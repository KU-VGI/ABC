"""Evaluate video-SALMONN 2+ + ABC on MMA-Bench (visual and audio prompts).

video-SALMONN 2+ reads media from files, so for misaligned samples the video
stream of `visual_source` and the audio stream of `audio_source` are first
muxed into one temporary mp4 with ffmpeg.

    accelerate launch video-SALMONN2plus/eval_mmabench.py \
        --questions /path/to/mma_bench_va_alignment.jsonl \
        --video-dir /path/to/processed_videos \
        --output results/salmonn_mmabench_abc.jsonl
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import torch
from accelerate import Accelerator
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import MODALITY_QUERY_PROMPT, MODEL_PATH, abc_kwargs, add_abc_args, add_salmonn_to_path  # noqa: E402

add_salmonn_to_path()
from abc_decode import abc_decode  # noqa: E402
from salmonn_io import build_branches, load_model_and_data  # noqa: E402


def mux_video_audio(video_path, audio_source_path):
    """Video stream of `video_path` + audio stream of `audio_source_path`."""
    fd, out_path = tempfile.mkstemp(suffix='.mp4')
    os.close(fd)
    result = subprocess.run(
        ['ffmpeg', '-i', video_path, '-i', audio_source_path,
         '-c:v', 'copy', '-map', '0:v:0', '-map', '1:a:0', '-shortest', out_path, '-y'],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    if result.returncode != 0 or os.path.getsize(out_path) == 0:
        os.remove(out_path)
        raise RuntimeError(f"ffmpeg mux failed: {result.stderr[-500:]}")
    return out_path


def clip_name(source):
    start = source.get('start', 0.0)
    end = source.get('end', start + 10.0)
    return f"{source['ytid']}_{start}_{end}.mp4"


class MMABenchDataset(Dataset):
    def __init__(self, questions, test_data, video_dir):
        self.questions = questions
        self.test_data = test_data
        self.video_dir = video_dir

    def __len__(self):
        return len(self.questions)

    def __getitem__(self, idx):
        sample = self.questions[idx]
        v_path = os.path.join(self.video_dir, clip_name(sample['visual_source']))
        a_path = os.path.join(self.video_dir, clip_name(sample['audio_source']))
        for p in (v_path, a_path):
            if not os.path.exists(p):
                print(f"[skip] missing file: {p}")
                return None

        muxed = None
        try:
            if v_path == a_path:
                va_path = v_path
            else:
                muxed = va_path = mux_video_audio(v_path, a_path)
            branches = build_branches(self.test_data, va_video=va_path, v_video=v_path, a_source=a_path,
                                      question=sample['prompt'], add_prompt=MODALITY_QUERY_PROMPT)
        except Exception as e:
            print(f"[skip] {sample['id']}: {e}")
            return None
        finally:
            if muxed and os.path.exists(muxed):
                os.remove(muxed)

        return {
            'branches': branches,
            'id': sample['id'],
            'question': sample['prompt'],
            'answer': sample['answer'],
            'question_type': sample.get('question_type', 'unknown'),
            'misalignment_type': sample.get('misalignment_type', 'unknown'),
            'video_path': v_path,
            'audio_path': a_path,
        }


def main(args):
    accelerator = Accelerator()
    device = accelerator.device
    model, tokenizer, test_data = load_model_and_data(args.model_path, device)

    with open(args.questions, 'r', encoding='utf-8') as f:
        questions = [json.loads(line) for line in f if line.strip()]
    questions = [q for q in questions if q.get('question_type') in ('visual', 'audio')]
    if args.limit:
        questions = questions[:args.limit]

    dataloader = accelerator.prepare(DataLoader(
        MMABenchDataset(questions, test_data, args.video_dir),
        batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=lambda batch: batch,
    ))
    if accelerator.is_main_process:
        print(f"{len(questions)} samples, {accelerator.num_processes} process(es)")

    local_results = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"rank {accelerator.process_index}"):
            for sample in batch:
                if sample is None:
                    continue
                start = time.time()
                try:
                    pred, weights = abc_decode(model, tokenizer, sample['branches'], device,
                                               max_new_tokens=args.max_new_tokens, return_weights=True,
                                               **abc_kwargs(args))
                except Exception as e:
                    pred, weights = f"ERROR: {e}", {'w_a': None, 'w_v': None}
                local_results.append({
                    'id': sample['id'],
                    'question': sample['question'],
                    'pred': pred,
                    'label': sample['answer'],
                    'question_type': sample['question_type'],
                    'misalignment_type': sample['misalignment_type'],
                    'video_path': sample['video_path'],
                    'audio_path': sample['audio_path'],
                    'w_a': weights['w_a'],
                    'w_v': weights['w_v'],
                    'inference_time': time.time() - start,
                })
                torch.cuda.empty_cache()

    accelerator.wait_for_everyone()
    gathered = accelerator.gather_for_metrics(local_results)
    if accelerator.is_main_process:
        results = sorted({r['id']: r for r in gathered}.values(), key=lambda r: r['id'])
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        n_err = sum(str(r['pred']).startswith('ERROR:') for r in results)
        print(f"saved {len(results)} results ({n_err} errors) to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="video-SALMONN 2+ + ABC on MMA-Bench")
    parser.add_argument('--model-path', default=MODEL_PATH)
    parser.add_argument('--questions', required=True, help='mma_bench_va_alignment.jsonl')
    parser.add_argument('--video-dir', required=True, help='folder with <ytid>_<start>_<end>.mp4 clips')
    parser.add_argument('--output', default='results/salmonn_mmabench_abc.jsonl')
    parser.add_argument('--max-new-tokens', type=int, default=5)
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--limit', type=int, default=0, help='evaluate only the first N samples (0 = all)')
    add_abc_args(parser)
    main(parser.parse_args())
