"""Evaluate VideoLLaMA2-AV + ABC on MMA-Bench (visual and audio prompts).

The visual stream is taken from `visual_source` and the audio stream from
`audio_source` of each sample, so aligned and misaligned pairs are both covered.

    accelerate launch VideoLLaMA2/eval_mmabench.py \
        --questions /path/to/mma_bench_va_alignment.jsonl \
        --video-dir /path/to/processed_videos \
        --output results/mmabench_abc.jsonl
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
from config import MODALITY_QUERY_PROMPT, abc_kwargs, add_abc_args, add_videollama2_to_path  # noqa: E402

add_videollama2_to_path()
from videollama2 import model_init  # noqa: E402

from abc_decode import abc_decode  # noqa: E402


def extract_audio(src_path):
    """Extract a 16 kHz mono wav from a video file with ffmpeg."""
    fd, wav_path = tempfile.mkstemp(suffix='.wav')
    os.close(fd)
    result = subprocess.run(
        ['ffmpeg', '-i', src_path, '-vn', '-acodec', 'pcm_s16le', '-ar', '16000', '-ac', '1', wav_path, '-y'],
        stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True,
    )
    if result.returncode != 0 or os.path.getsize(wav_path) == 0:
        os.remove(wav_path)
        raise RuntimeError(f"ffmpeg failed for {src_path}: {result.stderr[-500:]}")
    return wav_path


class MMABenchDataset(Dataset):
    def __init__(self, questions, video_processor, audio_processor, video_dir):
        self.questions = questions
        self.video_processor = video_processor
        self.audio_processor = audio_processor
        self.video_dir = video_dir

    def __len__(self):
        return len(self.questions)

    @staticmethod
    def clip_name(source):
        start = source.get('start', 0.0)
        end = source.get('end', start + 10.0)
        return f"{source['ytid']}_{start}_{end}.mp4"

    def __getitem__(self, idx):
        sample = self.questions[idx]
        v_name = self.clip_name(sample['visual_source'])
        a_name = self.clip_name(sample['audio_source'])
        video_path = os.path.join(self.video_dir, v_name)
        audio_path = os.path.join(self.video_dir, a_name)
        for p in (video_path, audio_path):
            if not os.path.exists(p):
                print(f"[skip] missing file: {p}")
                return None

        try:
            tensor_v = self.video_processor(video_path, va=False)
            wav_path = extract_audio(audio_path)
            try:
                tensor_a = self.audio_processor(wav_path)
            finally:
                os.remove(wav_path)
        except Exception as e:
            print(f"[skip] {sample['id']}: {e}")
            return None

        return {
            'tensor_va': {'video': tensor_v, 'audio': tensor_a},
            'tensor_v': tensor_v,
            'tensor_a': tensor_a,
            'id': sample['id'],
            'question': sample['prompt'],
            'answer': sample['answer'],
            'question_type': sample.get('question_type', 'unknown'),
            'misalignment_type': sample.get('misalignment_type', 'unknown'),
            'video_path': video_path,
            'audio_path': audio_path,
        }


def load_questions(path):
    with open(path, 'r', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def main(args):
    accelerator = Accelerator()
    model, processor, tokenizer = model_init(
        model_path=args.model_path,
        device_map=accelerator.device,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    questions = load_questions(args.questions)
    questions = [q for q in questions if q.get('question_type') in ('visual', 'audio')]
    if args.limit:
        questions = questions[:args.limit]
    dataset = MMABenchDataset(questions, processor['video'], processor['audio'], args.video_dir)
    dataloader = accelerator.prepare(DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=args.num_workers,
        collate_fn=lambda batch: batch,
    ))
    if accelerator.is_main_process:
        print(f"{len(dataset)} samples, {accelerator.num_processes} process(es)")

    local_results = []
    for batch in tqdm(dataloader, desc=f"rank {accelerator.process_index}"):
        for sample in batch:
            if sample is None:
                continue
            start = time.time()
            try:
                pred, weights = abc_decode(
                    [sample['tensor_va'], sample['tensor_v'], sample['tensor_a'], None],
                    sample['question'], model=model, tokenizer=tokenizer,
                    add_prompt=MODALITY_QUERY_PROMPT,
                    max_new_tokens=args.max_new_tokens,
                    return_weights=True,
                    **abc_kwargs(args),
                )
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
    parser = argparse.ArgumentParser(description="VideoLLaMA2-AV + ABC on MMA-Bench")
    parser.add_argument('--model-path', default='DAMO-NLP-SG/VideoLLaMA2.1-7B-AV')
    parser.add_argument('--questions', required=True, help='mma_bench_va_alignment.jsonl')
    parser.add_argument('--video-dir', required=True, help='folder with <ytid>_<start>_<end>.mp4 clips')
    parser.add_argument('--output', default='results/mmabench_abc.jsonl')
    parser.add_argument('--max-new-tokens', type=int, default=5)
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--limit', type=int, default=0, help='evaluate only the first N samples (0 = all)')
    add_abc_args(parser)
    main(parser.parse_args())
