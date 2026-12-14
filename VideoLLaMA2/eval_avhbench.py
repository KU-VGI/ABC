"""Evaluate VideoLLaMA2-AV + ABC on AVHBench.

--task qa       Audio-driven Video Hallucination + Video-driven Audio Hallucination (yes/no)
--task caption  AV Captioning

    accelerate launch VideoLLaMA2/eval_avhbench.py --task qa \
        --data-dir /path/to/AVHBench --output results/avhbench_qa_abc.jsonl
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

TASKS = {
    'qa': ['Audio-driven Video Hallucination', 'Video-driven Audio Hallucination'],
    'caption': ['AV Captioning'],
}
MAX_NEW_TOKENS = {'qa': 5, 'caption': 256}   # paper, Suppl. B.3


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


class AVHBenchDataset(Dataset):
    def __init__(self, qa_data, video_dir, tasks):
        self.samples = []
        for idx, item in enumerate(qa_data):
            task = item['task'][0] if isinstance(item['task'], list) else item['task']
            if task not in tasks:
                continue
            video_path = os.path.join(video_dir, f"{item['video_id']}.mp4")
            if not os.path.exists(video_path):
                print(f"[skip] missing video: {video_path}")
                continue
            self.samples.append({**item, 'idx': idx, 'task': task, 'video_path': video_path})

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def run_one(model, processor, tokenizer, sample, args):
    video_path = sample['video_path']
    question = sample['text']
    if sample['task'] != 'AV Captioning':
        question = question + " Answer yes or no."

    tensor_va = processor['video'](video_path, va=True)
    tensor_v = processor['video'](video_path, va=False)
    wav_path = extract_audio(video_path)
    try:
        tensor_a = processor['audio'](wav_path)
    finally:
        os.remove(wav_path)

    pred, weights = abc_decode(
        [tensor_va, tensor_v, tensor_a, None], question,
        model=model, tokenizer=tokenizer,
        add_prompt=MODALITY_QUERY_PROMPT,
        max_new_tokens=args.max_new_tokens or MAX_NEW_TOKENS[args.task],
        return_weights=True,
        **abc_kwargs(args),
    )
    return question, pred, weights


def main(args):
    accelerator = Accelerator()
    model, processor, tokenizer = model_init(
        model_path=args.model_path,
        device_map=accelerator.device,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )

    with open(os.path.join(args.data_dir, 'QA.json'), 'r', encoding='utf-8') as f:
        qa_data = json.load(f)
    dataset = AVHBenchDataset(qa_data, os.path.join(args.data_dir, 'videos'), TASKS[args.task])
    if args.limit:
        dataset.samples = dataset.samples[:args.limit]
    dataloader = accelerator.prepare(DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=args.num_workers,
        collate_fn=lambda batch: batch,
    ))
    if accelerator.is_main_process:
        print(f"{len(dataset)} samples ({args.task}), {accelerator.num_processes} process(es)")

    local_results = []
    for batch in tqdm(dataloader, desc=f"rank {accelerator.process_index}"):
        for sample in batch:
            start = time.time()
            try:
                question, pred, weights = run_one(model, processor, tokenizer, sample, args)
            except Exception as e:
                question, pred, weights = sample['text'], f"ERROR: {e}", {'w_a': None, 'w_v': None}
            local_results.append({
                'idx': sample['idx'],
                'video_id': sample['video_id'],
                'task': sample['task'],
                'text': question,
                'pred': pred,
                'label': sample['label'],
                'w_a': weights['w_a'],
                'w_v': weights['w_v'],
                'inference_time': time.time() - start,
            })

    accelerator.wait_for_everyone()
    gathered = accelerator.gather_for_metrics(local_results)
    if accelerator.is_main_process:
        results = sorted({r['idx']: r for r in gathered}.values(), key=lambda r: r['idx'])
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        n_err = sum(str(r['pred']).startswith('ERROR:') for r in results)
        print(f"saved {len(results)} results ({n_err} errors) to {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VideoLLaMA2-AV + ABC on AVHBench")
    parser.add_argument('--model-path', default='DAMO-NLP-SG/VideoLLaMA2.1-7B-AV')
    parser.add_argument('--task', choices=list(TASKS), default='qa')
    parser.add_argument('--data-dir', required=True, help='AVHBench folder with QA.json and videos/')
    parser.add_argument('--output', default='results/avhbench_abc.jsonl')
    parser.add_argument('--max-new-tokens', type=int, default=0, help='0 = 5 for qa, 256 for caption')
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--limit', type=int, default=0, help='evaluate only the first N samples (0 = all)')
    add_abc_args(parser)
    main(parser.parse_args())
