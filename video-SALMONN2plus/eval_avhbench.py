"""Evaluate video-SALMONN 2+ + ABC on AVHBench.

--task qa       Audio-driven Video Hallucination + Video-driven Audio Hallucination (yes/no)
--task caption  AV Captioning

    accelerate launch video-SALMONN2plus/eval_avhbench.py --task qa \
        --data-dir /path/to/AVHBench --output results/salmonn_avhbench_qa_abc.jsonl
"""
import argparse
import json
import os
import sys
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

TASKS = {
    'qa': ['Audio-driven Video Hallucination', 'Video-driven Audio Hallucination'],
    'caption': ['AV Captioning'],
}
MAX_NEW_TOKENS = {'qa': 5, 'caption': 256}   # paper, Suppl. B.3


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


def main(args):
    accelerator = Accelerator()
    device = accelerator.device
    model, tokenizer, test_data = load_model_and_data(args.model_path, device)

    with open(os.path.join(args.data_dir, 'QA.json'), 'r', encoding='utf-8') as f:
        qa_data = json.load(f)
    dataset = AVHBenchDataset(qa_data, os.path.join(args.data_dir, 'videos'), TASKS[args.task])
    if args.limit:
        dataset.samples = dataset.samples[:args.limit]
    dataloader = accelerator.prepare(DataLoader(
        dataset, batch_size=1, shuffle=False, num_workers=args.num_workers, collate_fn=lambda batch: batch,
    ))
    if accelerator.is_main_process:
        print(f"{len(dataset)} samples ({args.task}), {accelerator.num_processes} process(es)")

    local_results = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"rank {accelerator.process_index}"):
            for sample in batch:
                question = sample['text']
                if sample['task'] != 'AV Captioning':
                    question = question + " Answer yes or no."
                start = time.time()
                try:
                    vp = sample['video_path']
                    branches = build_branches(test_data, va_video=vp, v_video=vp, a_source=vp,
                                              question=question, add_prompt=MODALITY_QUERY_PROMPT)
                    pred, weights = abc_decode(model, tokenizer, branches, device,
                                               max_new_tokens=args.max_new_tokens or MAX_NEW_TOKENS[args.task],
                                               return_weights=True,
                                               **abc_kwargs(args))
                except Exception as e:
                    pred, weights = f"ERROR: {e}", {'w_a': None, 'w_v': None}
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
                torch.cuda.empty_cache()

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
    parser = argparse.ArgumentParser(description="video-SALMONN 2+ + ABC on AVHBench")
    parser.add_argument('--model-path', default=MODEL_PATH)
    parser.add_argument('--task', choices=list(TASKS), default='qa')
    parser.add_argument('--data-dir', required=True, help='AVHBench folder with QA.json and videos/')
    parser.add_argument('--output', default='results/salmonn_avhbench_abc.jsonl')
    parser.add_argument('--max-new-tokens', type=int, default=0, help='0 = 5 for qa, 256 for caption')
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--limit', type=int, default=0, help='evaluate only the first N samples (0 = all)')
    add_abc_args(parser)
    main(parser.parse_args())
