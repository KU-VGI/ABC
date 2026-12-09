"""Yes/no accuracy per AVHBench task.

    python VideoLLaMA2/score_avhbench.py --f results/avhbench_qa_abc.jsonl
"""
import argparse
import json
from collections import defaultdict


def normalize_answer(text):
    if isinstance(text, list):
        text = text[0] if text else None
    if not isinstance(text, str):
        return None
    text = text.strip().lower()
    if "yes" in text:
        return "yes"
    if "no" in text:
        return "no"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--f', required=True, help='result jsonl from eval_avhbench.py --task qa')
    args = parser.parse_args()

    stats = defaultdict(lambda: [0, 0])
    with open(args.f, 'r', encoding='utf-8') as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            task = d['task'][0] if isinstance(d['task'], list) else d['task']
            if task == 'AV Captioning':
                continue
            pred, label = normalize_answer(d['pred']), normalize_answer(d['label'])
            stats[task][1] += 1                       # unparsable answers count as wrong
            if pred is not None and pred == label:
                stats[task][0] += 1

    for task, (correct, total) in sorted(stats.items()):
        print(f"{task:<36} {100 * correct / total:6.2f}%  ({correct}/{total})")


if __name__ == "__main__":
    main()
