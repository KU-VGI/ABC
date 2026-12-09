"""Accuracy on MMA-Bench, split by prompt type (visual / audio) and alignment.

    python <model folder>/score_mmabench.py --f results/mmabench_abc.jsonl
"""
import argparse
import json
import re


def normalize(text):
    text = str(text).lower().strip().replace("_", " ").replace("-", " ")
    return re.sub(r"[^a-z0-9\s]", "", text)


def is_correct(pred, target):
    pred, target = normalize(pred), normalize(target)
    if pred == target:
        return True
    if len(target.split()) == 1:          # single-word label: exact word match
        return target in pred.split()
    return target in pred                 # multi-word label: substring match


def score(path):
    stats = {}
    with open(path, 'r', encoding='utf-8') as f:
        rows = {}
        for line in f:
            if line.strip():
                d = json.loads(line)
                rows[d['id']] = d

    for d in rows.values():
        q_type = str(d.get('question_type', '')).lower()
        if q_type not in ('visual', 'audio'):
            continue
        split = 'align' if str(d.get('misalignment_type', '')).lower() == 'baseline' else 'misalign'
        label = d.get('label') or d.get('answer') or d.get('ground_truth') or ''
        key = (q_type, split)
        correct, total = stats.get(key, (0, 0))
        stats[key] = (correct + is_correct(d.get('pred', ''), label), total + 1)
    return stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--f', required=True, help='result jsonl from eval_mmabench.py')
    args = parser.parse_args()

    stats = score(args.f)
    print(f"{'Prompt':<8} {'Aligned':>16} {'Misaligned':>16}")
    for q_type in ('visual', 'audio'):
        cells = []
        for split in ('align', 'misalign'):
            correct, total = stats.get((q_type, split), (0, 0))
            cells.append(f"{100 * correct / total:6.2f}% ({total:>4})" if total else f"{'-':>16}")
        if any(stats.get((q_type, s)) for s in ('align', 'misalign')):
            print(f"{q_type:<8} {cells[0]:>16} {cells[1]:>16}")


if __name__ == "__main__":
    main()
