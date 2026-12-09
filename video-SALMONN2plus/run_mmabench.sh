#!/usr/bin/env bash
# video-SALMONN 2+ + ABC on MMA-Bench, then scoring.
#   MMA_QUESTIONS=/path/mma_bench_va_alignment.jsonl MMA_VIDEOS=/path/processed_videos \
#   NUM_GPUS=1 bash video-SALMONN2plus/run_mmabench.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

: "${MMA_QUESTIONS:?set MMA_QUESTIONS to mma_bench_va_alignment.jsonl}"
: "${MMA_VIDEOS:?set MMA_VIDEOS to the processed clip folder}"
NUM_GPUS="${NUM_GPUS:-1}"
OUT="${OUT:-results/salmonn_mmabench_abc.jsonl}"

accelerate launch --num_processes "$NUM_GPUS" video-SALMONN2plus/eval_mmabench.py \
    --questions "$MMA_QUESTIONS" \
    --video-dir "$MMA_VIDEOS" \
    --output "$OUT" \
    --layer-start 29 --layer-end 32 --gamma 0.7 \
    --tau 2.0 --k 1.0 \
    --alpha-sup 0.3 --alpha-res 1.2 --beta-sup 1.0 --beta-res 1.2

python video-SALMONN2plus/score_mmabench.py --f "$OUT"
