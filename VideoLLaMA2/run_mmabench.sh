#!/usr/bin/env bash
# VideoLLaMA2-AV + ABC on MMA-Bench, then scoring.
#   MMA_QUESTIONS=/path/mma_bench_va_alignment.jsonl MMA_VIDEOS=/path/processed_videos \
#   NUM_GPUS=1 bash VideoLLaMA2/run_mmabench.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

: "${MMA_QUESTIONS:?set MMA_QUESTIONS to mma_bench_va_alignment.jsonl}"
: "${MMA_VIDEOS:?set MMA_VIDEOS to the processed clip folder}"
NUM_GPUS="${NUM_GPUS:-1}"
OUT="${OUT:-results/videollama2_mmabench_abc.jsonl}"

accelerate launch --num_processes "$NUM_GPUS" VideoLLaMA2/eval_mmabench.py \
    --questions "$MMA_QUESTIONS" \
    --video-dir "$MMA_VIDEOS" \
    --output "$OUT" \
    --layer-start 23 --layer-end 28 --gamma 2.0 \
    --tau 2.0 --k 1.0 \
    --alpha-sup 1.0 --alpha-res 0.75 --beta-sup 1.0 --beta-res 0.2

python VideoLLaMA2/score_mmabench.py --f "$OUT"
