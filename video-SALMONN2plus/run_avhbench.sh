#!/usr/bin/env bash
# video-SALMONN 2+ + ABC on AVHBench (yes/no tasks + captioning).
#   AVH_DIR=/path/AVHBench NUM_GPUS=1 bash video-SALMONN2plus/run_avhbench.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

: "${AVH_DIR:?set AVH_DIR to the AVHBench folder (QA.json, videos/)}"
NUM_GPUS="${NUM_GPUS:-1}"
ABC_ARGS="--layer-start 29 --layer-end 32 --gamma 0.7 --tau 2.0 --k 1.0 \
          --alpha-sup 0.3 --alpha-res 1.2 --beta-sup 1.0 --beta-res 1.2"

accelerate launch --num_processes "$NUM_GPUS" video-SALMONN2plus/eval_avhbench.py \
    --task qa --data-dir "$AVH_DIR" --output results/salmonn_avhbench_qa_abc.jsonl $ABC_ARGS
python video-SALMONN2plus/score_avhbench.py --f results/salmonn_avhbench_qa_abc.jsonl

accelerate launch --num_processes "$NUM_GPUS" video-SALMONN2plus/eval_avhbench.py \
    --task caption --data-dir "$AVH_DIR" --output results/salmonn_avhbench_caption_abc.jsonl $ABC_ARGS
