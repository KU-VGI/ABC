#!/usr/bin/env bash
# VideoLLaMA2-AV + ABC on AVHBench (yes/no tasks + captioning).
#   AVH_DIR=/path/AVHBench NUM_GPUS=1 bash VideoLLaMA2/run_avhbench.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

: "${AVH_DIR:?set AVH_DIR to the AVHBench folder (QA.json, videos/)}"
NUM_GPUS="${NUM_GPUS:-1}"
ABC_ARGS="--layer-start 23 --layer-end 28 --gamma 2.0 --tau 2.0 --k 1.0 \
          --alpha-sup 1.0 --alpha-res 0.75 --beta-sup 1.0 --beta-res 0.2"

accelerate launch --num_processes "$NUM_GPUS" VideoLLaMA2/eval_avhbench.py \
    --task qa --data-dir "$AVH_DIR" --output results/videollama2_avhbench_qa_abc.jsonl $ABC_ARGS
python VideoLLaMA2/score_avhbench.py --f results/videollama2_avhbench_qa_abc.jsonl

accelerate launch --num_processes "$NUM_GPUS" VideoLLaMA2/eval_avhbench.py \
    --task caption --data-dir "$AVH_DIR" --output results/videollama2_avhbench_caption_abc.jsonl $ABC_ARGS
