#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${PYTHON:-/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python}"
models=(gpt-j-6b llama3.1 qwen3-8B)
pids=()
for i in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$((4+i)) "$py" -m locweak.method_v12.r8_part2_runner \
        --model "${models[i]}" --device cuda:0 --resume &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
done
(( failed == 0 )) || exit 1
CUDA_VISIBLE_DEVICES='' "$py" -m locweak.method_v12.r8_part2_evaluate
