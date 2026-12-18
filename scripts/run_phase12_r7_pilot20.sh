#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
export HF_HUB_OFFLINE=1
py=/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python
models=(gpt-j-6b llama3.1 qwen3-8B)
pids=()
for i in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$((4+i)) "$py" -m locweak.method_v12.r7_runner --model "${models[i]}" --resume &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
(( failed == 0 )) || exit 1
CUDA_VISIBLE_DEVICES='' "$py" -m locweak.method_v12.r7_evaluate
