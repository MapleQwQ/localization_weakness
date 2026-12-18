#!/usr/bin/env bash
set -e
export PYTHONPATH=src
py=/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python
models=(gpt-j-6b llama3.1 qwen3-8B)
pids=()
for i in 0 1 2; do
    CUDA_VISIBLE_DEVICES=$((4+i)) "$py" -m locweak.method_v12.r6_runner --model "${models[i]}" --resume &
    pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
(( failed == 0 )) || exit 1
CUDA_VISIBLE_DEVICES='' "$py" -m locweak.method_v12.r6_evaluate
