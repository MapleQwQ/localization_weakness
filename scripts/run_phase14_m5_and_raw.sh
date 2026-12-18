#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py="${PYTHON:-/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python}"
IFS=, read -ra devices <<< "${P14_GPUS:-5,6,7}"
models=(gpt-j-6b llama3.1 qwen3-8B qwen3-8B)
count=${#devices[@]}
if ((count != 3 && count != 4)); then
    echo 'P14_GPUS requires three or four distinct GPU indices' >&2
    exit 2
fi
declare -A used=()
for gpu in "${devices[@]}"; do
    [[ "$gpu" =~ ^[0-9]+$ && -z "${used[$gpu]:-}" ]] || exit 2
    used[$gpu]=1
done
modules=(m5_multilayer raw_fresh20)
for module in "${modules[@]}"; do
    pids=()
    for i in "${!devices[@]}"; do
        shard=()
        if (( count == 4 && i >= 2 )); then
            shard=(--shards 2 --shard "$((i-2))")
        fi
        CUDA_VISIBLE_DEVICES="${devices[i]}" "$py" -m "locweak.phase14.$module" \
            --model "${models[i]}" --device cuda:0 "${shard[@]}" &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    (( failed == 0 )) || exit 1
done
for module in "${modules[@]}"; do
    CUDA_VISIBLE_DEVICES='' "$py" -m "locweak.phase14.$module" --evaluate
done
