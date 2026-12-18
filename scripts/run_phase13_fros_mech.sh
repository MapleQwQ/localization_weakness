#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
py=${PYTHON:-/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python}
models=(gpt-j-6b llama3.1 qwen3-8B)
IFS=, read -r -a devices <<< "${FROS_GPUS:-4,5,6}"
[[ ${#devices[@]} == 3 ]] || { echo "Set FROS_GPUS to three comma-separated IDs" >&2; exit 2; }
# With no arguments the literal fact-isolation preflight fails closed.
# Pass --allow-positive-fact only if the protocol permits intended positive facts.
CUDA_VISIBLE_DEVICES='' "$py" -m locweak.fros.audit "$@"
pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP
for i in 0 1 2; do
    CUDA_VISIBLE_DEVICES="${devices[i]}" "$py" -m locweak.fros.runner --model "${models[i]}" "$@" &
    pids+=("$!")
done
failed=0
for i in 0 1 2; do
    wait "${pids[i]}" || failed=1
    unset 'pids[i]'
done
(( failed == 0 )) || exit 1
CUDA_VISIBLE_DEVICES='' "$py" -m locweak.fros.evaluate
