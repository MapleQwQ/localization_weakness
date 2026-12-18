#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src
py="${PYTHON:-/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python}"
models=(gpt-j-6b llama3.1 qwen3-8B)

# Fail before any worker loads weights if either panel has a missing or stale source.
CUDA_VISIBLE_DEVICES='' "$py" - <<'PY'
from locweak.method_v12 import r6_blind_runner as run

for panel in run.PANELS:
    count = sum(len(run.preflight(tag, panel)) for tag in run.PHASE7_MODELS)
    print(panel, count, "R3 sources validated", flush=True)
PY

for panel in fresh20 rep60; do
    pids=()
    for i in 0 1 2; do
        CUDA_VISIBLE_DEVICES=$((4+i)) "$py" -m locweak.method_v12.r6_blind_runner \
            --panel "$panel" --model "${models[i]}" --device cuda:0 --resume &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    (( failed == 0 )) || exit 1
done

export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
for panel in pilot20 fresh20 rep60 dev80 dev100; do
    "$py" -m locweak.method_v12.r6_blind_evaluate --panel "$panel"
done
