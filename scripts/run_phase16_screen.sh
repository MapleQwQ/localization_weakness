#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="${PYTHON:-/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python}"

pids=()
cleanup() {
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || true; done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT TERM HUP

CUDA_VISIBLE_DEVICES=4 "$PY" -m locweak.phase16_eval.screen_knowedit --mode screen --model gpt-j-6b --device cuda:0 --only-zsre &
P4=$!; pids+=("$P4")

CUDA_VISIBLE_DEVICES=5 "$PY" -m locweak.phase16_eval.screen_knowedit --mode screen --model llama3.1 --device cuda:0 --only-zsre &
P5=$!; pids+=("$P5")

CUDA_VISIBLE_DEVICES=6 "$PY" -m locweak.phase16_eval.screen_knowedit --mode screen --model qwen3-8B --device cuda:0 --only-zsre &
P6=$!; pids+=("$P6")

wait "$P4"
wait "$P5"
wait "$P6"
pids=()

CUDA_VISIBLE_DEVICES='' "$PY" -m locweak.phase16_eval.screen_knowedit --mode finalize
echo "Phase 16 W0 screening + FREEZE_MANIFEST COMPLETE"
