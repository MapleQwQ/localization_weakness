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

(
    CUDA_VISIBLE_DEVICES=7 "$PY" -m locweak.phase14.raw_fresh20 --model qwen3-8B --device cuda:0
    CUDA_VISIBLE_DEVICES=7 "$PY" -m locweak.phase14.fidelity_and_kn --model qwen3-8B --device cuda:0
) &
P7=$!; pids+=("$P7")

(
    CUDA_VISIBLE_DEVICES=4 "$PY" -m locweak.phase14.m5_multilayer --model gpt-j-6b --device cuda:0 --shards 2 --shard 0
    CUDA_VISIBLE_DEVICES=4 "$PY" -m locweak.phase14.raw_fresh20 --model gpt-j-6b --device cuda:0
    CUDA_VISIBLE_DEVICES=4 "$PY" -m locweak.phase14.fidelity_and_kn --model gpt-j-6b --device cuda:0
) &
P4=$!; pids+=("$P4")

(
    CUDA_VISIBLE_DEVICES=5 "$PY" -m locweak.phase14.m5_multilayer --model gpt-j-6b --device cuda:0 --shards 2 --shard 1
    CUDA_VISIBLE_DEVICES=5 "$PY" -m locweak.phase14.raw_fresh20 --model llama3.1 --device cuda:0
    CUDA_VISIBLE_DEVICES=5 "$PY" -m locweak.phase14.fidelity_and_kn --model llama3.1 --device cuda:0
) &
P5=$!; pids+=("$P5")

wait "$P4"
wait "$P5"
wait "$P7"
pids=()

CUDA_VISIBLE_DEVICES='' "$PY" -m locweak.phase14.m5_multilayer --evaluate
CUDA_VISIBLE_DEVICES='' "$PY" -m locweak.phase14.raw_fresh20 --evaluate
CUDA_VISIBLE_DEVICES='' "$PY" -m locweak.phase14.fidelity_and_kn --evaluate
