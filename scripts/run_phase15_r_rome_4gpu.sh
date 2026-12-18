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

# Step 0: Resident-cache latency & VRAM benchmark across GPUs 4, 5, 6 (~25s total)
CUDA_VISIBLE_DEVICES=4 "$PY" -m locweak.phase15_ros.benchmark_efficiency --model gpt-j-6b --device cuda:0 &
E4=$!; pids+=("$E4")
CUDA_VISIBLE_DEVICES=5 "$PY" -m locweak.phase15_ros.benchmark_efficiency --model llama3.1 --device cuda:0 &
E5=$!; pids+=("$E5")
CUDA_VISIBLE_DEVICES=6 "$PY" -m locweak.phase15_ros.benchmark_efficiency --model qwen3-8B --device cuda:0 &
E6=$!; pids+=("$E6")
wait "$E4" "$E5" "$E6"
pids=()

# Step 1: r-ROME CAL20 all-layer scans (1,920 endpoints across GPUs 4, 5, 6, 7)
# Qwen (720) split across GPUs 6 & 7 (360 each); GPT-J (560) on GPU 4; Llama (640) on GPU 5
CUDA_VISIBLE_DEVICES=4 "$PY" -m locweak.phase15_ros.run_r_rome --mode cal20 --model gpt-j-6b --device cuda:0 &
C4=$!; pids+=("$C4")
CUDA_VISIBLE_DEVICES=5 "$PY" -m locweak.phase15_ros.run_r_rome --mode cal20 --model llama3.1 --device cuda:0 &
C5=$!; pids+=("$C5")
CUDA_VISIBLE_DEVICES=6 "$PY" -m locweak.phase15_ros.run_r_rome --mode cal20 --model qwen3-8B --device cuda:0 --shards 2 --shard 0 &
C6=$!; pids+=("$C6")
CUDA_VISIBLE_DEVICES=7 "$PY" -m locweak.phase15_ros.run_r_rome --mode cal20 --model qwen3-8B --device cuda:0 --shards 2 --shard 1 &
C7=$!; pids+=("$C7")
wait "$C4" "$C5" "$C6" "$C7"
pids=()

# Step 2: r-ROME Dev-100 union-of-locators real edits across all 100 subjects x 3 models
# Qwen split across GPUs 6 & 7; GPT-J on GPU 4; Llama on GPU 5
CUDA_VISIBLE_DEVICES=4 "$PY" -m locweak.phase15_ros.run_r_rome --mode dev100 --model gpt-j-6b --device cuda:0 &
D4=$!; pids+=("$D4")
CUDA_VISIBLE_DEVICES=5 "$PY" -m locweak.phase15_ros.run_r_rome --mode dev100 --model llama3.1 --device cuda:0 &
D5=$!; pids+=("$D5")
CUDA_VISIBLE_DEVICES=6 "$PY" -m locweak.phase15_ros.run_r_rome --mode dev100 --model qwen3-8B --device cuda:0 --shards 2 --shard 0 &
D6=$!; pids+=("$D6")
CUDA_VISIBLE_DEVICES=7 "$PY" -m locweak.phase15_ros.run_r_rome --mode dev100 --model qwen3-8B --device cuda:0 --shards 2 --shard 1 &
D7=$!; pids+=("$D7")
wait "$D4" "$D5" "$D6" "$D7"
pids=()

# Step 3: Evaluate r-ROME & CAL20 comparison report
CUDA_VISIBLE_DEVICES='' "$PY" -m locweak.phase15_ros.run_r_rome --mode evaluate
echo "Phase 15 Suite B (r-ROME + Resident Efficiency) COMPLETE"
