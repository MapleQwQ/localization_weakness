# Phase 50 Round 1

Run from the repository root in Bash. The historical scripts in `scripts/` must be importable. All outputs live under `results/phase50_gpu/r1`.

## CPU preflight

```bash
export PYTHONPATH=src
py=/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python
pkg=locweak.phase50_gpu
exp1=results/phase50_gpu/r1/exp1
CUDA_VISIBLE_DEVICES="" "$py" -m "$pkg.plan_and_load"
CUDA_VISIBLE_DEVICES="" "$py" -m unittest -v "$pkg.test_cpu"
```

The manifest pins the inputs, unrounded cached metrics, canonical key digests and complete plan fingerprints. The core shards contain 4,619 / 4,789 / 4,141 / 4,127 edits. The separate bonus shards contain 223 / 225 / 225 / 225 edits. Their historical medians imply about 10.6 minutes per shard before loading and spot checks.

## GPU execution

Run the gate first. The sequential example uses physical GPU 0. For parallel gates use separate processes with one visible physical device each and replace `all` with `deepseek-llm-7b-base`, `llama3.1`, or `qwen3-8B`. Stop on any mismatch. Workers verify all three reports before starting.

```bash
CUDA_VISIBLE_DEVICES=0 "$py" -m "$pkg.run_parity_gate" --model all --device cuda:0
```

For each stage, launch one process for each value of `s` in 0, 1, 2, 3. Expose only the matching physical GPU. Wait for the four workers before reusing those GPUs. Each command below illustrates one shard. Repeating it resumes from the atomic checkpoints.

```bash
s=0
CUDA_VISIBLE_DEVICES="$s" "$py" -m "$pkg.run_exp1_worker" --shard-id "$s" --device cuda:0 \
  --plan "$exp1/missing_plan.json" --out-dir "$exp1/missing_edits"
CUDA_VISIBLE_DEVICES="$s" "$py" -m "$pkg.run_exp2_interventions" --shard-id "$s" --device cuda:0
CUDA_VISIBLE_DEVICES="$s" "$py" -m "$pkg.run_exp3_zsre" --mode 3a --shard-id "$s" --device cuda:0
CUDA_VISIBLE_DEVICES="$s" "$py" -m "$pkg.run_exp3_zsre" --mode 3b --shard-id "$s" --device cuda:0
CUDA_VISIBLE_DEVICES="$s" "$py" -m "$pkg.run_exp1_worker" --shard-id "$s" --device cuda:0 \
  --plan "$exp1/p2_bonus_plan.json" --out-dir "$exp1/p2_missing_edits"
```

Exp 2 orders relations lexicographically and requests by the specified hash within relation. The shared loop returns the unscaled value vector directly. The write for the covariance direction divides the value by the denominator to match native ROME rounding. RR must reproduce the historical native scan metrics. The target deltas are post minus pre. The field `proj_energy` is kᵀPk and `proj_fraction` divides it by kᵀk.

Exp 3a reconstructs W0 screening batches of 32, compares normalized target-length prefixes, and saves full generations. Exp 3b uses the full SHA-256 digest as a Python integer seed to sample two positions without replacement in the ordered leave-one-out list. The held-out IDs and normalized subjects serve only to reject leakage. Selection never uses held-out outcomes.

## CPU analysis

```bash
CUDA_VISIBLE_DEVICES="" "$py" -m "$pkg.analyze_phase50_r1"
```

Use `--partial` for completed subsets. Both modes write `analysis/phase50_r1_summary.json`. Coverage entries give observed and required counts. Full analysis includes P2 and recomputes the optimal assignment for every bootstrap draw, which can take several minutes. Exp 3b scoring requires complete core coverage.

The original panel field `Pref` subtracts the frozen per-request Random policy from Q. The uniform preference bounds allow every unseen outcome to vary over [0,1]. With all ZsRE layers present they coincide and the summary also reports `uniform_Pref`. CF all-layer coverage and complete ten-bank CF Dynamic reassignment remain outside this plan.
