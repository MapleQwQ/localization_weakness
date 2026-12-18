# Step 7 DSV audit and launch

## Reproduce the CPU checks

From the repository root with the EasyEdit environment active, run

```bash
export PYTHONPATH=src CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python src/locweak/dsv_prod/verify_dev100.py
python -m pytest -q tests/test_dsv_prod.py tests/test_method_v12_r8_step6*.py
bash -n scripts/run_phase12_dsv_prod_fresh20.sh
```

The replay writes `dev100_canonical.{json,md}` under `results/phase12_method_v4/dsv_prod/`. It combines the two 24-entity raw **variances** with equal weights, takes the square root and uses the cached K=7 trajectory at update 20. It joins by ID before scoring and freezes all choices before reading development endpoints. The Strong-Fixed layer is the first locked Phase 8 index. The swapped operator supplies the other editor's placement on the same model and subject. The permutation test reassigns placements jointly across cells within nonsingleton relations.

## Audit before GPU launch

The optional CUDA numerical and placement parity test runs with a visible device via `CUDA_VISIBLE_DEVICES=4 python -m pytest -q tests/test_dsv_prod.py -k inverse_parity`. The CPU variant exercises the same FP32 inverse and FP64 restricted solve.

`bash scripts/run_phase12_dsv_prod_fresh20.sh` assigns GPT-J, Llama and Qwen to GPUs 4, 5 and 6. The workers verify the frozen development manifest, subject overlap audit, model identities, 20 trajectory records per model, and checksums for all covariance layers. The launcher resumes existing journals and runs the CPU evaluator only after all workers succeed. The evaluator can also run independently via `python -m locweak.dsv_prod.step6_v3_evaluate`.

The 420 instances each have one default placement, a seeded random placement, FiDAL-FFN and DSV. KN also has a global edit. LoRA and UnKE also have FiDAL-Block. Matching placements share a guarded edit. A missing subject or a failed DSV selection remains visible in the status counts. The report gives the number of paired instances and distinct subjects used in each contrast.

## Interpretation

- All nine editors use `core.score_dsv`. The three margins use the worst target offset against its best rival. ROME and AlphaEdit use capped-20. FT and LoRA forecast up to 25 Adam updates. MEMIT, PMET, NSE and UnKE use their editor-specific residual horizon, allowing for the final read-only step. KN has one sparse write. The sigmoid of a linearized margin is a forecast.
- UnKE-k10 runs ten local AdamW fit steps at each candidate and projects the response at prompt-last. All placements receive the same 50-step real fit. FT uses the linearized Adam forecast. LoRA uses the existing projection pairs, rank 8, alpha 16, learning rate 0.0005 and NLL threshold 0.01. The report provides merged-update norms relative to both the adapted matrices and the full block.
- KN uses the greedy continuation at the original weights in place of an externally supplied original label. It averages prompt-last integrated gradients over greedy prefixes. The column update follows EasyEdit's `knowledge_neurons.py` lines 147–196, 506–638 and 823–883. For multiple continuation tokens it adds the sum of new embeddings and subtracts the sum of greedy embeddings. For a single token it subtracts twice the greedy embedding. Tokenization uses the repository's fixed completion boundary.
- FiDAL-FFN and FiDAL-Block train separate multiplicative probes for 60 SGD steps at 0.0001 and read Eq. 4 after the last update. Down writes use the down score and windows sum those scores. For LoRA and UnKE the FFN baseline takes the layer of the highest-scoring FFN matrix. The block probe includes attention and sums over the editor's linear footprint.
- Full inverse storage is approximately 30.06, 26.31 and 21.74 GB respectively. The loader reserves 16 GiB beyond the inverse after model loading and streams rows from CPU if free space is insufficient or total VRAM is below 50 GB. GPT-J NSE gathers only its principal submatrix from the original CPU moment and applies the accepted jitter before FP64 Cholesky. The loader records accepted jitter per layer in `cov_meta/`. A CPU audit records `audit_only=true`. GPU setup recomputes the actual accepted values and replaces this metadata.
- `report_fresh20.json` includes synchronized times per request and arm. Solver times include local fits and charge cached solves at measured cost for standalone comparisons. Use `dsv_wall_s` once per request plus KN attribution for the combined selector. Edit time includes snapshot and measurement. Evaluation and restoration times are separate in the endpoint journals. The Markdown report summarizes by editor and model. The model macro resamples subjects after averaging their paired model differences.
