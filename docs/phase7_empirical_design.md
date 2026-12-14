# Phase 7 Empirical Study Design Specification (ACL 2027)

## 1. Research Goal & Scope
Conduct a rigorous, self-contained empirical study of existing knowledge-editing localization methods across 3 models and 2 distinct single-layer edit operators on CounterFact. Do **not** develop or tune any new localization method in this phase; preserve all prior `results/phase1..phase6` untouched and isolate all new artifacts under `data/phase7_empirical/` and `results/phase7_empirical/`.

## 2. Unified Experimental Matrix

### 2.1 Models (3 models, 96 layers total)
| Tag | Checkpoint Path | Depth $L$ | Target MLP Output Projection |
|---|---|---|---|
| `gpt-j-6b` | `/data0/shuhanliu/models/gpt-j-6b` | 28 | `transformer.h.{l}.mlp.fc_out.weight` (`nn.Linear`, `(4096, 16384)`) |
| `llama3.1` | `/data0/shuhanliu/models/llama3.1` | 32 | `model.layers.{l}.mlp.down_proj.weight` (`nn.Linear`, `(4096, 14336)`) |
| `qwen3-8B` | `/data0/shuhanliu/models/qwen3-8B` | 36 | `model.layers.{l}.mlp.down_proj.weight` (`nn.Linear`, `(4096, 12288)`) |

- Loading: `AutoModelForCausalLM.from_pretrained(..., local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa")` (with automatic `"eager"` fallback only if a model raises an unsupported SDPA error, recorded in metadata).
- Architecture fix required in `src/locweak/model_utils.py`: `get_mlp_down_proj_name(model, layer)` must inspect `get_layer_module(model, layer).mlp` for `down_proj`, `fc_out`, or `c_proj` in that order so GPT-J resolves `fc_out` cleanly without breaking GPT-2 `c_proj` or Llama/Qwen `down_proj`.

### 2.2 Dataset & Splits (CounterFact Only)
- Source: `/data0/shuhanliu/code/LLM-Guided_Localization/code/LLM_method/pre_experiment/E02/data/counterfact.json` (21,919 cases).
- Pre-edit 3-model common validity filter (strictly $W_0$-only, zero post-edit selection):
  1. Normalized `target_true` $\neq$ normalized `target_new` (both non-empty).
  2. `subject` is found in `prompt`, all ROME/AlphaEdit context templates, and `{subject} is a`, yielding non-empty `subject_tokens` on all 3 tokenizers.
  3. On all 3 base models $W_0$ (greedy generation, `max_new_tokens=12`, word-boundary prefix match): `matches_target(gen(prompt), target_true) == True` AND `matches_target(gen(prompt), target_new) == False`.
  4. `len(paraphrase_prompts) >= 1` and at least 1 base-correct neighborhood prompt (`len(N_r^+) >= 1`) on all 3 base models.
- Historical overlap audit:
  - Load all historical subject/prompt sets from `data/counterfact/{dev,dev_r2,dev_r3,dev_r4,layer_scan,test}.json`, `data/phase4/e4_factual_manifest.json`, and `results/phase3_blind/factual_paired_40.json`.
  - First attempt strict exclusion of ALL historically touched subjects and prompts; record complete screening funnel counts and per-relation availability in `data/phase7_empirical/split_audit.json`.
  - If strict exclusion yields $\ge 10$ relations with $\ge 5$ distinct valid subjects each plus $\ge 70$ additional distinct subjects for Calibration (20) + Independent Evaluation (50), build all 3 splits with zero historical overlap. If GPT-J's joint validity rate makes strict exclusion insufficient for 10 relations $\times$ 5 subjects, report exact coverage and allow only never-dev-tuned historical cases (still strictly disjoint from historical dev sets and strictly disjoint across Calibration / Empirical / Independent Evaluation in both normalized subjects and normalized prompts).
- Frozen Splits (`seed = 42`, saved to `data/phase7_empirical/splits.json`):
  - **Calibration Set**: 20 distinct subjects (for LGA, Strong-Fixed, and pilot verification).
  - **Empirical Set**: 50 distinct subjects — **10 relations × 5 distinct subjects per relation** (supports within-relation conditional swaps and relation-level Oracle).
  - **Independent Evaluation Set**: 50 distinct subjects reserved for future method evaluation (strictly untouched in Phase 7).

### 2.3 Shared Covariance Statistics (`MMLU-Cal-512`)
- For each of the 3 models, compute and cache raw FP32 uncentered second-moment matrices $C_\ell = \frac{1}{N_\ell} \sum_t k_{\ell,t} k_{\ell,t}^\top \in \mathbb{R}^{d_{\text{ff}} \times d_{\text{ff}}}$ over real (attention-masked) inputs $k_{\ell,t}$ to the target MLP output projection on `data/phase4/mmlu_cal_512.json` (512 MMLU questions, `max_length=256`, strictly disjoint from `mmlu_unseen_500.json`).
- Cache under `results/phase7_empirical/cov_cache/{model_tag}/`:
  - `cov_layer_{l}.pt` (raw FP32 $C_\ell$, or FP32 Cholesky factor `chol_layer_{l}.pt` for ROME with `ridge=0.01` + FP64 fallback if residual $> 10^{-3}$, AND AlphaEdit null-space basis `null_u_layer_{l}.pt` + singular value summary `svd_stats.json`).
  - Note: Saving thin `U_null` (columns of $U$ with $S_i < \tau_{\text{null}}$) instead of full $d_{\text{ff}} \times d_{\text{ff}}$ dense $P_\ell$ cuts disk & GPU RAM dramatically while preserving exact $P_\ell k = U_{\text{null}} (U_{\text{null}}^\top k)$.

### 2.4 Two Unified Single-Layer Editors
For every `(model, editor)` pair, all localizers and all $L$ candidate layers share identical frozen hyperparameters. Every edit starts from byte-exact $W_0$ and restores $W_0$ immediately after evaluation via `WeightGuard`.

1. **Covariance-Adjusted ROME (`ROME`)**:
   - Existing `ROMEEditor` rank-one update $\Delta W_\ell = v_\ell u_\ell^\top$ on `down_proj`/`fc_out`, `mom2_adjustment=True`, `mom2_ridge=0.01`, `v_num_grad_steps=25`, `v_lr=0.5`, `clamp_norm_factor=4.0`, `kl_factor=0.0625`, `v_stop_loss=0.05`, `context_templates=("{}", "The following is true: {}", "As a fact, {}")`.
   - `v_weight_decay`: `0.001` for `llama3.1` & `qwen3-8B` (matching existing validated config); `0.5` for `gpt-j-6b` (official ROME/WilKE GPT-J config, verified in pilot).
2. **Single-Layer AlphaEdit (`AlphaEdit`)**:
   - Explicitly documented as **Single-Layer AlphaEdit** (distinct from original multi-layer sequential AlphaEdit over `[3..8]`/`[4..8]` with cumulative `cache_c`).
   - Preserves official AlphaEdit (`reference/AlphaEdit/AlphaEdit/{AlphaEdit_main.py,compute_z.py,compute_ks.py}`) core mechanisms for single independent edits (`layers=[l]`, `cache_c=0`):
     - `compute_z`: optimizes residual-stream perturbation $\delta \in \mathbb{R}^{d_{\text{model}}}$ added to `layer_module` output at `subject_last` (`v_num_grad_steps=25`, `kl_factor=0.0625`, `v_weight_decay=0.5`, `clamp_norm_factor=0.75`, `v_stop_loss=0.05`, `v_loss_layer=L-1`, using deterministic context templates matching AlphaEdit's 6-prompt structure: `["{}"] + 5` fixed/model-cached prefixes).
     - `compute_ks`: mean input $k \in \mathbb{R}^{d_{\text{ff}}}$ to `down_proj`/`fc_out` at `subject_last` averaged over template groups.
     - Null-space projection: $P_\ell = U_{\ell,\text{null}} U_{\ell,\text{null}}^\top$ from SVD of $C_\ell$ with `nullspace_threshold=2e-2` (exact singular value distribution & null-space dimension audited per layer across all 3 models in pilot before freezing!).
     - Exact closed-form rank-1 update (`cache_c = 0`):
       $$u = U_{\ell,\text{null}} (U_{\ell,\text{null}}^\top k), \qquad \Delta W_\ell = \frac{1}{\lambda_{L2} + k^\top u}\, \delta \, u^\top \quad (\lambda_{L2} = 10.0),$$
       algebraically identical to `torch.linalg.solve(P @ (k @ k.T) + L2 * I, P @ k @ R.T).T` (verified by unit test to `< 1e-5` relative error!).
     - `v_lr`: `0.5` for `gpt-j-6b` (official `EleutherAI_gpt-j-6B.json`), `0.1` for `llama3.1` (official `Llama3-8B.json`) and `qwen3-8B` (verified in pilot on Calibration Set before freezing!).

### 2.5 Four Localizers (1 Faithful Implementation Each) + 3 Reference Policies
1. **Causal Tracing (`CT`)**: `ROMECTLocator(samples=10, window=10, seed=42)`, per-request argmax over all $L$ layers. Clearly labeled CT-based per-request layer selection.
2. **WilKE (`WilKE`)**: `WilKELocator` using official `LA(l) = ||Delta W_l||_F / ||W_l||_F` (unified score `-LA(l)`), internal covariance-adjusted ROME trial with **20 steps** (`v_num_grad_steps=20`, `v_lr=0.5`, `v_weight_decay=0.5`, `clamp_norm_factor=4.0`, `kl_factor=0.0625`, `mom2_adjustment=True`), exact weight restoration. Bounded search ceiling:
   - `gpt-j-6b`: `scanning_ceiling = 7` (`0..6`, official `EleutherAI_gpt-j-6B.json`).
   - `llama3.1`: `scanning_ceiling = 16` (`0..15`, `L // 2` bounded lower-half rule matching `gpt2-xl.json`).
   - `qwen3-8B`: `scanning_ceiling = 18` (`0..17`, `L // 2` bounded lower-half rule).
3. **FiDAL (`FiDAL`)**: `FiDALLocator(steps=60, lr=1e-4, seed=42, top_k=1, init_std=0.02, formula="eq4")` updated to support GPT-J `fc_out`. Selects argmax Eq. (4) score among MLP output projections (`down_proj`/`fc_out`), AND logs unrestricted `all@1` highest-scoring FFN matrix `(layer, module_name, score)` plus its agreement with `down@1` (without adding an extra FiDAL variant).
4. **LGA (`LGA`)**: Full upstream `Shrestha30/Golden-Layers-LGA` (`compute_lga_layer_scores(..., convention="upstream")` + `select_lga_layer` Tukey IQR fence) run on the 20-subject Calibration Set per model to pick one fixed golden layer per model.
5. **Reference Policies**:
   - `Random`: exact analytic uniform expectation across all $L$ layers (plus seeded paired draws for bootstrap/randomization checks).
   - `Strong-Fixed`: layer maximizing mean $H$ on the 20-subject Calibration Set, selected independently for each of the 6 `(model, editor)` pairs.
   - `Oracle`: post-hoc diagnostic upper bounds (Model-level, Relation-level, Request-level) computed on the Empirical Set.

### 2.6 Metrics (New 4-Term H-Score Without Code Retention)
- `Eff` $\in \{0, 1\}$: word-boundary prefix match on `prompt` vs `target_new` (`max_new_tokens=12`).
- `Gen` $\in [0, 1]$: fraction of `paraphrase_prompts` matching `target_new`.
- `Loc` $\in [0, 1]$: retention rate on $W_0$-correct neighborhood prompts $\mathcal{N}_r^+$ (fraction still predicting `target_true`).
- `KR` $\in [0, 1]$: retention rate on $W_0$-correct questions of the independent **`data/phase4/mmlu_unseen_500.json`** panel (next-token log-prob over `" A"," B"," C"," D"`).
- `H`: per-request harmonic mean `4 / (1/Eff + 1/Gen + 1/Loc + 1/KR)` (0 if any valid term is 0; `None` if any denominator is empty, reported with exact valid $n$, never imputed).
- **Per-endpoint telemetry** (all 13,440 endpoints): `eff`, `gen`, `loc`, `kr`, `h_score`, `nll_before`, `nll_after`, `nll_gain`, `kl_global` (frozen 24-sequence `estimation_r2` bank, seed 42, full-vocab forward KL), `param_update_norm`, `edit_time_s`, `eval_time_s`, `weight_restored`.

### 2.7 GPU 4 Performance Architecture (Zero-Loss Speedups)
- Precompute `w0_cache` (ROME/AlphaEdit keys & baseline KL) and `nll_before` once per `(model, request)`.
- Pre-tokenize and cache $W_0$-correct `mmlu_unseen_500` prompts sorted by length, evaluated in large batches (`batch_size=64` or `128`).
- Batch all factual generation prompts (`1 edit + paraphrases + W0-correct neighbors`) into ONE left-padded `model.generate` call per endpoint (verified in pilot to match sequential calls identically).
- Keep `ExactReferenceKLCache` on GPU (`keep_on_device=True`, `chunk_size=24`) for single-forward exact KL (~15 ms).
- Resumable atomic JSONL endpoint journals keyed by `(model_tag, editor_name, split, case_id, layer)` with strict config-fingerprint verification and shard support (`--layer-mod` / `--layer-rem` or `--case-start`/`--case-end`) so 2 worker processes can safely run concurrently on GPU 4 (~44 GiB total < 58 GiB free) to maximize GPU utilization!

## 3. Empirical Studies & Analysis Outputs
- **Study 1**: Full 6-matrix effectiveness table, paired bootstrap 95% CIs + Holm randomization $p$-values vs `Random` and `Strong-Fixed`, selection distribution & FiDAL `down@1` vs `all@1` agreement, Oracle Regret decomposition (`Search-Space Regret` + `Ranking Regret` for WilKE), layer quality curves & selection distribution plots.
- **Study 2**: Model/Relation/Request Oracle Headroom; Executed-edit Conditional Layer Swaps (Global + Within-Relation) for `CT`, `WilKE`, `FiDAL` × `ROME`, `AlphaEdit` × 3 models reporting $\Delta H$, $\Delta\text{Loc}$, 95% CIs, 10,000-draw permutation $p$-values, Holm corrections, valid swap counts, and layer concentration.
- **Study 3**:
  - Exp 3.1: Within-request Spearman $\rho$ (raw AND layer-mean-residualized) of `CT`, `WilKE`, `FiDAL` scores vs `Eff`, `Gen`, `Loc`, `KR`, `H` with valid $n$.
  - Exp 3.2: `nll_gain` vs `Eff`, `Gen`, `Loc`, `KR`, `H` on ALL endpoints and on `Eff == 1` endpoints; high-gain/high-damage quadrant rates.
  - Exp 3.3: Predictive power (within-request $\rho$ & high-damage AUROC) of raw locator scores, `nll_gain`, `param_update_norm`, and `kl_global` for `1 - KR` and `1 - Loc`; explicit count/rate of low-KL/high-local-damage endpoints.
  - Exp 3.4: Cross-editor ROME vs AlphaEdit layer ranking $\rho$, optimal-layer agreement, cross-editor transfer regret, and signal-effectiveness shifts; plus one pre-frozen 10-subject (1 per relation) fixed-step (`m=7`) short-run probe checkpoint across all layers for both ROME and AlphaEdit testing whether short-run `Gain` and `KL` predict full-edit outcomes.
