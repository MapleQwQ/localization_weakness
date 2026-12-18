# Step 6 Part 2 · KN, PMET and NSE

Run `bash scripts/run_phase12_r8_step6_part2.sh` after review. The launcher uses the local EasyEdit interpreter (overridable with `PYTHON`), offline model loading, and one worker per GPU. GPT-J uses 4, Llama uses 5 and Qwen uses 6. Only after all workers succeed does a CPU process write `report_step6_part2.{md,json}`. All experiment writes are under `results/phase12_method_v4/r8_step6_part2/`. The existing Step 6 and diagnostic result trees are unnecessary for this run.

## Panel and comparisons

The runner imports `STEP6_IDS` and `cases` from `r8_step6_runner.py`. The production panel, in order, is 4593, 1756, 14270, 13365, 7623, 21791, 9626, 20345, 15883, 9902. It checks the frozen development manifest hash and model identities against the Phase 7 split audit. It uses no sealed requests, formal FiDAL data or CAL20 subjects or labels. The MMLU inputs for covariance and the unseen KR panel are separate.

The Phase 7 screen checks generated text. A separate offline CPU check loaded all three local BF16 checkpoints, batched these ten prompts with right padding, and took the argmax of the LM head at the last real token. The greedy token matched the single original continuation ID in **10/10 cases per model**. Each replacement is also one token with the repository's fixed space and no continuation BOS. On launch the runner checks the greedy ID again after placement. Only the audit reads the original answer. All selectors and editors see the same stripped request containing ID, task, prompt, subject and replacement. KN derives the original token from W₀.

All indices are zero-based. KN compares Native-Top1Layer, Native-Global, Random, FiDAL and DSV. PMET and NSE each compare Native-Default, Random, FiDAL and DSV. The cross-editor macro uses Native-Top1Layer for KN. Native-Global has its own within-KN paired comparison. Random uses the same request/model/editor seed convention as Step 6, uniformly over all legal starts. A single `r8_fidal_universal.scores` trajectory per request supplies the exact 60-step Eq. 4 down scores (FT field) for KN and sliding sums (MEMIT field) for both windows.

## Reference audit and frozen settings

Paths below are relative to `/data0/shuhanliu/code/LLM-Guided_Localization/reference/`. All models use the final normalized LM head (block 27, 31 or 35). Down writes use GPT-J `mlp.fc_out.weight` or Llama/Qwen `mlp.down_proj.weight`. Biases stay frozen. For PMET and NSE, `r8_editors.templates` generates five length-ten contexts once per model from The, Therefore, Because, I and You with seed 42. The subject-last key is the average of the bare key and the mean generated-context key. Optimization averages the six rewrite losses and uses a separate subject-last KL row for “{subject} is a”.

|Setting|GPT-J-6B|Llama-3.1|Qwen3-8B|
|---|---|---|---|
|KN source in `EasyEdit/hparams/KN/`|gpt-j-6B.yaml|llama3-8b.yaml|qwen2.5-7b.yaml|
|KN threshold, steps|0.1, 20|0.2, 20|0.2, 20|
|PMET source in `EasyEdit/hparams/PMET/`|gpt-j-6B.yaml|llama3.2-3b.yaml|same Llama transfer|
|PMET layers, width|3–8, 6|4–8, 5|4–8, 5|
|PMET loss evaluations, Adam rate|30, 0.2|25, 0.5|25, 0.5|
|PMET clamp, norm penalty, KL|0.75, 0.5, 1|1, 0.5, 0.0625|1, 0.5, 0.0625|
|NSE source in `NSE/hparams/NSE/`|EleutherAI_gpt-j-6B.json|Llama3-8B.json|same Llama transfer|
|NSE layers, width|3–8, 6|4–8, 5|4–8, 5|
|NSE loss evaluations, Adam rate|25, 0.5|25, 0.1|25, 0.1|
|NSE clamp, norm penalty, KL|0.75, 0.5, 0.0625|0.75, 0.5, 0.0625|0.75, 0.5, 0.0625|
|NSE strict norm gate, mass|(15, 100), 0.8|(2.5, 50), 1|(2.5, 50), 1|

### KN

Audit `EasyEdit/easyeditor/models/kn/kn_main.py` and its nested `knowledge_neurons/knowledge_neurons/{knowledge_neurons,patch}.py`. The wrapper passes the original answer to attribution. Here the W₀ greedy token substitutes for that field. The reference actually patches the **output of fc_in or gate_proj** at prompt-last, before GELU or the gated product. The down-projection input is the feature used to deploy the resulting update. The GPT-J YAML has 20 steps, Llama and Qwen have one. The latter yields only zero in `linspace(0,1,1)`, so the protocol uses 20 uniformly spaced points including both endpoints everywhere. Refinement is off, making p = 0.4 inactive.

For each layer, multiply the clean preactivation elementwise by the mean derivative of the original token probability along that layer's zero-to-clean path. The baseline forward also caches the causal prefix. One batched IG forward and backward covers independent (layer, step) rows. Each row replaces a single layer's activation, leaving the other layers free to respond. Scaling every layer in the same row would change the derivatives.

Native-Global selects every neuron strictly above the threshold times the global maximum. Native-Top1Layer chooses the layer containing the maximal neuron. This arm and the other single-layer arms use the same strict rule with that layer's own maximum. EasyEdit indexes the single greedy original embedding with a scalar and the one-token target with a list. Its subtraction and addition therefore give `v = e_new − 2 e_greedy` from the input embedding table. Write this vector on each selected down column and zero elsewhere. The implementation combines the update in FP32 before casting once to the parameter dtype. Native-Global preserves the multi-layer rule with the disclosed step count, tokenization and rounding conventions.

### PMET

Audit `EasyEdit/easyeditor/models/pmet/{pmet_main,compute_zs,compute_ks}.py`. The single rewrite-module branch calls **compute_zs**, jointly intervening at `attn.out_proj` or `self_attn.o_proj` and the MLP down output at the window end. It retains only the MLP target. There is no Llama-3-8B or Qwen PMET YAML. The Llama-7B alternative agrees on layers and uses 20 evaluations. The Llama-3 family file supplies the 25-evaluation schedule here. Its tied readout is mapped to each actual model's LM head.

Adam optimizes the two perturbations with separate norm caps relative to their own initial bare outputs. The objective sums weighted rewrite NLL, weighted KL(current ‖ initial) and the norm penalty coefficient times the sum of each perturbation norm divided by the squared corresponding initial norm. Initial NLL multiplier is 1. Stop below loss 0.05. When mean target probability equals mean best-token probability, stop if weighted KL ≤ 0.01, otherwise reduce the next NLL multiplier to 0.1. Reset it to 1 when equality ceases. The last evaluation has no update. The editor uses FP32 loss and command arithmetic with model-dtype injections. Before every write it remeasures the current key and window-end **MLP output**. Divide the remaining MLP residual by the square root of the remaining layer count.

### NSE

The two `nse/nse_main.py` files under `NSE/` and `AlphaEdit/` agree. See also `NSE/nse/{compute_z,compute_ks}.py` and the matching JSONs in both trees. For each independent endpoint the history term is zero. Optimize the **block output** command with the native NSE settings via `r8_editors.optimize_delta` (loss stop 0.05, final evaluation read-only). Check the strict residual gate before each pass. With `max_iterations=3` the last iteration cannot write, allowing at most two passes. Remeasure the key and remaining block residual before every write. Divide by the remaining layer count.

Sort absolute pooled-key entries descending. Retain the longest prefix with cumulative sum **≤** mass times total, excluding the entry that would overshoot. Mass 1 selects all columns. An empty prefix yields a zero response. Solve on the principal submatrix for that set and extend by zero. Only selected columns change. No history crosses requests or placement arms.

## Covariance and self-response

`src/locweak/empirical/covariance.py` saves a spectrum, a partial null basis and a Cholesky factor after adding 0.01 I. The cache lacks a raw full second moment. Phase 7 Llama metadata gives median eigenvalues 0.000223, 0.000321, 0.000408, 0.000457 and 0.000488 at layers 4–8. The old ridge is about 20–45 times those medians.

Both editors now use the same fresh uncentered second moments. Replay `data/phase4/mmlu_cal_512.json` (SHA-256 `a7a890cdb88abc82075f429f31826034a4580aed99c1fc2406cab477167f6010`), joining question and choices with spaces, batch 16, right padding, length limit 256. Accumulate the Gram matrix on real down-input tokens in FP64 in chunks of 12 layers. Store the raw FP32 lower triangle atomically under `cov_scaled/{model}/` with metadata, per-layer SHA-256, count and jitter. Reload verifies the same identity and hashes. The full three-model cache takes approximately 36.4 GiB of disk. Host-resident FP64 factors plus GPT-J's retained full matrices require about 202 GiB combined. Setup time is measured on launch.

Let C be the empirical second moment plus `1e-5 × mean(diag(moment)) I`. For a column set M, solve in FP64 for `u = C_MM⁻¹ k_M`, `q = k_Mᵀ u`, `d_M = u/(15000+q)`. This equals the restricted rank-one solve with `15000 C_MM + k_M k_Mᵀ`. PMET uses all columns. The actual write is the outer product of the scheduled residual and the zero-extended dual. Self-response is `kᵀ d = q/(15000+q)`.

**Offline CPU diagnostic.** On the ten Llama prompts, with CPU-generated contexts and W₀ pooled keys, reconstructing an approximate moment from the verified Phase 7 FP32 factor in FP64 as `LLᵀ − 0.01 I` gave the following per-layer means. This diagnostic only checks scale. The launcher rebuilds moments from tokens and never uses this subtraction.

|Layer|Old response|Scaled response|Mean scaled q|
|---|---:|---:|---:|
|4|0.0658|0.8483|92,070|
|5|0.0859|0.8404|84,503|
|6|0.1018|0.8249|74,531|
|7|0.0950|0.7827|54,888|
|8|0.0903|0.7570|47,397|

The average response rose from 0.0878 to 0.8107. The report records the fresh W₀ per-layer q and response in the placement journals and compares the mean native-window response with observed native Eff. No target Eff is assumed. No GPU experiments were run during implementation.

## One DSV score for all legal anchors

The implementation calls `r8_dsv_universal.score_dsv` directly. The universal module SHA-256 is `e4a52cbd0d9d0f555b612044df2bc832b46d5add29a6867493713908a4d12048`. The frozen request permits one prediction per rewrite row. Seven active logits plus a log-sum-exp tail yield eight shared VJPs at all block, attention and MLP outputs. One deployment VJP supplies the three margin gradients at all causal positions. WikiBank48 contributes 144 fixed inputs. Subject-last is used for positive and bank projections.

* KN deploys `v × sum(x_j for j in J_p)` for every layer p. A is 1 for a direct write and 0 for an empty set. IG is reused by all arms.
* PMET jointly rolls out the same two-vector Adam objective on the linearized logits for all layers together. The aggregate tail enters normalization and KL. Only explicit classes can win the best-token comparison. The window command is the MLP perturbation at its last layer.
* NSE uses exactly the Step 6 MEMIT block perturbation from `r6.rollout` for its **forecast**. The shared 25-evaluation MEMIT stage uses rate 0.5, KL 0.0625 and clamp/penalty 0.75/0.5 on GPT-J or 4/0.001 on Llama and Qwen. The **real edit** uses the native NSE settings above. The forecast applies the native masks, restricted solves, pass gates and residual schedule.

For both windows, freeze W₀ keys and duals. At each layer take the command minus the cumulative bare displacement, divide by the editor's schedule denominator, and multiply by `dᵀx` for each feature. Sum displacements in the additive stream and contract each site's full causal response with its own adjoint. This approximates the nonlinear remeasurement in the real edits. A is bare displacement norm divided by command norm, with zero for a zero command.

All three feed the same `Action.components` and `R_p = A_p × S_p × G_stop(p)`. S uses the minimum oriented positive projection relative to within-entity RMS noise. G is the mean sigmoid of shifted margins. Enforce sigma > 1e-12 and geometric smoothing in physical order. Invalid sites are JSON null and break adjacency. No candidate bans, learned parameters, fallback placements or label-dependent thresholds are used. If no score is valid, the shared winner raises.

## Integrity and tests

The runner commits all W₀ plans before editing. Each distinct editor/request/anchor has one endpoint. The global KN placement records its actual layer set and uses the earliest touched layer for exact prefix reuse. `PreparedMMLUPanel` evaluates the unseen 500 panel, `evaluate_factual_batched` uses the frozen base-correct neighbors, and `compute_empirical_h` gives request-level H. Zero updates stay in the panel. `WeightGuard` checks restoration byte for byte before a journal commit. Synchronized localization times include shared IG for every KN arm, and shared FiDAL or DSV costs repeat across editors. Bank setup, edit, evaluation and restoration are timed separately.

Each model directory contains placements, endpoints and per-editor JSONL journals plus identities. A restart reuses only matching fingerprints. The CPU evaluator rechecks the scores, picks, footprints, retention ratios and H values before computing paired DSV-minus-arm mean ΔH and win/tie/loss counts.

```bash
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /home/shuhanliu/miniconda3/envs/EasyEdit/bin/python -m pytest -q \
  tests/test_method_v12_r8_step6_part2.py tests/test_method_v12_r8_step6.py \
  tests/test_method_v12_r8_v2_diag.py
```
