# Step 6 frozen protocol and local source audit

Run `bash scripts/run_phase12_r8_step6_4editors.sh` from the repository. The script assigns GPT-J, Llama and Qwen to CUDA devices 4, 5 and 6 respectively, waits for all workers and runs the report with CUDA hidden. It defaults to the EasyEdit environment. Set `PYTHON` to select another interpreter. All models and inputs must already exist locally.

## What “Native-Default” means

The arm holds the benchmark editor and footprint fixed and uses the reference placement wherever available. Indices are zero-based, endpoints inclusive. All paths below are relative to `/data0/shuhanliu/code/LLM-Guided_Localization/reference/EasyEdit/hparams`.

|Editor|GPT-J-6B|Llama-3.1-8B-Instruct|Qwen3-8B|
|---|---|---|---|
|FT-M|21 · `FT/gpt-j-6B.yaml`|21 · `FT/llama3-8b.yaml`|27 · `FT/qwen2.5-7b.yaml`|
|LoRA|14 · `LoRA/gpt-j-6B.yaml`|16 · `LoRA/llama3.1-8b.yaml`|18 · `LoRA/qwen2.5-7b.yaml`|
|MEMIT|3–8 · `MEMIT/gpt-j-6B.yaml`|4–8 · `MEMIT/llama3.2-3b.yaml` and `MEMIT/llama-7b.yaml`|4–8 · `MEMIT/qwen2.5-7b.yaml`|
|UnKE|7 · transferred from `reference/UnKE/code/config.py`|7 · `UnKE/Llama3-8B-Instruct.json`|7 · `UnKE/Qwen2.5-7B-Instruct.json`|

There is no exact Qwen3-8B config in these directories, no GPT-J UnKE config, and only LoRA has an exact Llama-3.1 file. The two Llama MEMIT configs agree on the window and optimization settings. The loss reads the actual final block through the model's normalization and LM head, layers 27, 31 and 35 respectively. All methods use the repository's fixed prompt/completion boundary and untemplated prompts.

- **FT** uses the `ft/ft_main.py` target_new branch requested for FT-M. The files default to prompt_last (FT-L). Training masks the prompt, minimizes autoregressive target NLL with Adam for up to 25 steps at 0.0005 and stops below 0.01. Weight decay and KL are zero. All three files disable the norm constraint. Only the down weight is trainable, including on GPT-J where the YAML substring could also select a bias.
- **LoRA** uses GPT-J fc_in and fc_out or grouped-query q_proj and v_proj. All three YAMLs set `layers: []`, which `lora/lora_main.py` maps to PEFT's unrestricted `layers_to_transform=None`. The benchmark restricts every arm to one layer, choosing the upper middle index `depth // 2` for the default. GPT-J and Llama specify AdaLoRA, Qwen specifies LoRA. The requested fixed-rank variant uses rank 8, alpha 32, Kaiming-uniform A, zero B, dropout 0.1, Adam at 0.005, zero weight decay and 50/50/60 steps. Masks and initialization use private request-seeded generators shared across placements. Training hooks are removed before merging 4 BA for evaluation.
- **MEMIT** follows `memit/{compute_z,compute_ks,memit_main}.py`. Optimize the subject-last block output at the window end with Adam, 25 loss evaluations (at most 24 updates), learning rate 0.5, stop below 0.05, KL 0.0625 on “subject is a”. Clamp and norm penalty pairs are (0.75, 0.5) for GPT-J and (4, 0.001) otherwise. Generate five top-five sampled prefixes from the native seeds to length ten once per model, seed 42. Average the bare and generated key groups equally. The real editor remeasures the keys and final residual after each update. With the checked Phase 7 Cholesky factor of C including ridge 0.01, the solve is `v = C^-1 k`, `d = v / (15000 + kᵀv)`. Use the outer product of the remaining residual divided by remaining layer count with d. The cache uses the empirical MMLU calibration inputs, separate from the unseen KR panel. This substitutes the requested local cache for EasyEdit's Wikipedia moments.
- **UnKE** follows `unke/{compute_z,unke_main}.py` and `reference/UnKE/code/{compute_z,unke}.py`. Stage one uses prompt-last, 25 evaluations, up to 24 Adam updates at 0.5, clamp 4, penalty 0.001, no KL or loss stop. Stage two fits the entire block for 50 AdamW steps at 0.0002 with decay 0.01 except layer norms. The loss adds two separate all-token mean squared errors. Only the last prompt output changes in the targets. Preserve the 20 generic bare UNIV20 texts, separate from WikiBank48 and evaluation prompts. Native block arguments, including position encodings and masks, are cached at W0. Only the selected block runs during stage two.

## Localization and interpretation

The local FiDAL paper (`reference_paper/ACL/Xu 等 - Fisher-Driven Adaptive Locating for Knowledge Edit.pdf`, Algorithm 1, Table 5 and Limitations) ranks individual FFN matrices. It gives no LoRA placement rule. The Step 6 extension includes attention in the same multiplicative probe, runs 60 SGD steps at 0.0001 and reads Eq. 4 once after the final update. Select one legal placement by down score, sum of adapter-module scores, sliding sum of down scores or sum of all block linear scores, respectively. These are benchmark aggregations. The existing FFN-only locator retains its original scope.

The DSV training graph batches separate rows for each target offset and the MEMIT KL probe. Seven active classes including the target plus one log-sum-exp tail cost eight shared backward passes. One further batched VJP contracts deployed perturbations on every token against the three worst-token target-versus-best-rival margins at W0. The 144 bank examples are captured together once per worker. Positive and bank features use subject-last for projection writes and prompt-last for the UnKE block fit.

|Action|Forecast at the unedited weights|Delivery A|
|---|---|---|
|FT|Exact token-pair weight Gram, factored SGD at the FT rate and stop rule. The real editor uses Adam.|1|
|LoRA|Adam on both factors of the linearized logit map, shared dropout draws, concatenated module displacements and summed VJP contributions.|1|
|MEMIT|R6 block-output Adam with the native loss, followed by the remaining-residual schedule with frozen keys. Sum the local writes in the additive residual stream and contract each site's own adjoint.|Bare displacement norm divided by command norm|
|UnKE|R6 block-output Adam, then the minimum-norm linear least-squares response on all block inputs with the two native MSE weights, via a Gram pseudoinverse.|Bare displacement norm divided by command norm|

The forecasts are approximations to nonlinear edits. In particular the MEMIT forecast holds keys fixed and the UnKE fit linearizes the block response. All four feed the same score. Project onto the unit bare displacement, take the minimum oriented positive projection divided by the raw within-entity RMS deviation, then multiply by A and mean sigmoid margin. Exclude sigma ≤ 1e-12. For geometric smoothing exclude negative products and keep gaps in physical order. Isolated valid sites have zero support. No calibration labels, shrinkage, tuned thresholds or fallback placements enter the score. JSON null denotes excluded sites. NoDel sets A to one, Nom skips smoothing and t1 uses the first forecast update. Only the four main arms trigger edits.

## Integrity and runtime

The manifest hash pins the development data. Only the ten registered IDs enter the run. The localizers and editors receive stripped requests. Base-correct neighbor indices, `evaluate_factual_batched`, `PreparedMMLUPanel` (unseen 500, batch size 64) and `compute_empirical_h` come from Phase 7. Every edit is guarded, including the merged LoRA weights. A true zero edit stays in the results. The runner freezes placements before editing, groups by earliest edited layer for exact prefix reuse and commits each unique restored endpoint before assembling editor JSONL files. The script resumes the fingerprinted journals after interruption.

Outputs live in `results/phase12_method_v4/r8_step6/`. Each model directory contains placements, unique endpoints, identities and one JSONL per editor. `report_step6.{json,md}` compares DSV against each arm on matched requests. Times are synchronized. Shared selector costs recur in each editor's row and should only be charged once per request. One-time bank and preservation setup is logged separately.

**Planning estimate** for three parallel 80 GB GPUs is roughly 25–45 minutes elapsed. The Phase 7 pilot report records approximately 3–9 seconds per evaluation and 0.9–2.3 seconds per edit for earlier editors. Allow around 10–15 seconds per unique endpoint for the slowest worker, up to 160 endpoints per model, plus loading, shared localization and cache checks. Deduplication and prefix reuse may shorten this. Hardware, storage contention and UnKE time have not been measured in Step 6.
