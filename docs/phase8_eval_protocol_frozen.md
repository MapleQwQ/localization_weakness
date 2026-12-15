# Phase 8 Frozen Method & Independent Evaluation Protocol (Pre-Unblinding Lock)

> **Freeze Timestamp**: 2026-12-14 22:10 UTC (strictly BEFORE any read or inspection of `splits["independent_eval"]`)  
> **Sign-off**: Jointly approved by Gemini + Codex (`gpt-6.2-astra · high`, `phase8-step8-freeze-and-eval-plan`)  
> **Holdout Split Status**: `splits["independent_eval"]` ($n=50$) — **UNOPENED / UNTOUCHED**

---

## 1. Dated Pre-Holdout Freeze Amendment
During development Iteration 3 (`empirical`, $n=50$), our three-part development check yielded:
- Criterion 2 (6-cell mean residual $\rho(\text{Loc}) \ge .15$ and positive paired common-ID gain over `category/gen/K=2`): **PASS** (`0.1635`, gain `+0.0771 [+.0080, +.1519]`).
- Criterion 3 (all-50 macro $H_{\text{emp}}$ floors `.5989` AllL / `.6165` Top2): **PASS** (`0.6081` AllL / `0.6251` Top2).
- Criterion 1 ($\ge 45/50$ coverage per model): **FAIL ONLY on GPT-J** (`41/50` GPT-J, `49/50` Llama, `49/50` Qwen), where strict fallback `category/gen/K=4` had identical GPT-J coverage (`41/50`) and weaker AllL $H$ (`.5978` vs `.6081`), weaker AllL `Loc` (`.9047` vs `.9161`), and half the residual $\rho(\text{Loc})$ (`.0865` vs `.1635`).

**Dated Pre-Holdout Decision (2026-12-14 22:10 UTC)**: Prior to any holdout access, we freeze **`OpRank` (`cotarget / logp / K=2`)** as the sole primary configuration for the one-shot Independent Evaluation, and retain `category/gen/K=2`, `category/logp/K=2`, `cotarget/gen/K=2`, and `category/gen/K=4` strictly as labeled secondary RQ2 ablations (which can NEVER replace the primary after unblinding).

---

## 2. Frozen Primary Method: `OpRank`
1. **Inputs**: Stripped `SelectorInput(id, prompt, subject, original_target, target)` + base weights $W_0$ + editor $\mathcal{E}$'s precomputed MMLU-Cal-512 covariance/null-space factors. Zero access to evaluator `generalization_prompts`, `locality`, `base_correct_loc_indices`, relation groups, or scan outcomes.
2. **Positive Context Probes ($\widehat{\mathcal{G}}_i$)**: Two fixed relation-neutral prefixes distinct from ROME/AlphaEdit training templates:
   - `"In an encyclopedia entry, {prompt}"`
   - `"According to historical records, {prompt}"`
3. **Co-Target Sibling Probes ($\widehat{\mathcal{N}}_i$)**:
   - Generated once per model on $W_0$ from `(prompt, subject, original_target)` ONLY (blind to `target` $y^*$) using the frozen 3-shot co-target completion template (`siblings_v3.py`), greedy decoding (`max_new_tokens=64`, stop at newline/period, `seed=42`).
   - Apply the exact structural parser, deduplication, alias/punctuation/old-target exclusion, and `subject_tokens` alignment check (cap 6 accepted candidates).
   - Rerank all accepted candidates by fresh-context, teacher-forced full-answer $\log P_{W_0}(y_{\text{old}} \mid p_{\text{sib}})$ (tie-break: generation order) and retain up to **$K=2$** siblings (`1` if only 1 exists; empty if 0).
4. **Operator Dual Projections & Midrank Score (Zero Fitted Parameters, Zero Backward Passes)**:
   - For every layer $\ell \in \{0,\dots,L-1\}$:
     $$C_{i\ell} = \frac{1}{2}\sum_{\hat{g}\in\widehat{\mathcal{G}}_i} d_{i\ell}^{\mathcal{E}\top} k_\ell(\hat{g}), \qquad B_{i\ell} = \frac{1}{|\widehat{\mathcal{N}}_i|}\sum_{\hat{n}\in\widehat{\mathcal{N}}_i} \big|d_{i\ell}^{\mathcal{E}\top} k_\ell(\hat{n})\big|$$
     with $d_{i\ell}^{\text{ROME}} = \frac{A_\ell \bar{k}_\ell}{b_\ell^\top A_\ell \bar{k}_\ell}$ and $d_{i\ell}^{\text{AE}} = \frac{P_\ell \bar{k}_\ell}{\lambda + \bar{k}_\ell^\top P_\ell \bar{k}_\ell}$ evaluated at `subject_last`.
   - Full-depth midranks: $R_\ell(x) = \big[|\{j: x_j < x_\ell\}| + \tfrac{1}{2}|\{j: x_j = x_\ell\}|\big] / L$.
   - Combined score: $S_{i\ell} = \tfrac{1}{2}\big[R_\ell(C_i) + R_\ell(-B_i)\big]$ (when $\widehat{\mathcal{N}}_i = \emptyset$, $R_\ell(-B_i) \equiv \tfrac{1}{2}$).
5. **Two Frozen Primary Regimes** (sharing identical full-depth ranks $S_{i\ell}$):
   - **`OpRank-AllL`** (calibration-free): $\arg\max_{\ell \in \{0,\dots,L-1\}} S_{i\ell}$, ties → lowest index.
   - **`OpRank-Top2`** (20-cal budget, identical to `Strong-Fixed`): $\arg\max_{\ell \in \text{TopMean-2}} S_{i\ell}$, ties → calibration order.

---

## 3. Frozen Calibration Artifacts (Zero Refitting on Holdout)
- **Ordered `TopMean-2` pairs** (first element = `Strong-Fixed`, from Phase 7's 20 calibration subjects):
  - `gpt-j-6b`: ROME `(0, 1)`, AlphaEdit `(0, 1)`
  - `llama3.1`: ROME `(0, 2)`, AlphaEdit `(21, 16)`
  - `qwen3-8B`: ROME `(5, 4)`, AlphaEdit `(7, 6)`
- **Frozen `LGA` layers** (from 20 calibration subjects): GPT-J `L1`, Llama-3.1 `L3`, Qwen3-8B `L34`.
- **Shared Covariance / Null-Space Caches**: Phase 7 `MMLU-Cal-512` caches (`results/phase7_empirical/cov_cache/`), identity-verified.
- **Fixed-Point `MMLU-500` Evaluation Panels**: exact `121/121` (GPT-J), `349/349` (Llama-3.1), `376/376` (Qwen3-8B) with mandatory $\text{KR}(W_0) = 1.0$ assertion and exact byte restoration after every edit.

---

## 4. Preregistered 9-Test Primary Holm Family ($\alpha = .05$)
Endpoint: per-request $H_{\text{emp}} = 4 / (\text{Eff}^{-1} + \text{Gen}^{-1} + \text{Loc}^{-1} + \text{KR}^{-1})$, equally averaged across the 6 model–editor cells within each subject ($n=50$ shared subjects), then averaged across subjects.
- **RQ1 (5 two-sided paired sign-flip tests)**:
  1. `OpRank-AllL` vs `CT`
  2. `OpRank-AllL` vs `WilKE`
  3. `OpRank-AllL` vs `FiDAL (out@1)`
  4. `OpRank-AllL` vs `LGA`
  5. `OpRank-Top2` vs `Strong-Fixed` (same 20-cal budget)
- **RQ2 (3 two-sided paired sign-flip tests)**:
  6. `OpRank-AllL` vs `Swapped-Operator-AllL`
  7. `OpRank-AllL` vs `Transfer-Only-AllL`
  8. `OpRank-AllL` vs `Spillover-Only-AllL`
- **RQ3 (1 upper-tail within-relation swap permutation test)**:
  9. `OpRank-Top2` within-relation $H_{\text{emp}}$ Conditional Layer Swap (exact executed outcomes, synchronized subject permutation within relation across all 6 cells, excluding self from own-minus-other effect estimate).

All tests use `10,000` draws (`9,999` random + observed, plus-one correction), `seed=42`, and separate `10,000`-draw aligned subject-block 95% bootstrap CIs. All 9 primary $p$-values are Holm-adjusted together as one family at $\alpha = .05$.

### Secondary & Diagnostic Outputs (Labeled Secondary)
- Per-cell (`6` cells) `Eff`, `Gen`, `Loc`, `KR`, `H_emp`, Oracle regret decomposition, `Random`, `Oracle`, and calibration-only `Relation-Fixed` (on represented calibration relations with coverage stated).
- Global and within-relation `H_emp` & `Loc` swaps for `OpRank-AllL`, `OpRank-Top2`, `CT`, `WilKE`, `FiDAL`.
- RQ2 secondary ablations: `Raw-Cosine`, `category/gen/K=2`, `category/logp/K=2`, `cotarget/gen/K=2`, `category/gen/K=4`, and common-ID layer-centered residual Spearman $\rho(\text{Loc})$ vs `-GlobalKL`.
- Post-hoc overlap audit (only AFTER picks are sealed!) for both all-accepted and selected-top-2 probes + overlap-excluded sensitivity + blind seeded semantic-validity export (15 requests/model).
- Exclusive single-A100-80GB synchronized Efficiency Benchmark (`OpRank`, `CT`, `WilKE`, `FiDAL`, `LGA`, `Strong-Fixed`, single edit; cold load/preload + warm 50-request mean/median/P95 + peak VRAM + amortized cost at $N \in \{1, 10, 50, 100\}$ with $N=100$ labeled extrapolation).
