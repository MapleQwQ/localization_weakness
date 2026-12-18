# Round 5 · Pilot and Fresh autopsy

CPU replay of the two archived panels, 20 subjects × six cells each. Each slash-separated pair below is Pilot / Fresh. Scores are macro H unless specified. No localization used endpoint labels. Strong-Fixed (SF) enters only as a frozen comparator. The 40 subjects are development evidence.

## Where the RTEP decline came from

The comparison changes three factors. MAIN replaces gp2 with ref1 and ref2, including any fallback texts. The total scale replaces the archived shrunk Bg8 standard deviation with √(W + Bbg + Bsub) from raw signed projections. Erosion replaces constant progress with the lower envelope of b_q − ρs_q. The table replays all eight combinations via `r5_rtep.score` with physical adjacency.

|Scale|Views|Erosion|k1 Pilot|k1 Fresh|k3 Pilot|k3 Fresh|
|---|---|---|---:|---:|---:|---:|
|Bg8|PREFIX|off|.706901|.710237|.706272|.700111|
|Bg8|PREFIX|on|.703676|.700443|.706562|.698285|
|Bg8|MAIN|off|.673201|.675702|.683678|.676838|
|Bg8|MAIN|on|.661426|.672712|.677830|.671100|
|Total|PREFIX|off|.711834|.688089|.704641|.696023|
|Total|PREFIX|on|.688036|.680302|.695787|.681985|
|Total|MAIN|off|.702900|.681428|.714051|.684444|
|Total|MAIN|on|.703096|.676823|.702235|.676618|

**Fresh k1, one explicit path.** Starting at .710237, replacing Bg8 by raw √W leaves H unchanged. Adding Bbg gives .688459 (−.021778), then Bsub gives .688089 (−.000370). Reversing the additions gives .687730 then .688089. Either nuisance alone costs about .022 here. MAIN then costs .006661 and erosion .004605, ending at .676823. For Fresh k3 the same path gives .700111 → .700111 → .696202 → .696023 → .684444 → .676618. Raw √W alone on Pilot gives .710274 / .707949 for k1 / k3. Erosion costs .011816 on Pilot k3 but **gains .000196** on Pilot k1 at Total + MAIN.

**Interactions matter.** Averaging marginal differences over all six switch orders gives this additive accounting. The last two rows decompose the actual between-panel drop. These are descriptive differences, with different subjects across panels.

|Comparison|Starting Bg8 PREFIX change|Scale switch|MAIN switch|Erosion|Final H change|
|---|---:|---:|---:|---:|---:|
|Fresh k1 vs same-panel Bg8 PREFIX|0|−.00841|−.01840|−.00660|−.03341|
|Fresh k3 vs same-panel Bg8 PREFIX|0|−.00097|−.01601|−.00651|−.02349|
|Fresh minus Pilot k1|+.00334|−.02629|−.00366|+.00034|−.02627|
|Fresh minus Pilot k3|−.00616|−.01183|−.00741|−.00022|−.02562|

For k1, SF rose .01557, population fell .01917 and matching fell .02267. Fresh population −.03888 plus matching +.02058 gives −.01830 vs SF. The largest Fresh population deficits were Llama/AlphaEdit (LA) −.08510 and Qwen/ROME (QR) −.05830. Fresh k3 has −.03830 population and +.01979 matching. The k3 point estimates trail k1 by .00086 / .00021, which gives little incentive for the extra computation. These small differences alone do not establish statistical inferiority.

**All three Fresh efficacy misses are L0 for both steps.**

- LA 9902 has no MAIN layer with both positive margin and positive progress. At k1 only 3 and 1 of 32 layers clear φ > .5 on the two generated references.
- LA 9613 clears both tests at L18,22,23,29. Even L22–23 each have a zero on the other side. The two-sided minimum makes every score zero. For both LA cases the first-valid tie selects L0. Total PREFIX with erosion restores efficacy on both, though Gen is still zero. W PREFIX k1 selects L20 and L18 with H .727 and 0.
- QR 9626 has a genuine L0 maximum even on Total PREFIX with erosion. W PREFIX k1 selects L4 with H .857. Dropping erosion alone leaves all three MAIN failures. Total PREFIX without erosion has two QR misses, 9626 and 9613.

## What the scale changes

W denotes the **archived** σ_bg8, approximately √(.9W + .1 iso_trace_bg), with keys centered before projection and historical fp32 rounding. In the sums, W is the raw within-entity variance of signed projections. Bbg is the mean squared entity mean, so W + Bbg is exactly the background second moment. Bsub is the mean squared substitution projection. Total adds two bank second moments. All of these are distinct sensitivity questions. Within-entity variation misses large context-invariant responses.

GPT-J/ROME (JR) L0 falls from 19 / 16 wins to 12 / 11 with Total, and to 7 / 6 with WBbg. This is a partial correction. At parallel GPT-J L0 the MLP sees the current token before contextual attention can affect it. Unchanged last-token IDs can make the within-entity variance vanish. Tokenization and numerical effects matter in practice. JR median σ_bg8 at L0 is .00136 / .00147 vs .00428 / .00385 at L1. L0 has near-unit φ and high progress. Sequential Llama and Qwen MLP inputs already include attention at L0. Their ROME L0 medians are .00243 / .00294 and .00494 / .00551. Architecture alone cannot determine the winning layer.

Total raises macro Loc by .01986 / .02708, particularly QR (+.04125 / +.07583) and Llama/ROME (+.05833 / +.01845). JR H rises .72208 → .76332 and .78909 → .79366. A policy can improve average Loc while losing H on a few requests where Gen or Loc reaches zero.

Physical winners below use layer × count, omitting ×1. QA means Qwen/AlphaEdit.

|Cell|Panel|W|Total|Sub|
|---|---|---|---|---|
|LA|Pilot|5×2 6×7 7×3 8×4 19 21×3|5 6×8 7×3 8×3 9 21 22×3|6×9 7×3 8×3 9 21 22×3|
|LA|Fresh|5 6×9 7×2 8 15 18×2 20 22×2 23|6×12 7×2 8 16×3 22×2|6×12 7×2 8 16×3 22×2|
|QA|Pilot|5×7 6×8 7 10×2 11 14|5×8 6×8 7×2 9 16|5×7 6×9 7×2 9 16|
|QA|Fresh|4 5×9 6×5 7×2 9×2 11|0 4 5×2 6×8 7×4 8×2 9 10|0 4 5×2 6×8 7×3 8×3 10 12|

Sub reproduces 76/80 Total picks in these two cells. WSub reproduces 77/80. Across all 240 decisions WSub differs from Sub only three times. Among changed Fresh picks the median σ_total/σ_bg8 at the W winner vs the Total winner is 187 vs 100 for LA and 60 vs 9 for QA. The denominator reorders both the site and its neighbors.

- LA H falls .72458 → .67824 and .64286 → .60520. Pilot 7005 moves L21 → L22 as substitution RMS falls .410 → .335. Loc goes .4 → 0. Fresh 9902 moves L20 → L16. Substitution RMS is large at both (.766 vs .744), overwhelming the old .00286 vs .00656 scale difference. Gen drops .5 → 0.
- QA H falls .72481 → .66699 and .63182 → .56998. Gen drops .05 on each panel. Pilot 7005 and 11046 move L10 → L9 and L14 → L16, both ending at zero H. Fresh 9626 moves L4 → L0 as substitution RMS drops .396 → .014. Gen goes 1 → 0. Fresh 9613 moves L5 → L8 and improves Loc .33 → 1 while losing Gen .5 → 0.

## What progress contributes

At each layer multiply the positive key margin divided by σ by the positive minimum **full-token** progress before applying adjacency. Each b_q averages answer-token margin derivatives, summing the action–adjoint product over all input positions. The worst transfer view and worst progress view can differ. The product suppresses a high-margin site with weak downstream effect and can suppress its neighbors too.

- Versus DROL, W changes 37 / 47 decisions. In 36 / 46 changes it increases minimum progress. Only 0 / 2 DROL winners had nonpositive progress. This is mostly a continuous reranking. Both methods achieve 240/240 Eff. Progress alone misses 4 / 5. W gains .00994 / .02069 H over DROL.
- LA shifts from 12 / 5 DROL winners in L5–8 to 16 / 13. Median minimum progress at L6 is 7.87 / 9.72 vs 5.25 / 4.43 at L20. Against fixed L21, W gains .13013 / .03778 H. Gen changes by +.075 / 0 and Loc by +.099 / +.029.
- Swapping replaces the whole operator, including keys and progress. LA swapped Eff is .40 / .35. Non-LA gains +.02991 / +.03335 have two-sided flip p .206 / .115 and come mainly from Llama/ROME (+.12907 / +.15031). JR and QR are nonpositive on both panels. This control cannot assign the full effect to b alone.

Pair AUC is raw / layer-adjusted. The archived and new comparisons have the same finite support. Gen uses 9,912 and 9,774 unequal pairs and Loc uses 24,993 and 19,867.

|Method|Pilot Gen|Pilot Loc|Fresh Gen|Fresh Loc|
|---|---|---|---|---|
|W|.7452 / .4971|.6096 / .4251|.7225 / .4847|.5963 / .4490|
|DROL|.7181 / .5374|.5960 / .5424|.7255 / .5337|.5779 / .5094|
|RTEP-k1|.6798 / .4465|.5830 / .4325|.7004 / .3872|.5669 / .4575|

W improves raw AUC over RTEP on both outcomes and panels. DROL wins both adjusted comparisons on both panels and narrowly wins Fresh raw Gen. Much of the ranking signal is shared across requests at the same depth. Fresh W global and within-relation matching p are .0182 and .0452. The paired SF comparison has CI [−.02838, .05975] and flip p .524. These test different hypotheses.

## ExitAction portability

**A common interface is feasible. Exact equivalence with C = Z(q₀) fails already for AlphaEdit.** For rank-one Z(q,t) = φ(q,t)v and a = φ(q₀,subject), the archived command is v. Taking C = av instead gives φ′ = φ/a and σ′ = σ/|a| under the same projected nuisance model. For a > 0 the effective numerator becomes [min φ − a/2]₊. Progress stays unchanged. a = 0 makes the normalization undefined and a < 0 reverses ordering. Zero action or a positive unbounded zero-noise site needs explicit invalid handling.

ROME normalizes its dual by the bare dot. Small batch differences remain. AlphaEdit uses a projected key with a regularized denominator and context averaging. Its bare dot need not equal one. Replaying this exact structural change using the cached bare subject projection and rescaled σ_bg8 changed **0/120 ROME** and **46/120 AlphaEdit** winners. LA median a was .701 / .702. LA changed 16 / 18 times and H became .58151 / .39830. This diagnostic is separate from the frozen evaluation. The existing `ExitAction.nuisance_proj` also computes Total. Reproducing archived W requires the within-entity key covariance and isotropic trace in the original feature space.

|Editor family|Requirement for a meaningful action|
|---|---|
|FT, UnKE|Use the realized first update and include every affected module. For nonlinear coupled blocks use a consistent tangent or a common-exit replay difference. A finite replay contracted with a base adjoint is still a first-order prediction downstream.|
|LoRA|Use the change in the effective scaled weight product, including initialization and the cross term for a finite step. A factor gradient alone is coordinate dependent.|
|KN|Honor the specified neuron selection, support and column update. An inactive bare feature or zero embedding difference can give a zero command.|
|MEMIT, PMET, NSE|Respect the native coupled solve, projections and distribution across sites. Stack aligned direct contributions and adjoints for independent first variations, or replay once at a common exit. Including both propagated upstream effects and the same effects again downstream double counts them. Define adjacency over physical placements with comparable footprints.|
|ROME, AlphaEdit|Keep native v and dual for archive parity. Substituting a bare response changes AlphaEdit's margin as measured above.|

The dual pairing is invariant to paired coordinate changes of action and gradient. Euclidean command projection on concatenated modules depends on their relative units. Scaling a real update by a positive factor scales b, even if normalized transfer and noise are unchanged. A common factor for every layer in one decision cancels in ranking. Layer-dependent learning rates, clipping, rank and footprint do not. No cross-editor calibration or tuned blend follows from these results. Only ROME and AlphaEdit were measured.

## Reproduction

From the repository root, in Bash. Skip collection for Pilot and Fresh. Their reports are under `results/phase12_method_v4/r5_k1/<panel>/report_r5_k1.{json,md}`. The original R5 reports remain unchanged.

```bash
export PYTHONPATH=src CUDA_VISIBLE_DEVICES=''
py=/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python
"$py" -m pytest -q tests/test_method_v12_r5_k1.py tests/test_method_v12_r5.py
"$py" -m locweak.method_v12.r5_k1_evaluate --panel pilot20
"$py" -m locweak.method_v12.r5_k1_evaluate --panel fresh20
```

The following GPU commands are for a future run. Wall time and GPU parity remain unmeasured. The collectors reuse cached R3 substitutions. If collecting Pilot separately, missing R3 substitutions come from its archived R5 file. The evaluator always uses archived R5 for Pilot and Fresh.

```bash
(
    set -e
    export PYTHONPATH=src
    py=/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python
    models=(gpt-j-6b llama3.1 qwen3-8B)
    pids=()
    for i in 0 1 2; do
        CUDA_VISIBLE_DEVICES=$((4+i)) "$py" -m locweak.method_v12.r5_k1_runner --panel rep60 --model "${models[i]}" --resume &
        pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    (( failed == 0 )) || exit 1
    for panel in rep60 dev80 dev100; do
        CUDA_VISIBLE_DEVICES='' "$py" -m locweak.method_v12.r5_k1_evaluate --panel "$panel"
    done
)
```
