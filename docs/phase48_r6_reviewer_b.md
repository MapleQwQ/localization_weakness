# Phase 48 Round 6 Blind ACL Review B (Knowledge Editing & Mechanisms)

## 1. Paper Summary

The paper investigates whether knowledge-editing layers can be reused across requests and across editing procedures, using an exhaustive scan of 19,600 single-layer edits on three language models. A frequency-preserving permutation analysis finds little average benefit from request-specific matching by three existing localizers, while transferring ROME-selected layers to single-layer AlphaEdit can substantially degrade performance. The authors propose OpRank, a target-free layer-ranking method derived from rank-one update coefficients, and demonstrate that its offline voting variant improves held-out CounterFact performance. Extensive controls suggest that coarse layer-dependent response scales explain much of the benefit, while ZsRE exposes a consequential failure of the proposed proxy.

## 2. Strengths

1. **The paper identifies an important distinction in knowledge-editing localization.** The separation between finding generally effective layers and matching layers to individual requests is genuinely useful (§3.2, lines 153–165; §4.2, lines 222–260). The latter is frequently implicit in evaluating dynamic localization methods. The proposed decomposition makes it directly measurable and provides a practical diagnostic that other researchers could adopt independently of OpRank.

2. **The exhaustive outcome matrix supports unusually informative comparisons.** Evaluating both editors at every layer on the same 100 requests, with weight restoration between edits (§4.1, lines 169–179), enables counterfactual comparisons that ordinary selected-layer evaluations cannot provide. Table 1 establishes substantial room for better dynamic selection, with the dynamic oracle reaching 0.784 against the static oracle's 0.620. This prevents the negative matching result from being mistaken for evidence that request-specific localization is intrinsically futile.

3. **The permutation decomposition is mathematically clean.** Equation (5), lines 227–237, correctly expresses the expected shuffled outcome as a convex combination of empirical layer means. Appendix A, lines 889–900, further distinguishes between-relation and within-relation matching. Table 5 reports heterogeneous effects across selectors and editors, and Table 17a tests alternative evaluation objectives. These analyses considerably strengthen the central empirical finding.

4. **The cross-editor results are scientifically interesting and appropriately qualified.** Figure 1 and Table 4 demonstrate substantial model-dependent differences in preferred depth. The Llama-3.1 AlphaEdit result of 0.558 versus 0.219 under transferred ROME layers is especially striking. The authors also report that excluding layers 0–3 reduces average transfer loss from 0.154 to 0.046, with a paired reduction interval excluding zero. I particularly appreciate the acknowledgment in lines 275–287 that separate selection has limited demonstrated advantage over simply sharing AlphaEdit's layer in the scan.

5. **The paper recognizes the normalization ambiguity of rank-one decompositions.** Section 5.1, lines 301–339, explicitly acknowledges that rescaling the two factors inversely leaves the weight update invariant while changing the proposed response coefficient. Appendix A, lines 810–834, distinguishes ROME's bare-key normalization, r-ROME's averaged-key normalization, and AlphaEdit's regularized projected response. This is an important mathematical qualification that many mechanistic localization arguments overlook.

6. **The direction-versus-scale controls are unusually extensive.** Tables 3, 13–16, and 19 systematically test projected directions, matched bare-key directions, swapped vectors, bank-mean scales, candidate restrictions, and cross-model depth-scale transfer. The five-way common candidate mask in Table 19a is particularly valuable. On CounterFact, the large AlphaEdit scale benefit of +0.253 shrinks to +0.041 after excluding the first four layers. This materially changes the interpretation of what the method learns about editing.

7. **The ZsRE failure analysis is candid and informative.** Lines 455–479 and Table 16b show that layer 1 can outperform layer 23 on both proposed proxy components while producing much worse realized editing quality. Pooling 100 voters selects the inferior layer in all 252 combinations. The authors also examine alternative metrics, shared-editor policies, and the contribution of individual model–editor pairs. The paper would be substantially less convincing without this negative result.

8. **The evaluation takes reference-set uncertainty seriously.** The ten additional disjoint reference sets, shared-request resampling, and two-way uncertainty estimates in Tables 16, 18, and 19 are considerable strengths. The conditional significance of the simplified method's advantage in Table 16a disappears under two-way resampling, and the authors appropriately retain the frozen primary policy.

9. **The practical findings are useful.** Table 10 shows that the CounterFact improvement is substantially attributable to avoiding complete failures, with 84 rescued and 46 newly degraded instances. Figure 4 and Table 12 provide meaningful selection-time and memory measurements. These are more actionable results than simply reporting an average improvement in efficacy.

## 3. Major Weaknesses

1. **The evidence for a distinctive mechanistic contribution from the editor's projected direction is limited.**

The local identity in Equation (6) is exact before rounding, but the proposed localization score in Equations (9)–(10) is a heuristic built from that identity. Across layers, the response coefficient omits the fitted value-vector norm, downstream propagation, and the relationship between the update direction and the desired output logits. The paper acknowledges these qualifications in lines 310–318, yet the demonstrated predictive signal depends heavily on coarse depth structure.

The strongest evidence comes from the authors' own controls. Table 7c reduces the interior-layer score correlation from 0.788 to 0.182 after quadratic depth residualization. The corresponding spillover specificity falls to 0.013, with an interval spanning zero. Table 16a shows that the simplified bare-key and mean-scale method reaches 0.675 against 0.668 for Full on the ten CounterFact reference sets. Table 19a finds no reliably detectable benefit from the projected direction over a scale-matched bare key in any of the nine reported cells.

These are valuable findings, and the authors correctly report them. However, they substantially limit the methodological novelty of OpRank as an editor-specific mechanistic localizer. The strongest contribution is the empirical diagnosis of layer reuse and response scale. I would make that hierarchy explicit throughout the paper.

2. **The cross-editor study identifies differences between configured editing procedures, but their mechanistic origin remains unresolved.**

ROME and single-layer AlphaEdit differ simultaneously in their input-vector construction, optimization location, learning rate, norm clamp, weight decay, context averaging, and regularization (§4.1 and Appendix B, lines 911–930). AlphaEdit additionally uses a zero cumulative cache and a single edited layer. These are consequential differences when interpreting the observed failures of very early layers.

For example, a small projected key energy relative to λ could suppress realized edits, but the substantially different value-fitting procedure could also account for early-layer failures. The scale controls change the selector while keeping the actual editor fixed. They therefore establish which information helps choose a layer without identifying which part of the editing procedure causes the layer to fail.

The authors explicitly recognize this limitation in lines 575–580, which mitigates the concern. Nevertheless, at least one intervention on actual editing behavior would substantially improve the mechanistic contribution. A matched value-fitting configuration, a controlled sweep of AlphaEdit regularization, or direct measurements of realized subject-position perturbations would be especially informative.

3. **The practical comparison with inexpensive static alternatives remains incomplete.**

The main fixed baselines use L5 and L6 across all three models (lines 194–206 and 931–941). The uniform-L5/L6 checks and Static-CT comparison are useful. However, the results themselves suggest a particularly competitive alternative based on broad depth preferences, with minimal dependence on target-model editor factors.

Table 15b shows that an isotonic approximation to AlphaEdit's response-scale curve performs comparably to MeanSc on the scan. Table 16c then shows that a monotone curve transferred from the other two models reaches 0.637 versus 0.639 for Full on main CounterFact and 0.328 versus 0.317 on main ZsRE. Unfortunately, the ten-set transfer comparison has 579 missing endpoints, leaving CounterFact bounds of [0.586, 0.666] and ZsRE bounds of [0.263, 0.324]. These bounds accommodate practically different conclusions.

The strongest inexpensive competitor is consequently unresolved. A complete ten-set evaluation of transferred depth scales, alongside a simple predefined depth-band policy and a small labeled static calibration baseline, would clarify whether full all-layer editor factors are worth computing. Table 6's cross-half experiment is informative but uses 50 labeled requests and exhaustive layer trials on the original scan, which answers a different practical question.

4. **The ZsRE diagnosis establishes proxy failure convincingly but provides insufficient guidance for recognizing that failure beforehand.**

The main ZsRE result of 0.319 is substantially influenced by an unusual Llama-3.1/ROME selection. Across the ten additional sets, Static falls to 0.268, below Dynamic at 0.294 and Random at 0.295. Sharing AlphaEdit's layer instead reaches 0.337 (Table 19b). Standalone r-ROME also trails its preset by 0.050 on ZsRE (Table 9).

The authors convincingly establish that vote agreement cannot serve as a reliability certificate. The remaining difficulty is that the proposed method provides no demonstrated way to decide when to deploy Static, Dynamic, a shared AlphaEdit layer, or a preset. The recommendation to conduct a small labeled check in lines 537–541 is sensible, but its effectiveness and required sample size are untested.

Furthermore, the ZsRE locality metric preserves potentially incorrect base-model prefixes (lines 184–186 and 984–988). Table 18 shows that removing or softening the locality term changes the comparison with Random. The failure is real under the specified objective, although its relationship to semantic knowledge preservation remains uncertain. A correctness-conditioned locality analysis and a modest held-out policy-selection experiment would make the deployment recommendation considerably stronger.

5. **Baseline fairness and external validity limit the breadth of the conclusions.**

WilKE uses ROME trial updates for both final editors and searches only the first half of layers. FiDAL is restricted to down_proj in the principal comparison. LGA's outlier filtering has a very large effect, with its CounterFact score increasing from 0.319 to 0.530 when the filter is omitted (Appendix B, lines 942–958). The paper discloses these choices and reports useful sensitivity checks. Still, the cross-editor finding itself predicts that transferring ROME-based localization to AlphaEdit can be disadvantageous. This makes the AlphaEdit comparison with WilKE especially difficult to interpret as evidence against dynamic localization more broadly.

The exhaustive scan covers 100 CounterFact requests across ten relations, and its 19,600 edits are repeated measurements over those requests. The three primary models were selected after examining a broader suite that included GPT-J (lines 391–396 and 959–977). The historical GPT-J results are responsibly disclosed, but the model-level conclusions remain conditional. The paper also does not establish applicability to multilayer MEMIT-style updates, ordinary batched or sequential AlphaEdit, or other editing regimes. These limitations are acceptable for a carefully scoped diagnostic paper, but they reduce the case for a general localization method.

## 4. Minor Weaknesses & Technical Questions

1. **Derivation of Equation (8).** Lines 319–331 provide the resulting input vectors without deriving them from the underlying editor optimization problems. A short derivation of the single-request, zero-cache AlphaEdit expression would clarify the role of the orthogonal projector, the regularizer, and the assignment of scale between the two factors. The exact covariance-adjusted expression defining u for ROME should also be given explicitly.

2. **Meaning of unit bare-key normalization.** Lines 495–499 and Table 3 call k/‖k‖² a unit bare key. This vector generally has norm 1/‖k‖. It has unit self-response. The distinction matters because the paper's central question concerns normalization.

3. **Positivity and validity conditions.** Appendix A, lines 835–855, excludes nonpositive bare responses for scale-matched controls. Please report how frequently this occurs by model, editor, and depth. The averaged projected-key response is nonnegative under the stated assumptions, but the bare-key cross-response need not be. The common-mask checks help establish fair comparisons, although the underlying response distribution remains unclear.

4. **Tie handling deserves a slightly clearer explanation.** Lines 867–883 assign distinct ranks to tied raw values through a stable sort, which can favor higher-index layers within tied components before the final lowest-index tie rule is applied. The reported sensitivity is reassuring for dynamic selection on the scan. Static voting sensitivity on the additional reference sets would be useful given the observed frequency of score ties.

5. **The pooled matching result conceals meaningful heterogeneity.** Table 5 reports global matching of −0.013 for ROME and +0.018 for AlphaEdit, with both editor-specific intervals excluding zero. The mean absolute panel effect is 0.020. The abstract's qualification 'on average' is important and should remain prominent. The contribution of FiDAL to this contrast, discussed in lines 1093–1105, deserves a brief mention in the main text.

6. **Numerical consistency should be corrected.** Line 240 gives the lower confidence bound for global matching as −0.007, whereas Tables 5 and 17a give −0.008. Lines 450–451 associate 0.160 with AlphaEdit collapse under ShR, but Table 19b shows 0.160 as the combined policy score and 0.086 as AlphaEdit's own score. Lines 464–467 move from a static-versus-dynamic comparison for AlphaEdit to a main-versus-additional-set comparison for ROME. The ten-set ROME static-versus-dynamic comparison is 0.234 versus 0.285 according to lines 1199–1201.

7. **The zero-score metric is highly sensitive to prompt counts.** Equation (4), lines 190–193, makes any zero component decisive. Reporting the distribution of available paraphrases and locality prompts by benchmark, along with failure overlap among Eff, Gen, and Loc, would help interpret Table 10. KR is close to saturation throughout, so its incremental contribution warrants a short discussion.

8. **ROS is insufficiently specified.** Table 2 reports a competitive 0.666 on CounterFact, with no significant difference from OpRank-Static. Lines 1053–1056 describe it only as an earlier margin-normalized variant. Please give its scoring formula and explain the distinction from Dynamic OpRank so readers can assess which scoring changes matter.

9. **Reference pooling has a specific interpretation.** Lines 1205–1210 pool votes while retaining each prompt's original 19-negative Spillover calculation. This establishes stability under aggregation of existing votes. Recomputing Spillover against all 99 other prompts in a 100-prompt bank would test a different and practically relevant question. The main-text discussion in lines 469–472 could make this distinction explicit.

10. **Efficiency claims should distinguish selection from factor construction.** Lines 530–536 and Table 12 clearly exclude one-time factor construction, but all-layer factors can require substantial additional work compared with a single preset layer. Reporting the incremental construction cost and amortization point would improve the practical comparison, especially given the competitiveness of bare-key variants.

11. **Presentation is generally strong but dense.** Figures 1–3 are clear, and the mathematical narrative is coherent. The main text nevertheless compresses a large number of controls, acronyms, and intervals into §6.3. A small plot showing the AlphaEdit response-scale profile alongside early-layer efficacy would communicate the central mechanistic observation more directly. Several supplementary tables contain very small text and lengthy captions.

## 5. Questions for Authors

1. Can you provide the distributions of projected key energy, bare response, fitted value-vector norm, and realized MLP-output change across layers for both editors? Which of these quantities best predicts the early-layer AlphaEdit efficacy collapse?

2. Does varying AlphaEdit's λ or matching the value-fitting hyperparameters between editors preserve the transfer asymmetry observed in Table 4? Even a focused experiment on the early layers of Llama-3.1 would be informative.

3. Can the missing LOMO-Depth endpoints in Table 16c be completed? How does the resulting factor-free selector compare with Full under the same two-way resampling protocol across all ten additional reference sets?

4. How well would a policy calibrated on 5, 10, or 20 labeled requests choose among Fixed, OpRank-Static, and ShAE on unseen requests? Would such a policy reliably detect the ZsRE failure without sacrificing the CounterFact benefit?

5. Does the ZsRE L1-versus-L23 locality gap persist when evaluation is restricted to base-correct locality answers or uses a semantic answer-preservation criterion? How much of the observed failure is associated with prefix length, prompt structure, or subject position?

6. Can you report the dynamic matching decomposition for an editor-matched trial-update selector, especially an AlphaEdit-based analogue of WilKE? This would help distinguish limitations of request matching from incompatibility between localization and final editing procedures.

7. Across the ten reference sets, how frequently do Full and Simplified select different layers with nearly identical realized outcomes? Table 16a suggests substantial disagreement despite similar aggregate performance. A distribution of per-pair regret would clarify whether the methods are practically interchangeable.

## 6. Scores

- **Soundness — 4.0 / 5.** The main empirical findings are well supported within the stated setting. The mathematical identities are sound, and the experimental controls are extensive. Mechanistic attribution and the incomplete transfer evaluation prevent a higher score.
- **Excitement — 3.5 / 5.** The reusable permutation diagnostic, directional transfer risk, and demonstration of stable proxy failure are scientifically interesting. The incremental novelty of the full OpRank scoring method is more limited.
- **Presentation — 4.0 / 5.** Clear organization, effective figures, substantial transparency, and unusually informative supplementary evidence. Some numerical ambiguities, derivational omissions, and dense reporting remain.
- **Overall Assessment — 3.5 / 5 — Weak Accept.** I would support acceptance at ACL Main as an empirical analysis of knowledge-editing localization. The paper makes a useful contribution by showing how apparent dynamic-localization gains can arise from layer preferences, how those preferences interact with editing procedures, and how apparently reliable unlabeled proxies can fail. Its case is strongest when interpreted as a diagnostic study with a useful selection heuristic. A stronger claim that the projected update geometry supplies a distinctive or broadly reliable localization mechanism would exceed the evidence.
- **Reviewer Confidence — 4.5 / 5.** High confidence in the assessment of the rank-one mathematics, experimental design, and interpretation of the reported controls. Confidence in implementation fidelity is necessarily limited by the PDF-only review scope.

## 7. Most Impactful Revisions

1. **Establish the source of the cross-editor failure through an intervention on actual edits.** Match value-fitting settings where feasible, vary AlphaEdit regularization, and measure realized perturbations and efficacy across depth. This would connect the selector's response-scale analysis to the behavior of the editing procedure itself.

2. **Complete the factor-free transfer evaluation and strengthen static comparisons.** Resolve the missing LOMO-Depth endpoints, evaluate simple predefined depth policies, and compare against a small labeled calibration procedure under a transparent compute budget. Bring the bare-key and coarse-scale findings into the central contribution statement.

3. **Turn the ZsRE failure analysis into an actionable reliability study.** Evaluate correctness-conditioned locality and test whether a small independent labeled calibration sample can choose among Static, Dynamic, Fixed, and ShAE. Report the resulting regret and uncertainty. This would establish when the proposed offline reuse strategy is practically trustworthy.
