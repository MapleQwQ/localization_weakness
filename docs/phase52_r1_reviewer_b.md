# Phase 52 Round 1 — Blind ACL Main Review (Reviewer B: Empirical & Mechanistic Specialist)

# ACL Main Conference Peer Review — Reviewer B

**Manuscript:** *Where to Edit Depends on How You Edit: Diagnosing Layer Reuse in Rank-One Knowledge Editing*

## 1. Paper Summary

This paper investigates whether knowledge-editing layers can be reused across requests and across editing algorithms. Using ROME and single-layer, single-request AlphaEdit on three 7–8B language models, it introduces a frequency-preserving shuffle to distinguish request-specific matching from general layer preference. Three existing dynamic localizers exhibit negligible average matching gains across the evaluated splits. Conversely, transferring ROME-calibrated layers to AlphaEdit incurs substantial losses on two models. Controlled and native editing interventions identify fixed ridge regularization as an important contributor to early-layer failure. The paper subsequently develops OpRank, an unlabeled diagnostic probe of editor-specific responses, and examines its successes on CounterFact and its limitations under ZsRE's prefix-retention metric.

## 2. Strengths

- **The central scientific question is important and well formulated.** The distinction between identifying generally effective layers and identifying which layer suits a particular request is consequential for both mechanistic interpretation and practical editing. The paper provides a direct empirical way to investigate this distinction.

- **The frequency-preserving decomposition is elegant and interpretable.** Equation (5) gives an exact finite-sample expectation under reassignment. Preserving empirical selection frequencies removes an important confound in comparisons between fixed and dynamic localization. The constrained assignment oracle in Appendix A further demonstrates that substantial matching headroom exists under the same layer frequencies.

- **The experimental coverage is substantial.** The exhaustive scan contains 19,600 edits. Completing the counterfactual outcomes required by the 36 held-out original-localizer panels is particularly valuable because it avoids estimating matching from selectively observed outcomes. The authors also explicitly disclose incomplete support for the additional CounterFact Dynamic OpRank analyses and provide deterministic bounds.

- **The statistical treatment is considerably stronger than a typical knowledge-editing evaluation.** Shared-request resampling, normalization for model-dependent eligibility, paired contrasts, stratified re-selection bootstraps, conditional permutation tests, Holm correction, and two-way resampling over reference sets and evaluation subjects address several common sources of misleading precision. I especially appreciate the distinction between uncertainty conditional on selected layers and uncertainty that includes layer re-selection.

- **The mechanism investigation contains meaningful causal interventions.** Crossing fitting procedures and input operators, replacing the projector with the identity, and changing regularization in actual edits provide substantially stronger evidence than correlations between layer properties and success. The Llama-3.1 L1 result is compelling. AlphaEdit fitting achieves 0.629 with the ROME operator and only 0.033 with the AlphaEdit operator.

- **The same-λ comparison materially improves the credibility of the recovery claim.** The paper correctly distinguishes improvement relative to a frozen λ=10 reference from reduction in the gap when both compared conditions receive λ=1. The latter gives the more informative 74.4% reduction. The additional intervention on 64 disjoint subjects provides valuable evidence beyond the original scan.

- **The manuscript reports unfavorable results candidly.** These include negative matching effects, weak transfer asymmetry evidence, Qwen3's different behavior, simpler alternatives outperforming plurality voting, the dependence of gains on Llama-3.1, and the reversal between the main and additional ZsRE reference sets. The disclosure of the original model suite and the shift in research emphasis is especially commendable.

- **The ZsRE audit is scientifically useful.** Inspecting all 400 locality outputs for the selected case study exposes a consequential distinction between behavioral stability and factual correctness. The component substitutions, initial-correctness breakdown, and alternative objective analyses give the paper a broader evaluation-methodology contribution.

## 3. Weaknesses & Concerns

### Major concerns

- **The intervention evidence identifies a controllable cause more convincingly than it identifies the complete mechanism.** Equation (7) implies that changing λ from 10 to 1, with the fitted output factor and projected key held fixed, multiplies the input factor by `(10 + E)/(1 + E)`. Consequently, the intervention strengthens the update directly. The reported recovery establishes that this change can alleviate failure, but it leaves open whether energy-dependent correction is essential or whether a simpler amplification of weak updates would achieve comparable results. This distinction matters because Table 7 reports inconsistent within-layer relationships between the predicted amplification factor and recovery, including negative correlations on Llama-3.1. A matched update-norm control or a layerwise constant amplification control would substantially sharpen the mechanistic conclusion. The authors acknowledge this limitation, which appropriately moderates my concern.

- **The low-λ experiments leave the optimal recalibrated transfer gap unresolved.** The main same-λ analysis freezes layers selected under the original configuration. This is a sensible intervention for testing whether the original failure can be repaired. It does not establish how much transfer loss remains if AlphaEdit is given the opportunity to select its best layer anew at λ=1. Table 7c is helpful, but its two candidates are derived from observed scan-best pairs and exclude potentially informative alternatives, including Llama-3.1 L0. The distinction is empirically important because the residual L0 gap is 0.389, whereas the L3 gap is only 0.007. I would prioritize an independently calibrated low-λ comparison on at least one affected model. Otherwise, the conclusion should consistently specify recovery on frozen layer choices.

- **The evidence is strongest for the average matching estimand, with considerably weaker support for broad statements about individual adaptive localization methods.** Table 6 demonstrates genuine heterogeneity. Scan AlphaEdit matching is +0.018 with a positive confidence interval, whereas ROME matching is −0.013. The held-out Llama-3.1/FiDAL editor contrast is +0.058. Averaging across heterogeneous panels can conceal useful and harmful effects that cancel. The manuscript generally uses appropriately qualified language, but the conclusion that layer preference is the primary lever should remain explicitly tied to the evaluated methods, implementations, and averaging scheme. Failure to survive Holm correction alone does not establish negligible effects in every panel.

- **Several conclusions remain conditional on exploratory study decisions.** The authors disclose that the model suite and emphasis on static reuse were finalized after examining broader results. The ten additional reference sets improve estimates of sensitivity to reference selection, but they reuse the same evaluation subjects. The 64-subject intervention is also nested within CF-Conf. These are legitimate analyses, and I see no direct evidence of subject leakage. Nevertheless, their independence from earlier design choices is more limited than the repeated use of the term 'held-out' might suggest. A chronological account of the decisions frozen before each evaluation would help distinguish confirmation from post-hoc diagnosis.

- **The practical advantage of OpRank depends strongly on the objective and model composition.** On CounterFact, the ten-set advantage over Fixed is +0.028, falling to +0.010 without Llama-3.1 and +0.006 without locality. Max-Mean achieves 0.677 and Simplified achieves 0.675, compared with 0.668 for OpRank-Static. On ZsRE, ShareAE achieves 0.337 against 0.268 for editor-specific voting. These results support the value of investigating coarse editor-specific preferences, but provide relatively limited evidence that the proposed voting rule is itself a preferred deployment method. I regard OpRank primarily as a useful diagnostic instrument.

### Minor concerns

- **The baseline comparison has implementation-specific limitations.** WilKE uses ROME trial updates for both editors and searches only the first half of the network. Its optimization settings also differ between the scan and held-out experiments. The sensitivity check in Appendix B helps, but an AlphaEdit-specific trial-update comparison would better isolate the quality of request matching.

- **The ZsRE correctness audit warrants slightly more precise language.** The change from 99 to 207 retained initially incorrect prefixes and from 8 to 12 retained initially correct prefixes establishes that 108 of the 112 *net additional* retentions are initially incorrect. Table 8 describes these as 'new retentions,' which would require the paired overlap counts between L1 and L23. Moreover, 373/400 prompts are initially incorrect, so the 96.4% figure is influenced by a substantial base-rate imbalance. The conditional retention changes of approximately +29.0 versus +14.8 percentage points are particularly informative and deserve greater emphasis.

- **The harmonic objective creates substantial threshold effects.** With one ZsRE paraphrase, two locality prompts, and a zero score whenever any component vanishes, small changes in discrete outcomes can produce large changes in H. Table 8 shows that zero-to-positive transitions explain much of the CounterFact improvement. The AM4 and H3 checks are valuable. Reporting analogous component-level or zero-transition breakdowns for the principal regularization intervention would make its practical meaning clearer.

- **Some essential reproduction details remain underspecified in the standalone manuscript.** The appendix provides many useful seeds and hyperparameters, but I could not reconstruct the exact scan and evaluation subject lists, the selection of the MMLU calibration and retention subsets, or every detail of the controlled fitting and injection procedures from the PDF alone. Exact dataset revisions, model revisions, split manifests, and pseudocode for the hybrid interventions would materially improve reproducibility.

- **The computational comparison excludes a potentially substantial setup cost.** Figure 5 and Appendix C appropriately disclose precomputation and memory requirements. Reporting the time needed to construct the complete covariance and projector factors would make the comparison with preset localization more actionable.

## 4. Writing, Narrative & Presentation Quality

The English is generally fluent, professional, and technically precise. The opening example clearly motivates the practical decision, and the three research questions provide an effective organizational structure. Sections 4 and 5 form a particularly persuasive progression from an evaluation confound to an experimentally testable mechanism.

The principal writing weakness is **excessive numerical density**. The abstract, introduction, results, and conclusion repeat several detailed effect sizes and recovery percentages. The exposition occasionally reads like a compressed experimental report, especially around lines 342–391 and 421–450. Readers must simultaneously track multiple splits, calibration procedures, candidate domains, reference sets, operators, and alternative denominators. The paper would benefit from retaining fewer numerical details in the abstract and using the recovered space to explain the intuition behind the intervention.

The figures are generally effective. Figure 1 establishes model-specific divergence clearly. Figure 2 is an excellent visual explanation of the shuffle and appropriately identifies its shaded band as a visual reference. Figure 3 presents the key intervention evidence well, although the combination of fit abbreviations, operator labels, reference lines, and condition-specific confidence intervals requires careful reading. Figure 4 is useful for understanding the probe, while its smaller annotations are difficult to read at ordinary page scale.

The main tables are readable and well organized. The appendix tables are exceptionally informative but sometimes overcrowded. Table 7 is the clearest example. It combines four substantial experiments, abbreviated condition names, multiple intervals, and a lengthy caption containing additional results. Splitting this table would improve accessibility. The protocol summary on page 12 is similarly compressed.

I checked the principal numerical results against the appendix. The macro averages and matching decompositions agree with the displayed component values up to rounding. The controlled factorial contrasts in Table 7a are also consistent with their definitions. The distinction between the 74.4% same-λ reduction and 95.7% fixed-reference recovery is mathematically coherent. I found no consequential arithmetic contradiction in the central results.

One presentation improvement would be to replace the occasional language of 'closure' or a gap that 'disappears' with the estimated residual and its uncertainty. For example, the held-out residual of +0.009 with interval [−0.023, +0.041] is encouraging, but the experiment does not establish equivalence within a prespecified tolerance.

## 5. Questions for Authors

1. Can a fixed multiplicative update-strength control, matched to the average realized norm increase under λ=1, reproduce the improvement? How much additional benefit comes specifically from request-dependent energy scaling?

2. If AlphaEdit is recalibrated over all available layers at λ=1 using separate calibration data, what transfer gap remains on unseen requests? Does the optimal layer move toward ROME's preferred depth?

3. What explains the substantial residual failure at Llama-3.1 L0 after reducing λ? Do the fitted output norm, projected energy, realized perturbation, or downstream propagation differ systematically from L3?

4. Which model-suite, reference-set, regularization, and analysis decisions were finalized before inspecting CF-Conf and ZsRE-Conf outcomes? In particular, what information was available when the 64-subject intervention protocol was fixed?

5. How sensitive are the matching conclusions to using editor-specific WilKE trial updates and a common candidate domain across localizers? Could the authors provide a compact summary of the largest individual matching gains with uncertainty?

6. For the ZsRE audit, can the authors report the paired L1/L23 retention transition counts, stratified by initial correctness? Would a locality metric restricted to initially correct answers or evaluated through relation-specific factual correctness produce similar conclusions on additional model–editor pairs?

## 6. Scores

| Criterion | Score |
|---|---:|
| **Overall** | **4 / 5** |
| **Soundness** | **4 / 5** |
| **Excitement** | **4 / 5** |
| **Presentation** | **3.5 / 5** |
| **Confidence** | **4 / 5** |

**Recommendation: Accept at ACL Main.**

## 7. Overall Justification

This is a strong empirical and diagnostic paper. The frequency-preserving matching analysis provides a useful evaluation protocol, the cross-editor transfer experiments establish a consequential failure mode, and the paired interventions give credible evidence that fixed ridge regularization is an important controllable contributor. The paper also demonstrates unusually good scientific transparency through its reporting of negative results, alternative objectives, incomplete counterfactual support, and exploratory design decisions.

My reservations concern the specificity of the mechanistic explanation, the absence of unrestricted low-λ recalibration, and the dependence of the offline localization results on particular models and metrics. These limit the strongest possible interpretation of the findings. They do not undermine the principal empirical contributions, which I consider sufficiently original, rigorous, and useful for ACL Main.

---

**Verification completed.** I read the eight-page principal paper, Limitations and Ethical Considerations on page 9, References on pages 9–11, and Appendices A–D through page 17. I visually inspected all rendered pages, including all five figures and thirteen numbered tables. The review is based exclusively on the specified anonymous PDF.
