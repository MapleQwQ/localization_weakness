# Phase 52 Round 2 — Blind ACL Main Review (Reviewer A: Knowledge Editing Specialist)

## 1. Paper Summary

**Where to Edit Depends on How You Edit: Diagnosing Layer Reuse in Rank-One Knowledge Editing** investigates whether knowledge-editing layers can be reused across requests and across editing algorithms. Using ROME and single-layer, single-request AlphaEdit on three 7–8B models, the authors introduce a frequency-preserving shuffle that separates the benefit of selecting generally effective layers from the benefit of matching particular layers to individual requests. They find little consistent aggregate evidence for request matching, identify substantial losses when transferring ROME-selected layers to AlphaEdit, and demonstrate that reducing ridge regularization substantially mitigates these losses. Finally, they introduce OpRank, an unlabeled diagnostic based on pre-edit operator responses, and use its contrasting performance on CounterFact and ZsRE to expose limitations of locality evaluation.

## 2. Strengths

- **The paper identifies a genuinely useful evaluation problem.** The distinction between selecting good layers and selecting the right layer for a particular request is important for interpreting dynamic localization methods. A selector can outperform a conventional preset while deriving essentially all its advantage from its marginal distribution over layers. Equation (5) provides a simple, exact, and readily reusable way to investigate this possibility.

- **The contribution advances the discussion initiated by Hase et al. (2023).** The manuscript clearly distinguishes its intervention on layer assignments from earlier investigations of whether causal localization predicts editing success after accounting for layer identity. The frequency-preserving counterfactual directly measures the realized value of a localization policy. This is a useful methodological advance, even though the underlying mathematical identity is elementary.

- **The empirical coverage of the primary diagnostic is unusually thorough.** The exhaustive 19,600-edit scan, complete counterfactual support for all 36 held-out localizer panels, within-relation controls, alternative aggregation objectives, and shared-request bootstrap procedures collectively make the central negative finding persuasive. I particularly appreciate that the authors report both signed and absolute matching effects and retain editor-specific exceptions in the discussion.

- **The cross-editor transfer experiment is scientifically interesting.** Figure 1 shows qualitatively different layer profiles for the two editors on DeepSeek and Llama-3.1, alongside a substantially more concordant profile on Qwen3. The manuscript goes beyond visual correlations by evaluating leave-one-relation-out calibration and transferring frozen layers to 200 new CounterFact subjects. The resulting losses of 0.154 and 0.137 are practically substantial on the reported scale.

- **The mechanistic investigation includes actual weight-edit interventions.** The controlled crossing of fitting procedures and input operators, followed by native AlphaEdit interventions on the layers actually selected by ROME, is considerably stronger than an analysis based solely on correlations between key norms and editing scores. The held-out 64-subject intervention gives additional credibility to the proposed explanation.

- **The distinction between the two recovery estimands is scientifically responsible.** The authors correctly separate recovery relative to the original AlphaEdit reference from reduction in the transfer gap when both layers receive the same regularization change. The latter is the more informative comparison, and the reported 74.4% reduction is compelling.

- **The treatment of unsuccessful results is commendable.** OpRank-Static loses to simpler alternatives in several settings, and the authors disclose these outcomes. The additional reference sets materially change the interpretation of the main ZsRE result. Reporting this reversal makes the paper more informative and credible.

- **The ZsRE audit raises an important evaluation issue.** Table 8 demonstrates that a large increase in prefix retention can coexist with essentially unchanged decoded factual accuracy. The distinction between retaining existing behavior and retaining correct knowledge deserves greater attention in knowledge-editing research.

## 3. Weaknesses & Concerns

### Major concerns

- **The evidence for ridge sensitivity is stronger than the evidence for the complete mechanistic explanation.** Equation (7) establishes the dependence of AlphaEdit's averaged-key response on projected energy and regularization. The native interventions demonstrate that changing this regularization causally improves performance at the transferred layers. However, moving from λ=10 to λ=1 also increases the magnitude of the update by a factor of `(10 + E)/(1 + E)` for fixed fitted vectors and keys. Consequently, the current experiment cannot establish how much of the recovery requires energy-dependent compensation versus a suitably chosen scalar amplification. Table 7 further reports inconsistent within-layer correlations between the predicted amplification factor and actual recovery. The authors acknowledge this limitation, but a direct magnitude-matched control would materially strengthen the mechanistic contribution. A useful experiment would compare λ=1 with a constant per-layer multiplier estimated from independent reference keys, holding fitting, projection, and evaluation requests fixed.

- **The transfer result concerns frozen layers calibrated under the original regularization.** The most impressive held-out result reduces the gap from 0.129 to 0.009, with a confidence interval of [−0.023, +0.041]. This is strong evidence that the original transferred locations become competitive with the original AlphaEdit locations after changing λ. It leaves open whether they remain competitive with layers independently calibrated for AlphaEdit at λ=1. The exploratory two-candidate re-selection in Table 7c is helpful but restricts the candidate set to locations discovered under the original protocol. An independent all-layer calibration at the new λ, even on a smaller subset, would establish whether the intervention genuinely changes the optimal localization policy. The manuscript should consistently describe the existing result as recovery on frozen layer choices.

- **The negative result for dynamic localization requires careful interpretation at the individual-policy level.** The aggregate matching estimates are convincing for the average of the tested configurations. Nevertheless, the scan produces positive matching for AlphaEdit and negative matching for ROME, and several held-out panel estimates have meaningful magnitudes in opposite directions. The absence of Holm-significant positive results does not establish practical equivalence for individual methods. Moreover, WilKE uses ROME trial updates for both editors, and FiDAL is represented principally by one configuration. These choices limit the conclusions about editor-adapted dynamic localization. I would welcome a distribution of panel-specific effect sizes with intervals, together with an explicit discussion of what magnitude of matching would justify the additional inference cost. The manuscript already avoids the strongest universal claim, which substantially mitigates this concern.

- **The practical contribution of OpRank remains modest relative to simpler alternatives.** On ten CounterFact reference sets, OpRank-Static obtains 0.668, Simplified obtains 0.675, and Max-Mean obtains 0.677. The advantage over the preset falls to 0.010 without Llama-3.1 and to 0.006 when locality is omitted. On ZsRE, the ten-set static mean of 0.268 falls below Random (0.295), Dynamic OpRank (0.294), and ShareAE (0.337). These results support the interpretation that coarse editor-specific layer preferences contain useful information. They provide limited evidence for recommending the complete OpRank scoring and voting procedure. The paper is strongest when OpRank serves as a diagnostic instrument. Its algorithmic novelty and practical effectiveness should remain secondary contributions.

- **The ZsRE case study exposes a metric mismatch but offers limited evidence about factual preservation more generally.** Only 27 of 400 locality examples are initially correct in the principal audit. The fact that 96.4% of additional retained prefixes are initially incorrect should be contextualized by the 93.25% base rate of incorrect prefixes. Importantly, correct-prefix retention also improves from 8/27 to 12/27, and the correct-only locality analysis continues to prefer L23. The flat decoded accuracy result is informative, but its interpretation is constrained by the small number of initially correct examples and automatic alias matching. I would emphasize the demonstrated divergence between behavioral retention and decoded accuracy while avoiding a broader implication that the deeper layer provides no meaningful preservation benefit.

### Minor concerns

- **The scope of AlphaEdit needs especially prominent qualification.** The single-request, zero-cache, single-layer specialization is appropriate for the controlled comparison. Its behavior need not characterize cumulative, batched, or multilayer AlphaEdit editing. The manuscript generally states this accurately. A short discussion of which aspects of the derivation might persist under MEMIT-style distributed updates or cumulative preservation constraints would improve its relevance to the wider literature.

- **The harmonic objective induces a strong threshold effect.** Table 8 shows that approximately 74% of the ten-set CounterFact gain comes from net transitions between zero and positive scores. On ZsRE, 64%–74% of requests receive zero under several policies. The alternative-objective results are valuable, but the main text should explain more directly how binary success, sparse locality prompts, and the zero convention shape the estimand.

- **The source of the remaining Llama-3.1 L0 failure deserves further discussion.** After changing λ, the L3 gap falls to 0.007 while the L0 gap remains 0.389. This striking exception could help distinguish insufficient response magnitude from downstream propagation or fitting limitations. Even a descriptive comparison of response scales, fitted-vector norms, and component scores at these two depths would be useful.

- **Supervised comparisons are somewhat fragmented.** The available 20-request supervised calibration results appear in prose and Appendix B because DeepSeek lacks the corresponding cache. A compact comparison restricted to the four available pairs would make the practical trade-off between labeled and unlabeled calibration easier to assess.

- **Optimization and protocol provenance limit confirmatory interpretation.** The authors appropriately disclose the change in emphasis from dynamic selection to static reuse, the finalization of the model suite after broader experiments, and the exploratory nature of several analyses. These disclosures are a strength. They also warrant treating the exact performance advantages of the proposed probe as exploratory.

- **The cost analysis excludes factor construction.** Figure 5 is useful for users with existing covariance or projector caches, but the additional all-layer memory footprint is substantial. End-to-end construction time and the approximate number of edits needed to amortize the extra setup would improve the deployment guidance.

## 4. Writing, Narrative & Presentation Quality

**English and academic style.** The manuscript is generally fluent, technically mature, and professionally written. The opening example is concrete, and the distinction between reuse across requests and reuse across editors is immediately understandable. The authors use appropriately cautious language around statistical uncertainty and acknowledge important exceptions. I found no pervasive grammatical or stylistic problems.

**Narrative structure.** The three-question organization provides a coherent progression from evaluation methodology through mechanistic diagnosis to practical probing. Sections 4 and 5 form the strongest scientific narrative. Section 6 introduces several additional objectives, policies, controls, and evaluation issues in limited space. As a result, the final third reads more densely than the opening sections. I would give greater prominence to the relationship between the shuffle result and the mechanistic interventions, then present OpRank and the ZsRE audit as applications of that understanding.

**Numerical density.** The abstract, introduction, and conclusion repeat many of the same numerical results. In particular, presenting 74.4%, 95.7%, and 1.0% together requires the reader to track multiple reference conditions before the experimental design has been explained. I recommend retaining the same-λ reduction as the headline result and moving the secondary recovery percentage to the intervention section. Expressions such as “same-λ closure,” “fixed-fold,” “native,” and “scan-fixed” would benefit from a compact definition when introduced.

**Figures.** Figure 1 is effective and establishes the empirical motivation immediately. Figure 2 communicates the shuffle intervention particularly well, including the explicit qualification that the shaded band is a visual reference. Figure 3 contains important evidence but requires substantial decoding of abbreviations, marker types, and reference conditions. A direct plot of paired transfer gaps at the two λ values would complement the condition means and make the principal comparison easier to see. Figure 4 provides a helpful worked example of OpRank. Figure 5 is legible and useful, subject to the stated cost exclusions.

**Tables and layout.** The main tables are generally well organized, and Table 2 makes the reversals between reference sets visible. The small design table on page 2 and protocol table on page 12 are difficult to read at normal page scale. Appendix Tables 7, 10, and 11 are rich in useful controls but extremely dense. Several captions contain substantive findings that deserve short explanatory paragraphs, particularly the residual L0 failure and the sensitivity of the probe to candidate depth. Table 7 would benefit from being split into separate controlled and native intervention tables. The rendered pages otherwise have a consistent two-column layout, with no substantial clipping or overlapping content apparent.

**Overall presentation assessment.** The manuscript is above average in scientific transparency and mathematical exposition. Its main presentation weakness is information compression, particularly the number of experimental qualifications and alternative reference conditions competing for attention.

## 5. Questions for Authors

1. How much of the λ=1 recovery remains when compared with a constant per-layer amplification of the λ=10 update, calibrated using only independent reference keys? Would this distinguish energy-dependent compensation from general under-scaling?

2. If AlphaEdit is recalibrated over all candidate layers at λ=1, how much transfer loss remains relative to this newly calibrated optimum? Do the preferred depths systematically move toward ROME's preferred layers?

3. What explains the large residual failure at Llama-3.1 L0 after regularization is reduced? Are the fitted-vector norms, bare-prompt responses, and efficacy or generalization scores qualitatively different from those at L3?

4. How sensitive are the matching conclusions to editor-specific WilKE trial updates and alternative FiDAL configurations? Is there evidence that adapting the localization procedure to AlphaEdit changes the matching component independently of its layer frequencies?

5. Given the performance of Simplified and Max-Mean, what practical circumstance favors the complete OpRank-Static voting rule? Would the authors recommend the simpler alternatives as defaults based on the current evidence?

6. Does the ZsRE discrepancy between prefix retention and factual accuracy recur on additional model–editor pairs or on a subset with a substantially higher initial correctness rate? How would the layer ranking change under a locality objective that explicitly separates retention of correct answers from preservation of incorrect behavior?

## 6. Scores

| Dimension | Score |
|---|---:|
| **Overall** | **4 / 5** |
| **Soundness** | **4 / 5** |
| **Excitement** | **3.5 / 5** |
| **Presentation** | **3.5 / 5** |
| **Confidence** | **4 / 5** |

**Recommendation — Accept at ACL Main.**

## 7. Overall Justification

I recommend acceptance at ACL Main. The manuscript makes a useful methodological contribution to knowledge-editing evaluation and provides a substantive empirical result about the interaction between layer selection and the editing operator. The frequency-preserving shuffle is simple enough to become a standard diagnostic for future localization studies. The combination of exhaustive scans, held-out counterfactual evaluations, and actual editing interventions makes the central findings credible.

My principal reservations concern the specificity of the mechanistic explanation, the absence of unrestricted recalibration at the modified regularization strength, and the limited incremental value of the complete OpRank procedure. These issues constrain the breadth of the conclusions, but they do not undermine the primary empirical contribution. The authors' willingness to report negative results, heterogeneous effects, alternative objectives, and protocol changes materially strengthens the submission.

The paper would be particularly valuable to researchers who currently interpret the success of dynamic localization as evidence that individual facts require different editing locations. It provides a concrete way to test that interpretation and demonstrates why the editing algorithm itself must be considered when evaluating layer reuse. These contributions meet my threshold for ACL Main publication.
