# ACL Main Conference — Blind Peer Review

**Manuscript:** *Where to Edit Depends on How You Edit: Diagnosing Layer Reuse in Rank-One Knowledge Editing*

**Reviewer B — Empirical and Mechanistic Analysis**

## 1. Paper Summary

This paper investigates whether knowledge-editing layers can be reused across requests and across editing algorithms. Using ROME and a single-layer, single-request configuration of AlphaEdit on three 7–8B language models, the authors introduce a frequency-preserving shuffle that separates the contribution of request-specific layer assignment from the contribution of selecting generally effective layers. They find little consistent average request-matching benefit among three existing localizers. They further identify substantial losses when transferring ROME-calibrated layers to AlphaEdit and demonstrate through controlled and native-editor interventions that reducing AlphaEdit’s ridge regularization substantially mitigates these losses. Finally, they introduce OpRank, an unlabeled pre-edit diagnostic for layer selection, and examine why its offline voting strategy succeeds on CounterFact but struggles on ZsRE, where the locality metric frequently rewards preservation of incorrect outputs.

## 2. Strengths

- **A well-posed and practically important methodological question.** The distinction between selecting favorable depths and genuinely matching requests to layers is valuable. Conventional comparisons against a preset layer conflate these effects. Equation (5) provides a simple, exact, and broadly reusable evaluation procedure that addresses this issue directly.

- **Substantial counterfactual coverage.** The 19,600-edit scan is unusually informative for this research question. Completing the assignment matrices for all 36 held-out panels substantially strengthens the evaluation. I particularly appreciate the explicit distinction between complete support for the original localizers and partially observed support for ten-set Dynamic OpRank on CounterFact.

- **Strong treatment of dependence and uncertainty.** Appendix B describes shared-request bootstrap resampling, paired intervention comparisons, relation-stratified resampling, multiplicity correction, and two-way resampling over reference sets and test requests. Accounting for the 587 eligible CounterFact evaluations as observations sharing 200 subjects is important. The paper also carefully distinguishes deterministic sample bounds from confidence intervals.

- **The mechanistic investigation goes substantially beyond correlation.** The controlled fitting-method × input-operator intervention is particularly compelling on Llama-3.1 at L1, where the operator effect is +0.609 and the fitting effect is +0.046. The subsequent native AlphaEdit interventions address an important external-validity concern because none of the original LORO folds actually selects L1.

- **The held-out same-λ experiment materially strengthens the paper.** On 64 common held-out subjects, reducing λ improves the transferred-layer score from 0.514 to 0.672 and the own-layer score from 0.643 to 0.681. The resulting paired gap reduction of 0.120, with a 95% CI of [0.068, 0.175], is persuasive evidence that regularization is an actionable contributor to the observed transfer failure.

- **Unusually transparent reporting of unfavorable results.** The paper reports the weak ZsRE performance of offline voting, competitive simplified probes, sensitivity to Llama-3.1, the earlier model suite, changes in research emphasis, and the locality cost of reducing λ. These disclosures increase my confidence in the authors’ empirical account.

- **The decoded-generation audit is scientifically useful.** Table 8b demonstrates that a substantial increase in the composite editing score can coexist with essentially unchanged factual alias accuracy. This is an important warning about interpreting behavioral stability as preserved factual knowledge.

## 3. Weaknesses & Concerns

### Major concerns

- **The interventions establish the importance of ridge strength more convincingly than they establish an energy-specific mechanism.** Under Equation (7), holding the fitted output vector and projector constant, changing λ from 10 to 1 multiplies the input factor by `(10 + E)/(1 + E)`. Consequently, this intervention also changes overall update magnitude. A generic amplification of an otherwise weak update remains a plausible explanation for much of the recovery. This matters because Table 7 reports inconsistent within-layer correlations between the predicted amplification factor and per-request recovery, including negative values on both reported Llama-3.1 strata. The authors acknowledge this limitation, but the proposed mechanistic interpretation still occupies a prominent position in the abstract and conclusion. A particularly informative control would match update magnitude using a constant multiplier estimated independently for each model or layer, then compare that intervention with the energy-dependent multiplier. Shuffling amplification factors within layers would additionally test whether their request-specific variation contributes useful information.

- **The same-λ comparison concerns frozen layer choices.** The principal comparison evaluates AlphaEdit at layers originally selected under λ=10. This answers an important intervention question, but it leaves open whether an independently calibrated AlphaEdit at λ=1 would still prefer substantially different layers from ROME. Table 7c partially addresses this issue through two-candidate re-selection. However, its candidate pairs come from the observed scan, and selecting the same layer for both procedures mechanically produces a zero gap. The held-out experiment establishes substantial recovery at frozen layers. A stronger claim about editor interchangeability after regularization changes would require independent all-layer calibration at λ=1. I would consistently describe the current result as a reduction in the frozen-layer transfer gap.

- **Post-hoc protocol evolution limits the confirmatory interpretation.** The manuscript discloses that the initial study emphasized Dynamic OpRank, included GPT-J, and subsequently shifted its emphasis toward static reuse and the current model suite. The ten additional reference sets improve the assessment of reference-set variability, but they repeatedly evaluate the same test subjects. They therefore provide limited protection against adaptation to previously observed test outcomes. The historical results in Appendix B are helpful, and I see no evidence of direct subject overlap. Nevertheless, the paper would benefit from a concise chronology identifying which hypotheses, selector definitions, candidate restrictions, and intervention settings were frozen before each evaluation. This is especially important for interpreting the practical OpRank findings.

- **The conclusions about request matching should remain explicitly aggregate and protocol-specific.** Table 6 supports the central statement that the evaluated localizers show little consistent positive matching on average. It also reveals meaningful heterogeneity, including a significant positive AlphaEdit scan average, a negative ROME scan average, and held-out point estimates ranging roughly from −0.041 to +0.045. The large assignment-oracle headroom establishes that favorable assignments exist in the observed outcome matrices, but does not establish that such assignments are predictable from available pre-edit information. Moreover, WilKE uses shared ROME trial updates for both editors and a restricted candidate range. An editor-native WilKE comparison, or a sensitivity analysis excluding WilKE, would make the generalization to existing dynamic localization methods more convincing.

- **The practical advantage of OpRank is narrower than the overall narrative sometimes suggests.** Across ten CounterFact reference sets, OpRank-Static reaches 0.668, compared with 0.675 for Simplified and 0.677 for Max-Mean. The improvement over Fixed falls to +0.010 with an interval spanning zero after excluding Llama-3.1, and to +0.006 when locality is omitted. On ZsRE, the ten-set static mean of 0.268 trails Dynamic, Random, and ShareAE. These results make OpRank valuable as a diagnostic of coarse editor-dependent layer preferences. They provide comparatively limited evidence for recommending its particular voting rule as a generally superior selection policy. The manuscript is commendably candid about these comparisons, although their implications deserve greater prominence in the abstract and practical recommendations.

### Minor concerns

- **Reproducibility remains incomplete despite substantial implementation detail.** Appendix B provides useful hyperparameters, seeds, templates, and eligibility criteria. I could not reconstruct the exact ten scan relations, their sample counts, the original 50+50 selection procedure, or the full construction of the held-out subject pools from the manuscript alone. A compact dataset manifest or sufficiently precise deterministic sampling specification would help considerably.

- **The ZsRE retention attribution needs more precise wording.** Table 8b shows an increase from 99 to 207 retained initially incorrect prefixes and from 8 to 12 retained initially correct prefixes. Thus 108/112, or 96.4%, is the share of the *net increase* attributable to initially incorrect prompts. The displayed marginals do not establish the composition of individual prompts newly retained when moving from L1 to L23. The caption should use the net-increase formulation or provide the paired retention transition counts. The high initial incorrect rate of 373/400 also deserves emphasis when interpreting this percentage.

- **The two recovery percentages are mathematically consistent but easy to confuse.** The 74.4% same-λ reduction and the 95.7% recovery against the fixed λ=10 reference have different numerators. The approximately 0.033 improvement in AlphaEdit’s own-layer score accounts for their difference. I recommend retaining the 74.4% figure in the abstract and reserving the fixed-reference percentage for the intervention section.

- **Some statistical descriptions could be more explicit.** The permutation and sign-flip protocols should state the precise test statistic and whether each test is one- or two-sided. The aggregate scan correlations in Appendix C would also benefit from explicit definitions of pooling, standardization, and the bootstrap unit used to construct their intervals.

- **The composite metric has consequential threshold behavior.** Table 8 reports that approximately 74% of the ten-set CounterFact gain over Fixed arises from net zero-to-positive transitions. The AM4 and H3 controls are therefore important. A breakdown showing which component most frequently causes these transitions would improve interpretation of the observed selection gains.

## 4. Writing, Narrative & Presentation Quality

The English is generally natural, precise, and professionally written. The opening example is effective, and the three research questions provide a coherent structure. The progression from evaluating layer assignment to diagnosing editor transfer and then probing response scale is logically motivated. The manuscript also does a good job of explaining the benchmark-specific meaning of locality before relying on it in the results.

The main weakness is information density. Section 5.3, in particular, introduces several overlapping estimands, numerical comparisons, interval types, and abbreviations within a small amount of space. Readers must repeatedly distinguish fixed-fold results, re-selection results, own-layer changes, transferred-layer changes, and two recovery denominators. A compact definition box for these quantities would improve readability.

**Figures 1 and 2 are particularly effective.** The layer curves make the cross-editor divergence immediately visible, while the shuffle diagram explains the central evaluation idea economically. Figure 2 correctly identifies its shaded band as a visual reference without claiming statistical equivalence.

Figure 3 contains important evidence, although the combination of bars, horizontal lines, diamonds, abbreviated operator names, and differently defined comparisons makes panel (b) relatively demanding. A companion plot of the paired transfer gaps and their reductions would communicate the principal intervention result more directly. Figure 4 is visually polished and useful for understanding OpRank, though its worked example is illustrative and should remain secondary to the aggregate results.

The appendix is exceptionally informative but compressed. Tables 7 and 10 are especially difficult to navigate at normal reading size. Several substantive findings appear only in long captions. The manuscript would benefit from separating mechanistic contrasts, metric-level outcomes, and statistical qualifications into shorter, more readable blocks.

I found no major numerical contradiction among the headline results, figures, and appendix tables. The reported aggregate matching estimates and principal transfer effects reconcile with the displayed component values to rounding precision.

## 5. Questions for Authors

1. Have you compared the λ=1 intervention against a constant update multiplier matched to the average amplification within each model and layer? How much of the recovery specifically requires energy-dependent scaling?

2. For the three Llama-3.1 L0 folds that retain a gap of 0.389, how do projected energy, bare-prompt response, fitted-vector norm, and installation success compare with the seven L3 folds? This residual appears particularly informative for the proposed mechanism.

3. Which decisions regarding the model suite, OpRank aggregation, intervention settings, and primary statistical comparisons were finalized before observing CF-Conf and ZsRE-Conf outcomes? Was the 64-subject intervention subset selected before inspecting any corresponding transfer outcomes?

4. Does the aggregate matching conclusion persist under editor-native WilKE trial updates or when excluding WilKE entirely? Can the authors provide uncertainty intervals for the most heterogeneous held-out panels?

5. Could the authors report the ten scan relations, their sample sizes, the exact sampling procedure for both scan cohorts and held-out subjects, and the degree of relation overlap between the scan and CF-Conf?

6. In the ZsRE audit, how many prompts individually gain and lose prefix retention between L1 and L23, separately for initially correct and incorrect outputs? Does the interpretation remain similar under a more permissive factual-answer matching criterion?

## 6. Scores

| Criterion | Score |
|---|---:|
| **Overall** | **3.5 / 5** |
| **Soundness** | **4 / 5** |
| **Excitement** | **3.5 / 5** |
| **Presentation** | **3.5 / 5** |
| **Confidence** | **4 / 5** |

## 7. Overall Justification

**Recommendation — Borderline acceptance, leaning toward ACL Main.**

The paper makes a meaningful methodological contribution to knowledge-editing evaluation and provides credible intervention evidence for a substantial, practically relevant cross-editor transfer failure. The frequency-preserving shuffle is simple, interpretable, and potentially useful beyond this particular study. The complete held-out assignment matrices, careful statistical treatment, and successful held-out regularization intervention place the empirical work above the typical standard for a purely diagnostic paper.

My principal reservations concern the specificity of the mechanistic explanation, the distinction between frozen-layer recovery and independently recalibrated transfer, and the extent of post-hoc protocol evolution. The evidence for the particular OpRank voting policy is also less compelling than the evidence for the broader diagnostic conclusions.

I nevertheless judge the central empirical findings sufficiently well supported and scientifically interesting to merit serious consideration for ACL Main. A matched-amplification control, clearer protocol chronology, and tighter calibration of the mechanistic and practical claims would strengthen my recommendation considerably.
