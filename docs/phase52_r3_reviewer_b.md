# ACL Main Conference Peer Review — Reviewer B

**Manuscript:** *Where to Edit Depends on How You Edit: Diagnosing Layer Reuse in Rank-One Knowledge Editing*

## 1. Paper Summary

This paper investigates whether layer selection for rank-one knowledge editing benefits from matching individual requests to layers and whether effective layers transfer across editing algorithms. The authors evaluate ROME and single-layer, single-request AlphaEdit across three 7–8B language models using an exhaustive CounterFact scan and held-out CounterFact and ZsRE evaluations. A frequency-preserving shuffle decomposition finds little consistent average benefit from request-specific matching by three existing dynamic localizers, despite substantial outcome-informed headroom. Cross-editor experiments reveal substantial losses when transferring ROME-selected layers to AlphaEdit, particularly at early layers on DeepSeek and Llama-3.1. Controlled and native editing interventions implicate fixed ridge regularization as an important contributor to this failure. Finally, the authors introduce OpRank, an unlabeled probe of editor-specific responses that supports offline layer selection on CounterFact and exposes a discrepancy between prefix retention and factual correctness on ZsRE. The paper's primary contribution is an empirical and mechanistic diagnosis of layer selection, supported by extensive controls and unusually detailed statistical analyses.

## 2. Strengths

- **The paper asks an important and well-defined methodological question.** Existing comparisons between dynamic localizers and fixed-layer baselines can conflate the ability to identify generally effective layers with the ability to determine which layer is particularly suitable for an individual request. The distinction is scientifically meaningful and has direct implications for the evaluation and deployment of knowledge editing methods.

- **The frequency-preserving shuffle is an elegant and interpretable diagnostic.** Equation (5) provides an exact expression for the expected score under random reassignment while preserving the empirical layer distribution. The resulting decomposition has a straightforward operational interpretation. On the exhaustive scan, the difference between observed and shuffled performance is only +0.003, compared with +0.035 attributable to layer preference relative to uniform selection. This is substantially more informative than another comparison against a single preset layer.

- **The authors invest considerably in counterfactual coverage.** The 19,600-edit exhaustive scan and completion of all 36 original-localizer held-out panels make the central matching analysis particularly credible. The paper also explicitly distinguishes complete matrices from partially observed ones and supplies deterministic bounds for the latter. This is a substantial methodological strength because selective availability of counterfactual outcomes could otherwise compromise the decomposition.

- **The statistical treatment is generally careful.** The shared-request bootstrap accounts for dependence across model–editor pairs, the held-out analysis correctly distinguishes 200 unique subjects from 587 eligible model–request evaluations, and the ten-reference-set analyses resample both reference sets and test IDs. The manuscript also reports conditional permutation tests, Holm corrections, within-relation controls, and alternative aggregation objectives. I particularly appreciate the distinction between uncertainty conditional on frozen layers and uncertainty incorporating layer re-selection.

- **The mechanistic section progresses beyond observational correlations.** The controlled crossing of fitting procedures and input operators in Table 7a is a useful attempt to isolate distinct components of the editing algorithm. At Llama-3.1 L1, the estimated operator effect of +0.609 substantially exceeds the fitting effect of +0.046, with a paired difference of +0.562 and a confidence interval of [+0.429, +0.692]. The fact that the AlphaEdit fitting procedure can perform well when paired with the alternative input operator is particularly informative.

- **The native interventions address a serious potential confound in the controlled experiments.** None of the actual LORO transfer folds selects L1, so results from the controlled L1 experiment alone would have provided incomplete evidence for the practical transfer failure. The authors recognize this and intervene directly on the actual transferred and own-editor layers. This substantially strengthens the connection between the proposed mechanism and the empirical phenomenon.

- **The distinction between fixed-reference recovery and same-λ gap reduction is scientifically important and correctly handled.** The reported 95.7% recovery relative to the original AlphaEdit reference and the 74.4% reduction in the same-λ transfer gap answer different questions. The paper evaluates both and reports uncertainty for each. This avoids attributing improvements available to AlphaEdit's own layer exclusively to the transferred layer.

- **The held-out intervention provides meaningful corroboration.** On 64 common CounterFact subjects, the transfer gap decreases from 0.129 to 0.009, with a paired reduction of +0.120 [+0.068, +0.175]. The additional contrast against half of the original gap is useful evidence that the reduction is substantial under the specified protocol.

- **The ZsRE analysis is a valuable evaluation contribution.** The decoded-generation audit in Tables 3 and 8 demonstrates that a large change in the composite score can coexist with essentially unchanged factual alias accuracy. In particular, the L1-to-L23 comparison increases H by 0.255 while decoded accuracy changes from 4.0% to 3.5%. The decomposition of retained prefixes by initial correctness makes the underlying metric behavior unusually transparent.

- **The authors report negative and inconvenient findings.** These include Qwen3's comparatively small transfer loss, the loss of locality under reduced regularization, persistent Llama-3.1 L0 failures, the superiority of some simplified selectors, the instability of the main ZsRE reference-set result, and the lack of a significant directional asymmetry in cross-editor transfer. This increases my confidence in the paper's scientific intentions and makes the contribution more useful than a narrowly optimized method comparison.

## 3. Weaknesses & Concerns

### Major concerns

- **The causal evidence supports ridge attenuation as a controllable contributor, but the more specific energy-dependent explanation remains incompletely identified.** Equation (7) makes the proposed mechanism plausible. Holding the fitted output vector and projected key fixed, lowering λ from 10 to 1 multiplies the input factor by (10 + E)/(1 + E). This is a direct intervention on update magnitude. However, the behavioral improvements could also arise from a more generic increase in update strength at underperforming layers. The paper does not compare the proposed energy-dependent amplification with a constant multiplier calibrated independently for each model or layer. This matters because Table 7 reports inconsistent within-layer correlations between the predicted amplification factor and per-request recovery, including negative correlations on both reported Llama-3.1 layers. The evidence is strong for the causal effect of changing λ in this implementation and weaker for the claim that request-level projected energy explains the behavioral recovery. A matched-amplitude control would make the mechanism considerably more convincing.

- **The projection ablation is informative but does not fully separate projection and regularization.** Removing projection at λ=10 produces approximately 1% recovery, and the reported preservation of 98–99% of early-layer key energy is consistent with this observation. Nevertheless, the comparison establishes the effect of removing projection at one regularization value. Projection could have a different behavioral effect after the regularization strength changes. A complete P × λ factorial on the native transferred layers, ideally including the held-out subset, would distinguish the main effects from their interaction. The manuscript explicitly acknowledges this limitation, which is commendable, but the contrast between projection removal and ridge reduction is prominent enough that the qualification should remain equally prominent throughout the paper.

- **The confirmatory status of the held-out results requires careful interpretation.** Appendix B and the Limitations section disclose that the original investigation focused on Dynamic OpRank, that the evaluated model suite was subsequently revised, and that additional reference sets and mechanistic interventions were introduced after broader results had been examined. Subject disjointness is valuable, but it does not fully protect against adaptation to previously observed aggregate outcomes. In particular, the 64-subject intervention draws from the existing CF-Conf evaluation population. Its deterministic selection prevents discretionary subject selection, but it does not automatically constitute a completely untouched confirmatory evaluation of all analytical choices. The current manuscript is more transparent about this issue than many empirical submissions. I would nevertheless like a clearer chronology distinguishing decisions frozen before the original evaluation, decisions frozen before the native intervention, and analyses added after examining held-out results.

- **The evidence for eliminating cross-editor transfer loss is conditional on frozen candidate layers.** The central same-λ analysis compares AlphaEdit and ROME layers selected under the original configuration. This is a legitimate and practically useful estimand. However, if λ changes the ranking of AlphaEdit layers, its newly optimal layer may differ from the original one. The exploratory two-candidate re-selection in Table 7c is encouraging, but the candidates themselves were identified using the original scan. An independent all-layer calibration at λ=1 would be needed to establish whether transfer continues to be nearly cost-free relative to a properly recalibrated AlphaEdit baseline. The paper generally recognizes this distinction, although the word “closure” occasionally sounds stronger than the evidence warrants.

- **Near-zero average matching is compelling at the macro level but conceals meaningful heterogeneity.** Table 6 reports mean absolute matching values of 0.020 on the scan and 0.017 on both held-out splits. The scan also exhibits opposite-signed editor-level effects, with AlphaEdit at +0.018 and ROME at −0.013. Individual held-out panels include effects around ±0.04. The authors appropriately avoid claiming that all dynamic localizers are ineffective. Nevertheless, the combination of a small grand mean and a nonsignificant family of individual tests cannot establish that useful matching is absent in every practically relevant regime. A prespecified practically meaningful effect threshold, together with a hierarchical or variance-component analysis across panels, would help distinguish genuinely negligible effects from heterogeneous effects that cancel under equal weighting.

- **The candidate-domain definition affects the interpretation of layer preference.** WilKE searches only the first half of the layers, while CT and FiDAL search all layers. The uniform baseline includes the final layer, where both editors have zero efficacy and generalization under the reported subject-position fitting protocol. Using the rounded values in Table 1 and excluding this universally unsuccessful final layer raises the scan's uniform baseline from approximately 0.437 to 0.451. The corresponding estimated layer-preference gain decreases from approximately +0.035 to +0.021. The central matching estimate is unaffected, but the magnitude of the preference contribution is sensitive to what constitutes a reasonable random policy. I recommend reporting candidate-matched uniform references and an all-methods comparison excluding structurally unsuccessful layers.

- **The practical advantage of OpRank is more limited than the breadth of the presentation initially suggests.** On the ten additional CounterFact reference sets, OpRank-Static reaches 0.668, compared with 0.640 for Fixed, 0.668 for Scan-Best, 0.675 for Simplified, and 0.677 for Max-Mean. Its gain over Fixed falls to +0.006 when locality is removed and to +0.010 with an interval spanning zero when Llama-3.1 is excluded. On ZsRE, the ten-set static score of 0.268 trails Dynamic OpRank, the frozen random baseline, and Share AE. These results support OpRank as a useful diagnostic and demonstrate that inexpensive editor-specific layer preferences can be informative. They offer weaker support for the particular voting procedure as a generally advantageous selection method. The paper largely reaches this conclusion, but the narrative could give the simpler alternatives greater prominence.

### Minor concerns

- **The dynamic-localizer comparison is tied to specific adaptations.** WilKE uses shared ROME trial updates for both editors, and Appendix B reports different optimization settings between the scan and held-out evaluation. The supplied sensitivity check is helpful. An editor-native WilKE variant would make it easier to determine whether low AlphaEdit matching reflects the localization principle or this implementation choice.

- **The interpretation of ZsRE locality should remain explicitly task-dependent.** Preserving an existing incorrect response can be a legitimate measure of behavioral stability. The paper acknowledges this, but the decoded audit covers one model–editor pair, and the base-correct subset contains only 27 prompts. Furthermore, correct-only locality on the available subset still favors L23. The evidence establishes a divergence between stability and measured factual correctness in this case. Broader claims about the benchmark would benefit from additional editor pairs or a larger correctness-conditioned audit.

- **The composite score has consequential discontinuities.** The harmonic mean assigns zero whenever any component is zero. Table 8 indicates that approximately 74% of the ten-set CounterFact gain over Fixed comes from net zero-to-positive transitions. This is important for interpreting relatively small differences in mean H. I would appreciate a breakdown identifying which component most frequently causes these transitions and whether the same qualitative conclusions hold for a continuous target-probability measure.

- **The held-out Random baseline conditions on one frozen draw.** This is reproducible and explicitly disclosed. The deterministic ZsRE uniform-mean bounds are a particularly good addition. Multiple random-layer draws or comparable CounterFact bounds would nevertheless improve the precision of policy comparisons involving Random, especially when differences are small.

- **Some replication details remain underspecified despite the extensive appendix.** Exact checkpoint revisions, the construction and identities of the MMLU calibration and retention subsets, the full request preparation procedure, and details of the supervised calibration cache would help an independent researcher reconstruct the experiments. The evaluation order described as “prepared order” also depends on information that is not recoverable from the manuscript alone.

- **Several statistical qualifications are difficult to track across analyses.** The manuscript uses re-selection intervals, fixed-fold intervals, request-level bootstrap intervals, two-way intervals, conditional permutation tests, and several Holm families. These choices are mostly sensible, but a compact table mapping each headline estimand to its sampling unit, conditioning assumptions, and multiplicity treatment would improve auditability.

- **The direct comparison between unlabeled and supervised selection is incomplete across the full model suite.** The 20-request in-domain supervised comparison is available for only four of the six main model–editor pairs. The manuscript correctly reports that restriction. Completing the DeepSeek comparison would strengthen the practical conclusions, particularly given the large supervised advantage on ZsRE.

- **The computational comparison excludes one-time factor construction.** The reported 3.84-second offline selection time is useful when editor factors already exist. The additional memory and preprocessing costs are considerable, with resident factors occupying 26.6–46.9 GiB. End-to-end costs for a deployment requiring factor construction would better establish when this approach is preferable to a small labeled calibration exercise.

## 4. Writing, Narrative & Presentation Quality

**Overall assessment:** The manuscript is professionally written, technically precise, and substantially clearer than many papers containing comparable amounts of empirical material. Its main weakness is excessive information density. The central ideas are understandable, but several important qualifications compete for attention with numerical details, implementation terminology, and secondary analyses.

### English and prose naturalness

The English is generally fluent and academically appropriate. The motivating example involving the Ferrari 333 SP provides a useful introduction to the practical problem, and the three research questions give the reader a clear conceptual roadmap. The authors usually distinguish observed results from broader interpretations and frequently specify the relevant experimental conditions.

Some passages feel compressed and overly engineered around reporting every numerical contrast. Expressions such as “native same-λ closure,” “fixed-fold diagnostics,” “complete counterfactual support,” and “shared-200-ID bootstrap” are understandable to a specialist after careful reading, but their cumulative use makes the paper less accessible. Several paragraphs in Sections 5.3 and 6.2 would benefit from a short interpretive sentence before the sequence of numerical results.

The abstract is accurate but crowded. It introduces two editors, three models, three dynamic localizers, two evaluation datasets, a shuffle decomposition, two different recovery percentages, a held-out intervention, and OpRank within a very limited space. I would prioritize the matching result and the native intervention, then summarize the OpRank finding more briefly.

### Narrative and organization

The progression from request matching to cross-editor transfer and finally to pre-edit response diagnostics is logical. Sections 4 and 5 form a particularly coherent scientific argument. The transition from the transfer mechanism to OpRank is reasonable, although Section 6 expands into several partially independent contributions involving selector design, offline calibration, reference-set robustness, metric validity, and computational efficiency.

The manuscript would benefit from a clearer hierarchy of contributions. In my assessment, the frequency-preserving matching analysis and the native ridge intervention constitute the primary contributions. OpRank is most persuasive as an instrument for examining editor-specific layer preferences and their limitations. The manuscript could emphasize this hierarchy earlier and reduce the impression that it is simultaneously proposing a new general-purpose localization algorithm.

Important experimental qualifications sometimes arrive later than their corresponding claims. The retrospective evolution of the model suite is explained in Section 6.1 and Appendix B, while the reader encounters the held-out terminology much earlier. A short protocol-provenance statement in Section 4.1 would help readers correctly interpret the evidence from the outset.

### Figures and tables

- **Figure 1** is effective. The model-specific panels, consistent color scheme, early-layer shading, preset markers, and uncertainty bands make the cross-editor divergence easy to identify. Showing Qwen3 alongside the other models is particularly helpful because it prevents an overly universal interpretation.

- **Figure 2** is one of the strongest presentation elements. The schematic provides an immediate explanation of the shuffle intervention, and the paired plot displays both the near-zero macro effects and the editor-level differences. The explicit statement that the shaded band is not an equivalence margin is good statistical practice.

- **Figure 3** communicates the central interventions effectively, although its labels require considerable familiarity with the notation. The repeated abbreviations for fitting methods, operators, and ablations make the left panel somewhat difficult to interpret at normal reading size. The right panel would benefit from a direct visualization of the paired gap reductions or their intervals alongside the condition means.

- **Figure 4** is visually polished and provides a concrete example of the distinction between offline voting and dynamic scoring. Its role in the central argument is somewhat less important than Figure 3, and a slightly smaller version could create room for clearer exposition of the mechanistic evidence.

- **Figure 5** usefully separates offline setup and online selection time. The exclusion of factor construction is visible in the caption, although the practical consequences deserve more prominent discussion in the main text.

- **Tables 1–4** are generally well organized and informative. Table 2 does a particularly good job of exposing the discrepancy between the main reference set and the ten additional sets. Table 3 is compact and supports the ZsRE argument effectively.

- **Appendix Tables 5–13** contain considerable scientific value, but their density is a presentation concern. Table 7 is especially demanding because it combines four distinct intervention designs, several estimands, multiple confidence intervals, and an extensive caption. Splitting this into separate controlled-intervention and native-intervention tables, with more descriptive column names, would substantially improve readability. Table 11 similarly requires repeated consultation of Appendix A to decode its abbreviated controls.

### Numerical precision and internal consistency

The principal numerical results are internally consistent across the abstract, main text, figures, and appendix. I independently checked the following quantities using the displayed values.

- The scan matching decomposition is consistent with 0.475 − 0.472 = 0.003 and 0.472 − 0.437 = 0.035.
- The three reported model-specific LORO transfer losses average approximately 0.154.
- The three model-specific held-out transfer losses average exactly 0.137 at the displayed precision.
- The 64-subject model-specific gaps average approximately 0.129 before the intervention and 0.009 afterward, yielding a reduction of approximately 0.120.
- The 74.4% same-λ reduction and 95.7% fixed-reference recovery agree with the unrounded baseline gap supplied in Table 7 and the corresponding absolute improvements.
- The ZsRE decoded audit is arithmetically consistent with the reported accuracy and retention changes. In particular, 108/112 corresponds to 96.4% of the net increase in retained prompts.
- The displayed held-out panel values in Table 6 reproduce the approximately −0.001 and −0.0003 macro matching estimates, as well as the reported mean absolute matching values, within rounding precision.

I found no major arithmetic contradiction that would materially alter the principal conclusions. Small discrepancies between differences calculated from displayed means and separately reported contrasts are compatible with rounding. The distinction between request-weighted scan results and relation-weighted LORO results is explicitly documented and should be retained.

One minor terminology issue is that “96.4% of new retentions” can be read as a count of individually identified newly retained prompts. The displayed marginal counts establish the composition of the **net increase** in retentions. Using that wording consistently would avoid ambiguity.

## 5. Questions for Authors

1. **Energy-specific mechanism.** Can the authors compare λ reduction with a uniform amplification of the original update, using a multiplier calibrated on separate requests to match the average update magnitude at each model–layer pair? Does energy-dependent scaling produce a measurable advantage under this control?

2. **Projection interaction.** Would the authors be able to report the missing P=I, λ=1 condition for the native transferred layers? How much does removing projection affect performance once ridge attenuation has been reduced?

3. **Layer recalibration.** If AlphaEdit is recalibrated over all layers at λ=1 using an independent calibration population, how much of the reported same-λ gap reduction remains? Are the best layers genuinely converging across editors, or are the original transferred layers becoming competitive with a previously selected reference?

4. **Protocol chronology.** Which decisions were finalized before observing CF-Conf and ZsRE-Conf results? In particular, when were the revised model suite, the λ=1 intervention, the 64-subject sample, and the principal statistical contrasts specified relative to the first examination of held-out outcomes?

5. **Candidate-matched preference.** How large is the layer-preference contribution when Random is restricted to each localizer's actual candidate domain and when the universally unsuccessful final layer is excluded? Does the ordering of the three existing localizers change under these comparisons?

6. **Matching heterogeneity.** Can the authors quantify the between-panel variability of request matching and provide confidence intervals for the largest practically plausible positive effects? Are there identifiable request properties associated with the positive AlphaEdit matching observed on the scan?

7. **Llama-3.1 residual failure.** What distinguishes the L0 folds that retain a gap of 0.389 from the L3 folds where the residual is approximately 0.007? Do their key energies, fitted-vector norms, target installation rates, or downstream responses suggest a separate failure mechanism?

8. **Metric dependence.** Can the authors provide a component-level breakdown of the CounterFact zero-to-positive transitions and extend the ZsRE decoded correctness audit to an additional model–editor pair? This would clarify how much of the apparent selector benefit depends on threshold effects in H or benchmark-specific locality definitions.

9. **Reproducibility.** Will the authors provide the exact split manifests, candidate-layer outcome matrices, reference-set identities, checkpoint revisions, calibration indices, and scripts for reproducing the bootstrap and permutation analyses? These artifacts would make the strongest methodological contribution particularly valuable to the community.

## 6. Scores

| Criterion | Score | Assessment |
|---|---:|---|
| **Overall** | **4 / 5** | Accept at ACL Main |
| **Soundness** | **4 / 5** | Strong empirical methodology with identifiable limitations in mechanistic specificity and confirmatory inference |
| **Excitement** | **4 / 5** | A valuable diagnostic contribution with implications for knowledge editing evaluation and layer selection |
| **Presentation** | **3.5 / 5** | Clear and professional writing, with excessive density and compressed technical presentation |
| **Confidence** | **4 / 5** | High confidence in the assessment of the reported methodology, numerical evidence, and causal interpretations |

## 7. Overall Justification

**Recommendation: Accept at ACL Main.**

This paper makes a substantial empirical contribution to knowledge editing research. The frequency-preserving shuffle supplies a clean diagnostic for an important confound in dynamic localization evaluation. The cross-editor transfer results establish a practically consequential phenomenon, and the native ridge interventions provide persuasive causal evidence that changing regularization can recover much of the observed performance loss under a clearly specified frozen-layer protocol. The ZsRE audit further demonstrates why favorable composite editing scores require careful interpretation.

My strongest reservation concerns the specificity of the mechanistic claim. The existing interventions demonstrate that regularization strength matters, but they do not completely establish that energy-dependent attenuation is the distinctive explanation for behavioral recovery. The missing matched-amplitude control, incomplete projection-by-regularization factorial, and absence of independent all-layer recalibration at λ=1 leave meaningful questions open. The retrospective evolution of the experimental suite also limits the strength of fully confirmatory interpretations.

These concerns do not overturn the main empirical findings. The authors have already performed substantial controls, reported important negative results, distinguished several easily confused estimands, and acknowledged most of the relevant limitations. I consider the paper's diagnostic and methodological contributions sufficiently original, rigorous, and useful for ACL Main. A stronger mechanistic identification experiment and a more streamlined presentation would move the paper toward a higher recommendation.

**Review verification:** I read the complete eight-page main paper, the Limitations and Ethical Considerations sections, the References, and Appendices A–D through page 17. I visually inspected all rendered pages, including Figures 1–5 and Tables 1–13, and cross-checked the principal reported numerical results. This assessment is based exclusively on the specified anonymous manuscript PDF. No other repository material was inspected.
