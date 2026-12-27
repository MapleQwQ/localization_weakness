# Phase 52 Round 1 — Blind ACL Main Review (Reviewer A: Knowledge Editing Specialist)

## 1. Paper Summary

**Where to Edit Depends on How You Edit: Diagnosing Layer Reuse in Rank-One Knowledge Editing** investigates whether editing layers can be reused across requests and across editing algorithms. Using ROME and single-layer, single-request AlphaEdit on three 7–8B models, the authors introduce a frequency-preserving shuffle that separates request-specific localization gains from preferences for generally effective layers. They find little consistent average matching benefit from three dynamic localizers, but substantial losses when transferring ROME-selected layers to AlphaEdit on two models. Controlled and native editing interventions implicate ridge-induced attenuation at early layers, while an unlabeled response-based probe, OpRank, demonstrates both the potential of offline layer selection and its sensitivity to the benchmark's definition of locality.

## 2. Strengths

- **The paper asks an important and unusually well-defined question about localization.** Comparing an adaptive selector against a preset layer confounds two distinct sources of performance. Equation (5) provides a simple, interpretable way to measure the value of assigning particular requests to particular layers while preserving the selector's marginal layer distribution. This is a useful evaluation protocol that future knowledge-editing papers could readily adopt.

- **The contribution advances the discussion initiated by Hase et al. (2023).** The observation that causal localization may poorly predict editing success is familiar. The paper goes further by directly measuring the utility of observed assignments, quantifying attainable assignment headroom, and investigating how the actual update operator changes the preferred depth. This combination gives the work a distinct scientific contribution.

- **The cross-editor analysis is particularly compelling.** Figure 1 shows markedly different layer profiles for ROME and AlphaEdit on DeepSeek and Llama-3.1, alongside a useful contrasting result on Qwen3. The replication of transfer loss on 200 new CounterFact subjects substantially strengthens the evidence beyond the initial 100-request scan.

- **The mechanistic investigation includes meaningful interventions.** The crossed fitting/operator experiment, projection removal, regularization changes, and native-editor replication provide considerably stronger evidence than correlations between key norms and editing quality alone. I especially appreciate the comparison against AlphaEdit's own layer under the same regularization setting. The distinction between 74.4% same-λ gap reduction and 95.7% recovery relative to the original reference is scientifically important.

- **The evaluation is unusually transparent about uncertainty and negative results.** The authors report shared-request resampling, relation-stratified analyses, multiple-comparison correction, incomplete-support bounds, sensitivity to reference sets, and the provenance of the revised experimental focus. They also preserve inconvenient results, including the competitive performance of simple alternatives to OpRank and the weakness of offline voting on ZsRE.

- **The ZsRE audit is valuable in its own right.** Tables 3 and 8 demonstrate concretely how a large improvement in the composite editing score can coexist with nearly unchanged decoded factual accuracy. This finding has implications for interpreting locality metrics beyond the particular selector studied here.

## 3. Weaknesses & Concerns

### Major concerns

- **The mechanistic evidence establishes a useful intervention more convincingly than a complete explanation of why layers differ.** For fixed keys and fitted output vectors, Equation (7) implies that changing λ from 10 to 1 simply multiplies the AlphaEdit update by $(10+E_ℓ)/(1+E_ℓ)$. The experiments demonstrate that this amplification substantially improves the selected early-layer edits. They leave open whether energy-dependent amplification provides any advantage over a suitably chosen constant multiplier. This distinction matters because Table 7 reports inconsistent within-layer correlations between the predicted amplification and realized recovery, including negative correlations on Llama-3.1. A matched constant-amplification control would considerably strengthen the causal account. The manuscript acknowledges this limitation, which mitigates my concern.

- **Transfer-gap reduction at frozen layers does not fully resolve the layer-selection question.** The principal same-λ experiment holds the original layer choices fixed. When λ changes, AlphaEdit's optimal layer may also change, potentially creating a new gap relative to a freshly calibrated optimum. The two-candidate re-selection in Table 7c provides encouraging evidence, but the candidates are themselves derived from the original scan. A broader re-calibration at λ=1, even on a smaller independent subset, would clarify whether the intervention actually makes the editors' preferred layers converge. The persistent Llama-3.1 L0 failure also deserves more mechanistic discussion.

- **The dynamic-localization conclusion depends on the particular adaptations of the baselines.** WilKE uses ROME trial updates for both editors and searches only the first half of the network. CT uses ten-block restoration windows, while the evaluated intervention changes a single MLP projection. These choices can weaken correspondence between the localization signal and the downstream operator. Given the paper's central finding that operators matter, an AlphaEdit-specific trial-update selector would be an especially informative control. The existing results support a carefully scoped negative finding for the evaluated implementations. General conclusions about the potential of adaptive localization remain premature.

- **OpRank's independent methodological contribution is modest.** On the ten additional CounterFact reference sets, Max-Mean achieves .677 and Simplified .675, compared with .668 for OpRank-Static. On ZsRE, sharing AlphaEdit's voted layer achieves .337, outperforming both static and dynamic OpRank. Furthermore, the CounterFact advantage over Fixed falls to .006 when locality is omitted, and the confidence interval spans zero when Llama-3.1 is removed. The most convincing result is that coarse editor-specific response information can guide selection. The evidence provides little reason to prefer the particular voting procedure. I would position OpRank explicitly as an experimental instrument throughout the paper.

- **The scope of the mechanistic finding remains relatively narrow.** The single-request, zero-cache reduction of AlphaEdit makes the analysis tractable, but removes interactions among multiple keys and accumulated edits. Those interactions are directly relevant to the motivation for null-space-constrained editing. The paper is appropriately explicit about this restriction. Nevertheless, readers should be cautious about transferring the resulting regularization advice to batched or sequential AlphaEdit, MEMIT-style procedures, or multilayer editors.

### Minor concerns

- The uniform-reference comparison includes a structurally ineffective final layer. Appendix C reports zero efficacy and generalization at that layer for both editors. Using the rounded Table 1 values, uniform sampling over the remaining layers would increase the scan reference from approximately .437 to .451, reducing the reported layer-preference advantage from .035 to about .021. This leaves the principal matching result intact, but illustrates why a feasible-layer reference would improve the interpretation of preference gains.

- The harmonic score has substantial mass at zero. Table 8 shows that approximately 74% of the ten-set CounterFact gain comes from zero-to-positive transitions. The alternative-objective analysis in Table 12 is welcome. Reporting the matching decomposition separately for efficacy, generalization, and locality would help identify compensating effects hidden by aggregation.

- The in-sample assignment oracle measures attainable performance using observed outcomes. Its large headroom need not be predictable from pre-edit information. A clearer distinction between combinatorial headroom and learnable request-specific variation would improve Section 4.

- The ZsRE example is persuasive as a behavioral audit, although 373 of 400 initial answers are already incorrect. Reporting that base rate alongside the 96.4% figure is essential for interpretation. The single-model/editor audit supports a case study, and broader claims about locality would benefit from replication.

- The reported selection times omit factor construction, and resident factors require approximately 27–47 GiB. The disclosure is adequate, but end-to-end preprocessing costs and approximate amortization points would make the practical recommendations more actionable.

## 4. Writing, Narrative & Presentation Quality

The English is fluent, technically mature, and generally natural. The opening Ferrari example makes the practical problem accessible, and the three research questions provide a coherent structure. The progression from assignment evaluation to cross-editor transfer and then to response-based selection is intellectually satisfying. The distinctions between observed and shuffled performance, fixed and re-selected layers, and behavioral stability and factual correctness are handled with commendable precision.

The main weakness is **excessive numerical density**. Sections 5.3 and 6.2 frequently combine multiple effect estimates, confidence intervals, alternative denominators, subgroup results, and qualifications within a single paragraph. Page 6 is particularly demanding. The abstract also attempts to communicate too many secondary numerical findings before the reader understands the experimental design. Moving several secondary estimates into tables would give the central ideas more space.

Figures 1 and 2 are effective and visually well organized. Figure 1 makes the cross-model heterogeneity immediately apparent, and Figure 2 explains the shuffle intuitively. Figure 3 conveys several important interventions, although its abbreviated labels require careful decoding. Figure 4 provides a useful worked example of the probe. Table 2 is informative and appropriately includes competitive simple alternatives.

The appendix contains substantial scientific value, but several tables are overly compressed. Table 7 on page 15 is the clearest example, with four experimental panels and a long caption carrying essential mechanistic results. The protocol summary on page 12 is similarly difficult to read at ordinary viewing size. The presentation would benefit from fewer abbreviations, larger appendix tables, and a more prominent summary of the principal intervention results in the main text.

Overall, the manuscript exhibits strong academic judgment and unusually candid reporting. Its main editorial need is prioritization and simplification.

## 5. Questions for Authors

1. Would a constant multiplicative rescaling of AlphaEdit updates, calibrated independently for each model or layer, reproduce the gains from lowering λ? How much additional explanatory power does the predicted energy-dependent multiplier provide?

2. If AlphaEdit were re-calibrated across all candidate layers at λ=1, how large would the transfer gap remain? Does its complete layer-quality profile become more correlated with ROME's?

3. What explains the persistent Llama-3.1 L0 gap of .389 after reducing λ, given the near-complete recovery at L3? Do the fitted output vectors, bare-key alignment, or downstream propagation differ systematically between these layers?

4. How would the matching results change if WilKE used editor-specific trial updates, particularly for AlphaEdit? Could the authors also report matching separately for efficacy, generalization, and locality?

5. How sensitive are the early-layer energy profiles and the recommended λ to the choice of calibration corpus, covariance estimation, and null-space threshold? The current experiments use MMLU-Cal-512 for these statistics.

6. Given the competitive performance of Max-Mean and Simplified, which component of OpRank would the authors recommend retaining for practical offline selection, and under what conditions?

7. Can the decoded ZsRE locality audit be replicated on another model/editor pair to determine whether the divergence between prefix stability and factual accuracy is systematic?

## 6. Scores

| Criterion | Score |
|---|---:|
| **Overall** | **4 / 5** |
| **Soundness** | **4 / 5** |
| **Excitement** | **3.5 / 5** |
| **Presentation** | **3.5 / 5** |
| **Confidence** | **4 / 5** |

**Recommendation — Accept at ACL Main.**

## 7. Overall Justification

This is a strong empirical analysis paper with a clear contribution to the evaluation and understanding of locate-and-edit methods. Its most important advances are the frequency-preserving assignment diagnostic and the intervention-based demonstration that apparent differences in preferred editing layers can arise substantially from the update rule's regularization. Both findings could improve how future knowledge-editing methods are evaluated and compared.

The paper falls short of a stronger acceptance recommendation because the mechanism remains partially identified, the transfer intervention lacks unrestricted re-calibration, and the proposed selector offers limited incremental benefit over simpler controls. These limitations constrain the breadth of the conclusions, but they do not undermine the principal empirical findings. The extensive controls, held-out replication, transparent reporting, and willingness to document negative results make the manuscript a worthwhile contribution to ACL Main.
