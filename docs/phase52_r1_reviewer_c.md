# Phase 52 Round 1 — Blind ACL Main Review (Reviewer C: General NLP Researcher)

# ACL Main Conference Peer Review — Reviewer C

**Paper:** *Where to Edit Depends on How You Edit: Diagnosing Layer Reuse in Rank-One Knowledge Editing*

## 1. Paper Summary

This paper investigates whether knowledge-editing systems benefit from selecting a different Transformer layer for each editing request and whether layers calibrated for one editor remain effective for another. Using ROME and single-layer, single-request AlphaEdit across three 7–8B language models, the authors introduce a frequency-preserving shuffle that separates the benefit of request-specific layer assignment from the benefit of favoring generally effective layers. They find little consistent evidence of positive request matching among three existing dynamic localizers. They subsequently identify substantial losses when transferring ROME-selected layers to AlphaEdit, trace much of this behavior to ridge regularization at early layers through controlled interventions, and investigate an unlabeled layer-selection probe, OpRank. The paper concludes with an informative analysis of how benchmark locality metrics can reward preserving incorrect outputs.

## 2. Strengths

- **A compelling and broadly understandable research question.** The distinction between choosing a generally effective layer and choosing a layer specifically suited to an individual request is important. It has implications beyond knowledge editing for evaluating adaptive routing and instance-dependent selection methods throughout NLP.

- **A particularly clean evaluation diagnostic.** The frequency-preserving shuffle in Section 4 is simple, mathematically transparent, and directly addresses a confound in comparisons between dynamic selectors and fixed presets. Equation 5 makes the estimand clear. The accompanying outcome-informed assignment analysis is valuable because it establishes that substantial potential improvement remains even when the layer frequencies are fixed.

- **Strong empirical coverage for a diagnostic study.** The full-layer scan involves 19,600 edits, and the authors subsequently evaluate new subjects on two benchmarks. Completing the counterfactual evaluations needed for the original localizers considerably strengthens the central negative finding. The distinction between 200 unique subjects and 587 eligible model–request evaluations is also handled carefully.

- **The mechanistic investigation goes considerably beyond correlational analysis.** The controlled crossing of fitting methods and input operators, projection removal, regularization interventions, and native-editor evaluations on transferred layers form a convincing sequence of experiments. The 64-subject held-out intervention is particularly useful. Reducing the transfer gap from 0.129 to 0.009 under the same regularization setting provides meaningful evidence that this is a practically consequential effect.

- **The paper reports inconvenient results openly.** Qwen3 exhibits very different transfer behavior, reverse transfer is comparatively inexpensive, simpler selectors sometimes outperform OpRank voting, and the initial research emphasis changed during development. The authors also disclose incomplete counterfactual support for one additional analysis. This transparency substantially increases my confidence in the empirical account.

- **The ZsRE audit offers a valuable lesson for the wider ACL community.** On the audited model–editor pair, moving from L1 to L23 raises the composite score by 0.255 while decoded factual accuracy changes by only −0.5 percentage points. The distinction between behavioral preservation and factual correctness deserves more attention in evaluations of language-model modification.

- **The statistical treatment is generally thoughtful.** Shared-request resampling, paired comparisons, re-selection intervals, multiple-testing correction, alternative objectives, and explicit discussion of conditional uncertainty are welcome. Tables 5–13 contain unusually extensive supporting evidence.

## 3. Weaknesses & Concerns

### Major concerns

- **The central mechanistic conclusion needs a slightly narrower interpretation.** The regularization experiments clearly establish that changing λ substantially improves AlphaEdit at the investigated transfer layers. The evidence identifying low projected key energy as the specific explanatory mechanism is less complete. Equation 7 provides a persuasive mathematical motivation, but lowering λ also amplifies the update more generally. Table 7 reports inconsistent signs for within-layer correlations between predicted amplification and recovery. A matched uniform-amplification control would help determine how much explanatory value comes from energy-dependent scaling. The authors acknowledge this limitation, although the abstract and conclusion convey a stronger degree of mechanistic resolution than I believe the experiments establish.

- **The meaning of transfer-gap reduction depends on which layers are held fixed.** The 74.4% reduction is an important result for the previously selected layers. However, once λ changes, AlphaEdit's optimal layer may also change. The exploratory two-candidate re-selection in Table 7c is informative, but it cannot establish the transfer loss relative to unrestricted calibration at λ=1. This distinction matters for the practical recommendation about layer reuse. I would foreground the frozen-layer interpretation whenever the headline percentage is reported.

- **The practical significance of OpRank is less established than that of the diagnostic findings.** On CounterFact, the ten-set average of OpRank-Static is 0.668, compared with 0.675 for Simplified and 0.677 for Max-Mean. On ZsRE, OpRank-Static obtains 0.268, below Random at 0.295 and Share AE at 0.337. The CounterFact advantage over Fixed also becomes small and uncertain without Llama-3.1. These findings are useful evidence about coarse depth preferences, but they leave limited evidence for a distinctive advantage of the proposed voting procedure. The paper would be stronger if it consistently presented OpRank as an experimental instrument for testing the response-scale hypothesis.

- **The composite objective makes some practical conclusions highly metric-dependent.** The per-edit harmonic mean assigns zero to an edit whenever any component vanishes. This is consequential when ZsRE has only one paraphrase and two locality prompts. Table 8 reports zero scores for 64.0% of OpRank-Static edits and 73.8% of Fixed edits on ZsRE. Table 12 further shows that the sign of the comparison with Random changes under alternative aggregation. The robustness of the matching result across objectives is reassuring. The relative merits of particular deployment policies warrant more qualified interpretation. I would move a small portion of this evidence into the main text.

- **The empirical scope supports a strong conditional finding, with limited evidence for a general principle across editing systems.** The model suite covers three similarly sized models, and the transfer effect is concentrated in two of them. The study evaluates a particular independent-edit configuration of AlphaEdit, with no cumulative cache. Moreover, WilKE uses ROME trial updates for both editors. These choices are well documented, but they constrain how broadly readers should interpret claims about dynamic localization and cross-editor transfer. An editor-matched trial-update control would strengthen the evaluation of WilKE.

### Minor concerns

- The paper's negative result concerns average matching under the tested protocols. Individual panels exhibit meaningful heterogeneity, including positive AlphaEdit matching on the scan. The abstract largely respects this distinction, but the discussion could make clearer that unsuccessful average matching leaves room for useful conditional strategies.

- The main comparison against supervised calibration would benefit from a complete, consistent low-budget supervised baseline. The 20-request comparison currently covers only four model–editor pairs and appears outside Table 2. This is especially relevant because the large Scan-Best baseline requires much more labeled computation.

- The treatment of selection cost excludes constructing the all-layer editor factors. Appendix C reports substantial memory requirements. A reader considering adoption would benefit from an end-to-end cost estimate or an approximate amortization analysis.

- LGA's exceptionally poor results in several settings, including 0.000 for Qwen3/AlphaEdit in Table 1, deserve a short explanation. Appendix B indicates substantial sensitivity to filtering. This raises a question about whether the reported configuration adequately represents the method's potential.

- The statistical provenance is admirably explicit, but the distinction between exploratory and confirmatory evidence becomes difficult to track. A compact statement identifying which decisions preceded examination of the held-out outcomes would make the evidential hierarchy easier to understand.

## 4. Writing, Narrative & Presentation Quality

### Narrative and accessibility

The title is excellent. It is memorable, accurately identifies the central issue, and makes the paper approachable to readers outside knowledge editing. The opening Ferrari example is similarly effective. The distinction between reuse across requests and reuse across editors gives the introduction a clear organizing principle.

The progression from Sections 4 to 5 is particularly successful. Once the authors establish that existing selectors derive much of their observed behavior from depth preferences, the question of whether those preferences transfer across editors follows naturally. The intervention study then gives the paper a satisfying explanatory contribution.

Section 6 is less tightly integrated. It introduces a scoring procedure, offline voting, several alternative policies, reference-set stability, a benchmark audit, scale ablations, and computational guidance within relatively little space. Each topic has merit, but their accumulation weakens the narrative focus. The paper effectively contains three substantial studies. I would preserve the diagnostic decomposition and transfer interventions as the central story and organize Section 6 more explicitly around what the response-scale probe reveals about those findings.

### English fluency and sentence rhythm

The English is grammatically sound and generally professional. The main readability problem is information density. Numerous sentences compress an experimental design, multiple estimates, uncertainty intervals, model-specific exceptions, and appendix references into a single unit. This produces a somewhat report-like rhythm that makes the manuscript harder to absorb on a first reading.

The abstract is a prominent example. It introduces two editors, three models, several evaluation populations, two recovery percentages with different denominators, and an additional probe before readers have learned how the editing score is defined. The introduction and conclusion repeat many of these quantities almost verbatim. I would retain the most important absolute transfer loss and one intervention result, then use the remaining space to communicate the intuition.

Section 5.3 is the most demanding passage. Expressions such as “native AlphaEdit same-λ closure on LORO folds,” “fixed-fold CI,” and “held-out same-λ closure” are understandable after careful reading, but they require considerable mental bookkeeping. A plain-language explanation that the authors keep both selected layers fixed and change the regularization of both edits would make the experiment substantially easier to follow.

The authors have clearly worked to prevent overstatement. At times, the resulting accumulation of qualifications interrupts the explanatory flow. Separating the main result, its interpretation, and its limitation into successive sentences would improve readability without sacrificing precision.

### Figures, tables, captions, and notation

- **Figure 1 is very effective.** The line styles, confidence shading, and highlighted early layers make the architectural differences immediately visible. The Qwen3 panel is especially helpful in preventing an overly uniform interpretation of the phenomenon.

- **Figure 2 is the strongest pedagogical figure.** The miniature reassignment example explains the central diagnostic quickly, and the adjacent confidence intervals communicate both the aggregate result and editor-level heterogeneity. I appreciate the explicit warning that the shaded band is only a visual reference.

- **Figure 3 communicates important evidence but requires too much decoding.** The abbreviations R-op, P-op, AP, T(10), Own(1), DS, LL, and QW occur within a small area. The caption could explicitly define each fitting and operator combination and explain what the horizontal lines and diamonds represent in ordinary language. The distinction between condition-mean and paired intervals is appropriately noted.

- **Figure 4 is visually polished and useful.** Returning to the Ferrari example gives continuity to the paper. The flow from model keys through selection to the actual edit is clear. The smaller annotations and formulas are challenging at normal two-column reading size.

- **Tables 1 and 2 are useful and reasonably readable.** Table 2 does an especially good job of describing the information budget of each selector. Table 3 would benefit from spelling out the meaning of Main, Add., and Wins directly in the caption. Table 4 should define the direction and scale variants more explicitly so that the reader can understand the comparison without consulting Appendix A.

- **The appendix is comprehensive but visually dense.** Table 7 combines four substantial experiments with many compact column labels and an exceptionally long caption. Tables 10–12 also place considerable interpretive content in their captions. Splitting Table 7 and introducing the remaining tables with short explanatory paragraphs would improve usability. The small design summary on page 2 and protocol summary on page 12 are also difficult to read at ordinary zoom.

- **Notation is largely consistent within sections.** Across sections, the accumulation of symbols becomes burdensome. In particular, the transfer score Tλ and the probe score Tℓ(x), along with the several uses of H, M, U, and Q, require readers to keep track of changing contexts. A short notation guide or more descriptive subscripts would help. The distinction between the bare-prompt response and averaged-key response also deserves emphasis because it is central to the proposed explanation.

Overall, the manuscript is carefully prepared and visually coherent. Its accessibility would improve substantially through prioritization and simplification of the prose. I did not observe serious rendering or layout defects.

## 5. Questions for Authors

1. How much of the recovery from lowering λ could be reproduced by multiplying the λ=10 updates by a common scalar chosen on calibration data? Would the energy-dependent explanation predict a measurable advantage over this control?

2. How do the authors expect unrestricted all-layer recalibration at λ=1 to affect the estimated transfer gap? Could a smaller independent full-layer experiment establish whether the frozen-layer result persists after re-selection?

3. What explains the especially large residual transfer gap in the three Llama-3.1 L0 folds after lowering λ? Does this indicate an additional mechanism associated with the first layer?

4. Would using AlphaEdit-specific trial updates change WilKE's matching results on AlphaEdit? More generally, which localizer configurations were validated independently of the final evaluation outcomes?

5. Given the strong performance of Max-Mean and Simplified, what is the principal reason to retain plurality voting as the focal offline policy? Is its intended contribution interpretability, stability, computational efficiency, or editing quality?

6. Can the decoded factual-accuracy audit be extended to another model–editor pair, particularly one where Share AE substantially outperforms editor-specific voting on ZsRE? This would help establish how broadly the metric explanation applies.

## 6. Scores

| Criterion | Score |
|---|---:|
| **Overall** | **4 / 5** |
| **Soundness** | **4 / 5** |
| **Excitement** | **4 / 5** |
| **Presentation** | **3.5 / 5** |
| **Confidence** | **4 / 5** |

## 7. Overall Justification

**Recommendation — Accept at ACL Main.**

The paper makes a substantial empirical contribution through a clean diagnostic for adaptive layer selection, a well-supported demonstration of cross-editor transfer failures, and unusually informative interventions into their causes. The frequency-preserving evaluation principle and the distinction between factual correctness and behavioral preservation are both relevant to a broad ACL audience. I find these contributions sufficient for Main Conference publication even though the proposed selector has mixed practical advantages.

My principal reservations concern the precise scope of the mechanistic explanation, the distinction between frozen-layer recovery and recalibrated optimality, and the manuscript's considerable reading burden. The authors already acknowledge many of these issues and supply extensive supporting analyses. I would favor acceptance with revisions that sharpen the central narrative, simplify the presentation of the intervention results, and calibrate the practical claims about OpRank.

**Review verification.** I read the complete eight-page main text, Limitations, Ethical Considerations, References, and Appendices A–D. I also inspected the rendered layout of all 17 pages, including Figures 1–5 and Tables 1–13. The review is based exclusively on the designated anonymous PDF.
