# Phase 48 Round 6 Blind ACL Review C (Senior Area Chair & Presentation)

## 1. Paper Summary

This paper investigates whether knowledge-editing layers can be reused across requests and across editing procedures, using 19,600 layer-wise edits on three 7–8B language models. A frequency-preserving shuffle reveals that three existing dynamic localizers obtain little average benefit from matching layers to individual requests, while transferring ROME-selected layers to single-layer AlphaEdit can substantially degrade editing quality. The authors introduce OpRank, a target-free layer-scoring method derived from rank-one update responses, and an offline voting variant, OpRank-Static, that improves held-out CounterFact performance from 0.640 to 0.676. Extensive controls reveal that simpler layer-scale approximations recover much of this benefit and that stable voting can select poor layers on ZsRE, establishing important boundaries on the method's applicability.

## 2. Strengths

1. **The research questions are clear, consequential, and well connected.** The title is memorable, and the introduction establishes a useful distinction between locating factual recall and identifying a layer amenable to a particular weight update (lines 26–43). The two reuse questions provide a coherent organizing principle that survives through the conclusion (lines 543–565). The Ferrari example makes the intended editing behavior immediately accessible.

2. **The frequency-preserving shuffle is the strongest scientific contribution.** Section 4.2, Equation (5), and Figure 2 provide a simple and interpretable way to distinguish generally favorable layer choices from genuine request-specific matching. The observation that the three selectors score 0.475 against a shuffled expectation of 0.472 is compelling precisely because the control preserves their marginal layer distributions. The additional within-relation analysis in Table 5 improves the credibility of this diagnostic. I would expect this evaluation technique to be useful beyond the proposed method.

3. **The empirical study motivates an interesting methodological question.** Table 1 and lines 208–221 establish that presets remain surprisingly competitive while the dynamic oracle retains considerable headroom (0.784 versus 0.620 for the static oracle). This creates a persuasive distinction between the theoretical opportunity for dynamic selection and the realized benefit of existing selectors. The transition at lines 253–260 is particularly effective.

4. **The cross-editor failure is concrete and practically meaningful.** Figure 1 makes the early-layer discrepancy immediately visible. The Llama-3.1 transfer result, 0.558 to 0.219, provides a memorable example of the cost of reusing an apparently effective layer. The restricted-candidate analysis and the qualifications at lines 268–287 appropriately distinguish directional transfer risk from a universal advantage for separately selected layers.

5. **The method is unusually transparent.** Equations (6)–(10) and lines 301–372 offer a comprehensible progression from the rank-one update to context transfer, spillover, and rank aggregation. The discussion of scale ambiguity at lines 310–318 is scientifically important. The explanation of why prefixes are needed to change a causal model's subject representation (lines 342–348) is an especially good piece of technical exposition.

6. **The evaluation contains genuinely informative negative results.** The authors disclose the ZsRE reversal, the effectiveness of simplified controls, the sensitivity to layer depth, and the historical GPT-J results. Tables 13–19 provide substantial evidence against an overly strong interpretation of the proposed mechanism. The Llama-3.1/ROME example at lines 455–472, where additional voters consistently select an inferior layer, is particularly valuable.

7. **The visual presentation is generally professional.** Figure 1 uses consistent axes and redundant color and line-style encodings. Figure 2 combines an intuitive schematic with quantitative results and uncertainty. Figure 3 supplies a worked example with actual votes and selected layers. Tables 1 and 2 have clear horizontal structure, sensible grouping, and useful emphasis. The paper is substantially easier to navigate than many empirical submissions of comparable experimental breadth.

## 3. Major Weaknesses

1. **The paper has a stronger contribution as a diagnostic study than its method-centered presentation fully conveys.** The introduction builds toward selecting layers from the editor's update rule (lines 64–81), and Section 5 invests considerable explanatory space in the editor-specific response. Yet Table 3a shows that the simplified policy achieves 0.675 versus 0.668 on CounterFact and 0.264 versus 0.268 on ZsRE across the additional sets. The layer-mean correlation falls from 0.788 to 0.182 after quadratic depth adjustment (lines 519–528), and the residual evidence for spillover specificity is particularly weak. These are interesting discoveries about what layer selection actually needs. They also leave the reader uncertain about the distinctive value of computing the full editor-derived vector. The paper acknowledges these results, but the narrative still treats them primarily as late-stage controls. I would elevate the investigation of how little information is sufficient for layer selection into a first-class contribution. This is the main issue limiting my excitement about the proposed algorithm.

2. **The pooled matching result obscures an important editor-dependent pattern.** Figure 2b and lines 238–246 show matching effects of −0.013 for ROME and +0.018 for AlphaEdit. Table 5 reports editor-specific confidence intervals excluding zero in opposite directions. Appendix C, lines 1093–1105, further reports a difference of +0.031 with a 95% interval of [+0.015, +0.046], alongside sensitivity to FiDAL and the request split. The abstract and conclusion carefully say 'on average,' so the headline is technically defensible. Nevertheless, the pooled +0.003 partly reflects cancellation, which is directly relevant to the title's claim that editor choice matters. The paper should explain the heterogeneity and its fragility in the main narrative. Otherwise readers may leave with an excessively broad conclusion about dynamic localization.

3. **The practical recommendation remains underspecified because the strongest competing reuse policy is absent from the primary results table.** Table 2 visually emphasizes OpRank-Static, but the ten-set ZsRE score of 0.337 from sharing AlphaEdit's selected layer exceeds editor-specific OpRank-Static (0.268), Dynamic OpRank (0.294), and Random (0.295). This result is disclosed at lines 444–454 and in Table 19b, yet it materially changes the comparison a practitioner would make. Conversely, editor-specific selection clearly wins on CounterFact. The resulting question is how to choose among these policies before observing outcomes. Lines 537–541 recommend a small labeled check, but no calibration size, decision rule, or evaluation of that recommendation is supplied. This limits the practical reach of the method, especially given the emphasis on unlabeled selection.

4. **The evaluation narrative becomes an accumulation of robustness results rather than a hierarchy of scientific conclusions.** Sections 6.2–6.3, particularly lines 410–479 and 495–528, compress many comparisons, alternative objectives, confidence intervals, exclusions, and abbreviated controls into a small space. The reader must repeatedly reconstruct which comparison, population, and reference-set regime each number describes. Meanwhile, the central cross-editor comparison is in Appendix Table 19, the principal editor-specific matching intervals are in Appendix Table 5, and the interpretation of the simplified method depends on Appendix Table 16. The paper has performed much of the analysis needed to answer its questions, but the organization makes the reader work too hard to discover the answers. This affects accessibility to ACL readers outside the immediate knowledge-editing literature.

5. **The evidence supports a narrower scope than the most memorable framing suggests.** The scan covers 100 CounterFact requests from ten relations, and the three-model suite was finalized after examining a broader evaluation (lines 391–396, 567–575, 959–977). The authors deserve credit for documenting this. However, model-specific effects are material. Appendix D reports that excluding Llama-3.1 reduces the main ZsRE advantage over Fixed to −0.0004 (lines 1142–1146), while Table 11 shows that both DeepSeek pairs trail Fixed on that split. The additional reference sets measure prompt-selection sensitivity on the same test requests, rather than independent replication across test distributions. Together these facts substantially qualify the generality of the broad framing. I would welcome a short main-body discussion distinguishing the robust CounterFact finding, the model-dependent transfer finding, and the distribution-dependent policy recommendation.

## 4. Minor Weaknesses & Writing/Visual Polish

1. **Abstract, lines 14–20.** 'Six-pair held-out CounterFact composite score H' is difficult to parse before the model–editor pairing and harmonic metric have been introduced. State that the result is averaged across six model–editor combinations and briefly identify what the composite measures. The reference to 'normalized bare-key and coarse layer-scale variants' also arrives before most readers have a conceptual understanding of these objects.

2. **Introduction, lines 82–95.** The final paragraph introduces reference-set sensitivity and simplified controls in rapid succession. A more memorable ending would explicitly enumerate the three takeaways about request matching, cross-editor transfer, and proxy reliability. The existing prose is accurate but reads somewhat like a compressed results report.

3. **Related work, lines 114–133.** The distinction from Hase et al. and Yan et al. is useful. I would expand the Hase comparison by one sentence explaining the different empirical quantity estimated by the frequency-preserving shuffle. This would strengthen the novelty argument for the paper's most reusable contribution.

4. **Figure 1, page 2.** This is a strong opening figure. The warm highlight for layers 0–3 is faint and resembles the AlphaEdit uncertainty shading, particularly at normal page scale. The early/middle/late labels add a second segmentation that competes with the specific early-layer failure. I would give layers 0–3 a clearer visual boundary and consider placing each model's cross-editor rank correlation directly in its panel. The existing 'Similar layer rankings' annotation could then become quantitative and symmetric across panels.

5. **Figure 2, page 4.** Panel (a) communicates the shuffle efficiently. In panel (b), the small bars and confidence intervals overlap near zero, and the numerical labels compete with the whiskers. A paired dot-and-whisker plot with slightly more vertical separation would improve readability. The caption should also specify that each editor result averages over three models and three selectors.

6. **Table 1, page 4.** The table is compact and legible, and the oracle separation is effective. The 'Selection Methods' heading groups methods with substantially different information requirements. Distinguishing the preset, dynamic, and labeled-static methods in the header would help readers connect this table to Table 2. The unusually low LGA and FiDAL results also merit a short explanation in the main body, given the alternative configurations reported at lines 943–950.

7. **Lines 240 and 251, Tables 5 and 17.** The primary pooled matching interval is reported as [−0.007, +0.013] in the main text and [−0.008, +0.013] in both appendix tables. Reconcile the discrepancy. Also, 'below 0.006' is awkward when Table 17 displays +0.006 for Gen and H3. 'Approximately 0.006 or less in magnitude' would avoid ambiguity from rounding.

8. **Lines 288–297.** Calling the two proxy properties 'requirements' is stronger than the evidence warrants. The observed failures motivate desirable properties, but the later analysis shows that the corresponding proxies do not consistently predict them. 'Design objectives' would be more precise.

9. **Figure 3, page 6.** The worked example, distinct static/dynamic paths, and separation of target fitting are excellent. The figure is also visually busy, with numerous boxes, five numbered steps, four colors, two plots, equations, and a bottom legend. The smaller labels in panels (a) and (b) are close to the readability limit. Simplifying the matrix illustration or redundant subheadings could create room for larger text. Label the dynamic bars as the top three candidates.

10. **Lines 376–380.** The placement of the tie-breaking sensitivity claim suggests that it was measured on the held-out splits. Appendix A, lines 875–883, describes the alternative tie-breaking analysis on the 100-request scan. Explicitly identify the population for the reported sensitivity.

11. **Table 2, page 7.** The grouping and selection-input column are informative. However, ROS is never adequately explained in the main body despite scoring 0.666 on CounterFact, close to the proposed static method. Its description appears inside the statistical protocol at lines 1051–1056. Give it a short definition near Table 2 and explain why its ten-set sensitivity is unavailable. Clarify in the column headings that '10 New Sets' refers to reference prompts while the evaluation requests remain fixed.

12. **Lines 430–433 and 473–476.** AM4, NZ, and H3 appear as shorthand without an explicit nearby mapping to their definitions. Although lines 247–250 describe the alternative objectives, they do not introduce these abbreviations. Define them there or write out the names in Section 6.

13. **Lines 450–451.** 'ShR again collapses AlphaEdit (0.160)' appears to attribute the combined policy score to AlphaEdit. Table 19b reports a combined score of 0.160 and an AlphaEdit-specific score of 0.086. Use the appropriate value or identify the aggregation explicitly.

14. **The unnumbered table at line 468.** This is among the most informative pieces of evidence in the paper, yet it has some of the smallest type in the main body. The 'L23 (Main)' row reports 20/200 votes from the additional sets, while the actual main-set count is 5/20 in Table 16b. Label the vote population explicitly. I would enlarge this comparison and give it a proper caption.

15. **Table 3, page 8.** This is the weakest main-body visual. It combines two different aggregation populations, abbreviated direction/scale labels, a five-way candidate mask, and paired differences in a single column. 'C0' and '5-Way Mask' require appendix consultation, while the caption discusses nine cells despite displaying three dataset columns for one candidate configuration. Replace the technical panel titles with explanatory ones, enlarge the table or remove redundant rows, and define the candidate restriction in plain language. 'Unit bare keys' should also be clarified as unit-response normalization because k/‖k‖² generally does not have unit Euclidean norm.

16. **Lines 495–528.** The sequence of 'Full−Key-AE,' 'Key-AE−MeanSc,' 'Key-AE minus Key-R,' and 'LOMO-Depth' reads like experimental bookkeeping. Lead with the substantive observation that coarse layer-dependent response magnitude recovers most of the benefit, then use one representative contrast to support it. Move remaining technical comparisons to the appendix.

17. **Conclusion, lines 543–565.** The conclusion faithfully summarizes the results, but its final sentence is generic. The paper has earned a sharper closing recommendation that future localization evaluations should report frequency-preserving shuffle controls, cross-editor transfer, and reference-set sensitivity alongside absolute editing quality.

## 5. Questions for Authors

1. How should readers interpret the opposite editor-specific matching effects in Figure 2b? Do you consider the AlphaEdit effect evidence of useful matching, given its sensitivity to FiDAL, the earliest layers, and the initial versus expanded request cohorts?

2. What practical evidence favors retaining full OpRank over the simplified unit-response/mean-scale policy? Could you report their relative factor-construction requirements, runtime, and memory costs alongside Table 3?

3. How would an editor choose between editor-specific OpRank-Static and reusing AlphaEdit's selected layer on an unfamiliar dataset? Could a small held-out calibration experiment quantify how many labeled requests are necessary for that choice to become reliable?

4. Could you evaluate the best per-editor static layer identified on the 100-request scan directly on CF-Conf, clearly labeling its greater supervision and computational cost? Table 6's cross-half experiment is helpful, but a held-out comparison would clarify the value of the unlabeled procedure against an empirically calibrated static alternative.

5. Why is ROS excluded from the ten-reference-set evaluation? Its main CounterFact performance is competitive enough that its sensitivity could change the interpretation of the static-versus-dynamic comparison.

6. Can you clarify the extent to which the ZsRE failure generalizes to alternative locality definitions? Table 18 shows that the comparison against Random changes sign under AM4 and H3. Is the practical recommendation specifically about exact prefix preservation, or do you expect the same behavior under other measures of factual retention?

## 6. Scores

- **Soundness: 4.0 / 5**
- **Excitement: 3.5 / 5**
- **Presentation: 3.5 / 5**
- **Overall Assessment: 3.5 / 5 — Weak Accept**
- **Reviewer Confidence: 4.5 / 5**

**Recommendation for ACL Main Conference — Weak Accept.** I lean toward acceptance because the paper supplies a useful diagnostic for dynamic localization, a convincing example of directional cross-editor transfer failure, and an unusually thorough investigation of the limitations of its own proposed method. The negative results increase its scientific value. My reservations concern the hierarchy of contributions, the limited evidence for preferring the full method over simpler controls, and the difficulty of extracting a reliable deployment recommendation from the distribution-dependent results. The experimental work is generally strong enough for the main conference. A clearer diagnostic framing and more selective presentation of the evidence would move this closer to an unqualified Accept.

## 7. Most Impactful Revisions

1. **Reframe the paper around the diagnostic contribution.** Make the shuffle decomposition, editor-dependent transfer risk, and the limits of response-based proxies the three central findings. Present OpRank as a principled method for investigating and exploiting these findings. Bring the opposing editor-specific matching effects and the simplified-method result into the main explanatory narrative earlier.

2. **Rebuild the primary comparison around the actual policy choices.** Add shared-AlphaEdit and shared-ROME policies to Table 2, distinguish the original reference set from the ten-set estimate, and highlight the strongest policy for each dataset. Include a small labeled-calibration experiment if feasible. Explicitly separate robust CounterFact improvements from the more conditional ZsRE evidence.

3. **Reduce numerical density and improve the main-body evidence hierarchy.** Rewrite Sections 6.2–6.3 around one substantive conclusion per paragraph. Promote the most informative editor-specific and failure-case results from Tables 5, 16, and 19. Move secondary robustness contrasts into the appendix, enlarge the line-468 comparison, simplify Table 3, and correct the small reporting inconsistencies. These revisions would substantially improve readability without requiring a broader experimental campaign.
