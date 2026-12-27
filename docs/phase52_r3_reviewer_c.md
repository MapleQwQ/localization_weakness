# ACL Main Conference Peer Review — Reviewer C

**Manuscript:** *Where to Edit Depends on How You Edit: Diagnosing Layer Reuse in Rank-One Knowledge Editing*

## 1. Paper Summary

The paper investigates whether knowledge-editing systems benefit from selecting a different Transformer layer for each request and whether a layer selected for one editing algorithm remains effective for another. Using ROME and a single-layer, single-request configuration of AlphaEdit across three 7–8B language models, the authors introduce a frequency-preserving shuffle that separates request-specific matching from general layer preference. Three existing dynamic localizers exhibit little consistent average matching benefit despite substantial oracle headroom. The authors also demonstrate that transferring ROME-selected layers to AlphaEdit can substantially degrade editing quality and identify fixed ridge regularization as an important contributor through controlled interventions. Finally, they introduce OpRank, an unlabeled diagnostic probe that supports effective offline layer selection on CounterFact while exposing a discrepancy between behavioral preservation and factual correctness on ZsRE.

## 2. Strengths

- **The paper asks a genuinely useful question.** Existing localization evaluations can reward a method simply for selecting generally effective depths. Establishing whether the additional computation of per-request localization actually buys meaningful adaptation is relevant to both researchers and practitioners. The distinction between reuse across requests and reuse across editors gives the paper a coherent scientific foundation.

- **The frequency-preserving shuffle is an excellent diagnostic.** Equation (5) is simple, interpretable, and directly addresses the question being asked. Preserving empirical layer frequencies makes the comparison considerably more informative than comparing a dynamic selector against an arbitrary preset. This evaluation principle could generalize to other NLP systems that make instance-dependent routing or component-selection decisions.

- **The empirical investigation is unusually thorough.** The full-layer scan, held-out subjects, relation-level calibration, complete counterfactual evaluations for the original localizers, alternative objectives, and reference-set sensitivity analyses collectively make the central findings persuasive. The distinction between 200 unique held-out subjects and 587 eligible model–request evaluations is particularly welcome.

- **The intervention experiments substantially strengthen the contribution.** Figure 1 establishes an interesting descriptive phenomenon, and Section 5 investigates its cause through actual weight updates. The comparison between removing projection and changing regularization is especially informative. The reduction of the transfer gap from 0.129 to 0.009 on 64 held-out subjects provides meaningful validation beyond the original scan.

- **The authors report inconvenient results openly.** The examination of editor-specific matching effects, the weak evidence for directional asymmetry, the competitive performance of simpler OpRank variants, and the disclosure of the original experimental focus all increase my confidence in the paper. The manuscript also appropriately distinguishes statistical nonsignificance from demonstrated equivalence.

- **The ZsRE audit has relevance beyond model editing.** The finding that a large improvement in the composite score can coexist with nearly unchanged decoded factual accuracy illustrates a broader problem in evaluating model behavior. Table 8b is particularly valuable because it distinguishes preservation of correct answers, preservation of errors, and changes in correctness.

- **The paper provides actionable guidance.** The recommendation to establish a fixed-layer baseline, consider offline selection when editor factors are available, and validate again when the editor or evaluation distribution changes follows reasonably from the evidence.

## 3. Weaknesses & Concerns

### Major concerns

- **The mechanistic explanation is convincing at the intervention level but less complete at the explanatory level.** Equation (7) establishes why a fixed ridge term can attenuate updates when projected key energy is small. Lowering λ clearly improves performance in the affected configurations. However, Table 7 reports inconsistent signs for the within-layer correlations between the predicted amplification factor and per-request recovery. Moreover, the intervention changes update magnitude directly. A comparison against a uniform amplification control matched for average update magnitude would help establish how much explanatory power comes specifically from key-energy-dependent shrinkage. The authors acknowledge this limitation, which appropriately moderates my concern.

- **The meaning of transfer-gap closure deserves greater precision.** The strongest intervention results hold the originally calibrated layers fixed while changing λ. This is a reasonable experiment for diagnosing an existing failure. It leaves open whether independently recalibrating AlphaEdit across all layers at λ=1 would produce a new optimum and reopen the transfer gap. The two-candidate experiment in Table 7c is reassuring but cannot settle this question. I would describe the result consistently as recovery on previously selected layers. The residual gap of 0.389 in Llama-3.1's frozen L0 folds also deserves more prominence.

- **The central matching result is sensitive to the level of aggregation.** The global means are impressively close to zero, and the held-out evidence supports the authors' carefully qualified conclusion. Nevertheless, Table 6 shows substantial variation across individual configurations. On the scan, AlphaEdit has a positive matching estimate of 0.018 while ROME has a negative estimate of −0.013. More importantly, the three localizers differ substantially in their overall quality and layer preferences. A general reader could easily leave with the impression that request-dependent localization is uniformly ineffective. I would emphasize that the evidence concerns the average realized benefit of these particular implementations. The sizable frequency-constrained oracle headroom makes this qualification scientifically important.

- **Some practical conclusions depend heavily on the composite evaluation objective.** The harmonic score becomes zero whenever any component vanishes. Table 8 shows that around 74% of OpRank-Static's ten-set CounterFact advantage over Fixed comes from net transitions between zero and positive scores. Table 12 further shows that removing locality reduces the advantage from 0.028 to 0.006, with the latter interval spanning zero. These analyses are valuable, but their implications deserve greater visibility in the main paper. The evidence for the shuffle diagnostic is more robust across objectives than the evidence for the practical superiority of offline selection.

- **The scope of the evidence limits the broader interpretation of the title.** The experiments cover two closely specified rank-one procedures, three similarly sized models, and independent English factual edits. The main transfer effect is concentrated in DeepSeek and Llama-3.1, with little corresponding loss on Qwen3. Single-request AlphaEdit with an empty cumulative cache is also a specific operating regime. The paper establishes a compelling example of editor-dependent layer suitability. Generalization to sequential, multi-layer, or substantially different editing procedures remains an open empirical question.

### Minor concerns

- WilKE uses ROME trial updates for both final editors and searches only the first half of the layers. These choices complicate conclusions about its adaptation to AlphaEdit. A comparison against uniform selection restricted to WilKE's candidate set would help interpret its layer-preference advantage.

- The strongest supervised in-domain comparison is available for only four model–editor pairs. Its omission from Table 2 is explained, but a clearly marked four-pair comparison within the main results would help readers understand the practical value of unlabeled selection.

- The ten additional reference sets provide a useful assessment of sensitivity to calibration prompts. They repeatedly evaluate the same test subjects, so they offer limited evidence about transfer to new test populations. The appendix handles this distinction carefully.

- The selection-time results exclude construction of the all-layer factors. Given the reported 26.6–46.9 GiB resident footprint, including an approximate end-to-end preparation cost or amortization estimate would improve the practical comparison.

- The ZsRE correctness audit covers one model–editor pair. Its conclusion should remain explicitly tied to that case and the benchmark implementation used here. Behavioral preservation can itself be a legitimate objective, even for initially incorrect outputs.

## 4. Writing, Narrative & Presentation Quality

### Research story and organization

The paper has a strong opening. The Ferrari example immediately makes the editing task concrete, and the question of whether a previously successful layer can be reused is intuitive even for readers unfamiliar with this literature. The three research questions provide an effective roadmap. Sections 4 and 5 form the strongest narrative sequence, moving naturally from evaluation methodology to an observed failure and then to an intervention.

Section 6 is somewhat less cohesive. It introduces a new scoring procedure, compares offline and dynamic policies, discusses experimental provenance, examines reference-set sensitivity, audits a benchmark metric, and studies several simplified scoring variants. Each analysis is relevant, but together they compete for attention. I would frame OpRank more consistently as an application of the preceding diagnosis and organize its results around two questions. How much useful information is available before fitting an edit, and when does that information become misleading?

The conclusion would benefit from returning to the practitioner's original decision. A succinct statement about when one should reuse a layer, recalibrate it, or distrust the evaluation objective would be more memorable than another enumeration of recovery percentages.

### English fluency and readability

The English is grammatically strong and generally professional. I encountered few sentences with genuinely unclear syntax. The main readability problem is excessive compression. Many paragraphs combine several estimates, confidence intervals, abbreviations, and experimental qualifications with almost no explanatory pause.

The abstract illustrates this problem particularly well. Readers encounter two transfer losses, multiple sample sizes, two regularization settings, two different recovery percentages with different denominators, a projection ablation, a held-out intervention, and a named probe before receiving an intuitive explanation of the mechanism. The difference between 74.4% and 95.7% is mathematically legitimate, but it is too demanding for an abstract aimed at a broad ACL audience.

Phrases such as *same-λ closure*, *complete counterfactual support*, *native fixed-fold diagnostics*, and *outcome-informed headroom* are individually understandable after careful reading. Their cumulative effect makes parts of the manuscript resemble a compressed experimental report. The prose would sound more natural with occasional short explanatory sentences connecting the numbers to the scientific question.

For example, the mechanism could initially be introduced in plain language as follows.

> At some early layers, AlphaEdit's regularization suppresses the intended update because the relevant activation vectors are small. Reducing regularization allows these layers to support substantially stronger edits.

The detailed definitions and qualifications can then follow. This would make Section 5 considerably more accessible without sacrificing precision.

### Figures, tables, and notation

- **Figure 1 is excellent.** The aligned model panels, contrasting line styles, shaded early layers, and rank correlations communicate the central empirical phenomenon quickly. Qwen3 provides a useful counterexample within the same visualization.

- **Figure 2 is the strongest explanatory figure.** The illustrated permutation makes the statistical idea accessible, and the adjacent estimates show why aggregate averages and editor-specific results should be considered together. Explicitly labeling the shaded band as a visual reference is good statistical communication.

- **Figure 3 contains important evidence but demands too much decoding.** The combinations of R, A, AP, R-op, P-op, T(10), Own(1), and abbreviated model names are difficult to interpret independently of the surrounding text. The caption should explicitly identify which component fits the output vector and which determines the input response. A reader should be able to recover the main intervention comparison from the figure alone.

- **Figure 4 is visually polished and useful.** Returning to the Ferrari example gives the paper continuity. Some labels are small at normal reading size, and the caption's CF-150 designation needs a brief explanation because the main experimental discussion centers on Scan-100 and the held-out splits.

- **Tables 1 and 2 are effective main-text summaries.** Table 2 is particularly helpful because it states the selection budget alongside performance. The distinction between the main reference set and the mean across additional reference sets could be explained more prominently in its caption.

- **The appendix is informative but extremely dense.** Tables 7 and 8 on page 15 contain several important scientific results in small type, with lengthy captions carrying substantial analytical content. Table 7 would benefit from being split into controlled interventions and native transfer experiments. The small study-design table on page 2 and protocol summary on page 12 are also difficult to read at normal page scale.

- **The notation is mostly consistent but introduces substantial cognitive overhead.** The reuse of T for transferred editing performance and later for the OpRank transfer channel is avoidable. The distinction between the response on the bare prompt and the response on the averaged key should also be made explicit immediately after Equation (7), since these quantities have different numerators.

Overall, the manuscript is professionally typeset, and I observed no major clipping or overlapping elements. Its visual hierarchy is strongest in the early figures. The principal presentation issue is the amount of information competing for attention on each page.

## 5. Questions for Authors

1. Would a simple multiplicative rescaling of the λ=10 update, matched to the average update magnitude obtained with λ=1 at each layer, produce comparable recovery? How do the inconsistent within-layer recovery correlations in Table 7 affect your interpretation of the mechanism?

2. If AlphaEdit were independently recalibrated over all layers at λ=1, how large would you expect the transfer gap to be? Is a smaller full-layer experiment feasible for at least Llama-3.1, where the original effect is largest?

3. What distinguishes the Llama-3.1 L0 cases that retain a large transfer gap from the L3 cases where the gap nearly disappears? Do their target-installation, generalization, and locality components suggest different failure mechanisms?

4. How much of WilKE's layer-preference benefit remains when its shuffled score is compared with a uniform draw from its actual candidate range? Would editor-specific trial updates change the matching results for AlphaEdit?

5. Can the authors clarify which experimental decisions were fixed before examining the held-out subject results, particularly the choice of λ=1, the early-layer cutoff, and the emphasis on static reuse?

6. Given the strong performance of Max-Mean and Simplified on CounterFact and ShareAE on ZsRE, which offline policy would the authors recommend as a default for a new model with no labeled calibration examples? What observable evidence would justify choosing the full OpRank voting procedure?

## 6. Scores

| Criterion | Score |
|---|---:|
| **Overall** | **4 / 5** |
| **Soundness** | **4 / 5** |
| **Excitement** | **3.5 / 5** |
| **Presentation** | **3.5 / 5** |
| **Confidence** | **4 / 5** |

**Recommendation: Accept to ACL Main.**

My confidence is relatively high regarding the empirical design, statistical interpretation, and general NLP significance. I am somewhat less confident about implementation-specific choices within the specialized model-editing literature.

## 7. Overall Justification

I support acceptance to ACL Main. The frequency-preserving shuffle is a clear, reusable contribution that improves how researchers can evaluate adaptive localization. The cross-editor interventions provide substantial additional scientific value by demonstrating that an apparent localization failure can originate in the update rule itself. The benchmark audit further broadens the paper's relevance to the ACL community.

The paper's strongest contributions are diagnostic. Its proposed offline selector has a more conditional advantage, and the mechanistic evidence leaves several plausible explanations unresolved. These limitations, together with the unusually dense presentation, keep me from assigning a stronger score. Nevertheless, the central findings are well supported within the stated experimental scope, and the authors demonstrate commendable transparency about negative results and exploratory analyses. A focused revision emphasizing the main scientific insights would make this a particularly useful conference paper.
