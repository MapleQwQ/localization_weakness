# Round 2 Independent Blind ACL Review (phase47-round2-blind-reviewer)

- **Reviewer Session**: `01a2aca8-a7e2-71f0-9a79-643d4046c95d`
- **Model / Effort**: `gpt-6.3-astra` · `high` (`permission_mode: read_only`, PDF-only)
- **Evaluated PDF**: `paper_ACL/snapshots/round2_main.pdf` (18 pages; 8-page main body)

---

1. Paper Summary

The paper investigates whether knowledge-editing layers can be reused across requests and editing algorithms. Through an exhaustive study of 19,600 edits, the authors find that existing dynamic localizers derive little average benefit from request-specific layer assignment, while transferring layers between editors can substantially degrade performance. They introduce OpRank, which ranks layers using the input vector of a rank-one update, and OpRank-Static, which aggregates rankings from 20 unlabeled reference prompts. The proposed approach delivers consistent improvements on held-out CounterFact, exhibits substantial reference-set sensitivity on ZsRE, and provides evidence that editor-specific response normalization is important for layer selection.

2. Strengths

• The research question is important and well motivated. Layer selection is a consequential component of knowledge editing, and the distinction between selecting generally useful layers and matching layers to individual requests is particularly valuable.

• The exhaustive evaluation is a substantial contribution. Evaluating both editors at every layer on the same requests enables controlled comparisons that would be difficult to obtain from conventional end-to-end benchmark results.

• The frequency-preserving permutation diagnostic in Section 4.2 is elegant, interpretable, and potentially reusable beyond knowledge editing. Equation (5) gives a particularly clear account of what remains after request-specific assignment is removed.

• OpRank is conceptually simple and practically attractive. The method exploits information already available from the editor and avoids fitting candidate edits or requiring labeled calibration examples.

• The experimental methodology is unusually careful. Subject-disjoint evaluation, additional reference sets, paired statistical tests, re-selection bootstraps, alternative baseline configurations, and per-editor breakdowns substantially strengthen the evidence.

• The authors report unfavorable results transparently. The ZsRE instability, weaker R-ROME results, competitive presets, and limitations of the mechanistic interpretation are all explicitly discussed. This makes the positive CounterFact results considerably more credible.

3. Weaknesses

• The practical improvement is substantially more convincing on CounterFact than on the other benchmark families. The evidence for a generally reliable static localization method remains mixed.

• The mechanistic contribution is less established than the empirical contribution. The experiments demonstrate that response normalization changes layer selection and downstream quality, but leave open how much of the benefit comes from avoiding a small number of particularly unsuitable layers.

• The headline near-zero request-matching effect aggregates heterogeneous and sometimes opposing effects. It is a valid average, although its implications for individual editors and selectors are more limited.

• The computational evaluation excludes construction of all-layer covariance and projection factors. Consequently, the practical cost of adopting the method from scratch remains uncertain.

4. Major Comments

4.1. Generality and reference-set sensitivity

The strongest result is the held-out CounterFact improvement in Table 2. OpRank-Static achieves 0.676 against 0.640 for Fixed and 0.641 for Dynamic OpRank. The additional reference sets are particularly persuasive because all ten retain the advantage, with scores between 0.651 and 0.682.

The ZsRE evidence is qualitatively different. Across the ten additional sets, OpRank-Static averages 0.268 and loses to both Dynamic OpRank (0.294) and Random (0.295) in every set. Appendix D further shows that Llama-3.1/ROME accounts for approximately 0.042 of the 0.050 decline from the main reference set. R-ROME also underperforms Fixed on ZsRE across all three models (Table 8).

This materially limits the broader practical contribution. The manuscript appropriately acknowledges the instability. I would nevertheless give the ten-set results greater prominence when characterizing expected performance on a new reference sample. The main-set ZsRE result appears unusually favorable relative to the repeated evaluations.

4.2. What does response normalization establish?

Section 6.3 and Table 13b provide strong evidence that the scale assigned to a fixed key direction matters for AlphaEdit. The scale-matched controls are among the most informative experiments in the paper. However, Table 13b also reveals that the largest differences occur when the ROME-scale control repeatedly selects layers 0–2 on DeepSeek and Llama-3.1. Qwen3 exhibits essentially no improvement from changing the scale.

This raises an important alternative interpretation. Much of the benefit may come from detecting and avoiding exceptionally poor early layers. Table 4 already demonstrates that excluding layers 0–3 substantially reduces cross-editor transfer loss. I would like to see the corresponding restricted-candidate comparison for the fixed-direction controls in Table 13b. This would distinguish the contribution of normalization among plausible editing layers from its ability to reject clearly unsuitable ones.

The results also suggest that the full editor-specific direction contributes relatively little in several settings. On the additional reference sets, the bare-key direction with AlphaEdit scale essentially matches Full OpRank-Static on both benchmarks. For ROME, the bare-key control scores 0.710 against 0.714 on CounterFact (Table 3). These findings are scientifically interesting and deserve more emphasis in the interpretation of the method's originality.

4.3. Interpretation of the permutation diagnostic

The decomposition is mathematically sound, and the reported average matching gain of 0.003 is supported by its confidence interval. Nevertheless, Figure 2 and Table 5 show that this average combines a negative effect for ROME (−0.013) with a positive effect for AlphaEdit (+0.018). The mean absolute effect across individual settings is 0.020, which is appreciable relative to several improvements elsewhere in the paper.

The diagnostic establishes that the tested selectors achieve little net benefit from their assignments under the specified evaluation distribution. It leaves considerable room for useful request-specific localization, as the 0.784 versus 0.620 dynamic/static oracle gap in Table 1 illustrates. The authors largely maintain this distinction. I recommend foregrounding the heterogeneous effects alongside the aggregate result, especially in the abstract and conclusion.

4.4. Comparison against inexpensive static calibration

The paper establishes a convincing case against the tested published localizers and uniform presets. Table 6 also provides a useful cross-half calibration experiment, although the confidence interval for the difference between OpRank-Static and supervised calibration includes zero.

A practically relevant remaining comparison is a small candidate shortlist calibrated using a modest number of labeled development edits. Such a baseline could exploit the broad layer profiles visible in Figure 1 without requiring exhaustive evaluation of all layers. This would help establish how much practical value OpRank adds relative to inexpensive model-specific tuning. I consider this a meaningful strengthening experiment, rather than a prerequisite for the validity of the present results.

4.5. Evaluation metric and failure modes

Equation (4) assigns zero whenever any component fails. This is defensible for an editing objective requiring simultaneous success, but it makes the score sensitive to the number and difficulty of paraphrase and locality probes. Table 9 shows that 64% of ZsRE edits receive zero even for the best main-set static method, while KR is nearly saturated across methods.

The component breakdowns are helpful. I would encourage a clearer account of which component most frequently causes zero scores and whether the main ordering survives a less discontinuous aggregation. This matters especially for ZsRE, where preserving an originally incorrect output can count as successful locality. The existing three-metric sensitivity result in Table 9 partially addresses this concern.

5. Minor Comments

• Section 5.1 correctly identifies the scaling ambiguity of rank-one factorizations. The explanation is important and should remain prominent. The term editor response could be explicitly described as a local coefficient whose cross-layer interpretation depends on the chosen normalization.

• Appendix B specifies that the three-model suite was finalized after exploratory evaluations on a broader set. Briefly explaining the model-selection criteria would improve transparency.

• Section 6.4 and Table 11 should ideally report the time required to construct the all-layer factors. Cached factors occupy approximately 10–25 GiB per model and editor, so construction and storage can affect deployment decisions.

• Appendix B indicates that the additional ZsRE reference sets underwent subject-tokenization checks. Please clarify whether the main reference set followed precisely the same sampling protocol.

• Tables 4, 5, and 13 contain valuable evidence but are visually dense. Slightly larger type or splitting the most crowded tables would improve readability.

• The limitation to independent, single-layer rank-one edits is reasonable for this submission. Extensions to sequential, batched, and multilayer editing are worthwhile future research directions.

6. Questions for the Authors

1. If layers 0–3 are excluded, how much of the AlphaEdit response-scale advantage in Table 13b remains?

2. Can a simpler selector using normalized bare keys for ROME and editor-specific scalar responses for AlphaEdit reproduce the full method across the additional reference sets? What computational savings would this permit?

3. What characteristics distinguish the ZsRE reference prompts that produce Llama-3.1/ROME layer 23 from those producing layers 1–2? Can the voting margin or another unlabeled statistic identify unreliable selections?

4. How frequently do efficacy, generalization, and locality individually cause the zero-score outcomes in Table 9?

5. What is the complete one-time cost of constructing the all-layer factors, compared with constructing the factors required by a preset-layer editor?

7. Soundness — 4/5

The central mathematical identities are correct, and the empirical design supports the principal claims within the stated scope. The paired analyses, disjoint evaluation sets, and repeated reference-set experiments are particularly strong. The main reservations concern the interpretation and generality of the mechanism, together with the sensitivity of the evaluation objective. I found no fundamental technical flaw that invalidates the central findings.

8. Excitement — 4/5

The permutation diagnostic and asymmetric cross-editor transfer results are valuable contributions to the understanding of knowledge editing. I expect the distinction between layer preference and request-specific matching to influence how future localization methods are evaluated. The proposed selector is useful and economical, although its algorithmic novelty is more modest than the empirical insights.

9. Presentation and Readability — 4/5

The manuscript is clearly structured, with a natural progression from empirical observations to method design and controlled evaluation. Figures 1–3 communicate the central ideas effectively. The paper is commendably candid about negative results. Some important qualifications and comparisons require substantial navigation through the appendices, and several supplementary tables are dense.

10. Overall Assessment — 4/5, Accept

I recommend acceptance at the ACL main conference. The strongest contribution is the combination of an informative diagnostic, a controlled study of editor-dependent layer preferences, and a practical method that performs consistently well on held-out CounterFact. The empirical investigation is more thorough than a conventional localization benchmark, and the additional reference-set experiments meaningfully strengthen the submission.

My principal reservations are the limited reliability on ZsRE and the incomplete separation of editor-specific normalization from simple early-layer avoidance. These issues constrain the breadth and mechanistic significance of the contribution, but the manuscript generally calibrates its claims appropriately. The paper remains valuable even if subsequent research establishes that simpler selection rules capture most of OpRank's benefits.

I would regard stronger evidence for cross-benchmark reliability and the incremental value of normalization among competitive candidate layers as necessary for a Strong Accept. The current evidence is sufficient for an Accept.

11. Confidence — 4.5/5

I have high confidence in this assessment after examining the complete manuscript, including its equations, figures, references, experimental protocols, and supplementary analyses. Confidence is slightly below maximum because the review is based exclusively on the submitted PDF, without independent implementation checks, experimental reproduction, or external verification of the cited literature.
