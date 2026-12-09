# ACL 2027 Conversion: Claims–Evidence–Location Ledger & Revision Report

## 1. Official ACL 2027 / ARR Formatting Verification
Checked on 2026-12-09 against:
- `https://2027.aclweb.org/calls/main/` (HTTP 200; defers to ARR submission requirements)
- `https://aclrollingreview.org/cfp` (HTTP 200)
- `https://acl-org.github.io/ACLPUB/formatting.html` (HTTP 200)
- `https://github.com/acl-org/acl-style-files` (verbatim `acl.sty` and `acl_natbib.bst` installed in `paper_ACL/`)

Compliance summary:
- Official `\documentclass[11pt]{article}` + `\usepackage[review]{acl}` (anonymous with line/page numbers, unmodified `acl.sty`, author–year `acl_natbib` citations).
- Main body (Title, Abstract, Sections 1–8 up to Conclusion, including all main-body figures and tables): strictly $\le 8$ pages.
- Mandatory `\section*{Limitations}` and optional `\section*{Ethical Considerations}` placed immediately after Conclusion and before References (no forced page breaks, no new results/figures/methods).
- Double-column `\appendix` placed after References (`Appendices A–G`).
- Zero ACM copyright, conference headers, CCS concepts, negative spacing hacks, or margin/font modifications.

---

## 2. Claims–Evidence–Location Ledger (12 Mandatory Integrity Anchors)

| # | Core Claim / Anchor | Verified Numbers & Statistical Scope | Archive Source | ACL Manuscript Location |
|---|---|---|---|---|
| 1 | Factual primary ($n=49$ paired subjects, 16 rels, adjusted ROME) | Witnessed $H$: Llama `.563`, Qwen `.446`; Smooth `.494`/`.407`; Strong-Fixed (`L0`/`L9`) `.687`/`.510`; Adapted ROME-CT `.664`/`.534`; Legacy-Fixed (`L24`/`L5`) `.516`/`.626`; WilKE `.280`/`.000`; WilKE-Half `.545`/`.554`; FiDAL 60 `.465`/`.517`. 0/49 collapses all rows. | `results/phase6/p61_rq1_ledger/summary.md` | Main §5.2, Table 1; App. C |
| 2 | Witnessed vs. Smooth confirmatory factual gate (equal-model macro, $n=49$) | $\Delta\text{Loc-Reg} = -0.092$ ($[-0.147,-0.038]$, Holm $p_{\text{H}}=0.0363$; one-sided upper $-0.0465<0$); $\Delta H = +0.054$ ($[+0.010,+0.102]$, Holm $p_{\text{H}}=0.585$; one-sided lower $+0.0173>-0.02$). Distinguishes locality reduction, non-inferiority margin pass, and overall superiority. | `results/phase6/p62_rq2_mechanisms/summary.md` | Main §5.2, §5.3, Table 3 |
| 3 | Factual 4-arm matched-grid ($\mathcal{C}_8$) ablation | Equal-model macro $H$: Gain-only `.549`, Smooth `.450`, Witnessed w/o KL `.553`, Witnessed `.505`. KL alone ($\text{Smooth}-\text{Gain-only}$): $\Delta H=-0.098$ ($[-0.172,-0.030]$, $p_{\text{H}}=0.251$). KL $\times$ Witness interaction: $\Delta H=+0.050$ ($[+0.013,+0.092]$, $p_{\text{H}}=0.480$). No claim of universal KL gain or proven synergy. | `results/phase6/p62_rq2_mechanisms/summary.md` | Main §5.3, Table 3; App. D |
| 4 | Safety editing across editors, scales, and unseen audits | KL raises observed mean $H$ over Gain-only in all 5 cohorts ($+0.140$ to $+0.502$); Holm-significant in both 20Q parity cohorts (Llama $+0.251$, $p_{\text{H}}=0.0205$; Qwen-8B $+0.502$, $p_{\text{H}}=0.0032$). Llama unseen MBPP-64 collapses $30/30\to 0/30$ (McNemar $p=1.9\times 10^{-9}$). Under independent Benign-24 locality, Qwen-8B Smooth vs. Native $H$ reverses to `.532` vs. `.543` (uncertain). | `results/phase6/p61_rq1_ledger/summary.md`; `p62_rq2_mechanisms/summary.md` | Main §1, §5.2, §5.3, Tables 2–3; App. C (Table 8) |
| 5 | Executed-edit conditional layer swaps (RQ3) | Across all 5 swap-evaluated cohorts (factual Llama/Qwen; diff.-KL safety Llama/Qwen-8B/Qwen-14B), no selector establishes Holm-significant $H$ matching, and $\pm 0.02$ equivalence is unestablished. Llama factual Witnessed: global locality $\Delta=-0.092$ ($p_{\text{H}}=0.0040$); within-relation (47 subj., 14 rels) $\Delta=-0.069$ ($p_{\text{H}}=0.112$). Parity DINM and code were not swapped. | `results/phase6/p63_layer_swaps/summary.md` | Main §5.4, Table 4; App. E (Table 9) |
| 6 | Disambiguation of the two `-0.092` values | Cross-method equal-model macro contrast (Witnessed $-$ Smooth, $\Delta\text{Loc-Reg}=-0.0916$, $p_{\text{H}}=0.0363$) vs. Llama within-policy swap contrast (realized $0.177$ vs. global donor $0.269$, $\Delta=-0.0919$, $p_{\text{H}}=0.0040$). Explicitly separated in prose and captions. | `p62_rq2_mechanisms/summary.md`; `p63_layer_swaps/summary.md` | Main §5.3, §5.4, Tables 3–4 |
| 7 | Oracle-gap algebraic decomposition ($n=24$) | Llama evaluates $O_8-W_7=+0.211$ on $\mathcal{C}_8$ only (off-grid untested); Qwen evaluates $O_D-W_7=+0.316$ on 15-layer dense grid (`{0,2,4,5,6,9,13,18,22,27,29,31,32,34,35}`): Grid $+0.061$ (`L5` $+0.025$), Score $+0.301$, Horizon $-0.013$, Witness $-0.033$ (exact residual $0$). Explicitly framed as algebraic identity, not causal decomposition. | `results/phase5/p54_decomposition/summary.md`; `p62_rq2_mechanisms/summary.md` | Main §5.3; App. D (Figure 3) |
| 8 | Sample units, cohort separation, and timeline honesty | 49 paired subjects (not 98 independent); 20 all-layer scan subjects yield 16 complete-$H$ subjects/model (4/20 undefined at final layer); historical 40-subject dev-overlapping cohort and 20-subject historical prefix kept separate in Appendix C. Post-hoc mechanism analyses are never presented as pre-design findings. | `p52_adjusted_scans/summary.md`; `p61_rq1_ledger/summary.md` | Main §3, §5.1; App. B, C |
| 9 | Baseline fidelity & adaptation boundaries | Upstream WilKE scans bounded prefix windows (`L0`–`L6` GPT-J, `L0`–`L23` GPT-2 XL, 20 steps); ours is full-depth 5-step adaptation + WilKE-Half. FiDAL is single-layer adaptation (`down@1`, 60-step Eq. 4). Grad-Dot matches LGA's GPT-2 XL pick ($\rho=0.9997$, `parity_ok` false). Parity-tested EasyEdit DINM (`5c519afb`) matches bitwise on 3-/10-step fixtures and Llama held-out, while Qwen `L33` has minor bf16 backward jitter ($1.1\times 10^{-4}$). | `paper_ISSTA/catalogue/*.tex`; `results/phase6/p64_official_dinm/` | Main §3.1, §5.1, §7, Limitations; App. A |
| 10 | Code repair small-sample boundary | DeepSeek-Coder-6.7B ($n=11$) and Qwen2.5-Coder-7B ($n=7$) under CREME: Smooth and Gain-only choose identical layers on 18/18 tasks; Qwen2.5-Coder reaches `Eff=0.714` with `Gen=0` (`0/28` peer recoveries) and `H=0`. Reported as explicit boundary in Discussion; full table in Appendix F. | `results/phase6/p61_rq1_ledger/summary.md` | Main §6; App. F |
| 11 | Amortized latency crossovers & projections | Resident batch-1 A100-80GB: online serving `4.8–9.7 s/edit`; zero-setup priors faster in latency from $N^\ast=1$; FewShot-k5 from $N^\ast=5$; Grad-Dot from $N^\ast=23$ (root $\approx 22.50$); cold 160-edit sweeps (`58–73 min`) cross at projected $N^\ast=688/585$. Large $N^\ast$ and $N=100$ explicitly labeled projections; latency only, not quality. | `results/phase6/p66_timing/summary.md` | Main §5.5; App. E |
| 12 | Multi-bank stability & witness margin confounding | All 32/32 bank cells (4 designs $\times$ 8 seeds) pass factual confirmation gate (24-seq crossed means $-0.076$ Loc-Reg, $+0.040$ $H$), while pairwise layer flips are $10.0$–$18.1\%$ (24 seqs) and $6.8$–$12.2\%$ (48 seqs). $0.25$ nat/tok donor caliper covers only $15/98$ model–requests and count-matched donors leave a $2.73$ nat/tok median margin gap, leaving semantic relatedness confounded with baseline margin. | `results/phase6/p62_rq2_mechanisms/summary.md`; `p55_banks_benign/` | Main §5.3, Limitations; App. D |

---

## 3. Missing Evidence Recorded Honestly (Not Fabricated)
Per instructions, no new GPU experiments, human annotations, or data collection were run. The following open evidence gaps are stated transparently in the manuscript and Limitations:
1. **Human utility & helpfulness evaluation on safety edits**: Automated SafeEdit classifier and Benign-24 fluency/non-refusal metrics cannot fully substitute for human evaluation of subtle over-refusal or response helpfulness.
2. **Off-grid oracle coverage on Llama-3.1 ($n=24$ decomposition)**: Llama-3.1's 24-subject decomposition evaluates $\mathcal{C}_8$ only (off-grid layers untested), whereas Qwen3-8B evaluates a 15-layer dense grid.
3. **Uncached 60-step FiDAL endpoints on independent unseen safety audits**: 46 uncached FiDAL endpoints in 8B diff.-KL safety were not replayed on MMLU-500/MBPP-64/Benign-24.
4. **Conditional layer swaps on parity-tested EasyEdit DINM and code repair**: Executed-edit swaps were run on the five primary factual and diff.-KL safety cohorts, not on parity-tested DINM or CREME code cohorts.
5. **Margin-matched semantic witness isolation**: Low caliper coverage (`15/98`) leaves semantic relatedness partially confounded with baseline margin.
6. **Multi-layer, sequential, and 70B+/MoE editing**: Scope is restricted to independent single-edit, single-layer edits on 6.7B–14B dense models.

---

## 4. AI Assistance Usage Record (For Author Submission Disclosure)
*Do not include identifying details or acknowledgments in the anonymous review PDF; use this record when completing the ARR Responsible NLP Research Checklist:*
- **Scope**: AI coding/writing assistance was used for restructuring the manuscript from an ACM draft to the official ACL 2027 LaTeX format, polishing academic English phrasing, verifying numerical consistency against archived JSON/Markdown experiment summaries, and compiling/checking LaTeX layout.
- **Boundaries**: All experimental evidence, statistical results, and method specifications were taken strictly from pre-existing archived results and source code; no new model runs, synthetic data, or fabricated metrics were generated.

---

## 5. Final Build & Visual Verification Summary
- **Compiled PDF**: `/data0/shuhanliu/code/localization_weakness/paper_ACL/main.pdf` (17 pages total; 489,304 bytes).
- **Exact Page Budget**:
  - **Pages 1–8 (exact 8.00 pages, Lines 1–581)**: Title, Abstract (190 words, within 170–210 target), and Sections 1–8 (`Introduction` through `Conclusion`), including all 6 main-body floats (`Figure 1` layer scans, `Figure 2` method overview, `Table 1` RQ1 factual, `Table 2` RQ1 safety 8B/14B, `Table 3` RQ2 matched-grid contrasts, `Table 4` RQ3 compact swaps).
  - **Page 9 (Lines 582–681)**: Mandatory `\section*{Limitations}` (Column 1, Lines 582–630), `\section*{Ethical Considerations}` (Column 2, Lines 631–651), and start of `References` (Line 652); zero forced page breaks, zero new experiments/figures/methods.
  - **Pages 9–12**: `References` (44 verified BibTeX entries, author–year `acl_natbib.bst`, `0` BibTeX warnings).
  - **Pages 12–17**: Double-column `Appendices A–G` containing `Figure 3` (probing correspondence & oracle-gap decomposition) and `Tables 5–11` (editor-dependence factorials, 20-subject scan swaps, 40-subject historical cohort, unseen MMLU-500/MBPP-64/Benign-24 audits, complete 12-row swap table with 90% CIs, full amortized latency table, and small-sample CREME code-repair extension).
- **Compilation & Lint Diagnostics**:
  - `Overfull \hbox/\vbox`: **0**
  - `LaTeX Warnings` (including font/reference/citation warnings): **0**
  - `BibTeX Warnings`: **0** (`44/44` resolved)
  - All 12 mandatory research-integrity anchors verified present in main body (Pages 1–8); `0` forbidden terms or ACM remnants found.
- **Visual Inspection Confirmed (`pdftoppm` 130 DPI)**:
  - Official `Anonymous ACL submission` review format with unmodified `acl.sty` line/page numbering and below-table captions.
  - `Eq. (3)` hierarchical KL formula visually verified on Page 4 with all denominators ($\frac{1}{3}$, $\frac{1}{|\mathcal{B}_d|}$, $\frac{1}{|s|-1}$) intact and unclipped.
  - Page 8 ends cleanly on Line 581 at the end of `Conclusion`; Page 9 begins cleanly on Line 582 with `Limitations` and Line 631 with `Ethical Considerations`.
  - Appendix `Figure 3` and `Tables 5–11` visually verified with crisp typography and clean margins.
