# Phase 51：论文语言、逻辑与写作风格精修迭代日志

## 基准版本与硬性规则
- **起始基准稿**：Phase 50 Round 4 终版 [phase50_round4_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase50_round4_main.pdf)（Commit `f6894d4` / `db746bc`，SHA-256 `b17dac969a47c74acb4b24864c11190f2dc80aad9a8ee45ad71984f935a45399`）。
- **基准三审评分**：Reviewer A `4.0` (`S 4.0 / E 4.0 / P 4.0`)、Reviewer B `4.0` (`S 4.0 / E 4.0 / P 3.5`)、Reviewer C `4.0` (`S 4.0 / E 4.0 / P 3.5`) → **Overall 均值 `4.00`，Soundness `4.00`，Excitement `4.00`，Presentation `3.67`**。
- **统一写作标准**：[phase51_style_standard.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase51_style_standard.md)（基于 `/data0/shuhanliu/code/localization_weakness/reference_paper/` 凝练）。
- **绝对红线**：仅允许修改语言、逻辑、段落组织及图表文字表达；**严禁**新增、删除或修改任何实验、设置、数据、方法、公式或结果；保持官方 `acl.sty`、精确 8.00 页正文、17 页总长、9 张附录表、0 Warnings / 0 Overfull；共进行 **严格 3 轮**（Round 1–3），结束后择优交付。

---

## Round 1

### Step 1：Codex 导师逐章可视化 HTML 批注（已完成）
- 全新资深博士生导师 `phase51-r1-advisor`（`gpt-6.3-astra · high`）完成全文审阅，生成可视化中文 HTML 修改建议稿 [phase51_r1_advisor.html](file:///data0/shuhanliu/code/localization_weakness/docs/phase51_r1_advisor.html)（共 51 条卡片：11 条 P0、28 条 P1、12 条 P2；严格只写 HTML，未触碰仓库其他文件）。

### Step 2：Antigravity 独立研判、修改与编译核验（已完成）
- 逐条审核 51 条导师建议，采纳全部高价值语言、叙事连贯性、符号消歧与图表文字精修建议，严格遵守“零实验/数据/方法/公式变动”红线：
  - **Abstract & Intro**：将 Abstract 精炼为 6 句清晰主线（去除堆叠括号 CI），保留核心数字（`0.154`、`74.4%`、`64 held-out subjects`、`OpRank`、`ZsRE`）；Intro 以流畅过渡串联两类复用与三个递进研究问题。
  - **Related Work & Formulation (§2–§3)**：优化 `Loc` 定义对比，并自然衔接 Oracle 与频率保持置换问题。
  - **Empirical Study (§4)**：展开三行设计概览表（去除晦涩缩写），优化 Fig. 2 caption，拆分超长句。
  - **Mechanism (§5)**：全面明晰 Fig. 3 caption（逐一解释 `R/A/R-op/P-op/AP`、柱/虚线/菱形及均值 vs 配对 CI），将 §5.1–§5.3 密集长句拆分为 15–25 词短句，保留全部关键数据（含 200 主体跨层泛化 `0.137`、Llama-3.1 L3/L0 分裂及 own-layer `Gen/Loc` 权衡）。
  - **Evaluation (§6) & Conclusion (§7)**：精修 §6.1–§6.3 与 Table 2/3/4 标题，Table 3 表头改为直观的 `Main/Extra/Sets`，将 `108/112 (96.4%) of new retentions` 精准修正为 `108/112 (96.4%) of the net gain in retained prefixes`，重写 3 段式流畅 Conclusion。
  - **Limitations, Ethics & Appendix**：拆分长嵌套句，显式定义 `D/V/Q`（`App. A`），优化 `Unit..Bare-T+B` 规则描述、Table 7 导读句、Table 8b 精准措辞、Table 10a `Spec W/T/L` 与 Table 11a `Full−Sqrt`。
- **编译与硬性门控全部通过**：`pdflatex + bibtex + pdflatex × 2` 零错误、`0 Warnings / 0 Overfull / 0 Undefined`、正文精确 **8.00 页**（`Conclusion` 齐平第 8 页底行，`Limitations` 顶格第 9 页首行）、总页数 **17 页**、9 张附录表（Tables 5–13）、3 份冻结文件 SHA-256 不变、零匿名/元文本泄漏、逐页 PNG 视觉抽检通过。
- **归档快照**：[phase51_round1_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase51_round1_main.pdf)（SHA-256 `01484b887c9e4f47ce48bf02c598de0e33f3344909f169b75458e763252da3f8`）。

### Step 3：三位全新独立 ACL 盲审（进行中）
- 即将基于 Round 1 本地提交并行派发三位全新、无历史上下文的 PDF-only 盲审审稿人（A：知识编辑领域专家；B：实证研究与机制分析专家；C：通用 NLP 研究者）。
