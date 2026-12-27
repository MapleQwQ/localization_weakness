# Phase 52：以成熟科研论文为范本的英文写作深度润色迭代日志

## 基本信息与工作纪律
- **基准主稿**：Phase 50 Round 4 完整主稿（Commit `db746bc` / `12b8f64`，快照 [phase50_round4_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase50_round4_main.pdf)，基准三审均值：Overall `4.00`、Soundness `4.00`、Excitement `4.00`、Presentation `3.67`）。
- **参考论文风格指南**：[phase52_style_guide.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_style_guide.md)（基于 `/data0/shuhanliu/code/localization_weakness/reference_paper/ACL/` 3 篇与 `软工论文/` 6 篇参考论文提炼）。
- **核心原则**：
  1. 唯一目标为提升英文表达质量、行文节奏、段落组织与成熟科研叙事；**严禁**改动任何实验、数据、方法、公式、贡献定位与结论强度。
  2. 三轮写作精修期间**不进行模拟审稿**，不向 Codex 编辑提供任何历史审稿意见、历史评分或目标评分；杜绝防御性写作与弱化贡献措辞（禁用 `modest/uneven/preliminary` 等主动降调词）。
  3. 保持 ACL 官方格式（`acl.sty` 冻结哈希不变）、正文 8 页、Limitations 从第 9 页开始、全文 17 页、附录 9 张表、0 Warnings / 0 Overfull。
  4. 三轮全部冻结后，先由 Antigravity 在不知情状态下记录独立写作质量排序，再对 Round 1–3 分别进行 3×3 共 9 份 PDF-only 独立盲审作为质量保障（审稿意见仅归档，绝不再改稿或开启第四轮），最后按规则择优定稿移交。

---

## Round 1：英文语言与句式精修

### Step 1：Codex 资深科研论文编辑逐章指导（已完成）
- 全新资深英文学术编辑 `phase52-r1-editor`（`gpt-6.3-astra · high`）对照全部 9 篇 ACL/SE 参考论文与风格指南逐句审校基准稿，生成可视化中文 HTML 修改建议稿 [phase52_r1_editor.html](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r1_editor.html)（共 68 张纯句级修改卡：23 条 P0、39 条 P1、6 条 P2；严格只写 HTML，零审稿信息介入）。

### Step 2 & 3：Antigravity 独立甄别、落盘与冻结（已完成）
- 逐卡核对后采纳 68 项句级精修，并对其中 6 处做了进一步自然化优化（如将重复的 `cuts ... and cuts it` 改为 `cuts ... and reduces it`，将 `gap with uniform selection` 改为更准确的 `difference from uniform selection`，将 `of new retentions` 改为准确的 `of additional retained prefixes`，并避免 Card 21/32 拆句过碎）。
- **代表性原文 vs. Round 1 润色对照**：
  - *Abstract*：`implicate fixed ridge regularization ($\lambda{=}10$) against small early-layer key norms: relaxing ...` → `implicate fixed ridge regularization ($\lambda{=}10$) when early-layer key norms are small. Lowering ...`（修复 `against` 语义歧义，保留原归因力度）。
  - *§1 Intro*：`Using a frequency-preserving shuffle ..., three dynamic localizers show...` → `With a frequency-preserving shuffle ..., three dynamic localizers show...`（消除悬垂分词）。
  - *§2 Related*：`preserving the selector's layer frequencies and changing which requests receive them` → `fixing the selector's layer frequencies and reassigning layers to requests`（消除 `them` 误指频率的代词歧义）。
  - *§5.1 Transfer*：`200 each others` → `200 for each of the other models`；`fixing each editor's Scan-best layer ... loses +0.137` → `transfer loss is +0.137 ... with each editor's Scan-best layer fixed`（修复语法错误与主谓错配）。
  - *§6.2 ZsRE Audit*：`other prompts about the edited subject, 373/400 of which are initially wrong` → `other prompts about the edited subject. Initially, 373/400 prefixes are wrong.`；`keeping initially incorrect output prefixes retained` → `retaining initially incorrect output prefixes`（消除修饰对象错位与动补重复）。
  - *Limitations / Appendix*：修复 `know the old answer and at least one base-correct neighborhood`、`do not perform ..., full P×λ factorials, or separate ...`、`All models edit mlp.down_proj`、`CIs resample`、`Full−Scan-best spans zero` 等十余处语法与日志腔问题。
- **零内容漂移与排版门控全部通过**：
  - `pdflatex + bibtex + pdflatex × 2` 零错误、`0 Warnings / 0 Overfull / 0 Undefined`、正文精确 **8.00 页**（`Conclusion` 齐平第 8 页第 547 行，`Limitations` 顶格第 9 页第 548 行）、总长 **17 页**、9 张附录表（Tables 5–13）、3 份冻结文件 SHA-256 未变。
  - **数字逐项核验**：相对 `db746bc` 新增数字 `0` 个、删减数字 `0` 个，科研内容、结论强度与段落结构 100% 完整保留。
- **冻结快照**：[phase52_round1_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase52_round1_main.pdf)（SHA-256 `b34ad133878a8274f2ee15165a89a82775984ae00ab0868959e285e69772d39c`）。

---

## Round 2：科研行文与段落逻辑精修

### Step 1：Codex 资深科研论文编辑逐章指导（进行中）
- 派发全新资深科研论文编辑 `phase52-r2-editor`（`gpt-6.3-astra · high`），对照全部 9 篇 ACL/SE 参考论文中承担相同科研功能的段落，从 Abstract/Intro 表达节奏、研究问题自然引出、段内信息组织、§4–§6 科研递进、克制的实验分析、图表标题/表头/图注清晰度与 Conclusion 凝练度出发，生成可视化中文 HTML 修改建议稿 [phase52_r2_editor.html](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r2_editor.html)。
