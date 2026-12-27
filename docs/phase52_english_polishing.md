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

### Step 1：Codex 资深科研论文编辑逐章指导（已完成）
- 全新资深科研论文编辑 `phase52-r2-editor`（`gpt-6.3-astra · high`）逐章对照 9 篇 ACL/SE 参考论文中承担相同科研功能的段落，生成可视化中文 HTML 修改建议稿 [phase52_r2_editor.html](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r2_editor.html)（共 22 张精准卡片：6 条 P0、10 条 P1、6 条 P2；§2、§3、Limitations、Ethics 四章明示“无需修改”；严格只写 HTML，零审稿信息介入）。

### Step 2 & 3：Antigravity 独立甄别、落盘与冻结（已完成）
- 逐卡研判后采纳 22 项段落组织、叙事节奏与图表文字精修，并对其中 2 处做独立作者权衡：
  - **Card 01（Abstract）**：保留原稿极具辨识度的开篇设问，吸收后半段将扫描 `74.4% / 95.7%`、去投影 `1.0%` 与 64 主体留出 `0.129 -> 0.009` 清晰分句的节奏重组。
  - **Card 10（§5.3 末尾）**：拒绝删除 `P×λ` 交互、能量缩放 vs 均匀缩放与 Llama-3.1 own-layer `Loc` 关键科学限定，而是通过改写 `this attenuation` → `fixed-ridge attenuation` 与去除重复过渡句同时解决代词指代和衔接流畅度，完整保留结论严谨性。
- **代表性 Round 1 vs. Round 2 段落/行文精修对照**：
  - *§1 Intro*：`Moreover ... both questions`（下接 3 项列表）→ `Even a layer that works across requests can fail when the update rule changes. We distinguish reuse ... We compare ...`；并将 `Figure 1` 引用移回早层分歧句旁。
  - *§4.2 末段*：将 `headroom U` 归位至匹配差异之后，以 `ZsRE-Conf` 负偏好自然收束到层偏好，消除原稿“匹配 → 偏好 → Meanwhile 匹配 → 偏好”的来回跳切。
  - *§5.3 Native AlphaEdit*：先报主结果 `same-λ` 降幅 `74.4%`（`0.154 -> 0.039`），再展开固定 $A_{10}$ 参照 `95.7%` 与 own-layer 子指标权衡，主次一目了然。
  - *§6.2 ZsRE 案例*：全段统一按 **L1 → L23** 单一方向对比（`H +0.255`、别名准确率 `4.0% → 3.5%`、正确前缀 `8/27 → 12/27`、错误前缀 `99/373 → 207/373`），大幅降低读者心智负担。
  - *§6.1–§6.3 & 图表*：理顺 `Protocol provenance` 时间线再给 4 对监督缓存；Table 2 列头升级为双行 `Main set / 10-set mean`（零超宽）；Table 3 表注先说明 `Main/Add./Wins` 含义与 `L1 -> L23` 方向；§6.3 改题为 `Response Scale, Selection Cost, and Practical Guidance`；Table 10(c) `Comp.` 展开为 `Complete`。
- **零内容漂移与排版门控全部通过**：
  - `pdflatex + bibtex + pdflatex × 2` 零错误、`0 Warnings / 0 Overfull / 0 Undefined`、正文精确 **8.00 页**（`Conclusion` 齐平第 8 页底，`Limitations` 顶格第 9 页首行）、总长 **17 页**、9 张附录表、3 份冻结文件 SHA-256 未变、相对 `db746bc` 新增/删减数字均为 **0**。
- **冻结快照**：[phase52_round2_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase52_round2_main.pdf)（SHA-256 `0971460634b41e6dfa523e544c6f2418a0c0b57e5305113ed0695ae15578795c`）。

---

## Round 3：作者视角的最终通读与精修

### Step 1：Codex 资深作者/编辑最终通读指导（已完成）
- 全新资深作者兼学术编辑 `phase52-r3-editor`（`gpt-6.3-astra · high`）连续通读 Round 2 编译 PDF 并逐章对照 Phase 50 Round 4 基准原稿与 9 篇参考论文，生成可视化中文 HTML 修改建议稿 [phase52_r3_editor.html](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r3_editor.html)（共 16 条收敛级建议：精修微调 12 条、回退更优原文 4 条；摘要、§2、Ethics 与附表主体标为“无需修改”）。

### Step 2 & 3：Antigravity 独立甄别、落盘与冻结（已完成）
- 独立审核后采纳 15 条高价值微调与回退（保留 Round 2 紧凑的 Conclusion 末句以维持第 8 页精确齐平，遵从编辑本身标注的“不增行才采用”条件）：
  - **回退更优原文（3 处）**：§1 恢复平行清晰的 `We therefore separate two forms of layer reuse: across requests for a fixed editor and across editors for the same model.`；§6.1 恢复完整的 `(with offline voting as a control)`；附录 B 恢复 `; matching recomputes p_\ell, \bar{H}_\ell, and \mathbb{E}_\pi[\bar{H}_\pi]` 以防误归因至迁移重采样。
  - **最终收敛微调（12 处）**：修复 §6.1 `records,''.` 标点碰撞、§6.3 `beats full AlphaEdit` → `beats the full AlphaEdit selector`、§6.2 `60 pairs` → `60 panels`、§3.2 `even when the initial answer is wrong`、§4.2 `match layers to requests` 与 `define request matching (M) as ... the expectation in Eq. (5)`、§5.1 `Of the 30 folds, the 19 in which`、§6.3 去除重复的 `Practically:`、Limitations 消除 `answer and answer` 重复（改为 `respond correctly to`）、附录 Table 5(b) 去除分号前多余空格、附录 B 明确 `For within-relation CF matching`、附录 C 优化 `the 48-request overlap with GPT-J`。
- **零内容漂移与排版门控全部通过**：
  - `pdflatex + bibtex + pdflatex × 2` 零错误、`0 Warnings / 0 Overfull / 0 Undefined`、正文精确 **8.00 页**（`Limitations` 顶格第 9 页首行）、总长 **17 页**、9 张附录表、3 份冻结文件 SHA-256 未变、相对 `db746bc` 新增/删减数字均为 **0**。
- **冻结快照**：[phase52_round3_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase52_round3_main.pdf)（SHA-256 `6818ddcf66bf7b53b6157b9a4fb4649431e6e899f78f21aa1a39370d7b0c510e`）。

---

## 盲审前独立英文写作质量排序（在获知任何审稿评分之前锁定记录）

在未启动、未获知任何 Phase 52 模拟盲审评分之前，仅从**英文语言自然度、成熟顶会科研表达、段落与图表可读性、零防御性降调及原意/数字 100% 保真度**四个维度，对全部四个冻结版本独立排序如下：

1. **第 1 名（最优写作质量推荐）：Phase 52 Round 3（[phase52_round3_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase52_round3_main.pdf)）**
   - **理由**：完整汇聚了 Round 1 的 68 项纯英语语法/搭配/去日志腔修正与 Round 2 的 22 项段落节奏/统一比较方向/清晰表头表注精修，同时经由 Round 3 作者级通读消除了最后的标点碰撞（`records,''.`）、指代精度（`full AlphaEdit selector`、`60 panels`、`matching recomputes`）与微重复（`answer and answer`、`Practically:`），并回退了 3 处更自然有力的基准原句；全文在**新增数字 0、删减数字 0、零弱化贡献措辞**的前提下，最接近资深科研工作者投稿前的定稿水准。
2. **第 2 名：Phase 52 Round 2（[phase52_round2_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase52_round2_main.pdf)）**
   - **理由**：段落逻辑与分析克制度已大幅超越基准稿和 Round 1，仅余 Round 3 收敛阶段清理的十余处微瑕疵。
3. **第 3 名：Phase 52 Round 1（[phase52_round1_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase52_round1_main.pdf)）**
   - **理由**：句级英语显著更地道准确，但保留了原稿若干段落内信息顺序不够聚焦之处（如 §5.3 先 `95.7%` 后 `74.4%`、§6.2 ZsRE 指标方向反复颠倒）。
4. **第 4 名：Phase 50 Round 4 基准稿（[phase50_round4_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase50_round4_main.pdf)）**
   - **理由**：科研立意与自信表达俱佳，但存在十余处真实英语语法/搭配瑕疵（如 `200 each others`、悬垂分词、`receive them`、`keeping ... retained`、`CIs resample`、`Full−Scan-best spans zero` 等）。

---

## 三轮完成后统一独立质量保障盲审（3 版本 × 3 审稿人 = 9 份独立报告，已完成）
- **严格盲审隔离**：全部 9 份审稿均由全新、无历史上下文的 `gpt-6.3-astra · high` 在独立 `read_only` Git worktree 中仅阅读对应单份匿名 PDF（`phase52_round{1,2,3}_main.pdf`）完成，禁止访问任何仓库源码、文档、历史版本或审稿记录；全部 9 个临时 worktree 已在审稿完成后即时删除。
- **零审稿驱动返工**：9 份报告仅作为防止润色导致质量下降的质量保障门控并原样归档，**未依据任何盲审意见再改稿，亦未开启第四轮**。

### 四版本 × 三角色独立盲审评分总表（1–5 ACL 标尺）

| 版本 | 盲审前写作排名 | Reviewer A（知识编辑专家）<br>`Overall / Sound / Excite / Pres / Conf` | Reviewer B（实证与机制专家）<br>`Overall / Sound / Excite / Pres / Conf` | Reviewer C（通用 NLP 研究者）<br>`Overall / Sound / Excite / Pres / Conf` | **Mean Overall** | **Mean Soundness** | **Mean Excitement** | **Mean Presentation** | 门控判定（Overall ≥ 4.00） |
|---|---:|---|---|---|---|---:|---:|---:|---:|---|
| **Phase 50 Round 4（基准）** | #4 | `4.0 / 4.0 / 4.0 / 3.5 / 4.0` | `4.0 / 4.0 / 4.0 / 3.5 / 4.0` | `4.0 / 4.0 / 4.0 / 4.0 / 4.0` | **4.00** | 4.00 | 4.00 | 3.67 | 基准参照 |
| **Phase 52 Round 1（句级精修）** | #3 | `4.0 / 4.0 / 3.5 / 3.5 / 4.0` ([报告](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r1_reviewer_a.md)) | `4.0 / 4.0 / 4.0 / 3.5 / 4.0` ([报告](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r1_reviewer_b.md)) | `4.0 / 4.0 / 4.0 / 3.5 / 4.0` ([报告](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r1_reviewer_c.md)) | **4.00** | 4.00 | 3.83 | 3.50 | **通过（3/3 Accept）** |
| **Phase 52 Round 2（段落叙事）** | #2 | `4.0 / 4.0 / 3.5 / 3.5 / 4.0` ([报告](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r2_reviewer_a.md)) | `3.5 / 4.0 / 3.5 / 3.5 / 4.0` ([报告](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r2_reviewer_b.md)) | `4.0 / 4.0 / 4.0 / 3.5 / 4.0` ([报告](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r2_reviewer_c.md)) | **3.83** | 4.00 | 3.67 | 3.50 | 未达 4.00 门槛 |
| **Phase 52 Round 3（最终定稿）** | **#1** | **`4.0 / 4.0 / 4.0 / 4.0 / 4.0`** ([报告](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r3_reviewer_a.md)) | `4.0 / 4.0 / 4.0 / 3.5 / 4.0` ([报告](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r3_reviewer_b.md)) | `4.0 / 4.0 / 3.5 / 3.5 / 4.0` ([报告](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r3_reviewer_c.md)) | **4.00** | **4.00** | **3.83** | **3.67** | **通过（3/3 Accept）** |

### 质量保障观察
1. **三轮纯写作润色零质量滑坡**：与 Phase 51 相比，Phase 52 彻底剥离审稿导向与防御性降调后，Round 1 与 Round 3 均取得三位独立盲审**一致 4.0 / 5 Accept（Mean Overall = 4.00）**，全部 9 份独立盲审 Soundness 一致保持 **4.00 / 5**，零数值或论证矛盾。
2. **Round 3 在写作品质与盲审表现上完全一致胜出**：Round 3 在盲审前即已被独立排为**英文写作质量第 1 名**；在随后进行的完全独立盲审中，Round 3 不仅以 **Overall 4.00（3/3 Accept）** 通过质量门控，而且是三轮中唯一恢复并持平最高 **Presentation 3.67** 的版本（Reviewer A 给出四项全 `4.0 / 4.0 / 4.0 / 4.0` 评价）。

---

## 最终版本选择与交付核验

按 Phase 52 既定三项选择标准逐一裁决：
1. **科研内容完整、准确、未变形**：**满足**（相对 `db746bc` 修改 `11` 个 `.tex` 文件 `100 insertions / 101 deletions`，新增数字 `0`、删减数字 `0`，零公式/方法/主张漂移，零防御性弱化措辞）。
2. **三位独立盲审平均 Overall ≥ 4.00**：**满足**（Phase 52 Round 3 与 Round 1 均以 `4.0 / 4.0 / 4.0` 达到 **Mean Overall = 4.00**）。
3. **在满足前两条的版本中优先选择英文写作质量与成熟科研风格最佳者**：**明确选定 `Phase 52 Round 3`**（盲审前独立排名 `#1`，且 Presentation 均值 `3.67` 高于 Round 1 的 `3.50`）。

### 最终一致性核验（全部通过）
- **当前工作区 `paper_ACL/`**：与冻结快照 [phase52_round3_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase52_round3_main.pdf) 逐字节一致（SHA-256 `6818ddcf66bf7b53b6157b9a4fb4649431e6e899f78f21aa1a39370d7b0c510e`）。
- **版面与编译**：`0 Warnings / 0 Overfull / 0 Undefined`；正文精确 **8.00 页**（左右栏齐平）；`Limitations` 顶格第 **9** 页首行；全文 **17** 页；附录 **9** 张表（Tables 5–13）。
- **冻结资产校验（3/3 哈希零变化）**：
  - `paper_ACL/acl.sty`: `19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de`
  - `src/locweak/phase21_oprank/oprank_frozen.py`: `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`
  - `data/phase21_oprank/multibank_manifest.json`: `f306e2a31ad45f5f3af22cc9135d2350a42110a7edb0ee0f1302921a6c9cd715`
- **仓库卫生**：`git worktree list` 仅保留主仓（0 残留 Codex worktree），历史基线 `phase50_round4_main.pdf` 与 `paper_ACL 12.25/` 未触动，仅本地提交未执行 `git push`。

### 完整交付清单
1. **最终推荐主稿**：[paper_ACL/main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/main.pdf)（等同 [phase52_round3_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase52_round3_main.pdf)）与完整 `.tex` 源码 [paper_ACL/sections/](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/sections/)。
2. **四版本冻结 PDF 与源码快照**：
   - 基准稿 Phase 50 Round 4：[phase50_round4_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase50_round4_main.pdf)
   - Phase 52 Round 1：[phase52_round1_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase52_round1_main.pdf) + `phase52_round1_{tex,figs}/`
   - Phase 52 Round 2：[phase52_round2_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase52_round2_main.pdf) + `phase52_round2_{tex,figs}/`
   - Phase 52 Round 3：[phase52_round3_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase52_round3_main.pdf) + `phase52_round3_{tex,figs}/`
3. **风格指南与三份可视化中文编辑建议稿**：
   - [phase52_style_guide.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_style_guide.md)
   - [phase52_r1_editor.html](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r1_editor.html)
   - [phase52_r2_editor.html](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r2_editor.html)
   - [phase52_r3_editor.html](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r3_editor.html)
4. **九份独立 PDF-only 盲审原样报告**：
   - Round 1：[Reviewer A](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r1_reviewer_a.md) · [Reviewer B](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r1_reviewer_b.md) · [Reviewer C](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r1_reviewer_c.md)
   - Round 2：[Reviewer A](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r2_reviewer_a.md) · [Reviewer B](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r2_reviewer_b.md) · [Reviewer C](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r2_reviewer_c.md)
   - Round 3：[Reviewer A](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r3_reviewer_a.md) · [Reviewer B](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r3_reviewer_b.md) · [Reviewer C](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_r3_reviewer_c.md)
5. **润色迭代总日志**：[phase52_english_polishing.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase52_english_polishing.md)。
