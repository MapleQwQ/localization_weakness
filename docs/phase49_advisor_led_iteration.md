# Phase 49：导师主导的论文深度精修与三位独立 ACL 审稿人联合迭代日志

> **阶段目标**：最多 5 轮完整迭代（Step 1 资深导师深度逐章逐句指导 → Step 2 Antigravity 执行精修与精简 → Step 3 三位全新独立盲审打分），目标三位独立审稿人 Overall 均分 $\ge 4.0/5$（Condition A），或完成 5 轮（Condition B），或连续两轮边际收益明显不足（Condition C）。
> **核心原则**：Presentation 与科研叙事第一；独立判断、拒绝盲从审稿人；严格筛选写入正文与附录的实验（删除无增量冗余与半成品探索）；彻底清除防御性写作与实验账本风格；正文保持官方模板精确 **8.00 页整**，三项冻结文件 SHA-256 逐字节不变。

## 累计评分表

| Round | Reviewer A (KE专家) | Reviewer B (实证/机制) | Reviewer C (通用NLP) | Average | Soundness Avg. | Excitement Avg. | Presentation Avg. | 主要改进 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Previous (P48-R6) | 3.5 | 3.5 | 3.5 | **3.50** | 3.83 | 3.50 | 3.67 | Phase 48 终轮基线（证据链最全，但正文过载、防御性表达与冗余附表拉低 Excitement 与 Presentation） |
| Round 1 | 3.5 | 3.5 | 3.5 | **3.50** | 3.67 | 3.67 | **4.00** | 统一主线重构、40/40 尺度入正文、Table 2 补共享策略、Table 3 单总体化、Fig.1/Fig.2 升级、删 LOMO-Depth、全稿 24→17 页；Presentation 全面跃升至 4.00，Excitement 升至 3.67 |
| Round 2 | 3.5 | 3.5 | 3.5 | **3.50** | 3.50 | **4.00** | 3.83 | 诊断优先重构 + 零GPU补齐深度/2×3交叉/排名路径/删组影响；**Excitement 全员跃升至 4.00**，第 7 页 ZsRE 单句措辞笔误被三审揪出拉低 Soundness |
| Round 3 | 3.5 | 3.5 | 3.5 | **3.50** | **3.83** | **3.83** | **3.83** | 修复 ZsRE 归零与联合表 + 保频最优指派上界(.183/1.5%) + 深度匹配尺度 + Table 2/3；三项分维均达 **3.83**，但 Table 8 图注出现 43 vs 71 分母笔误，且三审一致将“原始定位器独立请求重排”与“ZsRE 主体错位/§6减负”列为升 4.0 的核心门槛 |
| Round 4 | 进行中 | — | — | — | — | — | — | Step 1：资深导师诊断 Round 3 反馈并制定 Round 4（兼评估是否触发 Condition C） |
| Round 5 | — | — | — | — | — | — | — | 待定 |

---

## Round 1

### 1. 起始论文版本与基线输入
- **起始论文 PDF**：`paper_ACL/main.pdf`（commit `70f4f90`，SHA-256 前缀 `16ea2b6a4e68`，24 页，正文精确 8.00 页整，0 Warnings / 0 Overfull / 0 Leaks）。
- **上一阶段终轮三位盲审输入**：`docs/phase48_r6_reviewer_a.md`（3.5）、`docs/phase48_r6_reviewer_b.md`（3.5）、`docs/phase48_r6_reviewer_c.md`（3.5）。
- **Step 1 资深导师完整精读报告**：`docs/phase49_r1_advisor.md`（`phase49-r1-advisor`，`gpt-6.3-astra · high`，`read_only`，完整精读 9 篇参考论文 + 24 页 PDF + 11 个 `.tex` 源文件 + 原始 JSONL 数据核验，误差 `2.22e-16`）。

### 2. 资深导师核心诊断与参考论文风格要点
- **9 篇参考论文提炼的可迁移规律**：学习 CleanTest 的「实证分类→设计过滤→对应验证」衔接、RACE-bench 的「中间机制反差诊断」、DECODE 的「同一具体事实贯穿全文」以及 OSS 论文的「代理与真实行为错位」；同时确认成熟顶会论文不以冗长附录取胜，附录只保留可复现、可核查主结论、能解释反例的材料。
- **为什么 P48-R6 证据最全却只得 3.50（Excitement 3.50 / Presentation 3.67）**：
  1. 故事落点割裂：§4 提出层复用问题、§5 仿佛主打完整投影方向，到 §6.3 又发现简化尺度表现相近，在缺乏前置问题设定时容易被读成自我削弱。
  2. Finding 2 只强调整体 `+.003` 而把 ROME（`-.013`）与 AlphaEdit（`+.018`，且前后 50 条由 `.035` 降至 `.003`）的反方向异质性埋在统计附注里。
  3. 最有辨识度的 **40/40 模型相关尺度分离规律**（DeepSeek 与 Llama-3.1 上 ROME 尺度 40/40 选 L0–3、AlphaEdit 尺度 40/40 避开 L0–3；Qwen3 上 20/20 落在 L5–7）被埋在原 PDF 第 20 页附录。
  4. Table 2 缺少 `Share ROME's layer` 与 `Share AlphaEdit's layer`，导致视觉最优（`.319`）与完整实验最优（ZsRE 主集 `.357`、十组 `.337`）不一致。
  5. §6.2–§6.3 两栏内混杂多统计总体与密集缩写，且保留了存在 579 缺失端点的半成品 `LOMO-Depth`。

### 3. 上一轮审稿人意见独立裁决（采纳 vs. 拒绝）
- **明确采纳并落地的核心意见**：
  - 统一全文主线为「层复用（跨请求 vs. 跨编辑器）+ 编辑器究竟提供了什么信息 + 投票稳定不等于编辑有效」；
  - Finding 2 首段明确并列全局 `+.003 [-.008, +.013]` 与两编辑器相反效应（`-.013` vs. `+.018`，去 FiDAL 缩窄、前后半折降）；Finding 3 补充子指标不对称失败模式（AE `Eff .993→.759, Gen .535→.384` vs. ROME `Loc .874→.731`）；
  - Table 2 补充 `Share ROME's layer` / `Share AlphaEdit's layer` 两行，清晰标出 ZsRE 最佳策略，去除显著性星号与嵌套区间噪音；
  - Table 3 重建为单总体（Single-Layer AlphaEdit）4 行方向/尺度对照表，正文 §6.3 升格 40/40 模型相关尺度分离与 Eq. (8) 机制解释及 `BareOnly .107/.129`；
  - 删除半成品 `LOMO-Depth`（原 Table 16c 及正文对应句），删除 §6.4 未验证的小样本标注检查承诺；
  - 附录补齐 ROME/AlphaEdit 简洁推导、四句话双向重抽样算法、显式 ROS 公式。
- **明确拒绝的膨胀/偏题意见**（附理由）：
  - 拒绝新增实际编辑器值向量/正则化干预实验（属于物理机理后续工作，当前机制主张严格限定在选层打分所利用的信息）；
  - 拒绝新增 5/10/20 标签部署校准策略实验、额外模型/关系扩充、独立 100-prompt 新 bank、ROS 十组补跑及 ZsRE 语义重标（偏离主线或制造工程膨胀）；
  - 拒绝事后设定等价检验阈值（无预注册阈值反而引入主观任意性）。

### 4. 核心写作与语言风格改写对照（代表性改写）
1. **Abstract 去缩写与直入科学问题**：
   - 改前：`Its static variant, OpRank-Static, selects one reusable layer from 20 unlabeled reference prompts and raises the six-pair held-out CounterFact composite score H from 0.640 to 0.676... Normalized bare-key and coarse layer-scale variants perform comparably...`
   - 改后：`Its offline variant, OpRank-Static, selects a shared layer from 20 unlabeled prompts. On held-out CounterFact, it raises the average score across six model–editor pairs from 0.640 to 0.676, mainly by avoiding edits that fail on at least one evaluation criterion. Controlled comparisons show that layer-dependent response scales capture much of the benefit of editor-specific scoring.`
2. **Introduction 具体决策困境替代泛泛重要性陈述**：
   - 改前：`For a single-layer editor, choosing which layer to modify is central to meeting both goals.`
   - 改后：`For an editor that updates a single layer, each new request raises a practical question: should we locate a layer again or reuse one that worked before?`
3. **§6.3 机制发现去防御化与正面升格**：
   - 改前：把 Full vs. Simplified 放在审计清单式的密集括号与缩写里（`Key-AE`, `MeanSc`, `Unit`, `C0/C1/C2` 混排），读感像在辩解方法不够新。
   - 改后：以问题 `What Information Makes a Layer Reusable?` 统领，用单总体 4 行 Table 3 配合 40/40 模型相关分离（DeepSeek/Llama-3.1 `40/40` vs. Qwen3 `20/20`）与 Eq. (8) 投影能量解释，并补充 `BareOnly .107/.129` 证明尺度必须与跨语境/跨主体探针协同工作。

### 5. 实验筛选、删除与附录大幅精简
- **本轮新增实验**：0 项（全部实证与机制数据已完备且核验无误，严格执行“以高质量叙事与精简替代堆实验”）。
- **明确删除的冗余/半成品内容**：
  - 删除 `LOMO-Depth`（原 Table 16c 与正文对应句，彻底清除 579 缺失端点的半成品实验）；
  - 删除正文 §5.3 中的动态并列率统计（移入 Appendix A 一句）；
  - 删除 §6.4 未验证的「small labeled check」承诺；
  - 将附录由 **16 张表（全稿 24 页）** 精简合并为 **8 张零重复核心附表 + Figure 4（全稿 17 页）**：删除原 Table 6（压缩为一句话）、原 Table 8（合并入新 Table 8）、原 Table 9（r-ROME 收入新 Table 8 表注）、原 Table 12（时间信息完全由 Figure 4 + 内存段落承载）、合并原 Tables 13/14/15/16/19 冗余拆分。

### 6. 图表升级与视觉核查
- **Figure 1**（`scripts/make_phase47_figures.py` → `paper_ACL/figures/fig1_empirical_curves.pdf`）：移除相互竞争的 Early/Middle/Late 分段文字与竖线；增加干净的暖色 L0–3 区域高亮与虚线 L3/L4 边界，`L0–3` 标签置于虚线外侧 `x=4.3` 避免碰撞纵轴；三张子图对称标注 Spearman 相关系数 `ρ = +.518 / −.051 / +.862`。
- **Figure 2**（`scripts/make_phase45_figures.py` → `paper_ACL/figures/fig2_swap_decomposition.pdf`）：Panel (b) 由拥挤柱状图升级为清晰配对 **点-须置信区间图**，严格对齐 Round 6 精确 95% 区间（`[-.008, +.013]`、`[-.024, -.002]`、`[+.004, +.032]`）。
- **Table 1 / Table 2 / Table 3**：Table 1 优化四组信息分栏；Table 2 改为简洁 6 列含两行共享策略并去星号；Table 3 精简为单总体 4 行清晰对照；§6.2 保留简洁 5 列 Llama-3.1/ROME L1 vs. L23 正文对比小表。
- **全页视觉检查**：逐页检查渲染 PNG（Pages 1–17），0 遮挡、0 溢出、0 字体告警、排版均衡。

### 7. 编译与规范合规检查
- **编译结果**：`pdflatex + bibtex + pdflatex × 2` 返回 0，**0 Warnings / 0 Overfull `\hbox` / 0 Undefined refs / 0 Font warnings**。
- **精确页数**：全稿 17 页；**正文精确 8.00 页整**（Page 8 左栏 `y=[75.7, 775.2]`、右栏 `y=[74.4, 775.2]`，`Conclusion` 齐底结束于 Page 8 右栏底部，`Limitations` 起于 Page 9 左上 `y=73.6`）。
- **三项冻结文件 SHA-256 逐字节核验一致**：
  - `paper_ACL/acl.sty`: `19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de`
  - `src/locweak/phase21_oprank/oprank_frozen.py`: `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`
  - `data/phase21_oprank/multibank_manifest.json`: `f306e2a31ad45f5f3af22cc9135d2350a42110a7edb0ee0f1302921a6c9cd715`
- **匿名与泄露检查**：`pdftotext` 全文检查 0 身份/路径/内部阶段名/Strong-Fixed/LOMO-Depth 泄露（仅保留三处如实披露 GPT-J 历史边界）。

### 8. 本轮归档快照与提交
- **PDF 快照**：`paper_ACL/snapshots/phase49_round1_main.pdf`（SHA-256 `8b7412e83152912a8f9ac1207c0b883a7f34f3c75c465d8b1aafc47893128433`）。
- **LaTeX & 图表快照**：`paper_ACL/snapshots/phase49_round1_tex/`、`paper_ACL/snapshots/phase49_round1_figs/`。
- **Git Commit**：`c7d9df38f13148f0578a5186cb4da5abb2be1ff7`（`c7d9df3`）。

### 9. 独立审稿结果汇总（Step 3）
三位全新独立盲审（`gpt-6.3-astra · high`，`read_only`，三个独立 worktree，仅审阅 `paper_ACL/snapshots/phase49_round1_main.pdf`）已全部完成并清理 worktree，原文归档如下：
- **Reviewer A（知识编辑领域专家，科研创新性导向）**：`docs/phase49_r1_reviewer_a.md`
  - `Soundness 3.5 / Excitement 3.5 / Presentation 4.0 / Overall 3.5 (Borderline Accept) / Confidence 4`
- **Reviewer B（实证研究与机制分析专家，科学严谨性导向）**：`docs/phase49_r1_reviewer_b.md`
  - `Soundness 3.5 / Excitement 4.0 / Presentation 4.0 / Overall 3.5 (Borderline Accept) / Confidence 4`
- **Reviewer C（通用 NLP 研究者，整体科研价值与 Presentation 导向）**：`docs/phase49_r1_reviewer_c.md`
  - `Soundness 4.0 / Excitement 3.5 / Presentation 4.0 / Overall 3.5 (Borderline Accept) / Confidence 4`
- **本轮均值**：`Overall 3.50`（未达 $\ge 4.0$ 终止条件）；`Presentation 4.00`（三审全 4.0，较 P48-R6 +0.33）；`Excitement 3.67`（+0.17）；`Soundness 3.67`。

### 10. 三位审稿人核心收敛瓶颈（距离 4.0+ 的最后三道门槛）
1. **深度先验 vs. 编辑器响应尺度 + 诊断主次定位（A W1/E1、B M4/N3、C W1/N1）**：表 6 去二次深度趋势后相关由 `0.788` 降至 `0.182`，表 10 `Simplified`（`.675/.264`）与 `Full`（`.668/.268`）相近；三位审稿人一致追问“编辑器尺度究竟比简单深度先验多出多少策略收益”，并建议进一步明确以**层复用诊断与机制解析**为核心主线。
2. **早层响应尺度的具体机制路径（A W2/E2、B M1/N2）**：正文 §6.3 将 AlphaEdit 早层回避归因于低投影能量及双探针协同，但审稿人精准指出 $c_0 = (\mathbf{k}^{\text{bare}})^\top \mathbf{p}/(\lambda+\|\mathbf{p}\|^2)$ 同时受投影能量、bare-to-avg 对齐度与键范数影响，且正尺度缩放对 $T_\ell$ 和 $-B_\ell$ 方向相反、表 10 去掉 Spillover 影响极微，需要补齐 **投影能量/对齐度/$T$ vs $-B$ 排名变化分解** 与 **方向×尺度完整交叉控制（Projected×Unit、Projected×MeanSc、T-only/B-only）**，或据此精确校准表述。
3. **模型/关系敏感性与结论边界收紧（A W3/W4、B M2/M3/N1、C W2/W3/W4/N2）**：表 4 双向不对称 CI 跨零、表 9 ZsRE 下降约 83% 集中在 Llama-3.1/ROME（`0.042/0.051`），需补充逐关系/逐模型留一影响分析与多随机种子 Random 稳健性核验，并在主文更清晰地交代 `H` 与 `AM4/H3` 及分模型贡献。

### 11. Round 1 终止判定与下一步
- **终止判定**：`Overall Avg = 3.50 < 4.00`，不满足 Condition A；属于 Round 1，未达 Condition B/C；**自动进入 Phase 49 Round 2（Step 1 资深导师深度诊断与精修方案）**。

---

## Round 2

### 1. 起始论文版本与输入
- **起始论文 PDF**：`paper_ACL/snapshots/phase49_round1_main.pdf`（commit `c7d9df3`，17 页，正文精确 8.00 页整，Round 1 三位盲审均分 `3.50`，Presentation 全员 `4.0`）。
- **Step 1 资深导师完整诊断报告**：`docs/phase49_r2_advisor.md`（`phase49-r2-advisor`，`gpt-6.3-astra · high`，`read_only`，实地重建 19,600 扫描面板与 126,217 条合并端点缓存并复算全套分析包 A/B/C）。

### 2. 三份 R1 盲审意见总裁决（采纳 vs. 拒绝）
- **明确采纳并落地（零 GPU、零缺失端点，全部固化于 `results/phase49_r2/phase49_r2_summary.json`）**：
  - **分析包 A（深度先验与扫描校准基线）**：新增 `Relative preset`（`.641/.223`）、`Unit + early exclusion`（`.651/.177`，Full 仍显著领先 `+.017 [+.004,+.031]` / `+.091 [+.073,+.109]`）与有标签 `Scan-best`（`.668/.261`，与十组无标签 `OpRank-Static .668/.268` 两项配对区间均跨零）；计算 `MeanSc − Unit` 在 $\mathcal{C}_0$（`+.260 / +.215`）与 $\mathcal{C}_1$（`+.048 / +.176`，去 Llama 为 `+.007 / +.045`）；
  - **分析包 B（完整 2×3 方向×尺度交叉 + 排名路径 + 探针消融）**：在共同有效掩码上零 GPU 补齐 `Projected × Unit`（`.390/.085`）与 `Projected × Layer mean`（`.644/.306`），计算精确交互项区间（CF `-.009 [-.039,+.023]`，ZsRE `+.003 [-.021,+.026]`）；**彻底删除未实测的“低投影能量主导”物理归因**，代之以实测排名变化路径（Llama-3.1/CF 由 ROME 尺度切至 AlphaEdit 尺度时，L0–3 传递秩下降 `-.829` 而低溢出秩仅升 `+.020`，早层单提示胜票 `191/200 → 0`）；报告 $\mathcal{C}_2$ 探针消融（`Full .636/.307`、`T-only .634/.295`、`B-only .590/.128`、`Bare-T+B .476/.271`）与 $\mathcal{C}_0$ 上 `T-only` 退化（ZsRE Llama-3.1 在 6/10 组选末层 L31 导致均分降至 `.215`）；
  - **分析包 C（留一关系/留一模型影响分析 + 十组分模型拆解 + 精确事实纠偏）**：完成 10 个关系逐一剔除后完整重选（Global matching `[+.0002,+.0068]`，ROME→AE 损失 `[+.071,+.254]`，去 Llama `+.062`）；补全十组分模型 `H/Gen/Loc/Zero%` 与去 Llama 对比（CF/ZsRE 相反的 `Spec vs. ShAE` 偏好在去 Llama 后仍显著成立：`+.031 [+.017,+.044]` vs. `-.031 [-.051,-.010]`）；确认 Llama-3.1/ROME 占 ZsRE 主集至十组净下降的 **83.7%**；**纠正末层零分解释**（582/600 次末层编辑存在非零参数变化，零 Eff/Gen 源于值拟合时主语位置干预缺少后续注意力块）；补齐 `187/185` 筛选规则、ZsRE 仅 `14/27/16` 条基础正确 locality 提示稀疏性、Table 6 相关性定义、单次确定性 `Random` 的 100k/10-seed 边界说明与选择耗时盈亏平衡（21 次 resident / 2 次 streaming）。
- **明确拒绝的膨胀/高成本/偏题意见**：
  - 拒绝重跑独立样本 3,551 端点置换、17,050/9,126 缺失端点的全层 Random 重抽、新增多层编辑/新模型/实际 $\lambda$ 干预、以及构造独立 100-prompt 新 bank；同时因 0–3 号 GPU 当前正运行其他用户的在线 vLLM 服务，严格不干扰他人任务，按导师方案采用零缺失端点的完整零 GPU 证据链并彻底收紧物理机制表述。

### 3. 叙事升级与核心图表/表格精修
- **叙事主线升级（诊断优先）**：改写 Abstract、Intro、§5/§6 节标题（`Probing Layer Preferences with OpRank`、`When Does Layer Reuse Work?`）、§6.2–§6.3 与 Conclusion，将论文明确立意为**层复用条件、编辑器响应信息结构与代理失效诊断**；`Simplified ≈ Full` 与 `Scan-best ≈ OpRank-Static` 成为正面核心发现而非方法短板。
- **Table 2 & Table 3 升级**：Table 2 移除冲突底纹、统一按未舍入列最大值加粗，正面纳入 `Scan-best`、`ROS` 与 `Simplified`（十组 CF 列最大 **`.675`** 诚实加粗）；Table 3 升级为完整 6 行 **2×3 方向×尺度交叉表**。
- **Figure 1 & Figure 2 精修**：Figure 1 扩大三面板间距并使用 5 个清爽横轴刻度（`0,7,15,22,29` / `0,8,16,24,31` / `0,9,18,27,35`）；Figure 2 Panel (a) 去除重复 `ℓ̂_i` 符号，Panel (b) 升级为独立右对齐数值列的森林图（0 遮挡、0 裁切）。
- **附录精简整合（全稿仍保持 17 页、9 张核心附表 + Figure 4）**：新增紧凑 Table 12（深度先验与扫描校准基线），彻底清理重复审计用语（`zero mask discrepancies`、`zero missing endpoints`、`failure audit` 等），消除空白孤页（Figure 4 与 Tables 7–8 同页，Tables 11–12 同页）。

### 4. 编译、精确 8.00 页与合规验收
- **编译结果**：`pdflatex + bibtex + pdflatex × 2` 返回 0，**0 Warnings / 0 Overfull `\hbox` / 0 Undefined refs / 0 Font warnings**。
- **精确页数**：全稿 **17 页**；**正文精确 8.00 页整**（Page 8 左栏 `y=[74.4, 775.2]`、右栏 `y=[74.4, 775.2]`，`Conclusion` 齐底结束；`Limitations` 起于 Page 9 左上 `y=73.6`）。
- **三项冻结文件 SHA-256 逐字节核验一致** + **0 泄露检查通过** + **全页视觉核查通过**。
- **快照归档**：`paper_ACL/snapshots/phase49_round2_main.pdf`（SHA-256 `92782fdb5c306e9e9e72dc6a6fdaaa27f2ec21d0785ed7f014b61ff7d7ee4f7f`）、`phase49_round2_tex/`、`phase49_round2_figs/`。

- **Git Commit**：`bcf87fd3afd0dc1316a9b0b752dfb47d2825d29a`（`bcf87fd`）。

### 5. 独立审稿结果汇总（Step 3）
三位全新独立盲审（`gpt-6.3-astra · high`，`read_only`，三个独立 worktree，仅审阅 `paper_ACL/snapshots/phase49_round2_main.pdf`）已完成并清理 worktree，原文归档如下：
- **Reviewer A**：`Soundness 3.5 / Excitement 4.0 / Presentation 4.0 / Overall 3.5`（`docs/phase49_r2_reviewer_a.md`）
- **Reviewer B**：`Soundness 3.5 / Excitement 4.0 / Presentation 4.0 / Overall 3.5`（`docs/phase49_r2_reviewer_b.md`）
- **Reviewer C**：`Soundness 3.5 / Excitement 4.0 / Presentation 3.5 / Overall 3.5`（`docs/phase49_r2_reviewer_c.md`）
- **本轮均值**：`Overall 3.50`（**`Excitement 4.00`** 三审全 4.0，`Presentation 3.83`，`Soundness 3.50`）；自动进入 **Round 3**。

---

## Round 3

### 1. 起始论文版本与导师方案
- **起始论文 PDF**：`paper_ACL/snapshots/phase49_round2_main.pdf`（commit `bcf87fd`，17 页，正文精确 8.00 页整）。
- **Step 1 资深导师完整精修方案**：`docs/phase49_r3_advisor.md`（`phase49-r3-advisor`，`gpt-6.3-astra · high`，`read_only`，全零 GPU 核查 ZsRE 35,400 条端点、18 面板线性指派最优匹配上界与全套深度匹配尺度对照）。

### 2. 核心清零改写与零 GPU 固化实测（`results/phase49_r3/phase49_r3_summary.json`）
- **P0-1 彻底修复 ZsRE 归零算术与联合归零表**：核实全部 35,400 条端点最大误差 `0.000000`；`Loc = (m_1+m_2)/2 ∈ {0, 0.5, 1}`，清除原误句，补上 111 条共同 `Eff=Gen=1` 请求中 `63 vs. 30` 与 200 条中 `66 挽救 vs. 13 损失` 的配对证据，附录 Table 8(b) 补全互斥归零交叉计数与 `Loc` 分布；明示全部 400 条 ZsRE locality 提示均属同主体 `Relation_Specificity`。
- **P0-2 保频最优指派上界与 WilKE 原生域**：18 面板固定频率最优指派上界达 **$U=.183$**（关系内 `.120`，有效层数 `7.04`），实际有符号平均匹配收益（`+.003`）仅占 **1.5%**（关系内 **3.7%**），排除“选层塌缩”解释；WilKE 全层偏好 `+.092` 分解为前半层搜索域 `+.064` + 域内偏好 `+.029`；补原始 50 vs. 新增 50 两队列与历史 48 条 GPT-J 共同扫描。
- **P0-3 深度匹配响应尺度对照（零缺失端点！）**：两段尺度（L0–3 vs. L4+）恢复 `CF-Scan / CF-Conf / ZsRE-Conf` 增益的 **92% / 82% / 20%**；内部层 $\mathcal{C}_2$ 域内重拟合二次对数曲线分别得 `.565 / .640 / .322`（对照实测 `MeanSc .571 / .643 / .301`），四层块内残差置换（256 次）结果相近（`.565` Scan / `.298` ZsRE），如实披露全层拟合敏感性（`.048` 扫描差）并修正 `Scan C0 MeanSc−Unit` 为 `+.217`。
- **P0-4 叙事减负与细节清零**：Table 2 改为十组均值优先 + 三段清晰分组；Page 7 增设正式编号 **Table 3**（L1 vs. L23 含 `Votes, S, Gen, Loc, H, Zero%`）与 **Table 4**（2×3 方向×尺度）左右对称排布；统一全稿 `CF-Conf Spec−Fixed` CI 为 `[+.014,+.044]`；删除经验性 `matches`；补去 Llama-3.1/ROME 后三方均值（`.275/.282/.270`，两区间均跨零）、静态并列敏感性、Table 12 目标重选层说明与 ROME 键前向说明。

### 3. 编译、合规验收与快照提交
- **编译结果**：**0 Warnings / 0 Overfull `\hbox` / 0 Undefined refs**；全稿 **17 页**（正文 4 表 + 附录精确 10 表 + Figure 4）；**正文精确 8.00 页整**（Page 8 `y=[74.3, 775.2]`，Page 9 `Limitations` 起于 `y=73.6`）；三项冻结 SHA-256 一致；0 泄露；全页视觉核查通过。
- **归档快照与提交**：`paper_ACL/snapshots/phase49_round3_main.pdf`（SHA-256 `63725394741f5b18e72204cda58c57dd6cdf6d5a5c1d1f1b603280527641e6f0`），commit `6c6b5f9`（`6c6b5f9cd595587f1083d2a18b95374a07423123`）。

### 4. 独立审稿结果汇总（Step 3）
三位全新独立盲审（`gpt-6.3-astra · high`，`read_only`，三个独立 worktree，仅审阅 `paper_ACL/snapshots/phase49_round3_main.pdf`）已完成并清理 worktree，原文归档如下：
- **Reviewer A（KE 专家）**：`Soundness 4.0 / Excitement 3.5 / Presentation 4.0 / Overall 3.5`（`docs/phase49_r3_reviewer_a.md`）
- **Reviewer B（实证/机制专家）**：`Soundness 3.5 / Excitement 4.0 / Presentation 4.0 / Overall 3.5`（`docs/phase49_r3_reviewer_b.md`）
- **Reviewer C（通用 NLP / Presentation 专家）**：`Soundness 4.0 / Excitement 4.0 / Presentation 3.5 / Overall 3.5`（`docs/phase49_r3_reviewer_c.md`）
- **本轮均值**：`Overall 3.50`（未达 $\ge 4.0$ 终止条件）；**三大分维全部达到 `3.83`**（Soundness `3.83`，Excitement `3.83`，Presentation `3.83`）。

### 5. Round 3 反馈总结与下一步
- **重大认可**：ZsRE 算术修复成功（Soundness 从 3.50 跃升至 3.83，A 与 C 均给 4.0），保频最优指派上界（`U=.183 / 1.5%`）与 WilKE 原生域分解获三审高度赞扬！
- **剩余精准瓶颈**：
  1. **Table 8(b) 图注分母笔误（A、B、C 三审全员指出！）**：将 `Loc=.5` 全组（`n=71`）均分 `.484` 与 `Loc=1` 全组（`n=18`）均分 `.666` 误归于 43/12 条正分子集（正分子集真实均分约为 `.80` 与 `1.00`）；
  2. **原始三定位器在独立请求上的保频重排（A #1、B #1、C #1）**；
  3. **ZsRE 同主体异关系 locality vs. 异主体 Spillover 结构错位（A/B/C 共同指出）** 与 **§6.2–§6.3 叙事减负（C Presentation 3.5→4.0）** + 若干 Minor（表 5 最后一行拆行、表 9 引用修正、摘要加 `[0,1]` 范围、统一定义 `C0/C1/C2`）。
- **终止判定**：`Overall Avg = 3.50 < 4.00`；属于 Round 3，未达 Condition B（5 轮）；尚有明确可修复的 Table 8 分母错误与叙事/结构提升空间，自动进入 **Round 4（Step 1 资深导师深度诊断，同时评估边际收益与 Condition C）**。

---

## Round 4

### 1. 起始论文版本与导师方案
- **起始论文 PDF**：`paper_ACL/snapshots/phase49_round3_main.pdf`（commit `6c6b5f9`，17 页，正文精确 8.00 页整，Round 3 三项分维均达 `3.83`，Overall `3.50`）。
- **Step 1 资深导师完整精修方案**：`docs/phase49_r4_advisor.md`（`phase49-r4-advisor`，`gpt-6.3-astra · high`，`read_only`，全零 GPU 核查 126,217 条已缓存端点并挖掘 3 个 100% 完整独立留出原始定位器重排面板 + 全部 6 个 ZsRE-Conf Dynamic OpRank 面板）。

### 2. 核心修改与零 GPU 固化验证（`results/phase49_r4/phase49_r4_summary.json`）
- **P0-1 零缺失独立留出重排证据（§6.2 + Table 6(b)）**：全面普查 36 个留出原始定位器面板，定位 3 个零缺失完整面板（全在 `DeepSeek/AlphaEdit`）：`CF-Conf FiDAL` 真实匹配收益达 **`+.038 [+.009, +.067]`**（`U=.140`，`n=187`；关系内 `+.028`，与扫描期 `+.037` 高度一致），`ZsRE-Conf WilKE/FiDAL` 接近零（`-.004 / -.003`）；补齐全部 6 个 `ZsRE-Conf Dynamic OpRank` 完整面板（`+.001 [-.015, +.018]`，`U=.381`），并在 Limitations 坦诚说明 3/36 覆盖边界与单模型单编辑器属性。
- **P0-2 彻底修复 Table 8(b) 分母笔误与补全 ShAE 归零行**：明确区分 L1 全组 `Loc=.5/1`（`n=71/18`）含零均分 `.484/.666` 与正分子集（`n=43/12`）条件均分 `.799/.999`；增补 `6-Pair 10-Set ShAE (12k)` 完整 `Loc` 分布（`4047/4282/3671`）与互斥归零计数（`Only L=2691`、`Zero=7460`、`2691/7231=37.2%`）。
- **P0-3 全表统一统计口径与补齐高价值机制证据**：统一 Table 6(a) 共享请求自助法区间（`seed=202752`）、修正 `FiDAL M/U=3.4%` 与 `Dynamic OpRank Pref=+.126`，新增 18 面板双侧 Holm 置换检验（`min p_adj=.254`，`0/18`）；统一 Tables 10–13 双向自助法区间（`seed=202761`）；Table 5(c) 拆行 `Spec−Joint` / `Spec−ShAE` 并新增 Table 5(d) 连续早层截断敏感性（`Full .154 → L2+ .125 → L3+ .105 → L4+ .046 → L5+ .011 → L6+ .042`）；Table 12(c) 新增 ZsRE 十组 `ShAE − Spec/Dynamic/Fixed` 全六目标检验；Table 11(b) 补投影方向下早层 rank 降幅（`.447–.779`）；Table 14 补主参考集尺度直接迁移至十组（CF `.641/.641`、ZsRE `.302/.303`，四区间全跨零）。
- **P0-4 叙事减负与图表精修（回应 Reviewer C Presentation）**：重写精简 §6.2–§6.3，正面直述 ZsRE 同主体 `Relation_Specificity` 局部性与异主体 `Spillover` 的结构错位（附 App. B 词法重叠 `32/200` 与共享前缀 `2/400` 审计）；主文明确定义 $\mathcal{C}_0/\mathcal{C}_1/\mathcal{C}_2$；精修 **Figure 3**（`Input factor`、`Fit output vector`、`20 reference prompts`）；Table 2 去除 `same` 重复并显式标注 `OpRank-Static`、Table 3 改 `Votes/200`、修正正文 `ROS` 引用为 `App. Table 9`、§6.4 明示 `10.0–25.3 GiB` 缓存开销、App. B 列出 AlphaEdit 五条前缀与 SHA-256 构造细节。

### 3. 编译、合规验收与快照归档
- **编译结果**：**0 Warnings / 0 Overfull `\hbox` / 0 Undefined refs**；全稿 **18 页**（正文 4 表 + 附录 10 表 + Figure 4）；**正文精确 8.00 页整**（Page 8 `L=805.1, R=775.2`，`Conclusion` 齐底收尾；Page 9 首行即 `Limitations`）；三项冻结 SHA-256 一致；0 内部泄露；全页 PNG 视觉核查通过。
- **归档快照**：`paper_ACL/snapshots/phase49_round4_main.pdf`（SHA-256 `60e11f082e537d57e2b150fe813f6e6a2ce712bfa33dc49203d31cf57bef9dc1`）、`phase49_round4_tex/`、`phase49_round4_figs/`。
- **Git Commit**：`fa3ece89ef89e3c70056917a3b043d99d9f2667b`（`fa3ece8`）。

### 4. 独立审稿结果汇总（Step 3）
三位全新独立盲审（`gpt-6.3-astra · high`，`read_only`，三个独立 worktree，仅审阅 `paper_ACL/snapshots/phase49_round4_main.pdf`）已完成并清理 worktree，原文归档如下：
- **Reviewer A（KE 专家）**：`Soundness 3.5 / Excitement 3.5 / Presentation 4.0 / Overall 3.5`（`docs/phase49_r4_reviewer_a.md`）
- **Reviewer B（实证/机制专家）**：`Soundness 3.5 / Excitement 3.5 / Presentation 4.0 / Overall 3.5`（`docs/phase49_r4_reviewer_b.md`）
- **Reviewer C（通用 NLP / Presentation 专家）**：`Soundness 3.5 / Excitement 4.0 / Presentation 3.5 / Overall 3.5`（`docs/phase49_r4_reviewer_c.md`）
- **本轮均值**：`Overall 3.50`（`Soundness 3.50 / Excitement 3.67 / Presentation 3.83`）。

---

## Round 5（最终轮）

### 1. 起始论文版本与导师裁决
- **起始论文 PDF**：`paper_ACL/snapshots/phase49_round4_main.pdf`（commit `fa3ece8`，18 页，正文精确 8.00 页整）。
- **Step 1 资深导师完整精修方案**：`docs/phase49_r5_advisor.md`（`phase49-r5-advisor`，`gpt-6.3-astra · high`，`read_only`，零 GPU 全量核算部分识别界限、固定层跨请求相关、历史冻结八项族与现行七项族、以及 18 面板逐面板摘要）。
- **Condition C 裁决**：导师明确建议执行第 5 轮（最后一轮）零 GPU 科学精修，以吸收刚挖掘的严格部分识别新证据与清零全部口径偏差，并于 Round 5 盲审后无条件结束 Phase 49、交付最终版本。

### 2. 核心科学增补与零 GPU 独立复算固化（`results/phase49_r5/phase49_r5_summary.json`）
- **P0-1 Table 7 相关性口径彻底修正与补全**：明确区分 `Centered`（先减层均值再逐请求跨层 `.051`）、真正**固定层跨请求相关** `Fixed-Layer`（$\mathcal{C}_0$ `+.060 [.037,.083]`、`185/196` 有效层；$\mathcal{C}_2$ `+.053 [.030,.075]`、`162/166` 有效层；重排后 `.057/.051`）与**双中心化交互残差** `Interaction`（`.069/.069`）；清零全文 `within-layer` 误表述。
- **P0-2 十组 `Dynamic OpRank` vs. `OpRank-Static` 保频部分识别（§6.2 + Table 10(d)）**：直面交叉缓存缺失（`0/60` CF、`14/60` ZsRE 完整），基于 $H\in[0,1]$ 建立严格确定性上下界：在 `ZsRE-Conf` 十组均值 `+.0262 [+.0055,+.0470]` 中，**层频率变化严格解释至少 `65.5%`**（`F ∈ [+.0171, +.0260]`、`M ∈ [+.0002, +.0090]`），把 Finding 2 与 §6.2 形成严密闭环；同步报告主参考集精确分解（`-.0299 / +.0015`）。
- **P0-3 未完整确认集面板的部分识别新证据（§6.2 + App. C + Table 6(b)）**：在坚持 `3/36` 完整覆盖的同时，新增全 18 面板界限（CF `[-.077,+.058]`、ZsRE `[-.087,+.034]`）与 **`Llama-3.1/FiDAL` 同分配双编辑器方向反例**（任意 $[0,1]$ 补全下 `ROME` 恒负 `[-.277,-.037]`、`AlphaEdit` 恒正 `[+.016,+.018]`，去末层 101 请求仍保持异号；同时如实披露 `Qwen3/AlphaEdit` 为负 `[-.149,-.004]` 及共同支持敏感性）；Table 6(b) 完整列出 18 个扫描面板按模型排列的 `ROME M`、`AE M`、`AE−R` 差距与精确 Holm p 值（`.2538, .7548, .9504`）。
- **P0-4 口径清零与证据层级分层**：精确修正 `83.7%`（整对 `Llama-3.1/ROME`，含 9 次 L1 `75.8%` + 1 次 L2 `7.9%`）；Table 8(a) 给出 `77.5%` 精确加和分解（`+70.5295 − 37.5128 + 9.5824 = 42.5992`）；Table 8(b) 给出 L23 相对 L1 新增 112 条保留前缀中**至少 93 条（$\ge 83.0\%$）来自初始答错提示**，全文清除 `overwrites unrelated facts`；App. B 与 Table 9 完整分离原始八项冻结协议（含 20 请求监督校准 `.675/.463`）、现行七项 Holm 族（全七项精确 $p_{\mathrm{H}}$）与后续十组探索性敏感性；Table 2 重组为三段（Main 置左、Ten-set 置右、取消多余粗体并补入探索性 `Max-Mean` `.676/.272` 与 `.677/.275`）；Figure 3 图注补 Ferrari 实测得分 `.908 / .750`；Figure 4 图注首句前置预计算前提；重写 §6.2–§6.3 去审计化，Conclusion 给出面向实践者的三层清晰建议。

### 3. 编译、合规验收与快照归档
- **编译结果**：**0 Warnings / 0 Overfull `\hbox` / 0 Undefined refs**；全稿 **18 页**（正文 4 表 + 附录 10 表 + Figure 4，Pages 11–18 逐页平衡无半页空白）；**正文精确 8.00 页整**（Page 8 `L=805.1, R=775.2`，Conclusion 齐底收尾于第 553 行；Page 9 首行第 554 行即 `Limitations`，右栏首行即 `References`）；三项冻结 SHA-256 逐字节一致；Advisor §5.4 全部关键词/边界核查通过；全页 PNG 视觉核查通过。
- **归档快照**：`paper_ACL/snapshots/phase49_round5_main.pdf`（SHA-256 `649e7d2f1b379d9677558f5f32670dcde2108b938e32b6526cf3f5d540480d67`）、`phase49_round5_tex/`、`phase49_round5_figs/`。
- **Git Commit**：`200ffdb7af11c3f05a9a475e0701f780e3776890`（`200ffdb`）。

### 4. 独立审稿结果汇总（Step 3）
三位全新独立盲审（`gpt-6.3-astra · high`，`read_only`，三个独立 worktree，仅审阅 `paper_ACL/snapshots/phase49_round5_main.pdf`）已完成并清理全部 worktree，原文归档如下：
- **Reviewer A（KE 专家）**：`Soundness 4.0 / Excitement 3.5 / Presentation 4.0 / Overall 3.5`（`docs/phase49_r5_reviewer_a.md`）
- **Reviewer B（实证/机制专家）**：`Soundness 3.5 / Excitement 3.5 / Presentation 4.0 / Overall 3.5`（`docs/phase49_r5_reviewer_b.md`）
- **Reviewer C（通用 NLP / Presentation 专家）**：`Soundness 3.5 / Excitement 3.5 / Presentation 3.5 / Overall 3.5`（`docs/phase49_r5_reviewer_c.md`）
- **本轮均值**：`Overall 3.50`（`Soundness 3.67 / Excitement 3.50 / Presentation 3.83`）。

---

## Phase 49 全部五轮总览与最终版本选定

### 1. 五轮三审总表（15 次独立盲审全部给予 3.5 Borderline Accept，零拒稿）
| 轮次 | Commit | Reviewer A (S/E/P/**O**) | Reviewer B (S/E/P/**O**) | Reviewer C (S/E/P/**O**) | Avg S | Avg E | Avg P | **Avg Overall** |
|---|---|---|---|---|---:|---:|---:|---:|
| Round 1 | `c7d9df3` | 3.5 / 3.5 / 4.0 / **3.5** | 3.5 / 4.0 / 4.0 / **3.5** | 4.0 / 3.5 / 4.0 / **3.5** | 3.67 | 3.67 | 4.00 | **3.50** |
| Round 2 | `bcf87fd` | 3.5 / 4.0 / 4.0 / **3.5** | 3.5 / 4.0 / 4.0 / **3.5** | 3.5 / 4.0 / 3.5 / **3.5** | 3.50 | 4.00 | 3.83 | **3.50** |
| Round 3 | `6c6b5f9` | 4.0 / 3.5 / 4.0 / **3.5** | 3.5 / 4.0 / 4.0 / **3.5** | 4.0 / 4.0 / 3.5 / **3.5** | 3.83 | 3.83 | 3.83 | **3.50** |
| Round 4 | `fa3ece8` | 3.5 / 3.5 / 4.0 / **3.5** | 3.5 / 3.5 / 4.0 / **3.5** | 3.5 / 4.0 / 3.5 / **3.5** | 3.50 | 3.67 | 3.83 | **3.50** |
| **Round 5** | **`200ffdb`** | **4.0** / 3.5 / **4.0** / **3.5** | 3.5 / 3.5 / **4.0** / **3.5** | 3.5 / 3.5 / 3.5 / **3.5** | 3.67 | 3.50 | 3.83 | **3.50** |

### 2. 终止条件与最优版本选定
- **触发终止条件**：**Condition B（已完成全部 5 轮完整迭代）**，同时与导师 Condition C 研判完全一致——全部零 GPU 可解决的科学严谨性、口径一致性与排版问题已基本清零，冲击 `>= 4.0 Accept` 的核心硬瓶颈高度集中于需新跑 GPU 编辑的独立留出重排复验（`3/36` 面板外推缺口）。
- **最终推荐交付版本**：**Round 5（`200ffdb`，当前 `paper_ACL/main.pdf` 与 `paper_ACL/snapshots/phase49_round5_main.pdf` 字节一致）**。
  - 该版本彻底消除了 Round 2–4 的全部算术/定义瑕疵（ZsRE 归零算术、Table 8(b) 分母、Table 7 `Fixed-Layer` vs. `Centered` 口径、`83.7% = 75.8% + 7.9%`、`77.5%` 精确加和分解、ZsRE 错题前缀保留界限），补齐了十组 Dynamic vs. Static 部分识别界限（$\ge 65.5\%$）、Llama-3.1/FiDAL 跨编辑器异号界限、18 面板全量摘要与 7/8 项 Holm 证据层级分离，且达到严格 **8.00 页正文 + 18 页全稿 + 0 Warnings / 0 Overfull + 三项冻结哈希一致**。
- **人工接管后最值得优先处理的 2 项冲刺任务**：
  1. **GPU 释放后补跑代表性留出重排实验（冲击 4.0 的 #1 决定性动作）**：待 GPU 0–3 空闲后，在 `CF-Conf` 上对 3 模型 × 2 编辑器 × `FiDAL`/`CT`/`WilKE` 补齐缺失交叉端点（或按预抽样保频置换执行蒙特卡洛估计），彻底消除 `3/36` 覆盖缺口；
  2. **1 处微小文字修正（1 分钟手工修改）**：Round 5 Reviewer B M1 指出正文第 420–424 行将十组 `+.028` 增益直接挂接主参考集 Table 8 的 `77.5%` 零转正分解（建议改为明确引用十组 Table 12 的 `NZ +.024` 与主参考集 Table 8 的 `77.5%` 分开表述，并同步把 Table 6(a) 第二行拆成两行以彻底消除脚注依赖）。




