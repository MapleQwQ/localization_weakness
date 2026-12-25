# Phase 48：三位独立 ACL 审稿人联合评审与最终论文迭代日志

## 累计评分表

| Round | Reviewer A (KE专家) | Reviewer B (实证/机制) | Reviewer C (通用NLP) | Average | Soundness Avg. | Excitement Avg. | Presentation Avg. | 核心变化 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Round 1 | 3.5 | 3.5 | 3.5 | **3.50** | 3.83 | 3.83 | 4.00 | 衔接 Finding 3 与 Table 3 的 40 组早层选层机制；厘清 ROME 规则 vs. 事后选层；修正响应尺度干预及 Holm 术语；优化 Abstract/Conclusion 与 F2→F3 过渡；正文严控 8 页整 |
| Round 2 | 待评 | 待评 | 待评 | — | — | — | — | 补齐两项 P0 核心实验（19,600 编辑逐层验证 Table 7 + 零缺口受限候选层与同协议静态探针对照 Table 15）；闭合 ZsRE 分编辑器与层分布分解；补充 GPT-J/ROS/WikiRec 透明度；Abstract 降密度、Table 3 增 Change 列、区分 Context Transfer 与 c₀ |
| Round 3 | — | — | — | — | — | — | — | — |

---

## Round 1

### 1. 当前版本与快照
- **PDF 快照**：`paper_ACL/snapshots/phase48_round1_main.pdf`（SHA-256: `10f3f5889012...`；与当前 `paper_ACL/main.pdf` 逐字节一致）
- **LaTeX 快照**：`paper_ACL/snapshots/phase48_round1_tex/`
- **版面与冻结校验**：共 18 页，正文严格 8 页整（Conclusion 止于第 8 页第 576 行，Limitations 始于第 9 页第 577 行）；0 warnings、0 overfull、0 unresolved refs；`acl.sty`、`oprank_frozen.py`、`multibank_manifest.json` SHA-256 与冻结基线完全一致。

### 2. 本轮修改的科研逻辑
基于 Phase 47 终稿与 Phase 48 Section VI 的四项核心检查，在不新增实验、不改动冻结方法与核心主线的前提下，完成以下精准修正：
1. **建立 Finding 3 与 Table 3 的自然机制桥梁（§6.3）**：核验 Table 13(b) 原始数据确认，在 DeepSeek 与 Llama-3.1 两个模型、两个数据集共 40 组额外参考集运行中，`Key with ROME scale` 全部（40/40）选入 L0–3，而 `Key with AlphaEdit scale` 全部（40/40）避开 L0–3；在 Qwen3 上两种尺度均选 L5–7 且得分几乎一致。将该机制联系简洁写入 §6.3，与 Finding 3 的极早层迁移风险形成前后呼应。
2. **厘清 ROME 更新规则与基于 ROME 编辑结果的事后选层（Abstract / Intro / Finding 3）**：消除“when ROME selects very early layers”的歧义表述，改为“layers selected for ROME” / “ROME's strongest layers / training optimum”，严格区分编辑器本身与 LORO 事后选层。
3. **平滑 Finding 2 到 Finding 3 的逻辑过渡（§4.2）**：以“If a single layer can be reused across requests, a natural next question is whether it can also be reused across editors.”承上启下，统摄跨请求复用与跨编辑器复用两条线。
4. **修正响应尺度干预与统计术语准确性（§6.3 / Table 3 / App. B）**：
   - 将“keeping Transfer, Spillover, and static voting unchanged”改为“keeping the contextual probes, ranking rule, and static voting unchanged”，避免暗示 Transfer/Spillover 数值不变；
   - 删除无外部预注册记录支撑的 `pre-registered` 与 `pre-specified`，改为客观准确的 `fixed Holm families from our evaluation script` 与 `five main controls`；
   - 在 §5.1 明确 `editor response` 为 `a local signed coefficient`。
5. **完善 Abstract 与 Conclusion 的核心边界表达**：补充 Finding 2 跨编辑器方向相反的异质性（`with opposing effects across editors`），并如实写明 ZsRE 主参考集胜过预设层而十组额外参考集落后于动态选择与 Random。

### 3. 修改前后的关键英文句子对照
- **Abstract（F2 & F3 & ZsRE）**：
  - *Before*: `we find that three dynamic localizers gain little on average from matching layers to individual requests (0.475 vs. 0.472). Reusing ROME's selected layers for single-layer AlphaEdit can be costly, particularly when ROME selects very early layers... On held-out ZsRE, the relative performance of static and dynamic selection depends on the reference prompts.`
  - *After*: `we find that three dynamic localizers gain little on average from matching layers to individual requests (0.475 vs. 0.472), with opposing effects across editors. Reusing layers selected for ROME on single-layer AlphaEdit can be costly, particularly when ROME favors very early layers... On held-out ZsRE, static selection improves over presets on the main reference set, but trails dynamic selection and Random across ten additional reference sets.`
- **Empirical Finding 2 → 3 过渡（§4.2）**：
  - *Before*: `This motivates deployable shared-layer selection and raises the question of whether a layer chosen for one editor transfers to another.`
  - *After*: `If a single layer can be reused across requests, a natural next question is whether it can also be reused across editors.`
- **Mechanism Scale Intervention（§6.3）**：
  - *Before*: `while keeping Transfer, Spillover, and static voting unchanged.`
  - *After*: `while keeping the contextual probes, ranking rule, and static voting unchanged.` + 新增：`The selected layers explain this gap: on DeepSeek and Llama-3.1, the ROME scale picks layers 0--3 in all 40 runs across both datasets, whereas the AlphaEdit scale always avoids them, restoring efficacy and generalization. On Qwen3, both scales pick layers 5--7 and yield nearly identical scores, mirroring Finding 3.`
- **Statistical Terminology（App. B / Table 3）**：
  - *Before*: `retain the pre-registered Holm families` / `five pre-specified controls`
  - *After*: `use the fixed Holm families from our evaluation script` / `five main controls`

### 4. 本轮补充实验
- 无新增实验（按 Section V/VI 原则，先以文本与机制连贯性修改提交首轮三盲审，待审稿人与导师综合评估后再决定是否开展排除 L0–L3 的 Table 13(b) 缓存分析）。

### 5. 三位独立审稿人评审意见与评分汇总
- **Reviewer A（知识编辑领域专家，`phase48-r1-reviewer-a`）**：Soundness **4.0** / Excitement **3.5** / Presentation **4.0** / **Overall 3.5（Borderline Accept）** / Confidence **4.5**。完整原文见 `docs/phase48_r1_reviewer_a.md`。
- **Reviewer B（实证研究与机制分析专家，`phase48-r1-reviewer-b`）**：Soundness **3.5** / Excitement **4.0** / Presentation **4.0** / **Overall 3.5（Borderline Accept）** / Confidence **4.5**。完整原文见 `docs/phase48_r1_reviewer_b.md`。
- **Reviewer C（通用 NLP 研究者，`phase48-r1-reviewer-c`）**：Soundness **4.0** / Excitement **4.0** / Presentation **4.0** / **Overall 3.5（Borderline Accept）** / Confidence **4.0**。完整原文见 `docs/phase48_r1_reviewer_c.md`。
- **Round 1 三人均值**：Overall **3.50 / 5**，Soundness **3.83**，Excitement **3.83**，Presentation **4.00**（尚未达到 Condition A 的 4.0/5 门槛；三位审稿人高度一致指出两项核心可解决的科学缺口与透明度/表述改进空间，已派发第四位 Codex 资深博士生导师综合裁决）。

### 6. 资深博士生导师综合建议
- 完整原文归档于 `docs/phase48_r1_advisor.md`。
- 核心裁决：仅新增两项 P0 机制验证（① 受限候选层 `C1=L4+` / `C2=L4..L-2` 下的响应尺度与同协议静态控制；② 19,600 次扫描矩阵上的逐层行为相关性验证），拒绝 P3 项（全面 editor-matched WilKE、超参数干预、新增模型/多层/连续编辑）；同步闭合 ZsRE 的 Finding 2 分解解释、恢复 GPT-J/ROS/WikiRec 简洁透明披露，并优化 Abstract 密度与 Table 3 可读性。

### 7. Round 1 → Round 2 决策清单

| 具体问题 | 来源 | 对应章节 | 优先级 | 是否采纳 | 修改方式 | 是否补实验 | 理由 |
|---|---|---|---|---|---|---|---|
| 排除 L0–3 及末层后响应尺度是否仍具选层价值 + 同协议静态 `Bare-T`/`Mean-scale`/`Bare-only` | A/B/C 共识 | §6.3, App. A/D Table 15 | P0 | **采纳** | 单次前向重放 + 补齐 2,090 个留出集稀疏端点，零缺口报告 `C0/C1/C2` | 是（实验一） | 三人头号共同关切，直接区分极早层规避、层尺度与上下文探针 |
| `T↔Gen` / `-B↔Loc` / `S↔H` 逐层及去层均值相关性验证 | A/C 必要, B 可选 | §6.3, App. C Table 7, Limitations | P0 | **采纳** | 零编辑前向提取 100 条扫描请求信号，与 19,600 真实编辑对齐 | 是（实验二） | 闭合从局部代数到真实行为及 Static 优于 Dynamic 的核心证据链 |
| GPT-J 四模型历史汇总、`ROS` / `WikiDataRecent` / `KE Avg.` 透明度与 ZsRE 主集分词复核 | A/B/C 共识 | §6.1, App. B | P0 | **采纳** | 复用既有 JSON 精准披露，不补新实验 | 否 | 消除模型筛选与省略比较的选择性报告疑虑 |
| 用 Finding 2 与分编辑器分解闭合 ZsRE 十组反转 | C #3, B Minor 7 | §6.2, App. D | P1 | **采纳** | 拆分 ROME vs AE（.234/.285 vs .302/.303）并给缺失供体保守界（≥64% 来自层分布） | 否 | 直接用自身诊断闭合全篇故事 |
| Abstract 降密度、区分 `Context Transfer` vs 跨编辑器复用、提前定义 `c_0`、Table 3 增 `Change` 列 | A/B/C 表达建议 | Abstract, §1, §2, §4, §5, §6.3 | P1–P2 | **采纳** | 精简冗余小数，优化表头与术语一致性 | 否 | 提升通用 NLP 读者可读性并稳控正文 ≤ 8 页 |
| 全面 editor-matched WilKE、修改 λ/阈值、参考集大小搜索、多层/连续编辑 | A/B/C 扩展 | — | P3 | **拒绝** | 保持冻结协议与单层秩一边界 | 否 | 超出本轮 2 项实验上限与论文范围 |

---

## Round 2

### 1. 当前版本与快照
- **PDF 快照**：`paper_ACL/snapshots/phase48_round2_main.pdf`（SHA-256: `1c5b9b77c6e8...`；与当前 `paper_ACL/main.pdf` 逐字节一致）
- **LaTeX 快照**：`paper_ACL/snapshots/phase48_round2_tex/`
- **版面与冻结校验**：共 19 页，正文严格 ≤ 8 页（Conclusion 止于第 8 页第 565 行，Limitations 始于第 8 页第 566 行并延续至第 9 页）；0 warnings、0 overfull、0 unresolved refs、0 匿名泄露；三项冻结文件 SHA-256 不变。

### 2. 本轮新增的两项核心实验（动机、方法、结果与结论）
- **实验一：受限候选层（`C0=0..L-1`, `C1=4..L-1`, `C2=4..L-2`）与同协议静态机制对照**
  - 代码与产物：`src/locweak/phase48_experiments/run_exp1_restricted_replay.py`、`run_exp1_missing_edits.py`、`analyze_phase48_round2.py`、`results/phase48_experiments/phase48_round2_summary.json`（66/66 银行前向 parity 通过，21/21 留出补点 parity `<1e-4`）。
  - 核心结果（三模型 × 10 组互斥参考集，AlphaEdit）：
    - **受限尺度增益**：在 `CF-Conf` 上排除 `L0–3` 使 $\Delta_{\text{scale}}$ 由 `+0.253 [+0.226, +0.280]` 降至 **`+0.044 [+0.023, +0.065]`**（10/10 胜出，$p=.0001$；配对降幅 `+0.209`；100 条扫描集上由 `+0.220` 降至 `+0.021 [-0.010, +0.053]`）；在 `ZsRE-Conf` 上 **`+0.176 [+0.152, +0.200]`** 仍保留（10/10 胜出，$p=.0001$），因 ROME 尺度在 DeepSeek/Llama 上仍塌缩至 L4；同时排除末层 `L-1`（`C2`）结果几乎不变（`+0.042` / `+0.174`）。
    - **层均尺度 vs 完整方向**：固定裸键方向并用银行平均尺度 `Mean-scale` 替代逐提示 $c_0$，十组均分达 `0.644`（CF-Conf）与 `0.300`（ZsRE-Conf），与 Full（`0.635` / `0.302`）持平，证实完整投影方向增量有限。
    - **严格同协议静态探针验证**：即使在排除 `L0–3` 与 `L-1` 的 `C2` 上，仅把两个前缀探针换为裸 $c_0$（`Bare-T`）仍使 AlphaEdit 显著下降 **−0.159**（CF-Conf）与 **−0.036**（ZsRE-Conf，均 $p=.0001$）；静态 `Bare-only` 塌缩至 `0.214`/`0.216`。证明**编辑器层级响应尺度与上下文探针的结合是核心机制来源**。
- **实验二：19,600 次真实全层编辑上的逐层行为相关性验证**
  - 代码与产物：`src/locweak/phase48_experiments/run_exp2_layer_validation.py`、`results/phase48_experiments/phase48_round2_summary.json`。
  - 核心结果（6 组模型×编辑器均等加权，10,000 次共享请求 bootstrap）：
    - **层均 Spearman 相关**：`T ↔ Gen` 达 **`+0.626 [+0.538, +0.677]`**（`L4+` 为 `+0.704`），`-B ↔ Loc` 达 **`+0.537 [+0.482, +0.578]`**（`L4..L-2` 为 `+0.541`），综合分 `S ↔ H` 达 **`+0.799 [+0.721, +0.817]`**（ROME `+0.801`，AE `+0.798`），且在排除极早层后仍为 **`+0.807`**、同时排除极早层与末层后仍为 **`+0.788`**（6 组全在 `+0.51` 至 `+0.96` 之间）。
    - **去层均值后的请求内残差相关**：`S ↔ H` 仅为 **`+0.051 [+0.020, +0.087]`**（`L4+` 为 `+0.054`），直接从第一性原理解释了为何静态复用可持平或超越逐请求动态选择。

### 3. 本轮三位独立审稿人评审意见（等待回传）
- `phase48-r2-reviewer-a`（知识编辑领域专家）：待完成
- `phase48-r2-reviewer-b`（实证研究与机制分析专家）：待完成
- `phase48-r2-reviewer-c`（通用 NLP 研究者）：待完成
