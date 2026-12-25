# Phase 48：三位独立 ACL 审稿人联合评审与最终论文迭代日志

## 累计评分表

| Round | Reviewer A (KE专家) | Reviewer B (实证/机制) | Reviewer C (通用NLP) | Average | Soundness Avg. | Excitement Avg. | Presentation Avg. | 核心变化 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Round 1 | 待评 | 待评 | 待评 | — | — | — | — | 衔接 Finding 3 与 Table 3 的 40 组早层选层机制；厘清 ROME 规则 vs. 事后选层；修正响应尺度干预及 Holm 术语；优化 Abstract/Conclusion 与 F2→F3 过渡；正文严控 8 页整 |
| Round 2 | — | — | — | — | — | — | — | — |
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

### 5. 三位独立审稿人评审意见（等待回传）
- `phase48-r1-reviewer-a`（知识编辑领域专家）：待完成
- `phase48-r1-reviewer-b`（实证研究与机制分析专家）：待完成
- `phase48-r1-reviewer-c`（通用 NLP 研究者）：待完成
