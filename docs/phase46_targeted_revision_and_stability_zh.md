# Phase 46：OpRank 论文机制补强、双向迁移与共同最优层实验及独立盲审日志

## 一、本轮任务概况与冻结核验

本轮（Phase 46）基于最新版论文与逐页导师批注稿 `OpRank_0732_Review.pdf`（全部 88 条批注），在保持 OpRank 方法、模型、数据集和主评价协议完全冻结的前提下，完成了两项补充实验、核心图表重绘、全文科研逻辑与英文精修，以及一轮全新独立盲审（Codex `gpt-6.3-astra · high`）与全部可修审稿意见的落地。

### 冻结文件 SHA-256 核验（全部未改动）

| 文件 | SHA-256 | 状态 |
|---|---|---|
| `paper_ACL/acl.sty` | `19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de` | 未改动 |
| `src/locweak/phase21_oprank/oprank_frozen.py` | `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5` | 未改动 |
| `data/phase21_oprank/multibank_manifest.json` | `f306e2a31ad45f5f3af22cc9135d2350a42110a7edb0ee0f1302921a6c9cd715` | 未改动 |

---

## 二、补充实验 A：双向编辑层迁移与共同最优层对照（纯 CPU 复用 19,600 端点缓存）

- **代码**：`src/locweak/phase46_experiments/analyze_exp_a_bidirectional_joint.py`
- **结果文件**：`results/phase46_experiments/exp_a_bidirectional_joint.json`
- **协议**：与 Table 4 保持 100% 一致的 Leave-One-Relation-Out（LORO）协议（100 条 CounterFact 请求、10 种关系、3 模型、2 编辑器；训练折在其余 9 个关系上按请求等权选层，测试在 10 个留出关系上按关系等权平均），并补充了“关系等权训练/关系等权测试”和“请求等权训练/请求等权测试”两项敏感性核验，以及**在每次按关系分层 bootstrap 抽样内重跑 9 关系选层**（re-selection bootstrap，2,000 次）与**固定 OOF 配对符号翻转检验**（10,000 次）。

### 2.1 四种 LORO 策略核心结果（已写入 Appendix Table 4）

| 模型 | Editor-Specific (R / AE) | Jointly Selected (R / AE) | Shared AlphaEdit (R / AE) | Shared ROME (R / AE) | ROME 借层损失 | AE 借层损失 |
|---|---:|---:|---:|---:|---:|---:|
| DeepSeek | .628 (.631 / .624) | .600 (.617 / .584) | .620 (.615 / .624) | .572 (.631 / .512) | $+.016$ | $+.112$ |
| Llama-3.1 | .574 (.590 / .558) | .521 (.521 / .520) | .543 (.529 / .558) | .404 (.590 / .219) | $+.061$ | $+.339$ |
| Qwen3 | .548 (.530 / .567) | .539 (.528 / .550) | .562 (.557 / .567) | .542 (.530 / .554) | $-.027$ | $+.012$ |
| **3 模型均值** | **.583 (.584 / .583)** | **.553 (.555 / .551)** | **.575 (.567 / .583)** | **.506 (.584 / .429)** | **$+.017$** | **$+.154$** |

- **加权敏感性**：关系等权训练/测试为 Spec `.587` / Joint `.549` / ShAE `.577` / ShR `.524`；请求等权训练/测试为 `.596` / `.566` / `.586` / `.518`，主要排序完全一致。
- **配对统计对照（3 模型均值）**：
  - `AlphaEdit 借层损失`：`+.154`（重选 95% CI `[+.029, +.240]`，固定 OOF $p=.0001$）；
  - `ROME 借层损失`：`+.017`（重选 95% CI `[-.031, +.096]`，固定 OOF $p=.460$）；
  - `双向不对称性 (AE loss - ROME loss)`：`+.138`（固定 OOF `[+.079, +.200]`, $p=.0001$；重选 95% CI `[-.002, +.205]`，微跨零）；
  - `Editor-Specific - Jointly Selected`：`+.030`（3/3 模型、20/30 折占优；固定 OOF `[+.010, +.050]`, $p=.0070$；重选 95% CI `[-.028, +.061]`）；
  - `Editor-Specific - Shared AlphaEdit`：`+.008`（重选 95% CI `[-.016, +.048]`，固定 OOF $p=.462$）；
  - `Editor-Specific - Shared ROME`：`+.077`（重选 95% CI `[+.015, +.120]`，固定 OOF $p=.0001$）。
- **分项机理与同层频率**：
  - 独立选层在 30 个模型×关系折中仅 **3/30** 选出同一层（全部在 Qwen3；DeepSeek 0/10，Llama-3.1 0/10）；
  - AlphaEdit 借用 ROME 早层时，**Eff（`.993→.759`）与 Gen（`.535→.384`）大幅下滑**（Llama-3.1 Eff `.990→.396`、Gen `.501→.193`），Loc 反而上升（`.923→.971`）；
  - ROME 借用 AlphaEdit 中层时，**Eff 上升（`.997→1.000`）且 Gen 提高（`.576→.637`）**，仅 **Loc 下降（`.874→.731`；Llama-3.1 `.864→.530`）**；
  - Joint 折中选层同时削弱了 ROME 的 Loc（`.874→.793`）与 AlphaEdit 的 Gen（`.535→.514`）。

### 2.2 Evaluation 原始未舍入辅助核验（Section 3.3）

| 选层策略 | Empirical LORO（有标签） | CF-Conf（主集 OpRank-Static） | ZsRE-Conf（主集 OpRank-Static） |
|---|---:|---:|---:|
| Editor-specific layers | .583 | **.676** | .319 |
| Shared AlphaEdit layer | .575 | .618 | **.357** |
| Shared ROME layer | .506 | .562 | .288 |

- **科学结论**：实验 A 支持“直接将 ROME 的层借给 AlphaEdit 会造成显著损失（尤其在 Llama-3.1 与 DeepSeek）”及“共同选层在三模型上点估计均低于分别选层”，但也诚实表明在有标签 LORO 与 ZsRE-Conf 主集上，**复用 AlphaEdit 层（ShAE）与分别选层接近甚至在 ZsRE-Conf 上更高**（因 DeepSeek 上 ROME 借用 AlphaEdit 的 L22 从 `.197` 升至 `.430`，而 Llama/Qwen 两编辑器本来就选同层）。因此，Finding 3 将结论准确限定为“跨编辑器借层可能代价高昂（尤其 AlphaEdit 借用 ROME 早层），由此激励检验编辑器相关信息能否改善选层”。

---

## 三、补充实验 B：AlphaEdit 响应尺度的跨参考提示集稳定性

- **代码**：
  - `src/locweak/phase46_experiments/run_exp_b_locate.py`（在 3 模型 × 2 数据集 × 10 组互斥 20-prompt 参考集上运行前向 replay，并 100% 校验 `bank_00_orig` 与多参考集 Full 选层一致性）
  - `src/locweak/phase46_experiments/run_exp_b_missing_edits.py`（仅补跑全部 60 组中唯一缺失的 51 个 `zsre_confirm / llama3.1 / alphaedit / L0` 真实编辑端点，先在 2 个已缓存 L0 端点上验证误差 `<1e-4`）
  - `src/locweak/phase46_experiments/analyze_exp_b_alphaedit_scale.py`
- **结果文件**：`results/phase46_experiments/exp_b_alphaedit_scale_summary.json`
- **候选层可用性核验**：全部 **60/60** 组额外参考集上，`Full`、`Key with AlphaEdit scale`、`Key with ROME scale` 候选层有效集合 **100% 完全一致**（DeepSeek 600/600、Llama-3.1 640/640、Qwen3 720/720）。

### 3.1 实验结果汇总（已写入 Appendix Table 13b）

| 数据集 / 模型 | 同层次数 | Key-AE 选层分布 | Key-ROME 选层分布 | Full $H$ (SD) | Key-AE $H$ (SD) | Key-ROME $H$ (SD) | W/T/L | $\Delta H$ [95% CI] | $p$ |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| CF-Conf / DeepSeek | 0/10 | L7(9), L5(1) | L2(8), L1(2) | .690 (.000) | .689 (.002) | .495 (.072) | 10/0/0 | $+.194$ $[+.141,+.248]$ | .0001 |
| CF-Conf / Llama-3.1 | 0/10 | L22(6), L6(4) | L0(6), L1(4) | .598 (.032) | .594 (.041) | .028 (.037) | 10/0/0 | $+.566$ $[+.516,+.613]$ | .0001 |
| CF-Conf / Qwen3 | 8/10 | L6(5), L5(4), L7(1) | L5(5), L6(5) | .616 (.028) | .629 (.003) | .629 (.003) | 1/8/1 | $+.000$ $[-.003,+.003]$ | .973 |
| **CF-Conf 均值** | **8/30** | — | — | **.635 (.012)** | **.637 (.013)** | **.384 (.019)** | **10/0/0** | **$+.253$ $[+.227,+.279]$** | **.0001 ($p_{\text{H}}{=}.0002$)** |
| ZsRE-Conf / DeepSeek | 0/10 | L25(4), L24/22/7(2) | L2(10) | .163 (.086) | .166 (.050) | .035 (.000) | 10/0/0 | $+.131$ $[+.091,+.173]$ | .0001 |
| ZsRE-Conf / Llama-3.1 | 0/10 | L20/22/23(3), L21(1) | L1(6), L0(4) | .530 (.007) | .519 (.015) | .011 (.010) | 10/0/0 | $+.508$ $[+.453,+.563]$ | .0001 |
| ZsRE-Conf / Qwen3 | 5/10 | L6(5), L7(4), L5(1) | L6(8), L5/7(1) | .213 (.003) | .213 (.007) | .212 (.007) | 4/5/1 | $+.002$ $[-.013,+.017]$ | .792 |
| **ZsRE-Conf 均值** | **5/30** | — | — | **.302 (.029)** | **.299 (.018)** | **.086 (.005)** | **10/0/0** | **$+.213$ $[+.187,+.240]$** | **.0001 ($p_{\text{H}}{=}.0002$)** |

- **科学结论**：
  1. 在固定 bare-key 输入方向下，切换为 AlphaEdit 自身响应尺度在 **两个数据集的全部 10/10 组参考集** 上稳定胜出（CF-Conf `+.253`，跨集范围 `[+.212, +.295]`；ZsRE-Conf `+.213`，范围 `[+.182, +.237]`；双数据集 Holm 校正均为 $p_{\text{H}}=.0002$）。
  2. 收益完全来自 DeepSeek 与 Llama-3.1（恢复 Eff 与 Gen：CF-Conf Eff `.625→.987`、Gen `.319→.555`；ZsRE-Conf Eff `.380→.820`、Gen `.194→.485`），而 Qwen3 两尺度选层几乎一致——与 Finding 3 完美呼应。
  3. 重要边界：跨 10 组额外参考集上，较简单的 `Key with AlphaEdit scale` 与完整 `Full OpRank-Static` 均值非常接近（CF-Conf `.637` vs `.635`；ZsRE-Conf `.299` vs `.302`），表明完整向量方向相对固定方向+编辑器尺度的增量贡献尚未确立，已在正文 §6.3 如实说明。

---

## 四、逐章节修改前后逻辑与语言精修总结

- **Abstract**：去除 `score` 重复与 `reusable shared` 冗余，明确 Finding 2 均值背后两编辑器符号相反，明确 held-out ZsRE 依赖参考提示。
- **Introduction**：修复开篇 Ferrari 例子语义（改为保持关于其他车的回答），补上 Finding 3 → Finding 2 的自然衔接，去重绝对数字，用 10 组参考集稳定性和 AlphaEdit 固定方向尺度结论收尾。
- **Related Work**：拆分超长分类句；将置换对比紧贴 Hase et al.、跨层输入向量对比紧贴 Yan et al.；修正过度因果表述（不再宣称两编辑器对比“孤立了单一更新规则因子”）。
- **Problem Formulation**：消除 `it` 指代歧义，分开定义 Static/Dynamic Oracle，删除与 Empirical Setup 重复的定义。
- **Empirical Study (§4)**：
  - Setup 补清 WilKE（ROME 试更新用于两编辑器）和 FiDAL（`down@1`）；
  - Finding 1 修正 `when optimized` 歧义；
  - Finding 2 对齐 Figure 2b 增量表述，将细碎分组数字移至 Appendix Table 5，并用 **Eq. (5) 凸组合上界**自然过渡至 Finding 3；
  - Finding 3 完整融入双向迁移不对称性、分项指标原因与共同最优层对照（同时保留 re-selection CI 含零与 ShAE `.575` 参照）；
  - Empirical → Method 过渡删去打断叙事的 0.573 vs 0.580，以试编辑成本（1,500–1,800 次）和释义/局部性需求直接引出 OpRank。
- **Method (§5)**：简化 Eq. (7) 后局部系数与启发式边界说明；消除 ROME 单位响应重复描述；明确 §5.1 理论 $a/(\lambda+a)$ 针对平均键 $\bar{\mathbf{k}}_\ell^{\mathrm{A}}$ 而 §6.3 尺度对照匹配原提示键；将 Spillover 准确界定为 proxy；重写 §5.3 为方法主语。
- **Evaluation (§6)**：
  - §6.2 补充 CF-Conf 上两编辑器不同收益来源（ROME 提升 Loc `.825→.951`，AlphaEdit 提升 Gen `.522→.551` 且 Loc `.957→.924`），拆分 ZsRE 两模型与三模型总体比较；
  - §6.3 按三大机制问题（输入向量交换、响应尺度与方向含实验 B 与 ROME 稳定性、Transfer 与 Spillover 坦诚交代非一致受益项）重构；
  - §6.4 消除与子集混写，补充 ZsRE 10 组范围 `.242–.286`（全部低于 Random `.295`）与主集投票 vs 均分敏感性；
  - §6.5 删除 `zero online cost`，明确 3.84 s 为驻留因子下的增量选层耗时。
- **Conclusion / Limitations / Ethics**：收束至严格第 8 页底，消除 `while how well` 生硬句型，区分 GPU 峰值张量显存与磁盘因子大小，简化伦理段重复枚举。
- **Figures & Appendix**：
  - 重绘 Figure 1（完整标注 `AlphaEdit favors middle layers` / `ROME favors early layers` / `Similar layer rankings`，零曲线遮挡，caption 说明分区均值与 DeepSeek L5 峰值）与 Figure 3（`Reuse L1 without online selection`）；
  - 升级 Appendix Table 4（含双向迁移、Joint、ShAE、ShR 及全部配对区间）、Table 5（拆半改为与正文一致的 Within-Rel.，补充 4 位小数 CI 下界 `+.0002` 与平均绝对面板效应 `.020`）、Table 9（列头标明有效样本范围）、Table 11（放大字号清晰区分离线与在线单位）、Table 13（扩展为 Panel a ROME 方向稳定性 + Panel b AlphaEdit 尺度稳定性，采用紧凑频次格式）；
  - Appendix C 补充最终层 `L-1` 全零机制解释（主语末 token 位于最后一块无后续注意力传递到预测位）及去 `L0-L3` 敏感性分析，澄清 100k 抽样收敛的 Finding 2 类内 `p=.053` 与 `4,241/17,217`（无 KL 过滤）精确计数；Appendix D 按三主题分段并纳入跨编辑器静态复用汇总。

---

## 五、独立盲审（`phase46-acl-blind-review`, `gpt-6.3-astra · high`）评语与采纳情况

### 5.1 盲审评分与结论
- **Soundness**: `3 / 5`
- **Excitement / Significance**: `3 / 5`
- **Overall**: `3 / 5`（**ACL Findings**，尚低于 ACL Main 录用线）
- **核心肯定**：研究问题定义清晰、19,600 次全层扫描极具信息量、Eq. (5) 分解透明、Table 13 诚实呈现正负机制结果；所有主结果数字均可复现。

### 5.2 采纳 vs. 未采纳清单

| 类别 | 审稿意见 | 处理决定 | 原因说明 |
|---|---|---|---|
| **P0.1–P0.4** | 收窄 Related Work 单因子因果表述、Finding 3 双向不对称/分别选层结论、Intro/Conclusion 尺度归因、§6.3 Transfer/Spillover 平衡呈现 | **全部采纳** | 显著提升科学严谨性，使每条主张严格匹配实证证据。 |
| **P1.1–P1.13, P1.15–P1.21** | 修复全部末位四舍五入偏差（`+.155→+.154`, `.051→.050`, `.214→.213`, `.564→.563`, `.280→.279`, `.296→.295`, `.183→.182`），核实 `4,241/17,217`（原始扫描精确值），补充 `L-1` 全零解释、去 `L0-L3` 敏感性、平均绝对匹配效应 `.020`、WikiCF 探索性匹配 `+.026 (p=.0024)`、GPT-J→DeepSeek 模型筛选披露、ZsRE 10 组区间 `.242–.286`、增量耗时界定等 | **全部采纳** | 逐项在原始数据核实无误后落地，消除一切末位舍入与口径歧义。 |
| **P2.1, P2.3–2.6, P2.8–2.14** | 逐句去冗余、去审计口吻、优化 Table 4/6 信息排布与 §6.4 开头 | **全部采纳** | 同步提升了英文流畅度并腾出正文空间。 |
| **P1.14（修改图内文字）** | 建议把 Figure 1 内 `AlphaEdit favors middle layers` 改写为更长的 `AlphaEdit has a higher middle-band mean` | **部分采纳（在 caption 与 App. C 澄清）** | 图内空间有限，加长文字会破坏双栏排版与留白；在 Figure 1 caption 中直接点明 `Callouts summarize band means (DeepSeek AlphaEdit's peak is L5)` 并在 App. C 补充去 `L0-L3` 反转分析，兼顾视觉简洁与科学精确。 |
| **P2.7 / P2.15 / P2.16（简化 Fig. 3、拆表 Table 13、移走 Fig. 4）** | 若正文缺空间可把 Figure 4 移至附录，或进一步简化 Figure 3/Table 13 | **未采纳** | 经精修后正文已严格控制在 8 页且 0 Overfull，保留 Figure 4 在第 8 页与 §6.5 同页呈现效率对比更直观；Figure 3 与 Table 13 视觉审查清晰无重叠。 |

---

## 六、最终编译验收与仍存核心科研局限

- **最终编译**：[main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/main.pdf)（共 18 页，**正文严格止于第 8 页 line 548，Limitations 始于第 9 页 line 549**，0 Warnings，0 Overfull `\hbox`，0 未解析引用）。
- **最关键的结构性局限（无法靠文字修改解决，决定是否冲击 ACL Main）**：
  1. **缺少单层逐层预测验证**：尚未在全层扫描上直接检验 Transfer / Spillover / $S_\ell$ 在控制层深度先验后对单层 Gen / Loc / $H$ 的逐层相关性；
  2. **缺少“简单早层规避/深度先验”基线对照**：鉴于去 `L0-L3` 会反转 AlphaEdit 早中层均值差，审稿人质疑 AlphaEdit 响应尺度的大部分收益是否主要来自规避极早层（`L0-L3`），需与 `min_layer` / 简单深度缩放对比；
  3. **完整 OpRank 相对较简 `Key-AE` 尺度的增量价值未定**：10 组参考集上 `Key-AE`（`.637` / `.299`）与 `Full`（`.635` / `.302`）均值几乎持平；
  4. **外部泛化与基线范围**：仍限于 3 个 7–8B 模型、英文单层独立秩一编辑，且缺少小预算有标签编辑器专属校准基线及匹配超参的受控编辑器对照。
