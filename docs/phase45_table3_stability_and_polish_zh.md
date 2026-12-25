# Phase 45：Table 3 机制稳定性实验、科研逻辑重构与 ACL 论文逐句精修日志

## 一、任务背景与冻结边界

本轮（Phase 45）基于 Phase 44 提交基线（`79f2017`）与 82 处逐页审阅批注，在**严格保持方法、模型、数据划分和主实验结果冻结**的前提下，完成了三项核心工作：

1. **新增机制稳定性实验**：在 10 组互斥的 20 条无标签 ZsRE 参考提示集上验证 Table 3 中 `ZsRE-Conf / ROME` 的 `Full OpRank-Static` vs. `Rescaled swap` 差异是否稳定。
2. **重构 Empirical Study 与机制分析逻辑**：优化 Finding 1 → Finding 2 → Finding 3 的逻辑递进，并按真实实验证据重组 Table 3 与 §6.3。
3. **全文英文精修、图表排版优化与独立 ACL 审稿**：逐节消除防御性写作、实验审计报告式表达和超长复杂句，完成独立 ACL 审稿并落地全部可行的 P0/P1/P2 修订。

### 冻结文件 SHA-256 核验（全部未改动）

| 文件 | SHA-256 | 状态 |
|---|---|---|
| `paper_ACL/acl.sty` | `19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de` | 未改动 |
| `src/locweak/phase21_oprank/oprank_frozen.py` | `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5` | 未改动 |
| `data/phase21_oprank/multibank_manifest.json` | `f306e2a31ad45f5f3af22cc9135d2350a42110a7edb0ee0f1302921a6c9cd715` | 未改动 |

---

## 二、新增实验：Table 3 `ZsRE-Conf / ROME` 十组参考提示集稳定性验证

### 2.1 科学动机

在主参考提示集（`bank_00_orig`）下，Table 3 中 `ZsRE-Conf / ROME` 出现了一项看似支持“输入向量方向本身有显著增益”的现象：
- `Full OpRank-Static` 得分 `0.320`，选层为 `L2 / L23 / L7`（DeepSeek / Llama-3.1 / Qwen3）；
- `Rescaled swap` 得分 `0.235`，选层为 `L2 / L1 / L7`；
- 二者差值 $\Delta H = +0.0849$（95% CI `[+0.0620, +0.1082]`，$p = .0001$），**100% 来自 Llama-3.1 上 L23 → L1 的跳变**（`0.487 → 0.232`），且在主集上 L23 仅以 `5/20` 票（领先亚军 2 票）险胜。

因此，必须检验该方向性差异是稳健机制，还是单组 20 条提示投票的偶然结果。

### 2.2 实验设计与工程核验

- **代码实现**：
  - `src/locweak/phase45_stability/run_zsre_table3_stability.py`（纯前向 replay，复用已有 ROME/AlphaEdit 因子，不执行额外编辑）
  - `src/locweak/phase45_stability/analyze_zsre_table3_stability.py`（关联缓存中的 `zsre_confirm` + `rome` 200 条测试请求完整端点）
- **参考提示集**：复用已冻结的 `multibank_manifest.json` 中 ZsRE 主集（`bank_00_orig`）+ 10 组互斥的 20 条无标签参考提示集（`bank_01`–`bank_10`），不接触任何测试主体。
- **工程一致性与完整性校验**：
  - `bank_00_orig` 上 `Full`、`Swap`、`Rescaled swap`、`Key with editor scale` 与既有主实验缓存 **100% 完全一致**；
  - `bank_01..10` 上 `Full` 选层与此前多参考集缓存 **100% 完全一致**；
  - 所有 3 个模型 × 11 组参考集下 `Full`、`Rescaled swap`、`Key with editor scale` 选出的全部层均命中已有 `zsre_confirm` 完整 200 请求编辑缓存（**0 缺失端点**）。
- **原始结果文件**：
  - `results/phase45_stability/zsre_table3_stability_{deepseek-llm-7b-base,llama3.1,qwen3-8B}.json`
  - `results/phase45_stability/zsre_table3_stability_summary.json`

### 2.3 实验结果汇总（已写入 Appendix Table 13）

| 模型 | 选层一致率（10 组） | Full 选层序列（`bank_01..10`） | Rescaled swap 选层序列（`bank_01..10`） | Full 均票 (领先幅) | RS 均票 (领先幅) | Full $H$ (SD) | RS $H$ (SD) | $\Delta H$ [95% CI] | 双侧 $p$ |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| *主参考集（3 模型均值）* | *2/3* | *`L2 / L23 / L7`* | *`L2 / L1 / L7`* | *5.3 (1.7)* | *5.7 (2.0)* | *.320* | *.235* | *$+.0849$ $[+.062, +.108]$* | *.0001* |
| DeepSeek-LLM-7B-Base | 9/10 | `3,1,2,2,2,1,2,2,2,1` | `3,1,3,2,2,1,2,2,2,1` | 7.5 (2.6) | 7.1 (2.3) | .2171 (.0294) | .2186 (.0281) | $-.0015$ $[-.0072, +.0042]$ | .602 |
| Llama-3.1-8B-Instruct | 9/10 | `1,1,1,1,1,1,2,1,1,1` | `1,1,1,1,1,1,1,1,1,1` | 6.0 (2.8) | 6.9 (3.8) | .2335 (.0051) | .2318 (.0000) | $+.0017$ $[-.0036, +.0071]$ | .559 |
| Qwen3-8B | 7/10 | `6,4,5,6,6,6,6,6,7,6` | `6,4,5,6,6,6,7,5,4,6` | 5.5 (2.1) | 6.3 (3.1) | .2524 (.0131) | .2503 (.0159) | $+.0021$ $[-.0080, +.0120]$ | .679 |
| **3 模型均值（10 组）** | **25/30 (83.3%)** | **Llama 上 L23: 0/10** | **Llama 上 L23: 0/10** | **6.3 (2.5)** | **6.8 (3.1)** | **.2343 (.0079)** | **.2336 (.0093)** | **$+.0008$ $[-.0034, +.0048]$** | **.728** |

- **10 组参考集逐组差值分布**：$\Delta H \in [-0.0050, +0.0180]$，1 胜、6 严格平局、3 负，跨集标准差 $0.0063$。
- **核心科学结论**：
  1. 在 10 组独立参考提示集上，Llama-3.1 上 `Full` 有 9/10 选 L1、1/10 选 L2（**0/10 选 L23**），`Rescaled swap` 10/10 选 L1（**0/10 选 L23**）。
  2. `Full` 与 `Rescaled swap` 在 30 个模型×提示集单元格中有 **25/30 选层完全一致**，平均编辑质量几乎完全相同（`0.234` vs. `0.234`，$\Delta H = +0.0008$，$p = .728$）。
  3. **结论判定**：Table 3 主参考集上 ROME 在 `ZsRE-Conf` 的方向性收益**无法在不同参考提示集间复现**，不能作为“输入向量方向独立带来显著收益”的机制主张，必须诚实收缩该主张并在正文 §6.3、Limitations 与 Appendix Table 13 中明确交代。

### 2.4 额外缓存核验（零新增 GPU 成本）

1. **Appendix A 五项对照候选集一致性核验**：在唯一存在 `<100%` 有效条目的单元格（Qwen3 / CounterFact / AlphaEdit，716/720）上，将全部五项对照（含探索性 `Key with ROME scale`）统一限制在公共 716 个条目后，所有五项对照的选层完全不变（`L7, L6, L6, L5, L5`）。
2. **Finding 2 类内（within-relation）编辑器差值统计口径核验**（10,000 次配对重采样，保持跨模型/编辑器/定位器共享请求 ID）：
   - 固定 donor 频率 bootstrap（与 sign-flip 检验 $p = .052$–$.057$ 对应同一统计量）：95% CI `[-0.0003, +0.0316]`（跨零）；
   - Plug-in bootstrap（每次重采样重估类内 donor 频率，对应 Fig. 2b 与 Table 5 的绘制口径）：95% CI `[+0.0020, +0.0267]`。
   已在 Appendix B 与 Appendix C 中清晰区分两种口径，避免正文与附录统计口径冲突。

---

## 三、Finding 2 与 Finding 3 的科研逻辑演化（修改前后对比）

| 维度 | 修改前（Phase 44） | 修改后（Phase 45） |
|---|---|---|
| **Finding 2 主张定位** | 倾向将动态定位器的平均收益概括为几乎完全来自整体层偏好，正文同时把 ROME 与 AlphaEdit 的匹配差异展开过多，容易喧宾夺主，也易被质疑对 AlphaEdit 的小幅正差值（`+.018`）轻描淡写。 | 明确收束为 **“The three tested selectors gain little on average from matching layers to requests.”**（所测三种动态定位器平均而言从请求-层匹配中获益很小：`+.003`，跨 18 组 0/18 Holm 显著），同时在正文简洁交代编辑器差异（ROME `-.013` vs. AlphaEdit `+.018`，但该差值主要在初始 50 条上出现，新 50 条上几乎消失，且去掉 FiDAL 后缩至 `+.010`）。 |
| **Figure 2 视觉重心** | `Average` 放在柱状图最底部，视觉上先看到 ROME/AlphaEdit 分化再看到均值。 | 重绘 Figure 2b，将加粗的 **`Average`** 置于最上方并用水平分割线与下方按编辑器拆分开，图例统一为 `Global matching`，一眼锚定平均匹配增益极小的核心发现。 |
| **Finding 2 → Finding 3 过渡** | 两节之间缺少明确的逻辑承接句，读起来像两条并列的实证现象。 | 在 Finding 2 末尾加入自然承接：既然三种动态定位器主要依赖整体层偏好而非逐请求匹配，那么**能否为整个模型复用同一个层？** 由此自然引出 Finding 3：**层是否可复用取决于编辑器本身**。 |
| **Finding 3 叙事与边界** | LORO 跨编辑器迁移数字堆叠较多，且反向迁移在 Qwen3 ROME 上存在反例未在正文中轻点。 | 提炼出“层质量与编辑器更新规则强耦合”的主线（Llama-3.1 上 ROME 偏好早层 `.612`、AlphaEdit 偏好中层 `.459`，跨层秩相关 $\rho = -.051$；LORO 将 ROME 最优层用于 AlphaEdit 导致 Llama-3.1 从 `.558` 暴跌至 `.219`、DeepSeek 从 `.624` 降至 `.512`），同时如实点出反向迁移的 Qwen3 例外（`though not on Qwen3`）以及移除极早层 `L0-L3` 后相关性回升的现象。 |
| **Implications for Method Design** | 偏总结式罗列三条发现。 | 浓缩为清晰的两步设计推导：① 低开销静态单层复用值得优先探索；② 选层信号必须直接来自编辑器自身更新规则（而非脱离编辑器的模型内知识探测），无缝衔接到 §5 OpRank。 |

---

## 四、Table 3 与 §6.3 最终能够可靠支撑的机制结论

按照实证证据强度，重组后的 Table 3 与 §6.3 形成四层清晰结构：**Swapping input vectors → Response scale at fixed direction → Vector direction on ZsRE-Conf → Transfer and Spillover**。

### 4.1 能够可靠支撑的结论
1. **交换编辑器输入向量会直接重现另一编辑器的选层，并在 `CF-Conf` 上造成严重退化**：将排层向量替换为另一编辑器的输入向量（`Swap vectors`）在全部 held-out 设定上选出与另一编辑器完全相同的层，在 `CF-Conf` 上使 ROME 从 `.714` 降至 `.597`、AlphaEdit 从 `.639` 降至 `.411`（$p_{\text{H}} = .0005$）。
2. **对于 AlphaEdit，匹配编辑器自身的原提示响应尺度即使在固定方向下也能显著改善选层**：
   - 将交换后的向量逐层重缩放至当前编辑器的原提示响应尺度（`Rescaled swap`）可在 `CF-Conf` 的 5/6 组合上恢复原层与原性能（ROME `.714`、AlphaEdit `.641`）；
   - 直接固定输入方向为原始 prompt key，仅将响应尺度从 ROME（$c_0 \approx 1$）切换为 AlphaEdit 自身尺度，即可使 AlphaEdit 在 `CF-Conf` 上从 `.409` 提升至 `.611`、在 `ZsRE-Conf` 上从 `.088` 提升至 `.323`（均 $p = .0001$）。（同时诚实说明：在 `CF-Conf` 上固定方向控制项 `.611` 仍略低于 Full OpRank-Static 的 `.639` 和 Fixed 的 `.615`。）
3. **Transfer 与 Spillover 共同决定选层，且二者缺一不可**：在 `CF-Conf` 上去掉 Transfer 会使 AlphaEdit 暴跌（`.639 → .328`），去掉 Spillover 会使 ROME 明显下降（`.714 → .637`）；在 `ZsRE-Conf` 上去掉 Spillover 会使 AlphaEdit 在 Llama-3.1 上从 L23 跳至 L31（`.519 → .004`），反而拖垮 Eff 与 Gen。因此两者是通过共同塑造选层来影响整体编辑质量，而非单一对应某一子指标。

### 4.2 必须收缩、不可过度宣称的结论
1. **不宣称 ROME 的输入向量方向在 `ZsRE-Conf` 上具有稳健增益**：主参考集上 `Full (.320)` vs. `Rescaled swap (.235)` 的差异来自 Llama-3.1 单一组合的 5/20 票险胜（L23 vs. L1）；在 10 组独立 ZsRE 参考集上，二者 25/30 选层一致、L23 在 Llama-3.1 上 0/10 出现、平均得分完全持平（`.234` vs. `.234`, $p = .73$）。
2. **不宣称 `OpRank-Static` 在 `ZsRE-Conf` 上稳健超越 `Dynamic OpRank` 或 `Random`**：正文 §6.2 与 §6.4 明确交代主集上 `OpRank-Static` 相对 `Random`（`.295`, $p_{\text{H}}=.089$）和相对 `Dynamic OpRank`（`.290`, $p_{\text{H}}=.100$）均未通过 Holm 显著性检验，且在 10 组替代 ZsRE 参考集上降至 `.268`，低于 `Dynamic OpRank`（`.294`）与 `Random`（`.295`）。
3. **明确标注 Eq. (7) 的启发式桥梁**：在 §5 Eq. (7) 后明确写出：$g_\ell(q \mid x)$ 在被编辑矩阵输出处给出精确的相对激活幅度比，但直接用 $g_\ell$ 跨层排序来代理泛化与局部保持是一种忽略 $\|\mathbf{v}_\ell\|$ 与下游传播的启发式近似。

---

## 五、逐章节关键英文精修对比（Before / After）

| 章节 | 修改前问题（Before） | 修改后精修（After） | 改进要点 |
|---|---|---|---|
| **Abstract** | `existing dynamic selectors` 范围偏宽；机制句过长且把 ROME 方向与 AlphaEdit 尺度混在一起。 | `three dynamic selectors`；`Ablations show that matching AlphaEdit's layer-wise response scale improves layer selection even when the input direction is fixed.` | 准确限定实证范围，机制结论严格匹配 Table 3 + Table 13 证据。 |
| **Introduction** | 部分句子超过 35 词，存在多重从句与破折号嵌套；贡献列表偏“审计总结”口吻。 | 拆分长句为主谓宾短句（15–25 词为主）；围绕单一问题 *Can we identify effective editing layers directly from the editor's update rule?* 自然展开四段递进叙事。 | 降低阅读负荷，强化 ACL 主会故事线。 |
| **Related Work** | 偏逐篇罗列文献，缺少与本文视角的清晰对比。 | 按 *Model-centric localization*、*Trial-edit and gradient selection*、*Static presets and operator geometry* 三脉络组织，直接引出“忽略编辑器更新结构”的研究空白。 | 叙事紧扣核心命题。 |
| **Empirical Study (§4)** | 缩写 `CT` 首次出现未展开；efficacy-only oracle 归因模糊；Finding 2 标题过泛；缺少与 Finding 3 的衔接。 | 首次展开 `Causal Tracing (CT)`；澄清 efficacy-only oracle 为本文全层扫描所得（`cf. Datta et al.`）；收紧 Finding 2 标题并加入 Finding 2 → 3 过渡句；明确 Qwen3 ROME 反向迁移例外。 | 逻辑连贯，归因准确，去除防御式括号堆砌。 |
| **Method (§5)** | Eq. (7) 直接跳到跨层排名的启发式假设未显式声明；符号解释略冗长。 | 在 Eq. (7) 后增补一句简洁的机制界定：`ranking layers by g_\ell for generalization and locality is a heuristic that omits \|\mathbf{v}_\ell\| and downstream propagation.` 保留公式排版清洁无溢出。 | 增强数学严谨性与透明度。 |
| **Evaluation (§6)** | 曾存在 `ZsRE-Conf / ROME` 把 `Swap (.398)` 与 `Rescaled swap (.235)` 混淆比较的 prose bug；§6.3 重复罗列 Table 3 数字；§6.4 未点出 ZsRE-Conf 主集 $p_{\text{H}}=.100$ 与 10 集均值 `.268`。 | 修正 §6.3 比较逻辑，严格区分 `Swap (.398)`、`Full (.320)` 与 `Rescaled swap (.235)`，引入 10 集稳定性结果；§6.4 如实给出 $p_{\text{H}}=.100$ 及 `.268` vs `.294/.295`；§6.1 补齐 CF-Conf 有效样本范围（187–200）及 WilKE 使用 25-step ROME trial updates。 | 消除唯一 P0 文本错误，提升统计透明度与可读性。 |
| **Conclusion & Limitations** | Conclusion 略长且带分号长句；Limitations 中未记录 10 集 ZsRE ROME 稳定性边界。 | Conclusion 精炼至 2 短段（严格止于第 8 页底部）；Limitations 新增 *Reference prompts and evaluation metrics*，诚实总结 ZsRE 提示集敏感性与前缀匹配局部性边界。 | 严格满足 ACL 8 页正文规范，首尾呼应。 |
| **Appendix** | 残留内部工程词（`sign audit`, `evaluation-replay median`, `grids`, `slots`）；Page 15 右栏大面积留白；未明示 plug-in bootstrap 与 7 项对照家族来源。 | 全部替换为标准学术表达；Tables 7 & 8 合并为双栏并排 `table*[t]`，彻底消除 Page 15 留白；新增 Table 13 完整呈现 10 集稳定性结果；澄清 plug-in bootstrap 与 Holm 检验族构成。 | 视觉布局与审稿级细节全面达标。 |

---

## 六、图表与排版更新汇总

1. **Figure 1 (`paper_ACL/figures/fig1_empirical_curves.pdf`)**：重新调整三条子图注释（`AE favors middle`, `ROME favors early`, `Similar rankings`）位置至曲线下方空白区，彻底消除对实测曲线与阴影误差带的遮挡。
2. **Figure 2 (`paper_ACL/figures/fig2_swap_decomposition.pdf`)**：通过 `scripts/make_phase45_figures.py` 重绘，将 `Average` 置顶加粗并加水平分割线，图例更新为 `Global matching`，零重叠、零裁切。
3. **Appendix Tables 7 & 8 与 Table 13**：Tables 7 & 8 并排放入 Page 15 顶部消除空白栏；Table 13 置于 Page 17 下半页展示完整 10 集 `ZsRE-Conf / ROME` 稳定性数据。
4. **最终编译验收**：
   - 页数：总计 17 页；**正文（§1–§7 Conclusion）严格结束于第 8 页底部（line 545）**，**Limitations 严格起始于第 9 页顶部（line 546）**；
   - 日志：`0` LaTeX Warnings、`0` Overfull `\hbox`、`0` 未解析交叉引用（66 个标签、32 篇参考文献、Tables 1–13、Figures 1–4 全部连续正确）。

---

## 七、独立 ACL 审稿结果与后续修补记录

本轮在完成初稿修改后，调用了全新只读会话 Codex（`gpt-6.3-astra · high`，任务 ID：`phase45-acl-independent-review`），直接审阅编译后的 `paper_ACL/main.pdf` 与相关结果文件。

### 7.1 审稿评分与总体评价
- **Soundness**: `3.5 / 5`
- **Excitement**: `3.5 / 5`
- **Overall**: `3 / 5`（稳健达到 ACL Findings 水平，处于 Main Conference 边界）
- **核心肯定**：
  - 全文 66 处交叉引用、32 篇文献及 Tables 2/3/10/12/13 全部聚合数值均可在舍入精度内核对一致；
  - 新增的 10 组 `ZsRE-Conf / ROME` 稳定性实验诚实有效，避免了过度宣称方向性机制；
  - 科研故事主线清晰、方法极简无训练无试编辑、英文流畅可读。

### 7.2 审稿意见落地情况（全部可修 P0/P1/P2 已完成并重编译核验）

| 优先级 | 审稿指出问题 | 处理状态与落实位置 |
|---|---|---|
| **P0** | §6.3 原文在 ZsRE-Conf / ROME 段把 `Swap (.398)` 和 `Rescaled swap (.235)` 的比较关系写混，且将 `Full vs Rescaled swap` 误写为泛指“two controls”。 | **已修复**：重写 §6.3 *Vector direction on ZsRE-Conf*，明确区分 `Swap (.398)` 与 `Full (.320) → Rescaled swap (.235)`，清晰点名 `Full and Rescaled swap`，并把 AlphaEdit 正向尺度结论与 ROME 不稳定方向结论彻底分开。 |
| **P1** | Abstract 与 Finding 2 标题应明确限定为“所测三种动态定位器”；§4.1 首次出现 `CT` 需展开，efficacy-only oracle 需明确来源。 | **已修复**：`abstract.tex`、`empirical.tex` 全面更新。 |
| **P1** | §5 Eq. (7) 到跨层打分之间的启发式桥梁应显式写明。 | **已修复**：`method.tex` Eq. (7) 后明确补充省略 $\|\mathbf{v}_\ell\|$ 与下游传播的启发式界定。 |
| **P1** | §6.1 需说明 CF-Conf 有效样本区间（187–200）及 WilKE 对两编辑器均用 25-step ROME trial updates；§6.4 需点出 ZsRE-Conf 主集 $p_{\text{H}}=.100$ 与 10 集 `.268` 低于 Dynamic `.294` / Random `.295`。 | **已修复**：`evaluation.tex` 与 `appendix.tex` 同步补充。 |
| **P1** | Table 3 caption 需声明对照仅改选层、不改编辑器；Figure 4 caption 需说明均值为未舍入逐模型中位数平均。 | **已修复**：`evaluation.tex` 对应 caption 已更新。 |
| **P2** | Figure 1 注释遮挡局部曲线；Page 15 右栏空置；Appendix 残留工程术语（`sign audit` 等）及统计协议细节待补全。 | **已修复**：Figure 1 重绘无遮挡；Appendix Tables 7 & 8 并排排版消除留白；Appendix A/B 术语与 bootstrap/Holm 家族说明已清理补全。 |

### 7.3 仍存在的结构性局限（无法仅靠文字修改消除，需知悉）
1. **单层得分验证空白**：Table 3 与 Table 12 验证了去除 Transfer / Spillover 对最终选层和 $H$ 的影响，但尚未在全部层上直接检验 Transfer / Spillover 与各层真实 Gen / Loc 的逐层相关性。
2. **跨数据集与跨模型泛化不均衡**：主要显著增益集中在 CounterFact 与 Llama-3.1 上；ZsRE 上收益高度依赖 Llama-3.1 且对 20 条参考提示集敏感，同时最终三模型组合是在探索性实验后确定的（已在 Appendix B 与 Limitations 中如实披露）。
3. **缺少小预算有标签编辑器感知校准基线**：正文仅包含 20-edit 的 LGA（梯度基线）及 Appendix 的 50-request 跨半折全层校准，未引入 5–20 条带标签试编辑的编辑器专属校准基线。
4. **范围边界**：目前限于英文事实知识、单层秩一独立编辑（非多层/批量/连续编辑），且 ZsRE 局部性沿用 EasyEdit/FiDAL 的原输出前缀保留定义；耗时基准不含一次性全层协方差/零空间因子构建时间（均已在 Limitations 中明确说明）。
