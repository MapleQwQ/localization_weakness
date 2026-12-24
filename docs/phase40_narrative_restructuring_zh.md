# Phase 40：OpRank 论文整体叙事重构、英文精修与附录精简（ACL 2027 中文修改记录）

## 一、本轮核心目标与冻结边界

本轮围绕 **Editor-Aware Layer Selection（“Where to edit depends on how you edit”）** 对 ACL 2027 论文进行了整体叙事重构、章节重排、低成本缓存核验、图表升级、附录大幅精简与逐段英文精修。

冻结项核验（SHA-256 与前期完全一致）：
- `paper_ACL/acl.sty`: `19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de`
- `src/locweak/phase21_oprank/oprank_frozen.py`: `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`
- 未进行任何新的方法迭代、模型替换或大规模 GPU 实验。

---

## 二、核心科研故事重构与章节结构调整

### 2.1 新标题与核心主线
- **新标题**：*Where to Edit Depends on How You Edit: Layer Selection from Rank-One Update Rules*
- **核心科研逻辑**：
  1. 知识编辑耦合了“在哪里编辑”和“如何更新权重”两个决策。
  2. 19,600 次全层扫描揭示：预设层与现有定位器竞争、仅看 `Eff` 时静态/动态 Oracle 差距为零而综合指标 `H` 仍有 0.164 差距、测试的动态定位器平均请求匹配收益极小，且**有效编辑层高度依赖具体编辑器**（如 Llama-3.1 上将 ROME 所选层迁移至单层 AlphaEdit 使 `H` 从 0.558 降至 0.219）。
  3. 提出 **OpRank**，直接从秩一编辑器的更新规则 $\Delta W_\ell = \mathbf{v}_\ell \mathbf{d}_\ell^\top$ 中构造编辑前可计算的响应 $g_\ell(q \mid x) = \mathbf{d}_\ell(x)^\top \mathbf{k}_\ell(q)$，衍生 **Transfer** 与 **Spillover** 排名信号。
  4. 结合 Finding 2，离线在 20 条无标签参考提示上投票得到可复用编辑层 **OpRank-Static**（零在线选层成本），并保留 **Dynamic OpRank** 作为同评分规则的逐请求对照。
  5. Evaluation 优先展示整体有效性、**编辑器更新规则的机制消融（提升至 §6.3 与正文 Table 3）**，再将 Static vs. Dynamic 作为补充研究问题（§6.4）与计算效率分析（§6.5）。

### 2.2 章节编号重排
1. Introduction（含 Figure 1）
2. Related Work（提前至 Intro 之后，精简至约 250–300 词，明确区分 Hase et al.、WilKE、FiDAL、LGA 与 Yan et al.）
3. Problem Formulation
4. Empirical Study: How Layer Choice Depends on the Editor（含 Table 1、Figure 2）
5. Method: OpRank（含 Figure 3）
6. Evaluation（6.1 Setup、6.2 Effectiveness + Table 2、6.3 Editor Update Rule + Table 3、6.4 Per-Request Selection、6.5 Efficiency + Figure 4）
7. Conclusion
8. Limitations & Ethical Considerations
9. Appendix（A–D 四节，9 张表 + 1 张图，压缩至 5.5 页）

---

## 三、低成本缓存补充核验结果

全部核验均直接基于冻结缓存完成，无新增 GPU 编辑：

1. **Eff vs. H Oracle Gap（Empirical 100，19,600 次编辑）**
   - 仅优化 `Eff`：`Fixed` 均值为 `0.987`（5/6 组合达 `1.000`，Llama/AlphaEdit 为 `0.920`），`Static Oracle` 与 `Dynamic Oracle` 在 6/6 组合上均为 **`1.000`**，**Eff Oracle Gap = `0.000`**。
   - 优化综合质量 `H`：`Fixed` 均值为 `0.580`（600 次预设编辑中有 **211 次 `H=0`**，其中 191 次在全部改写上失败），`Static Oracle` 为 `0.620`，`Dynamic Oracle` 为 `0.784`，**H Oracle Gap = `0.164`**。
   - 科学价值：直接解释为何早期偏重 `Eff` 的工作（Hase et al., 2023）认为固定层接近最优，而综合泛化与保持后选层空间依然显著。

2. **Plurality Voting vs. Mean Normalized Score（Empirical 100，20 条参考提示缓存）**
   - 在 CounterFact 参考提示集上，两种聚合规则在 **6/6** 模型—编辑器组合中选择**完全相同的层**（DeepSeek L2/L7、Llama-3.1 L1/L24、Qwen3 L6/L7），均得 `H = 0.599`，配对差值 `Δ = 0.000`（95% CI `[0.000, 0.000]`）。
   - 跨全部 4 个数据集参考提示集共 **19/24** 组合一致（差异出现在 WikiCF Llama R/AE、WikiRec Qwen AE，以及 ZsRE Llama R [L23 vs. L1] 与 Qwen R [L7 vs. L6]）。已移除原 Limitations 中“未比较投票与均值聚合”的过时表述。

3. **分编辑器消融核验（CF-Conf & ZsRE-Conf，Table 3 & Appendix Table 11）**
   - CF-Conf `OpRank-Static`（Full `H`: ROME `.714` / AlphaEdit `.639`）：
     - Remove Transfer：ROME `.000`，AlphaEdit `+.311*`
     - Remove Spillover：ROME `+.077*`，AlphaEdit `-.004`
     - Swap vectors（raw）：ROME `+.117*`，AlphaEdit `+.228*`
     - Rescaled swap：ROME `.000`，AlphaEdit `-.002`；Rescaled key：ROME `+.004`，AlphaEdit `+.028`
   - ZsRE-Conf `OpRank-Static`（Full `H`: ROME `.320` / AlphaEdit `.317`）：
     - Swap vectors（raw）使 AlphaEdit 下降 `+.061*` 但使 ROME 反而上升 `-.078*`；尺度匹配后 ROME 仍损失 `+.085*` / `+.093*`。
   - 科学边界：准确将核心机制定位在**编辑器响应尺度（response scaling）**与双信号的编辑器不对称贡献，不夸大向量精确方向的普遍不可替代性。

4. **独立 r-ROME 缓存核验（等模型、等数据集均值，Appendix Table 10）**
   - `CF-150`：`OpRank-Static = .709` vs. `Fixed = .673`（`+.036, p=.0014`），`Dynamic = .663`。
   - `CF-Conf`：`OpRank-Static = .712` vs. `Fixed = .668`（`+.045, p=.0001`，三模型全胜：DeepSeek `.739/.683`、Llama `.738/.663`、Qwen `.660/.657`），`Dynamic = .687`。
   - `ZsRE-Conf`：`OpRank-Static = .194` 低于 `Fixed = .244`（`-.050, p=.0059`），`Dynamic = .264`，`Random = .382`（因 r-ROME 静态投票选了极早层 `L2/L1/L0`）。已在正文 §6.2 与 Appendix Table 10 中如实独立报告，不再藏于 `r-ROME + AlphaEdit` 宏平均内。

5. **删除 6B 替换模型与 ROS 历史过程**
   - 全文彻底删除关于此前被替换 6B GELU 模型的描述，Limitations 改为简洁陈述 7–8B 同类架构局限，Appendix B 仅保留 *"We selected the final three-model suite after exploratory evaluation and kept the OpRank scoring rule fixed."*
   - 从正文与附录表格中移除历史候选方法 ROS，仅在 Appendix B 统计协议中如实说明 Table 2 冻结 7-comparator 检验家族包含 1 个已归档开发基线以保持 $p_{\text{H}}$ 可复现性。

---

## 四、Appendix 精简决策记录

原论文全文 22 页（附录约 13 页、17 张表、2 张图），本轮精简为 **16 页（正文 8.0 页 + 附录 5.5 页、9 张表、1 张图）**：

| 原附录内容 | 本轮操作 | 理由 |
|---|---|---|
| Appendix A 数学性质与推导 | 精简保留（App. A） | 保留秩一恒等式、尺度匹配定义、排秩规则，删去冗长 7,581 向量浮点平局审计 |
| Appendix B 模型/编辑器实现 & ROS | 保留必要配置、删除 ROS 章节（App. B） | 保障复现性，去除历史研发支线；WilKE 20/25 步敏感性压缩为两句话 |
| Appendix C 数据划分 & 6B 模型替换 | 保留划分、删除 6B 替换过程（并入 App. B） | 清晰定义 200/187/185 样本口径，去除冗余历史过程 |
| 原 Table 4（深度分布） | 升级合并 LORO 跨编辑器迁移（新 Table 4） | 直接支撑 Finding 3 核心主线 |
| 原 Table 5（OpRank-Static 选层） | 保留（新 Table 7） | 直观展示方法如何为不同编辑器自适应选层 |
| 原 Table 6（大型统计协议表） | 转为精炼文字段落（App. B） | 信息无损且大幅减少审计报告感 |
| 原 Table 7 / 8 / 9（Finding 2 批次/子集/分半） | 合并精简为单表（新 Table 5） | 消除三表重复，保留编辑器/定位器/模型分层及分半 $D$ 稳定性 |
| 原 Table 10（Cross-half 校准） | 与新 Voting vs. Mean 对照合并（新 Table 6） | 同时说明有标签校准噪声与无标签聚合稳健性 |
| 原 Table 11（98 格 p-value 矩阵） | 删除独立表 | Table 2 星号及正文/附录文字已涵盖全部关键显著性结论 |
| 原 Table 12（分项指标） | 精简保留（新 Table 8，去 ROS 与 all@1 行） | 支撑 Locality 提升与零分率下降分析；`all@1` 改由文字简述 |
| 原 Table 13（分模型分编辑器完整结果） | 保留并去 ROS 列（新 Table 9） | 支撑跨模型与跨编辑器细致分析 |
| 原 Table 14（交互/排除大表） | 删除独立表，保留核心去 Llama 数值入文字 | 避免重复与过度统计审计化 |
| 原 Table 15（Dynamic Swaps 表） | 转为正文 §6.4 精炼叙述 | 核心数字（185 请求 `+0.044` vs. `+0.007`）已足够清晰 |
| 原 Table 16（分编辑器消融） | **OpRank-Static 提升至正文 Table 3**；Dynamic 留作新 Table 11 | 直接服务“编辑器更新规则”核心创新 |
| 原 Table 17（r-ROME+AE 替换表） | 重建为**独立 r-ROME 表**（新 Table 10） | 如实暴露 ZsRE-Conf `−0.050` 失效边界，不被 AlphaEdit 掩盖 |
| 原 Table 18（Static vs. Dynamic 重复表） | 删除独立表，保留 95% CI 与 $p_{\text{H}}$ 入 App. D 文字 | 与 Table 2 重复 |
| 原 Table 19（ZsRE 非零分解小表） | 合并进新 Table 8 图注 | 两句话即可完整表达 |
| 原 Table 20（完整显存计时大表） | 精简保留核心行（新 Table 12，去 ROS/r-ROME 重复行） | 保留 Offline / Online / E2E 与显存权衡 |
| 原 Figure 5（18 设置匹配散点） | 保留（新 Figure 5） | 保留请求匹配异质性与正负抵消的关键视觉证据 |
| 原 Figure 6（编辑器交互森林图） | 删除 | 与 Table 3、Table 9 高度重复 |

---

## 五、图表更新记录（`scripts/make_phase40_figures.py`）

- **Figure 1 (`fig1_empirical_curves.pdf`)**：修正 DeepSeek 标注为 `ROME prefers L2 to L7` / `AlphaEdit prefers L7 to L2`，并在图注中明确定义 Early/Middle/Late 分区及 Llama-3.1 中层均值含义。
- **Figure 2 (`fig2_swap_decomposition.pdf`)**：保留 Phase 39 重绘的带零线与 95% CI 绝对分差柱状图。
- **Figure 3 (`fig3_oprank_framework.pdf`)**：强化 `Editor Update Rule (ROME: inv.-cov. scaled / AlphaEdit: null-space proj.) → g_ℓ(q|x) = d_ℓ(x)^T k_ℓ(q) → Transfer & Spillover → Layer Ranking → Layer Selection` 主线，突出 `OpRank-Static (Primary)` 实线主路径与 `Dynamic OpRank (Control)` 虚线对照路径，图例明确标注 `v_ℓ: Fitted update vector`。
- **Figure 4 (`fig4_efficiency.pdf`)**：重命名并新增真实秩一编辑耗时参考带（`Edit step: 0.67–2.15 s`），在图面直观区分 Offline Setup、Online Localization 与实际编辑开销。
- 所有图表均经自动化 `pdfinfo` / `pdffonts` / `pdftotext -bbox` 验证：0 重叠、0 裁切、全矢量 TrueType 字体、最小字号 $\ge 7.5\,\text{pt}$。

---

## 六、三次关键 Codex（`gpt-6.3-astra · high`）评审与核验摘要

1. **科研主线论证（`phase40-narrative-strategy`）**：确认 Editor-Aware Layer Selection 较原 Static vs. Dynamic 主线更具 ACL Main 创新辨识度；明确以 Llama-3.1 跨编辑器迁移（0.558→0.219）和分编辑器 Table 3（Static-only）作为叙事支柱，并校准响应尺度与独立 r-ROME 边界。
2. **独立盲审（`phase40-acl-blind-review`，仅读 `main.pdf`）**：
   - **真实评分**：Soundness **3.5/5** | Excitement **3.5/5** | Presentation/Clarity **4.0/5** | Overall **3.5/5**（Strong Findings / Borderline Main）。
   - **已采纳并落实的高杠杆修改**：深化 Related Work 对 Hase et al.、WilKE、LGA 与 Yan et al. (2025) 的精准差异化；逐项修正 Eff 零 gap 引文、Finding 2 拆句、Eq. (7)/(8) 精确限定、Locality 非因果表述、WikiRec 假设标注、Conclusion 边界总结、App. B 200/187/185 样本口径定义，以及 Table 2/3 与 Figure 1/3/4 细节优化。
   - **未在本轮盲目扩增的审稿建议（及判断）**：
     - *M1（恢复多组参考提示敏感性表格）*：遵循本轮“不恢复已删十组表格、但如实说明已观察敏感性与 ZsRE 排序翻转”的要求，已在 Limitations 与 §6.4 明确披露该已观察翻转，未重新扩表；如后续冲刺 ACL Main，可考虑以紧凑小段补充多参考集方差。
     - *M2（在全层扫描上直接检验 Transfer–Gen / Spillover–Loc 相关性）* & *M3（将 100 条扫描有标签最优层迁移至 CF-Conf）*：均涉及新增实验分析或新端点评估，超出本轮“以叙事重构、英文精修和附录精简为主”的边界，但属于未来若继续补强机制证据时最具性价比的两个方向。
3. **最终科学准确性独立审核（`phase40-scientific-audit`）**：
   - 核验全部 1,009 个表格数值、29 个显著性星号、19,600 次扫描原始记录、`acl.sty` 与冻结代码 SHA-256 及版面合规性；
   - 针对审核指出的 8 项精细问题已**全部修复并重新编译通过**：
     1. 明确 §6.4 “Dynamic 未显著超过 Static”限定于 Table 2 参考提示集，并在 Limitations 如实写明替代 20-prompt 参考集下在 ZsRE-Conf 上已观察到的排序翻转（Dynamic 与 Random 可显著超过 Static）；
     2. 将 Table 10 独立 r-ROME 均值统一为**等模型、等数据集均值**（与 Table 2 口径严格一致，修正 `.667→.668` 等 0.001 级口径差）；
     3. 修正 App. D bare-probe 平均层范围为 `23.6--29.2`（汇总口径 `25.3--29.2`）并收窄归因措辞；
     4. 明确 App. A 整数平局变动上界 `<0.0014` 适用于主编辑器（独立 r-ROME 最高 `0.0027`）；
     5. 明确 §6.4 Dynamic 匹配范围 `+.001` 至 `+.010` 指四项汇总口径；
     6. 在 App. B 明确披露冻结 7-comparator Holm 家族包含 1 个已归档开发基线及 Dynamic-vs-Static 跨列校正口径；
     7. 修正 Table 11 CF-Conf Dynamic ROME 四舍五入（`.678→.677`）；
     8. 澄清 Method 中 AlphaEdit $a/(\lambda+a)$ 对应平均键 $\bar{\mathbf{k}}_\ell^{\mathrm{A}}$ 以及 App. B 中 bare key 权重 $1/2$、五前缀各 $1/10$ 的精确实现。

---

## 七、最终交付检查

- 编译产物：`paper_ACL/main.pdf`（**16 页**，正文严格 **8.0 页**，Conclusion 止于第 8 页末，Limitations 始于第 9 页首行；Appendix 5.5 页，9 表 1 图）。
- 编译质量：**0 LaTeX Warnings**，**0 Overfull `\hbox`**，0 未解析引用，0 禁用/过时术语。
- `acl.sty` 与 `oprank_frozen.py` 校验和完全未变。
