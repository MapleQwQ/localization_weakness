# Phase 42：OpRank 论文导师级精修日志（科研故事、逻辑衔接与 Table 3 机制核验）

- **修改日期**：2026-12-25
- **最终稿件**：`paper_ACL/main.pdf`（ACL 2027 匿名投稿格式，**16 页总长，严格 8.00 页正文，0 Warnings，0 Overfull `\hbox`**）
- **冻结约束核验**：
  - `paper_ACL/acl.sty` 未修改（SHA-256：`19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de`）
  - `src/locweak/phase21_oprank/oprank_frozen.py` 未修改（SHA-256：`6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`）
  - 未开展新 GPU 实验，未修改冻结方法公式、超参数与统计协议。

---

## 一、核心科研故事与结构逻辑升级

结合 `reference_paper/软工论文/` 中六篇成熟论文的写作范式（BOUND 矛盾引出方法、CREME 单一案例贯穿、Less Is More 问题与设计一一对应、OSS 递进式研究问题衔接、RACE-bench 区分代理与终极指标、LLM Vulnerability 分层结论强度），本轮完成了以下主线重构：

1. **三问贯穿全文**：
   - *Why should layer selection depend on the editor?*（Finding 3 与跨编辑器 LORO 双向迁移）；
   - *What information in the update rule can guide layer selection?*（Method §5.1 归一化不变性推导 + §6.3 / Table 3 控制实验）；
   - *How often should we perform layer selection?*（Finding 2 全局置换 + §6.4 同评分规则 Static vs. Dynamic 比较与 10 组参考提示敏感性）。
2. **关键段落逻辑修复（修改前后核心对比）**：
   - **Intro 动态→静态过渡**：
     - 修改前：*"A separate question is how often to select an editing layer... This motivates selecting a shared layer... since fixed defaults—even editor-specific presets—can be suboptimal."*（逻辑断裂，未回答“Fixed 已很强为何还要 OpRank-Static”）
     - 修改后：*"If effective layers depend on the editor, must we also choose a different layer for every request?"* → 通过打乱结果引出共享层探索，并直接用 Table 1 的 AlphaEdit 对比（Qwen3 预设 L6 已达最优共享层 `0.592`，而 Llama-3.1 `0.511 vs. 0.569` 仍有差距）阐明跨模型/新领域无验证预设时的需求。
   - **Evaluation Metrics 技术准确性修复（§4.1）**：修正原先笼统称四项指标均采用 prefix matching 的错误，准确区分 Eff/Gen/Loc 使用标准化词边界前缀匹配、KR 使用 multiple-choice logits。
   - **Finding 1 Oracle 差距指代修复（§4.2）**：先说明仅按 Eff 评估两 Oracle 均达 `1.000` 但 Fixed 600 次编辑中有 191 次全部释义失败，再明确“在四项指标综合评分下 Dynamic Oracle `0.784` vs. Static Oracle `0.620` 的差距”自然引出 Finding 2。
   - **Finding 2 → Finding 3 衔接修复**：明确 Finding 2 标题为 *"Three dynamic selectors gain little on average from request matching"*（补充 18 组设置的平均绝对效应 `0.020` 及全球请求匹配口径），删去与探索性分编辑器分析矛盾的过渡句，改为 *"Within each editor, these selectors gain little on average from request matching; we next test whether a layer selected for one editor remains effective when applied to the other."*
   - **Finding 3 统一比较口径与双向迁移**：将 DeepSeek 与 Llama-3.1 统一至 Early vs. Middle 深度分带比较（同步更新 Figure 1 标注并加入 Qwen3 相似排序说明），在正文补充反向迁移（ROME 使用 AlphaEdit 所选层：Llama-3.1 `0.590→0.529`，DeepSeek `0.631→0.615`，Qwen3 `0.530→0.557`），并在附录 Table 4 新增 `Own − Cross`（$\Delta$）列。
   - **Empirical → Method 过渡 & Method 归一化前提（§5.1）**：将 Appendix A 中的尺度不变性 $\mathbf{v}\mathbf{d}^\top=(c\mathbf{v})(c^{-1}\mathbf{d})^\top$ 提前至正文 §5.1，明确跨层排序依赖编辑器原生归一化，直接为 §6.3 的控制实验建立理论呼应；在 Transfer（§5.2）中延续 Ferrari 案例解释为何需要前文前缀变化；修正 §5.3 逻辑主语错误（提示本身不计算分数）。
   - **§6.2 显著性与指标梳理**：将 Table 2 列序调整为 **Held-out Splits (`CF-Conf`, `ZsRE-Conf`) 置前**（同步调整附录 Table 9 顺序），明确 Table 2 星号仅检验对 Fixed 的 Holm 显著性，并在 Appendix B 给出与全部四个公开定位器（CT/WilKE/FiDAL/LGA）在同一 7 项比较族中的精确检验结果（5/6 切分及 KE Avg. 均 $p_{\text{H}}\le.0084$；WikiRec 对 CT/WilKE/FiDAL $p_{\text{H}}\le.016$，对 LGA $p_{\text{H}}=.386$）；补充 ZsRE-Conf 上 OpRank-Static 为两个编辑器同选 L23 的重要现象；将 r-ROME 移回 §6.2 末尾保持主实验完整性。
   - **§6.4 方向错误修复与 10 组参考提示提前**：修正 185 条 CF-Conf 关系内置换的方向描述（原始 `0.642`、置换后 `0.635`，匹配增益 `+0.007`；同一 185 条子集上 Static 为 `0.679`，分别高出 Dynamic `0.037`、高出置换基线 `0.044`）；将 10 组独立参考提示集对比（CF-Conf `0.668 vs. 0.631` 稳定领先；ZsRE-Conf `0.268 vs. 0.294` 反转）提至正文。

---

## 二、Table 3 机制离线核验结论（Section 13.2）

在不启动任何 GPU 实验的前提下，基于已有缓存（`phase36_master_report.json`、`static_ablation_picks_{llama3.1,qwen3-8B}.json`、`oprank_ros_{cf_sealed,zsre}.json`）完成了全部 9 项核验：

1. **未舍入绝对分数与重构后的 Table 3**：本轮将 Table 3 升级为直接展示**绝对编辑分数 $H$**（并新增 `Fixed` 参考行与加粗列最优，星号标记相对 Full 的 5-control Holm 显著差异），彻底消除正负差值阅读负担：
   - **CF-Conf**：Fixed (`R .665`, `AE .615`)；Full (`R .714`, `AE .639`)；Swap (`R .597*`, `AE .411*`)；Rescaled swap (`R .714`, `AE .641`)；Rescaled key (`R .710`, `AE .611`)；Remove Transfer (`R .714`, `AE .328*`)；Remove Spillover (`R .637*`, `AE .643`)。
   - **ZsRE-Conf**：Fixed (`R .240`, `AE .207`)；Full (`R .320`, `AE .317`)；Swap (`R .398*`, `AE .256*`)；Rescaled swap (`R .235*`, `AE .317`)；Rescaled key (`R .227*`, `AE .323`)；Remove Transfer (`R .208*`, `AE .014*`)；Remove Spillover (`R .326`, `AE .145*`)。
2. **平均分恢复是否对应相同选层**：
   - **CF-Conf ROME**：Full 与 Rescaled swap（以及 Remove Transfer）在全部 **3/3 模型上选层完全一致**（DeepSeek L2、Llama-3.1 L1、Qwen3 L6）。
   - **CF-Conf AlphaEdit**：Full (`L7, L24, L7`) 与 Rescaled swap (`L7, L24, L6`) 在 DeepSeek 和 Llama-3.1 上选层一致，仅 Qwen3 由 L7 变为 L6；而 Rescaled key (`L8, L6, L5`) 在全部 3 个模型上均发生偏移（Llama-3.1 从 L24 移至 L6）。
   - **ZsRE-Conf**：AlphaEdit 的 Rescaled swap 在全部 3/3 模型上与 Full 选层完全一致 (`L22, L23, L7`)；ROME 的未缩放 Swap 仅将 DeepSeek 从 L2 移至 L22（反而提升分数至 `.398`），而 Rescaled swap/key 使 Llama-3.1 从 L23 坍塌至 L1（分数降至 `.235`/`.227`）。
3. **负缩放系数（$\mathbf{c}^\top\tilde{\mathbf{k}}_\ell^{\mathrm{bare}}<0$）审计**：在全部 12 组参考网格共 7,840 个 prompt–layer 槽位中，仅出现 **4 例负缩放**（0.05%，全部位于 Qwen3/CF/ROME 的晚层 L16/23/26/30）。离线剔除这 4 个槽位后，每条参考提示的投票与最终所选层（L6）**完全不变**。
4. **候选层集合一致性审计**：12 组参考网格中有 11 组在所有对照间 100% 一致；唯一存在差异的 Qwen3/CF/AlphaEdit（4 个槽位因 $c_0\le 0$ 被剔除，716/720）在强制对齐到共同 716 个槽位后，四项对照（Full/Swap/Rescaled swap/Rescaled key）的选择层**全部保持不变**（`L7, L6, L6, L5`）。
5. **$\tilde{\mathbf{k}}_\ell^{\mathrm{bare}}$ 与 Eq. (8) 中 $\mathbf{k}_\ell^{\mathrm{bare}}$ 的关系**：二者为同一裸提示主语末 token 的 MLP 输入激活，仅来自两条独立前向抓取路径，差异仅为 BF16/批处理舍入误差。

---

## 三、独立盲审（`phase42-acl-blind-review`，Codex `gpt-6.3-astra · high`）核心意见与落实情况

独立盲审严格仅阅读编译 PDF 并逐项回答了 Step 6 的 13 个问题。本轮已判断并落实以下高价值建议：

- **已采纳并完成修改**：
  1. 将 Table 3 改为直观的绝对分数 $H$ + `Fixed` 参考行，并在 §6.3 补全 ZsRE-Conf 上 AlphaEdit 去除 Transfer（`.014`）与 Spillover（`.145`）的明显塌陷分析；
  2. 修正 Intro 结尾与 Conclusion 中关于原提示响应的措辞（改为 *"matching the editor's source-response normalization largely removes the cost of replacing its input direction"*，消除与 ROME 裸提示响应恒为 1 的潜在歧义）；
  3. 修复 Intro Para 4 过渡句、Finding 2→3 过渡句、Finding 2 标题及 18 组平均绝对效应 `0.020`、Finding 3 反向迁移结果、§6.4 删除 `"differing only"` 并补全 185 子集 `0.037` Static–Dynamic 差值；
  4. 落实全部 4 处报告式/防御式改写与 6 处英文自然度精修；
  5. 优化 Table 2 间距与去 `(Ours)` 标签、为 Table 4 新增 `Own − Cross` 列、将 Table 9 顺序与 Table 2 对齐（Held-out 置顶）、将 Figure 4 底部标注由 `0 s/req online` 改为 `no online selection`、修复 `references.bib` 中 `hase2023does` (`{Surprising}`) 与 `yang2025qwen3` (`{Qwen3}`) 大小写保护，并合并附录末页至 16 页。
- **经评估未大改的次级建议**：保留 Figure 4 在正文第 8 页（版面已严格满足 8.00 页正文且无拥挤，保留可视化效率对比更有说服力）；未恢复冗长的 10 组参考提示大表。

---

## 四、仍存在的关键科研问题与需新增实验才能解决的事项

以下问题无法仅通过文字精修彻底消除，正文与 Limitations 已诚实限定主张边界；若后续冲刺相机就绪或二轮实验，建议按优先级补做：

1. **剥离编辑器尺度与方向的决定性对照（需新实验）**：在 Table 3 中，`Rescaled swap` 在 CF-Conf 上几乎完全恢复成绩，且 `Rescaled key` 在 ROME 上达 `0.710`（对比 Full `0.714`）。要彻底分离“编辑器原生尺度”与“输入方向”，需新增两项受控基线：（a）对两个编辑器统一令 $c_0=1$ 的纯归一化裸 key 选层；（b）将 AlphaEdit 自身方向缩放到单位响应（$c_0=1$）的对照实验。
2. **Transfer / Spillover 代理指标的直接层内相关性验证（需新计算/探针评分）**：目前 Transfer 与 Spillover 仅通过最终编辑质量与消融评估，尚未在 100 条全层扫描上控制层编号后直接检验 `Transfer vs. Gen` 与 `−Spillover vs. Loc` 的层内秩相关（以及替换不同前缀模板的稳健性）。
3. **跨新模型家族、冷启动构建耗时与多层/连续编辑推广性（需新实验）**：当前三模型组合在探索性评估后确定，且耗时统计未计入全层协方差/零空间因子的首次构建耗时；若要主张跨未见模型家族的普适性、总部署成本优势或原版多层 AlphaEdit / 连续编辑适用性，需新增独立未见模型测试、实测全层因子冷启动构建时间及多层/序列编辑实验。
