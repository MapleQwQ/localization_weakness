# Phase 39：精简 Evaluation 与重构 Finding 2（中文研发日志）

## 一、本轮任务目标与冻结边界

本轮在 Phase 38 版本基础上完成两项核心修改：

1. **精简 Evaluation 报告范围**：删除正文与附录中额外构造的十组参考提示集敏感性实验（含原 Figure 4、原 Appendix Table 6/19/20 及 Table 7/18/22 中的十组行/列），全文统一报告原始 20 条无标签参考提示集（统一称为 reference prompts / reference set）下的实验结果。所有历史实验记录、原始缓存与 `multibank_manifest.json` 完整保留，不做删除或修改。
2. **重构 Finding 2 科研主张与 Figure 2**：不再将“92.7% 的增益来自层偏好”作为核心主张，改为更稳健、直观的绝对分差表述——“Matching requests to layers adds little on average, but the effect varies by editor.” 重绘 Figure 2(b) 为带零线和 95% bootstrap 置信区间的有符号分差横向柱状图。

冻结项核验（SHA-256 与前期完全一致）：
- `paper_ACL/acl.sty`: `19dfeddc...`
- `src/locweak/phase21_oprank/oprank_frozen.py`: `6a9e9e04...`
- `data/phase21_oprank/multibank_manifest.json`: `f306e2a3...`

---

## 二、报告范围调整及其对科研结论的影响

### 2.1 删除的实验与保留资产

- **从论文移除**：十组额外参考提示集的跨集合敏感性结果（包括 40/40 跨集统计、十组均值/标准差、ZsRE-Conf 十组下 Dynamic 反超 Static 的归因分析、以及十组下移除 Spillover 后方差放大 1.9–3.8× 的结果）。
- **完整保留**：六个 Evaluation 划分（`CF-150`、`WikiCF`、`WikiRec`、`ZsRE`、`CF-Conf`、`ZsRE-Conf`）、三个模型、两种主编辑器、r-ROME 补充验证、所有定位基线、Conditional Layer Swap、机制消融、效率实验、100 条扫描中的 10 种关系/LORO/前后两半稳定性分析及跨半固定层迁移分析。所有十组实验原始数据与 Phase 36/38 缓存未做任何删改。

### 2.2 对科研结论的影响（仍成立 vs. 需收窄）

**仍然成立的核心结论**：
1. 现有预设层与四种已有定位方法在 100 条全层扫描上表现接近，而 Static/Dynamic Oracle 之间存在 0.164 的优化空间（Finding 1）。
2. 在 18 个设置上，现有三种动态定位器平均得 0.475，随机重排选层得 0.472，平均请求级匹配增益仅 +0.003（95% CI: −0.007 至 +0.013），但各设置平均绝对效应为 0.020、正负抵消，且探索性分编辑器对比显示 ROME（−0.013）与单层 AlphaEdit（+0.018，且后半样本由 0.035 降至 0.003）存在差异（Finding 2）。
3. 有效共享层依赖具体模型与编辑器，在 Llama-3.1 与 DeepSeek 上尤为明显（Finding 3）。
4. 仅凭编辑器更新规则与 20 条无标签参考提示，OpRank-Static 在留出集上相对 Fixed 显著提升 +0.036（CF-Conf）与 +0.096（ZsRE-Conf），在 6 个独立划分中的 5 个数值领先 Fixed（4 个 Holm 显著，加上 KE Avg. 共 5 个显著），且在全部 6 个划分上数值超过四种已有定位器（4 个主汇总列全部 Holm 显著）。
5. 使用同一评分规则时，Dynamic OpRank 未在任何划分上显著优于 OpRank-Static；在 CounterFact 两个划分上，OpRank-Static 显著优于 Dynamic OpRank（+0.038 / +0.035）。
6. 机制消融表明 Transfer 与 Spillover 均有贡献，而编辑器依赖主要来自各编辑器对响应尺度的归一化。

**必须收窄或明确边界的结论**：
1. **不再宣称“跨任意参考提示集稳定提升”**：由于正文中只报告每数据集一组 20 条参考提示，无法在当前报告范围内主张对任意参考提示采样均稳定；已在 Limitations 中明确指出不同参考提示可能改变所选层与方法排序，尤其在 ZsRE 上对小票差较敏感。
2. **不再宣称“Spillover 降低跨提示集方差”**：该结论依赖十组实验，已从 §5.4 删除，仅保留单组参考提示下移除 Spillover 对得分的影响。
3. **不将数值领先表述为统计显著**：WikiCF 上 Static 相对 Fixed（+0.024, p_H=.091）、WikiRec 上 Static 相对 LGA（+0.018, p_H=.386）、ZsRE-Conf 上 Static 相对 Random（+0.024, p_H=.089）与 Dynamic（+0.028, p_H=.100）均明确标注未通过 Holm 校正；Abstract 与 Conclusion 也明确写出 ZsRE 上未显著超过 Random。
4. **模型集中度**：收益仍高度集中于 Llama-3.1（去掉 Llama-3.1 后，CF-Conf 仍留有显著的 +0.021，ZsRE-Conf 降为 −0.0004）。
5. **Finding 2 不作普遍性或等价性宣称**：明确平均匹配小是带符号平均的结果（含显著正负抵消），且编辑器差异为探索性发现并在后半样本减弱。

---

## 三、原始缓存数字复算核验

全部引用数字均直接从 `results/phase36_deepseek_paper/phase36_master_report.json` 与 `results/phase37_empirical_expansion/phase37_emp100_report.json` 独立复算，未用表格四舍五入值相减：

- **Finding 2 (Combined-100)**：Random 0.4374、Shuffled 0.4725、Observed 0.4752；Preference +0.0350 [+.0136, +.0577]、Matching +0.0028 [−.0073, +.0129]、Mean |Match| 0.0196；ROME Pref +0.0686 [+.0454, +.0926] / Match −0.0128 [−.0237, −.0016]；AlphaEdit Pref +0.0014 [−.0234, +.0271] / Match +0.0183 [+.0041, +.0320]（前半 +0.0349、后半 +0.0028）；编辑器差值 +0.0311 [+.0155, +.0460]。
- **Evaluation（参考提示集）**：
  - CF-150: Static .6704 vs Fixed .6424 (Δ=+0.0280, p_H=.0010), Dyn .6328 (Dyn−Static=−0.0376, p_H=.0018)
  - WikiCF: Static .1766 vs Fixed .1527 (Δ=+0.0239, p_H=.0911), Dyn .1817 (Dyn−Static=+0.0052, p_H=1.000)
  - WikiRec: Static .3459 vs Fixed .3669 (Δ=−0.0209, p_H=.3860), Dyn .3362 (Dyn−Static=−0.0098, p_H=1.000)
  - ZsRE: Static .2849 vs Fixed .2006 (Δ=+0.0843, p_H=.0007), Dyn .2673 (Dyn−Static=−0.0176, p_H=1.000)
  - KE Avg.: Static .2692 vs Fixed .2401 (Δ=+0.0291, p_H=.0024), Dyn .2617 (Dyn−Static=−0.0074, p_H=1.000)
  - CF-Conf: Static .6765 vs Fixed .6401 (Δ=+0.0363, p_H=.0007), Dyn .6412 (Dyn−Static=−0.0353, p_H=.0007)；分模型 Δ(Static−Fixed): Llama +0.0672、DeepSeek +0.0393、Qwen +0.0026；去 Llama +0.0209 (p_H=.0466)
  - ZsRE-Conf: Static .3186 vs Fixed .2231 (Δ=+0.0955, p_H=.0007), vs Random .2947 (Δ=+0.0239, p_H=.0888), vs Dyn .2901 (Dyn−Static=−0.0285, p=.0200, p_H=.1000)；分模型 Δ(Static−Fixed): Llama +0.2873、DeepSeek −0.0123、Qwen +0.0115；去 Llama −0.0004 (p_H=1.000)

---

## 四、独立 ACL Reviewer 审稿与局部修改

完成初版改稿与重绘后，派发了一次无历史上下文的只读独立 Codex 审稿（`phase39-acl-independent-review`, `gpt-6.3-astra · high`）。

- **评分**：**Soundness 3.5/5 | Excitement 3.5/5 | Overall Assessment 3.5/5**（borderline Main, strong Findings；较 Phase 38 的 3 / 3.5 / 3 明显提升）。
- **交叉引用与数字核验**：零未解析引用、零重复标签、零缺引文献、零图表裁切、核心数字全部自洽。

### 局部修改处理清单

| 审稿意见 | 处理结果 |
|---|---|
| 4A.1 Finding 2 正文补充平均绝对匹配值（0.020）、探索性编辑器对比 CI（+0.031 [+.015, +.046]）及 AlphaEdit 后半下降（0.035→0.003） | 已改（`empirical.tex`） |
| 4A.2 披露被替换 6B 模型原因并报告其结果 | 未加入旧模型结果（严格遵循 Phase 36 删除 GPT-J 实验数据的明确要求）；正文 §5.1、Limitations 与 App. C 已透明披露模型集在评估后确定且结论以此集合为条件 |
| 4A.3 §5.2 显式提及主 ZsRE 显著；§5.3 首句改为 “Dynamic OpRank does not significantly outperform OpRank-Static on any split”；Table 18 补全全部 7 个评估列 | 已改（`evaluation.tex`, `appendix.tex`） |
| 4A.4 明确 Table 3 汇总消融的 5-control Holm 检验家族；强调“响应尺度”比“精确向量方向”更稳定 | 已改（`evaluation.tex`, `appendix.tex` Table 6） |
| 4A.5 修正“50 条有标签校准迁移差”的措辞为“跨半不稳定且未优于预设层”；明确“每模型、编辑器、数据集一个层”与预计算因子；Abstract 补充 ZsRE 相对 Random 不显著 | 已改（`abstract.tex`, `intro.tex`, `method.tex`） |
| 4A.6 明确 ROME $\mathbf{u}_\ell$ 使用平均主体键；补充 plurality voting 防止单条异常提示主导的理由；区分与 Yan et al. (2025) 训练适配器方法的差别 | 已改（`method.tex`, `related.tex`） |
| Minor：Fig 2 图注改为 “Signed score differences”；Eq.(5) 下写 “expected shuffled score is bounded above by the Static Oracle”；Finding 3 同引 App. D 与 Table 4；Table 9 图注修正 Match 定义为 original minus shuffled；App. B FiDAL 的 Eq.(4) 注明 “their Eq. 4” | 全部已改（`empirical.tex`, `appendix.tex`） |

### 最终编译验证

- 总页数：22 页（Conclusion 结束于第 8 页第 556 行，Limitations 从第 9 页第 557 行开始）
- 警告/报错：0 LaTeX Warnings，0 Overfull `\hbox`
- 图表编号连续：正文 Figures 1–4、Tables 1–3；附录 Figures 5–6、Tables 4–20
