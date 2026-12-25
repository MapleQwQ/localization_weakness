# OpRank（ACL 2027 主会投稿）最终科研移交文档

> **文档状态**：Phase 47 自动化联合迭代正式结束（触发 **Stopping Condition A**：Round 2 独立 PDF 盲审达到 **Overall 4.0 / 5 Accept**，且 Senior NLP Advisor 零容忍核验未发现推翻核心贡献的严重错误）。即日起移交人工进行最终审校与投稿准备。

---

## 1. 最终推荐版本与版本定位

| 版本文件 | 路径 | SHA-256（前 12 位） | 页数 / 编译状态 | 角色与评分说明 |
|---|---|---|---|---|
| **最终推荐稿件**（含审后事实勘误） | `paper_ACL/main.pdf`（同步快照 `paper_ACL/snapshots/round2_post_audit_main.pdf`） | `3a01306674b3` | 18 页（正文严格 ≤ 8 页，结论止于第 8 页）；0 warnings / 0 overfull | **推荐人工接管基线**：在 Round 2 基础上修正了 Advisor 审出的 6 项精确事实/统计口径/显存口径勘误，未改动核心论断、实验数据或方法设计。 |
| **Round 2 原始盲审快照** | `paper_ACL/snapshots/round2_main.pdf` | `c7202d5c6df8` | 18 页（正文 ≤ 8 页）；0 warnings / 0 overfull | **独立盲审 4.0 / 5（Accept）对应原件**（Soundness 4.0 / Excitement 4.0 / Presentation 4.0 / Confidence 4.5），原封不动归档。 |
| **Round 1 原始盲审快照** | `paper_ACL/snapshots/round1_main.pdf` | `e5912dabae1e` | 17 页（正文 ≤ 8 页）；0 warnings / 0 overfull | 独立盲审 3.5 / 5（Borderline Accept；Soundness 4.0 / Excitement 3.5 / Presentation 4.5 / Confidence 4.0）。 |

> **审后勘误透明声明**：4.0 / 5 的独立盲审分数严格属于 `round2_main.pdf`。`main.pdf`（即 `round2_post_audit_main.pdf`）在其基础上仅执行了以下 6 项审后勘误，未重跑第 3 轮盲审：
> 1. **统计协议口径（App. B）**：明确 95% 百分位置信区间未做多重校正，Holm–Bonferroni 仅作用于指定 p 值家族；如实说明主评测沿用了原评测脚本的 7-comparator、7-summary 及 4-regime（CF-150 / KnowEdit Avg. / CF-Conf / ZsRE-Conf）检验家族（所有报告的 $p_{\text{H}}$ 数值不变）。
> 2. **表 11 显存口径统一（App. D）**：原表 11 在线选择行混用了端到端（E2E）显存字段，已依据 `phase36_master_report.json` 统一为 `loc_peak_vram_gib`（Dyn. OpRank resident: 31.1/26.2, 46.6/43.5, 41.9/30.3 GiB；CT: 16.2/19.8/19.4；FiDAL: 16.3/20.7/19.6；WilKE: 17.1/20.6/20.5）；图 4 图注同步明确离线为单次总耗时、在线为每请求中位数。
> 3. **表 2 星号作用域（§6）**：图注明确定位星号仅标示主参考集列相对 `Fixed` 的 Holm 显著提升（`in main-set columns`），避免误读十组参考集列。
> 4. **附录 A 计数措辞（App. A）**：将 `all 60 additional reference sets` 修正为 `all 60 model--split--reference-set combinations (20 distinct sets)`。
> 5. **模型组合选择时点与 ZsRE 参考集抽样差异披露（App. B）**：如实披露最终三模型组合是在考察含 GPT-J 的更广评估结果后确定的（OpRank 评分与投票规则在评估 DeepSeek 前已冻结），且报告检验以该模型组合为条件；同时明确 ZsRE 仅额外十组参考集执行了显式跨分词器主体分词检查。
> 6. **微观表达与排版**：`empirical.tex` 修正一处过渡句语法；`evaluation.tex` §6.2 明确零分率下降基线为 26.7% (`Fixed`) 与 27.0% (`Dynamic OpRank`) → 23.4%；表 5 Qwen3 关系项 `-.000` 改为 `-.0003`；表 13 增加行距（`\arraystretch=1.15`）改善可读性且保持 0 overfull。

---

## 2. 核心科研故事、定位与贡献边界

### 核心科学问题
> **When can an editing layer be reused across requests, and can we identify effective editing layers directly from the editor's rank-one update rule without labeled edits or trial edits?**
> 主标题：**Where to Edit Depends on How You Edit: Layer Selection from Rank-One Update Rules**

### 逻辑主线（四步闭环）
1. **实证诊断（§4, 19,600 次受控全层编辑）**：
   - **Finding 1**：现有四种代表性定位方法（CT、WilKE、FiDAL、LGA）在三模型 × 两编辑器上整体难以超越固定预设层（Fixed 0.580 居首），但全层动态 Oracle（0.784）显著高于静态 Oracle（0.620），表明存在逐请求优化空间。
   - **Finding 2（保频置换诊断，Eq. 5）**：提出保持各层使用频率 $p_\ell$ 不变的条件层置换诊断，将动态定位器的表现分解为“层偏好（layer preference）”与“逐请求匹配（request matching）”。三种动态定位器平均增益几乎全部来自层偏好（+0.035），逐请求匹配平均仅贡献 +0.003（0.475 vs. 0.472，95% CI $[-0.007, +0.013]$），且在编辑器间方向相反（ROME −0.013，AlphaEdit +0.018）。Eq. (5) 说明置换期望受限于同一样本的静态上界，自然引出对可复用静态选层的研究动机。
   - **Finding 3（跨编辑器迁移与早层瓶颈）**：通过留一关系验证（LORO）发现，将 ROME 选出的层直接用于单层 AlphaEdit 会导致严重退化（三模型均值损失 0.154，Llama-3.1 上从 0.558 跌至 0.219），而反向迁移损失仅 0.017。进一步排除极早层 L0–L3 后，AlphaEdit 迁移损失由 0.154 降至 0.046（配对降幅 0.108，95% CI $[+0.027, +0.212]$），说明跨编辑器迁移的主要风险源于 ROME 偏好极早层而 AlphaEdit 在该区域失效。
2. **方法设计（§5, OpRank & OpRank-Static）**：
   - 利用秩一更新 $\Delta W_\ell = \mathbf{v}_\ell \mathbf{d}_\ell^\top$ 在拟合目标答案 $y^*$ 之前即可确定输入侧向量 $\mathbf{d}_\ell(x)$ 的代数结构，定义编辑器响应 $g_\ell(q\mid x) = \mathbf{d}_\ell(x)^\top \mathbf{k}_\ell(q)$，通过同主体跨前缀的 **Transfer** 与他主体背景池的 **Spillover** 做等权秩和评分，并由 20 条无标签域内参考提示投票聚合为离线静态策略 **OpRank-Static**（单次离线选择后，在线编辑零选层开销）。
3. **受控评测与机制干预（§6）**：
   - **CounterFact（强正面且稳健）**：在留出集 `CF-Conf` 上，OpRank-Static 主集达 **0.676**，显著优于 Fixed（0.640，$p_{\text{H}}=.0007$）、Dynamic OpRank（0.641，$p_{\text{H}}=.0007$）及全部四个既有定位基线（$p_{\text{H}}\le.0084$），并在全部 **10 组互斥额外参考集**中保持领先（均值 0.668，区间 `[0.651, 0.682]`，10/10 胜 Fixed 与 Dynamic）；去掉 Llama-3.1 后仍保持显著优势（+0.021，$p_{\text{H}}=.047$）。
   - **ZsRE（如实报告敏感性与边界）**：主参考集上 OpRank-Static 达 0.319（胜 Fixed 0.223，$p_{\text{H}}=.0007$），但优势集中于 Llama-3.1；在十组额外参考集上均值降为 0.268（`[0.242, 0.286]`），虽 10/10 胜 Fixed，但落后于 Dynamic OpRank（0.294）与 Random（0.295），归因于 Llama-3.1/ROME 选层对参考提示敏感。
   - **机制发现（受控尺度干预）**：在固定每层裸键方向（保留 Transfer、Spillover 与投票）的前提下，仅将 ROME 响应尺度替换为 AlphaEdit 响应尺度，即可在十组额外参考集上实现 10/10 胜出（CF-Conf +0.253，ZsRE-Conf +0.213，$p_{\text{H}}=.0002$），且几乎复现完整 OpRank-Static 的均值（0.637 vs. 0.635；0.299 vs. 0.302）；而去掉上下文探针仅按 AlphaEdit 裸响应动态选层会剧烈崩溃（0.126 vs. 0.605）。该组受控干预揭示：**编辑器特有的响应归一化与上下文探针的结合，是 OpRank 有效性的核心机制来源**。

---

## 3. 参考论文写作风格学习与转型总结

在 Phase 47 启动前，系统研读了 `/data0/shuhanliu/code/localization_weakness/reference_paper/` 中 9 篇高质量参考论文（包括 `AdaEdit` ACL'25、`DECODE` ACL'26、`FiDAL`、`BOUND`、`RACE-bench` 等），沉淀为 [phase47_writing_style_guide_zh.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase47_writing_style_guide_zh.md)（11 条风格铁律 + 全量实验筛选表），完成了从“防御性实验审计报告”到“成熟 ACL 主会论文”的三项关键转型：
1. **以问题驱动而非审计驱动**：将保频置换诊断与早层跨编辑器风险提炼为清晰、可复用的科学洞见，把次要敏感性检查、辅助计数与历史对照移至附录，恢复正文流畅叙事。
2. **用短句、直接主谓宾和准确术语表达克制**：摒弃结尾堆砌防御性免责声明（Phase 46 掉分主因），代之以主表直接并列呈现“主集 + 十组范围”（Table 2），用数据本身说话。
3. **图表服务论点而非堆砌数字**：重绘 Figure 1（加入 L0–L3 淡色标区与准确标注，撤除过宽的“中层偏好”标签），将 Figure 4 移至附录 D 紧邻 Table 11，为主文 §6.3 机制分析与 §7 结论腾出整洁版面。

---

## 4. 跨阶段评分轨迹与演化分析（Phase 38 → Phase 47）

| 阶段 / 版本 | 盲审模式 | Soundness | Excitement | Presentation | Overall | 关键变化与分数波动因果分析 |
|---|---|---:|---:|---:|---:|---|
| Phase 38（旧叙事） | Codex ACL 盲审 | 3.5 | 3.0 | 3.5 | **3.0** | 故事松散、缺乏完整跨编辑器机制对照与统一主线。 |
| Phase 45（重构版） | Codex ACL 盲审 | 4.0 | 3.5 | 4.0 | **3.5** | 确立 `Where to Edit Depends on How You Edit` 主线，引入十组稳定性。 |
| Phase 46（防御过重版） | Codex ACL 盲审 | 3.5 | 3.0 | 3.5 | **3.0** | 为回应审稿人堆砌过多防御性限定与审计日志式表达，冲淡核心贡献与可读性（详见 [phase47_history_audit_zh.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase47_history_audit_zh.md)）。 |
| **Phase 47 Round 1** | 独立 PDF-only 盲审 | **4.0** | **3.5** | **4.5** | **3.5** (Borderline Accept) | 按参考论文重写全文，清除防御性堆砌，Presentation 跃升至 4.5；主要保留意见集中在 L0–L3 早层归因、十组结果未入主表、固定方向尺度 vs. 裸响应边界不清。 |
| **Phase 47 Round 2** | 独立 PDF-only 盲审 | **4.0** | **4.0** | **4.0** | **4.0 (Accept)** | 补充唯一低成本诊断（L0–L3 受限 LORO），提升 Eq. (5) 诊断叙事地位，将十组 Held-out 范围直接并入 Table 2，清晰区分固定方向尺度 / 完整向量 / 动态 `bare_ae`，重绘 Figure 1 并将 Figure 4 移至附录。**Excitement 3.5→4.0，Overall 3.5→4.0，触发 Stopping Condition A**。 |

---

## 5. 补充实验与低成本诊断完整汇总

本阶段严格遵守方法冻结与预算上限，未改动任何模型、数据集、编辑器或 OpRank 公式，所有补充分析如下：

1. **Experiment A（Phase 46 已完成，Round 2 深度整合）**：跨编辑器双向 LORO 迁移与共享层对照（`Spec` / `Joint` / `ShAE` / `ShR`）。
   - 全层结果（3 模型均值，2,000 次按关系分层重选 bootstrap）：AlphaEdit 借层损失 **+0.154** `[+0.029, +0.240]`；ROME 借层损失 +0.017 `[-0.031, +0.096]`；`Spec − Joint` = +0.030 `[-0.028, +0.061]`；`Spec − ShAE` = +0.008 `[-0.016, +0.048]`。
2. **Experiment B（Phase 46 已完成，Round 2 完整写入 §6.3 & Table 13b）**：AlphaEdit 响应尺度跨 10 组互斥参考集稳定性。
   - 固定裸键方向下，`Key with AlphaEdit scale` vs. `Key with ROME scale` 在两组留出集上均 **10/10 胜出**：CF-Conf **+0.253**（0.637 vs. 0.384，`[+0.227, +0.279]`），ZsRE-Conf **+0.213**（0.299 vs. 0.086，`[+0.187, +0.240]`），均 $p_{\text{H}}=.0002$。
3. **Phase 47 唯一额外低成本诊断（Round 2 完成，纯 CPU 复用 19,600 缓存端点）**：排除 L0–L3 极早层后的受限候选层 LORO 与配对重选 bootstrap。
   - 脚本：[run_round2_diagnostics.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase47_diagnostics/run_round2_diagnostics.py)
   - 结果：[round2_diagnostics.json](file:///data0/shuhanliu/code/localization_weakness/results/phase47_diagnostics/round2_diagnostics.json)
   - 核心数字（Full `0..L-1` → Restricted `4..L-1`，seed `202706`，2,000 次按关系分层重选）：
     - **AlphaEdit 借层损失**：`+0.1545 [+0.029, +0.240]` → **`+0.0462 [-0.041, +0.070]`**；配对降幅 **`+0.1082 [+0.027, +0.212]`**（DeepSeek `+.112→+.026`，Llama-3.1 `+.339→+.100`，Qwen3 `+.012→+.012`）。
     - **ROME 借层损失**：`+0.0166` → `+0.0106`（配对降幅 `+0.0061 [-0.040, +0.073]`）。
     - **共享层策略均值**：`Spec` `.583→.580`，`Joint` `.553→.553`，`ShAE` `.575→.575`，`ShR` `.506→.557`。
4. **既有动态裸响应对照复核（无新增 GPU 实验）**：从 `phase36_master_report.json` 恢复并核验 `bare_ae`：仅按 AlphaEdit 裸响应动态选层在 CF-Conf 仅得 **0.1257**（vs. Dynamic OpRank 0.6049，$p=.0001$），ZsRE-Conf 仅得 **0.1625**（vs. 0.2927，$p=.0001$）。

---

## 6. 全量独立盲审与 Advisor 原文归档

所有审稿与顾问报告均原封不动保存，未作任何删改：
- Round 1 独立盲审原文：[phase47_round1_blind_review.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase47_round1_blind_review.md)
- Round 1 Senior Advisor 原文：[phase47_round1_advisor.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase47_round1_advisor.md)
- Round 1 逐项决策表：[phase47_round1_decision_table_zh.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase47_round1_decision_table_zh.md)
- Round 2 独立盲审原文：[phase47_round2_blind_review.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase47_round2_blind_review.md)
- Round 2 Senior Advisor 原文：[phase47_round2_advisor.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase47_round2_advisor.md)
- Round 2 逐项决策表与停止裁决：[phase47_round2_decision_table_zh.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase47_round2_decision_table_zh.md)

---

## 7. 最终推荐版与历史版本优缺点对比

| 维度 | Round 1 (`round1_main.pdf`) | Round 2 (`round2_main.pdf`) | Round 2 Post-Audit (`main.pdf`, 推荐) |
|---|---|---|---|
| **核心优势** | 语言最轻盈（Presentation 4.5），叙事流畅。 | 补齐 L0–L3 LORO 证据，主表直出十组范围，机制归因更严密，Excitement 与 Overall 跃升至 4.0（Accept）。 | 完整保留 Round 2 的结构与 4.0 级论证力，同时彻底修复统计家族、表 11 显存口径、模型选择时点、ZsRE 抽样差异与 60 组合计数 6 处隐患，表 13 行距更易读。 |
| **相对短板 / 权衡** | 十组结果藏在附录，早层解释不够到位，被盲审质疑过度概括“中层偏好”。 | 附录表格偏密，且存在上述 6 项统计/显存/披露口径细节瑕疵。 | 审后修正未再跑第 3 轮盲审（但仅涉事实/口径修正与 1 行排版调整，未改变任何主结论或图表结构）。 |

---

## 8. 科学正确性、冻结校验与排版最终审计报告

- **公式与代码一致性**：已由 Senior Advisor 与本端双重核验 Eq. (1)–(10)、附录 A 缩放恒等式、置换上界、稳定排序、双前缀、19/20 负例、单有效层 0.5 规则及平局规则，与 `src/locweak/phase21_oprank/oprank_frozen.py` 100% 一致。
- **核心数值一致性**：19,600 条全层扫描记录（0 条 $H$ 误算、0 条权重恢复异常）、Table 1–13（含 Table 10 全部 240 个单元值与 Table 11 修正后的 `loc_peak_vram_gib`）、Figure 1–4 及 L0–L3 LORO 数据全部通过机器核验。
- **审计边界如实说明**：表 5 少量分模型组内 CI、附录 C 个别历史重采样 p 值及表 8 独立检验 p 值系对照既有阶段报告核验，未重新抽样；参考文献外部 URL 未联网逐篇复核。
- **冻结文件 SHA-256 校验（全程未触碰）**：
  - `paper_ACL/acl.sty`: `19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de`
  - `src/locweak/phase21_oprank/oprank_frozen.py`: `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`
  - `data/phase21_oprank/multibank_manifest.json`: `f306e2a31ad45f5f3af22cc9135d2350a42110a7edb0ee0f1302921a6c9cd715`
- **版面与匿名性**：
  - 总页数 18 页，**正文（标题至 Conclusion）严格 ≤ 8 页**（Conclusion 止于第 8 页第 568 行，Limitations 紧随其后并延续至第 9 页，Ethical Considerations 与 References 在第 9–11 页，Appendix A–D 在第 11–18 页）。
  - `pdflatex + bibtex + pdflatex × 2` 编译输出 **0 Warnings、0 Overfull `\hbox`、0 Undefined references**。
  - 全文检索确认 **0 作者身份、0 本地路径、0 GitHub 链接、0 TODO/?? 残留**。

---

## 9. 核心文件与可复现性地图

- **LaTeX 源码与最终 PDF**：
  - 主入口与最终 PDF：[main.tex](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/main.tex)、[main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/main.pdf)
  - 章节目录：[paper_ACL/sections/](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/sections/)（`abstract.tex`, `intro.tex`, `related.tex`, `formulation.tex`, `empirical.tex`, `method.tex`, `evaluation.tex`, `conclusion.tex`, `limitations.tex`, `appendix.tex`）
  - 轮次快照目录：[paper_ACL/snapshots/](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/)（`round1_main.pdf`, `round2_main.pdf`, `round2_post_audit_main.pdf`）
- **图表与绘图脚本**：
  - Figure 1 重绘脚本：[make_phase47_figures.py](file:///data0/shuhanliu/code/localization_weakness/scripts/make_phase47_figures.py) → `paper_ACL/figures/fig1_empirical_curves.pdf`
  - 全部图件：`paper_ACL/figures/{fig1_empirical_curves,fig2_swap_decomp,fig3_oprank_overview,fig4_efficiency}.pdf`
- **核心数据与诊断代码**：
  - 冻结方法实现：[oprank_frozen.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase21_oprank/oprank_frozen.py)
  - 主实验汇总：[phase36_master_report.json](file:///data0/shuhanliu/code/localization_weakness/results/phase36_deepseek_paper/phase36_master_report.json)
  - Round 2 L0–L3 LORO 诊断脚本与结果：[run_round2_diagnostics.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase47_diagnostics/run_round2_diagnostics.py)、[round2_diagnostics.json](file:///data0/shuhanliu/code/localization_weakness/results/phase47_diagnostics/round2_diagnostics.json)

---

## 10. 人工接管与投稿前最终检查清单（可选精细润色）

核心事实、数值、统计与版面均已到位，你在人工接管阶段只需按个人偏好决定以下轻量润色（均不需任何新实验）：
1. **摘要可选微调（对应 Blind Major 4.1 & 4.3）**：目前摘要已如实说明 ZsRE 依赖参考提示；若希望更显眼地回应审稿人，可将末尾两句微调，点明“在全部 10 组 ZsRE 额外参考集上静态策略落后于动态策略与 Random”或“逐请求匹配效应在 ROME（−0.013）与 AlphaEdit（+0.018）上方向相反”（注意控制摘要总词数不超过当前长度）。
2. **§6.3 可选补一句早层伴随说明（对应 Blind Major 4.2）**：在讨论 `Key with AlphaEdit scale` 的 10/10 胜出后，可酌情加一句 `Much of this gain coincides with avoiding very early layers on DeepSeek and Llama-3.1.`，与 Finding 3 形成更强呼应（不超出已有证据边界）。
3. **表 9 图注可选补充 ZsRE 零分拆解（对应 Blind Major 4.5）**：已由 Advisor 核验原始端点：ZsRE-Conf 主集 OpRank-Static 共 1,200 次编辑，768 次（64.0%）得零分，其中 `Gen=0` 占 484 次、`Loc=0` 占 419 次、`Eff=0` 占 127 次、`KR=0` 占 0 次（存在重叠；仅 Loc 失败 273 次、仅 Gen 失败 247 次）。可按版面空间决定是否写入表 9 图注。
4. **§5.1 术语微调（对应 Blind Minor 1）**：可将 `editor response` 首次定义补充为 `a local signed coefficient under the editor's normalization`。
5. **参考文献人工核对**：逐条核对 `paper_ACL/custom.bib` 中 2025–2026 年论文（如 `xu2026fidal`, `datta2026golden`, `liu2026cake`, `fang2025alphaedit`, `yan2025keys`）的最终发表出处、页码与年份是否与 ACL 2027 截稿时的最新正式出版记录一致。
6. **匿名代码包与 ARR 表格准备**：整理不含个人路径/姓名的匿名补充代码包，并核对 ARR/ACL 官方 Checklist（Limitations 位置、Ethical Considerations、Reproducibility、Artifacts 许可协议）。
7. **最终通读 PDF**：在提交前通读 `paper_ACL/main.pdf` 全文 18 页，确认打印缩放下表 2、表 4、表 5、表 13 的清晰度符合个人预期。

---

## 11. 关于 ACL 主会投稿准备度与剩余风险的诚实判断

- **总体准备度**：**已完全具备进入人工终审与正式投稿 ACL Main Conference 的条件**。独立盲审（4.0/5 Accept，Confidence 4.5/5）与 Senior Advisor（Weak Accept 至 Accept 区间）均高度认可本文的三项硬核资产：（1）19,600 次受控全层配对扫描；（2）简洁、优雅且可跨任务复用的 Eq. (5) 保频置换诊断；（3）代数动机清晰、零标签零试编辑的 OpRank-Static 及其在 CounterFact 10/10 参考集上的稳健收益与受控响应尺度干预。
- **最现实的投稿风险（供提前准备 Rebuttal 预案）**：
  1. **ZsRE 参考集失稳与跨基准普适性**：强硬审稿人仍可能认为方法主要在 CounterFact 上可靠，在 ZsRE 上未形成稳定静态优势。应对思路：在 Rebuttal 中坚持“实证诊断 + 有界方法”的定位，强调本文并未宣称普遍静态 SOTA，而是首次量化了静态复用何时成立、何时失效。
  2. **完整向量方向 vs. 固定方向 + 尺度（以及避开早层）的分离度**：审稿人最容易追问的机制问题是“如果在排除 L0–L3 的受限候选层上重跑 Table 13b，尺度收益还剩多少？”。若有余力在投稿后 Rebuttal 期间做一项轻量实验，**排除 L0–L3 的 Table 13b 受限控制**以及**全层因子从零构建壁钟时间实测**是性价比最高的两项 Rebuttal 补强。
  3. **三模型组合的后验确定**：附录 B 已诚实披露。面对质疑时，可依托 `CF-Conf` 上即使在原含 GPT-J 组合（+0.0277）与四模型组合（+0.0306）下均保持正向增益的留存记录，证明结论并非选模假象。

**结论**：自动化迭代已在最合理的节点（Overall 4.0/5 + 零严重科学错误 + 6 项审后勘误闭环） cleanly 结束，建议直接在此版本基础上进行人工终审与投稿。
