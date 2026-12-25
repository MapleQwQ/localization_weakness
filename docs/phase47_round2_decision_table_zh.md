# Round 2 审稿与 Advisor 决策表及停止条件裁决

## 一、Round 2 评估总览
- **独立盲审（PDF-only，`phase47-round2-blind-reviewer`）**：
  - Soundness: **4.0 / 5**
  - Excitement: **4.0 / 5**（较 Round 1 的 3.5 提升）
  - Presentation & Readability: **4.0 / 5**（较 Round 1 的 4.5 回落 0.5，主要因附录表格更密与跨页跳转）
  - **Overall Assessment**: **4.0 / 5（Accept）**（较 Round 1 的 3.5 Borderline Accept 提升）
  - Confidence: **4.5 / 5**
- **Senior NLP Advisor（`phase47-round2-advisor`）**：
  - 核心数值、公式与冻结实现全面通过，**未发现足以推翻任何核心科学结论的错误**。
  - 发现 6 项无需新实验的精确事实/口径勘误（P0），明确建议执行 **Stopping Condition A**：冻结 Round 2 盲审快照，仅落实 6 项审后事实勘误并透明记录，不启动 Round 3。

## 二、逐项意见决策表

| 来源 | 编号/议题 | 级别 | 本轮决策 | 具体动作 / 理由 |
|---|---|---|---|---|
| Advisor Audit | P0-1：统计协议 Holm 家族与未校正 CI 口径 | P0 事实勘误 | **立即审后修正** | `appendix.tex` 明确 95% CI 未做多重校正，Holm 仅用于 p 值；如实交代原脚本继承的 7-comparator、7-summary 和 4-regime（CF-150/KE Avg./CF-Conf/ZsRE-Conf）检验家族，保留原 p 值。 |
| Advisor Audit | P0-2：表 11 显存口径混用 E2E 与 `loc_peak_vram_gib` | P0 事实勘误 | **立即审后修正** | 经源码与 `phase36_master_report.json` 独立复核后，表 11 在线选择行统一为 `loc_peak_vram_gib`（Dyn. resident 31.1/26.2、46.6/43.5、41.9/30.3；CT 16.2/19.8/19.4；FiDAL 16.3/20.7/19.6；WilKE 17.1/20.6/20.5）；图 4 图注明确离线为单次总耗时、在线为每请求中位数。 |
| Advisor Audit | P0-3：表 2 星号范围说明 | P0 事实勘误 | **立即审后修正** | `evaluation.tex` 表 2 图注明确定位为 `in main-set columns`，消除十组列未标星的歧义。 |
| Advisor Audit | P0-4：附录 A “60 additional reference sets” 计数措辞 | P0 事实勘误 | **立即审后修正** | 改为 `all 60 model--split--reference-set combinations (20 distinct sets)`，避免误读为 60 组独立参考集。 |
| Advisor Audit + Blind Minor 2 | P0-5：模型组合确定时点与推断条件披露 | P0 事实勘误 | **立即审后修正** | `appendix.tex` 如实写明最终三模型组合是在考察含 GPT-J 的更广评估结果后确定的，OpRank 规则已在评估 DeepSeek 前冻结，所报统计检验以该选定模型组合为条件。 |
| Advisor Audit + Blind Minor 4 | P0-6：ZsRE 主/额外参考集抽样差异及 3 处微观文字/排版 | P0 事实/版面修正 | **立即审后修正** | (a) 明确仅额外参考集经过显式跨分词器主体分词检查；(b) `empirical.tex` 修正动宾衔接句；(c) `evaluation.tex` 明确 26.7% (Fixed) 和 27.0% (Dynamic) 均降至 23.4%；(d) 表 5 Qwen3 关系项 `-.000` 改为 `-.0003`；(e) 表 13 增加行距（`\arraystretch=1.15`）改善可读性且保持 0 overfull。 |
| Blind Major 4.1 | 摘要进一步突出 ZsRE 十组均值反转 | 风格/润色 | **留作人工接管选项** | 正文 Table 2、§6.2、Conclusion 已正面披露 ZsRE 反转；保留人工最终决定是否再压缩摘要字数以写入具体十组结论。 |
| Blind Major 4.2 | 表 13b 排除 L0–L3 的受限尺度控制实验 | 需新实验 / 润色 | **实验拒绝（预算已尽）；文字留人工接管** | 额外诊断预算已由 L0–L3 LORO 耗尽；正文和附录已不宣称尺度收益独立于避开早层。可在人工接管时决定是否在 §6.3 增加一句早层伴随说明。 |
| Blind Major 4.3 | 摘要/结论中同时展示 ROME (−.013) 与 AlphaEdit (+.018) 异质性 | 风格/润色 | **留作人工接管选项** | 正文 Finding 2、Figure 2b 和 Table 5 已完整展示编辑器异质性；是否放入摘要交由人工权衡篇幅。 |
| Blind Major 4.4 | 小规模候选层短名单监督校准基线 | 需新实验 | **拒绝（超范围/超预算）** | 盲审明确定位为可选加强项而非录用前提；Table 6 跨半监督校准已提供可比参照。 |
| Blind Major 4.5 | 零分来源拆解与非断崖聚合指标 | 需新分析 / 润色 | **新聚合拒绝；零分计数留人工接管** | Advisor 已核验 ZsRE 主集 Static 的 768/1200 个零分来源（Gen=0: 484, Loc=0: 419, Eff=0: 127, KR=0: 0，可重叠），完整数据附于移交文档供人工决定是否写入表 9 图注。 |
| Blind Minor 1, 3, 5, 6 | 术语补充、因子从零构建耗时、附录表格排版、连续/批量/多层扩展 | 润色 / 未来工作 | **留人工接管或未来工作** | 现有日志无可靠全层从零构建计时，不编造；Limitations 已覆盖连续/批量/多层扩展。 |

## 三、停止条件裁决
- **触发条件**：**Stopping Condition A**（Round 2 独立盲审 Overall = **4.0 / 5 Accept**，且 Senior Advisor 核验确认不存在推翻核心贡献的严重科学错误）。
- **版本区分声明**：
  - `paper_ACL/snapshots/round2_main.pdf`（SHA-256: `c7202d5c...`）：**4.0 / 5 (Accept) 原始评审版本**，原封不动保留。
  - `paper_ACL/main.pdf` 与 `paper_ACL/snapshots/round2_post_audit_main.pdf`（SHA-256: `3a013066...`）：在 Round 2 基础上仅应用上述 6 项审后事实勘误与微观排版修正后的**最终推荐版本**。我们明确说明 4.0 分对应原始 `round2_main.pdf`，未在勘误后再额外跑一轮盲审，以防陷入无休止迭代或文本过度防御化回退。
