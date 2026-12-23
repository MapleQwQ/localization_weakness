# OpRank 论文 Phase 31 深度润色、叙事重构与盲审审计报告（ACL 2027）

本报告记录针对 ACL 2027 匿名稿件（*"Where Should We Edit a Fact? Operator-Aware Layer Selection for Rank-One Knowledge Editing"*）开展的 **Phase 31 深度叙事重构、去防御化英文润色、低成本缓存分析、图表精修、完全盲审独立评估及最终零容忍事实/数学/合规审计** 的全过程与交付成果。

> **冻结与合规约束核验**：
> - `src/locweak/phase21_oprank/oprank_frozen.py` SHA-256：`6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`（100% 未修改）
> - `paper_ACL/acl.sty` SHA-256：`19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de`（100% 未修改）
> - `scripts/make_acl_oprank_figures.py` SHA-256：`8dd8f43b6e0fe5b11b76fb0af83c4fdbc4bd885b638db9dc625d84fe25a6703c`
> - `paper_ACL/main.pdf` SHA-256：`d70530d3e3e9403b2cdbbda9b459ef85467131d4ceeeb01c00afab98ab1a2c3c`（全量 `pdflatex + bibtex` 干净重编，零告警/零超框 `CLEAN_LOG` / `CLEAN_BIB`，正文严格止于第 8 页末尾第 515 行，`Limitations` 从第 9 页首行开始，总计 20 页；摘要渲染词数 180 词；零负 `\vspace`、零字体压缩 hack、零 `Strong-Fixed` 残留、零匿名泄露）。

---

## 一、全流程评审演进总览

| 阶段 | 独立评估对象 | Soundness | Excitement | Presentation / Readability | Overall | 关键结论 |
|---|---|---:|---:|---:|---:|---|
| 基线审查（`p31-baseline-review`） | 润色前稿件 | 4/5 | 4/5 | 3/5 | 3/5（Borderline Accept） | 科学问题与证据扎实，但全文高度压缩、防御性从句堆叠，Empirical→Spillover 缺少实证桥接，Appendix C/D 统计与 Holm 清单难核对 |
| 盲审独立评估（`p31-blind-review`） | Phase 31 主轮重构后（零历史上下文盲审） | 4/5 | 4/5 | 3/5（含精细可落地润色建议） | **4/5（Weak Accept）** | 审稿人明确表态支持主会录用（*"I would argue for acceptance"*）；提出 5 项高价值概念/术语/清晰度收口建议（已全量落地） |
| 最终零容忍审计（`p31-final-audit`） | 盲审精修版 | — | — | — | **1,689 项表格数值 0 误差**；发现 3 项阻断报告精确性问题 + 6 项措辞微调 | 全部 3 项阻断与 6 项微调均已逐项修复并重新全量编译通过 `CLEAN_LOG` |

---

## 二、逐章节逻辑、语言问题诊断与具体修改

### 1. Abstract（`paper_ACL/sections/abstract.tex`）
- **原问题**：将置换占比、资格限定与编辑器反转挤在同一长句；在介绍 `+.023`、`+.046` 之前未命名评测指标；出现生硬缩写（`answer-unlabeled prompts`、`signed gain`、`prefix-retention locality`）；尾句中 `where neither beats random` 的指代对象模糊。
- **具体修改**：
  - 改写为清晰的两段式结构（第一段：问题与实证发现；第二段：`OpRank`/`OpRank-Static` 方法、独立核心结果与 `Dynamic OpRank` 边界）。
  - 明确给出评价指标（`0--1 harmonic editing score`），将 `signed gain` 改为通俗的 `aggregate gain over random selection`，将 `OpRank-Static` 的十库确认集结果（`+.023` on held-out CounterFact、`+.046` on held-out ZsRE，主要集中在 Llama-3.1）独立成句。
  - 尾句明确说明 `Dynamic OpRank` 仅在 ZsRE 上超过 `OpRank-Static`（`+.034`），且移除输出前缀保留后优势基本消失、两种模式均未在 ZsRE 上可靠超过随机选层。
  - 精确控制为 **180 渲染词**（落在 150–180 词目标区间）。

### 2. Introduction（`paper_ACL/sections/intro.tex`）
- **原问题**：宣称提出两个问题却写出三个问句；长句几乎复读摘要；在解释“编辑器更新规则本身携带定位信息”之前直接抛出 RQ2；`dual` / `shifted subject contexts` 引入过急；末尾贡献列表像目录清单，缺乏实质结论收束。
- **具体修改**：
  - 保留直观的 **Ferrari 333 SP → Honda** 案例，在引言即点出 \citet{hase2023does} 与“编辑器已决定不同输入如何激活更新”的过渡句，自然引出精确对应的 **RQ1**（现有动态定位器收益来源）与 **RQ2**（能否无标签/无试编辑地从更新规则直接选层）。
  - 将“预设竞争力 + 94.7% 置换保留”与“跨编辑器深度反转”拆为两句，并点出核心洞见：**无需为每条事实重新求解“改哪一层”**。
  - 用直白自然语言阐释秩一更新的内积缩放结构，突出 **`OpRank-Static`**（20 条标主体的无答案提示离线投票、零在线定位开销、每条请求仍重算新权重更新）与 **`Dynamic OpRank`**（检验逐请求选层增量价值）的定位分工。
  - 用紧凑的结论型收尾段替代冗余的目录式贡献清单，直接点明核心发现与适用边界。

### 3. Problem Formulation（`paper_ACL/sections/formulation.tex`）
- **原问题**：直接给出静态与动态两个理想目标公式（Eq. 2–3），缺少操作层面的对比说明，也未明确区分不同基线可访问的信息集合。
- **具体修改**：在 Eq. (2)–(3) 前先阐明部署时的二选一策略（全流复用单层 vs. 逐请求选层），在公式后一行清晰区分 **Preset (`Fixed`)**、**Offline Static**（辅助提示）、**Dynamic**（当前请求）与 **Post-hoc Oracle**（事后真实编辑结果）的信息边界。

### 4. Empirical Study（`paper_ACL/sections/empirical.tex`）
- **原问题**：
  - 未在 Eq. (4) 说明调和平均对单项归零的惩罚特性（导致后文 ZsRE 零分率机制铺垫不足）；
  - Finding 1 与 Finding 2 之间缺少自然过渡，且堆叠了过多防御性子句；
  - Finding 2 直接进入公式，未先用自然语言解释置换操作，也未在正文正面说明 `94.7%` 是带正负抵消的聚合分解（`8/18` 为负、平均绝对变化 `.028`）；
  - Finding 3 中的 `training-fold` 未在正文说明是 leave-one-relation-out；
  - **最关键漏洞**：Design Takeaway 仅用 `87/96` 泛化失败支撑 Transfer，完全缺少对 **Spillover** 的实证桥接！
- **具体修改**：
  - 在 Eq. (4) 后明确指出归零惩罚使 $H$ 对完全失败高度敏感；
  - 精简 `Fixed` 预设说明并展开 Table 1 中的缩写（`WilKE`、`FiDAL`、`AE`），标注“50 条请求逐层评估（9,600 次编辑）”及 Qwen LGA 过滤敏感性索引；
  - Finding 1 结尾直接以问题过渡到 Finding 2；Finding 2 先说明“均匀置换下每条请求以概率 $p_\ell$ 分配到层 $\ell$”，正面并列呈现 `94.7%` 聚合保留率与 `8/18` 负值/平均绝对变化 `.028` 的抵消性质，并区分样本上界与 18/18 事后最优固定层胜出事实；
  - Finding 3 明确写出 `selecting the best layer on the remaining relations (leave-one-relation-out)`；
  - **补齐 Empirical → Method 桥接**（`From diagnosis to design`）：明确提出核心估计问题（最优固定层是事后的，需在编辑前估计），并同时呈现 **87/96 零分固定层编辑在复述泛化上归零（`Gen=0`）**（按最终审计微调精确措辞，避免把 6 例同时失败 `Eff`/`Loc` 的样本过度归因于单一复述原因）与 **8,643 例低全局漂移（参考集平均前向 `KL <= .02`）成功编辑中仍有 2,077 例（24.0%）局部保持 `Loc <= .5`**，使 Transfer 与 Spillover 双探针均具备坚实实证动机。

### 5. Method（`paper_ACL/sections/method.tex`）
- **原问题**：核心算法 `OpRank-Static` 隐藏在三个技术小节之后；Eq. (6)–(7) 把“$\|\mathbf{v}_\ell\|_2$ 约消”与“$\mathbf{d}_\ell$ 可在目标优化前计算”揉在同一因果句里，且未在公式前直观解释 ROME 与 AlphaEdit 构造 $\mathbf{d}_\ell$ 的物理含义；未说明“因果注意力下后置词不影响主体末位键”；声称序数排名 `without hyperparameters` 且 `modal voting approximates Eq. (2)` 存在轻度夸大；早先存在无依据的 `outlier-resistant` 措辞。
- **具体修改**：
  - 第 4 节开篇直接陈述核心科学假设，并预览三步流程与 `OpRank-Static` / `Dynamic OpRank` 双模式；
  - §4.1 明确区分同层范数比约消机制与编辑前可得性，先用通俗语言解释 ROME 归一化（原始提示响应恒为 1）与 AlphaEdit 零空间投影抑制，再给出 Eq. (7)，并精准界定 `valid layer` 的数值守卫（`|\text{denom}| >= 10^{-8}` 显式用于 ROME/r-ROME，AlphaEdit 在 $\lambda>0$ 下自动成立）；
  - §4.2 清楚解释因果注意力为何需要前缀上下文，给出 Eq. (8)–(9) 后加入直观的三层排名算例（$\{0, 0.5, 1\}$，$S_\ell \in [0, 2]$），将 `without hyperparameters` 精确改为 `without tuning a trade-off weight`；
  - §4.3 明确将多数投票定位为针对 Eq. (2) 的简洁启发式（`a simple heuristic for Eq. (2) that avoids comparing raw score margins across prompts`），彻底删除 `outlier-resistant`。

### 6. Evaluation（`paper_ACL/sections/evaluation.tex`）
- **原问题**：
  - §5.1 混合了开发期选型、数据集划分、基线差异与 ZsRE 指标说明，且未明示 ZsRE 前缀保留不等于事实正确；
  - §5.2 存在一个重要科学发现未展开（CF-Conf 上 `OpRank-Static` 主要提升 `Loc .883→.946` 而非 `Gen .588→.585`），且将十库结果与原始库敏感性检查（`Uniform L5/L6`、无过滤 `LGA`）混在同一句；
  - §5.3 标题问动态何时有效，首段却先比较 4 个基线而非直接对比 Static；Table 3 缺少 `Fixed`/`Random` 参照；曾误把 `2,744` 次跨模型-编辑器-银行的匹配分配写成 `requests`；
  - §5.4 消融表行名晦涩（`Spillover only`），与 Table 3 的星号 `*` 含义冲突，且 `Matched key/swap` 解释滞后、因果措辞略强；
  - §5.5 重复罗列图 5 中的大量耗时数字，未在主文强调“共享因子初始构建时间未计入”与 `r-ROME` 49.2 GiB 上限。
- **具体修改**：
  - §5.1 清晰分离主基准选型（含 `ROS` 简注）与冻结确认集/十库敏感性设计，并在正文直接指出 ZsRE `Loc` 衡量的是保留模型原输出前至多 $k$ 词（无需事实正确），统计口径统一表述为 `10k request bootstraps, sign-flip tests, and Holm correction`；
  - §5.2 突出 CF-Conf 上 `Loc .883→.946`（其余三项变动 $\le .004$）的行为签名，显式隔离十库结果与原始库敏感性检查，完整报告分模型/单对敏感性（Llama-3.1 `+.066/+.167`、剔除 Llama/AlphaEdit `+.017/-.012`、仅 GPT-J+Qwen3 `+.001/-.014`）及 WikiRec 主体重叠边界，并以实用总结句收束；
  - §5.3 开篇直击 Table 3 匹配对比（标题补充 `Fixed`/`Random` 参照与清晰调整 $p$ 值），清晰叙述 Llama-3.1/ROME 从原库 5/20 票选 `L23` 到十库 9/10 选 `L1` 的反转案例，严格修正为 `2,744 matched assignments (186/200 requests)` 并区分全量 12,000 分配的非零率/条件均值，明确“十库完整置换因缓存缺失未可得，逐请求匹配机理仍未决”及“均未显著超越 `Random`”；
  - §5.4 将 Table 4 行名规范为 `Remove Transfer` / `Remove Spillover`，统一符号（`*` 在 Table 3/4 均表示 Holm $p_{\text{H}} < .05$，`^{\diamond}` 表示未校正 $p<.001$），克制解读响应匹配对照（支持编辑器条件化响应缩放，而非因果归因全部增益）；
  - §5.5 精简图 5 已展示的重复数字，明示排除初始共享因子构建、主编辑器 30–48 GiB（`r-ROME` 至 49.2 GiB）峰值分配张量显存。

### 7. Related Work, Conclusion, Limitations & Ethics（`related.tex`, `conclusion.tex`, `limitations.tex`, `ethics.tex`）
- **Related Work**：改为两段流畅连贯的散文（`Knowledge Editing` 与 `Localization for Knowledge Editing`），准确保留 `CaKE` 归属知识编辑、`CAKE` 归属定位，突出相对 \citet{hase2023does}、`LGA` 与 \citet{yan2025keys} 的核心差异。
- **Conclusion**：重写为简洁有力的短句组合，依次回答 RQ1、RQ2、响应匹配机制发现与动态选层边界，零堆砌从句、零生造复合词。
- **Limitations & Ethics**：`Limitations` 清晰分为三大主题（编辑方法范围、泛化与提示敏感性、评测与计算假设），补齐 `WikiRec` 数值优势（$p_{\text{H}}=.065$）、`Random` 显著性限定与 `r-ROME` 49.2 GiB 上限；`Ethics` 直接引用 24.0% 低 KL 局部损伤实证发现。

### 8. Appendix（`paper_ACL/sections/appendix.tex`）
- 将 Appendix C 跨页长段统计协议重构为结构化全宽表 **Table 8（`tab:app_stats_proto`）**，覆盖全部 11 类统计检验（含独立 empirical `Random` 家族、探索性编辑器分组置换、动态置换 10k 普通/9,999 错排+1 与 seed 2027，以及脚注列明的未校正敏感性测试）。
- 将 Appendix D 难读的 98 项 Holm 项目符号清单重构为清晰的 8 列双区块矩阵 **Table 9（`tab:app_holm_p`）**，完整保留全部 98 个精确 $p_{\text{H}}$ 值并指向 Table 2 方向。
- 新增 **Exploratory editor-grouped request matching** 小节（完整报告类内独立重采样与跨模型共享请求重采样两种敏感性）。
- 统一全部 15 张附录表（Tables 5–19）的术语与格式：全表统一 `Dynamic OpRank`、`AE`、`Llama-3.1`/`Qwen3`、`CF-150`/`CF-Conf`/`ZsRE-Conf`、`FiDAL (down@1)`、`response-matched`、`Remove Transfer`/`Remove Spillover`、`Bare Resp. Only`（替代歧义的 `Orig. Only`）、`H_{\text{no-Loc}}`（替代易误解的 `H_{-Loc}`）、`Select (s)`（替代与 Locality 冲突的 `Loc (s)`）、`Static Drop %`/`Dyn. Lead %`、$\Delta_{\text{-p}}/\Delta_{\text{-m}}$（与交互项 $I$ 清晰区分），并高亮 Llama/ROME ZsRE 关键反转行。

---

## 三、低成本缓存补充分析结果与论文写入决策（零新增 GPU 实验）

经独立脚本直接重放 Phase 7/11/16/21/28 存档缓存（任务 `p31-supp-analyses` 并在 `p31-final-audit` 中二次独立复现），得出 4 项精确结论：

| 补充分析项 | 精确量化结果 | 敏感性与局限 | 论文写入决策 |
|---|---|---|---|
| **1. 编辑器分组请求匹配（9,600 次实证编辑，普通置换）** | `ROME` 均值 `-.0129`（GPT-J `-.0152`, Llama `-.0214`, Qwen `-.0021`）；`Single-Layer AlphaEdit` 均值 `+.0206`（`-.0025`, `+.0398`, `+.0245`）；差值 **`AE − ROME = +.0334`**。模型内独立重采样（seed 42）：fixed-donor CI `[.0063, .0612]`、plug-in CI `[.0108, .0545]`、$p=.018$；跨模型共享请求重采样（seed 42）：fixed-donor CI `[.0074, .0591]`、plug-in CI `[.0122, .0530]`、$p=.0165$；25-step WilKE 重建：`+.0314, p=.017$ | 高度受 Llama-3.1 `FiDAL` 驱动（`AE +.0738` vs. `ROME -.0592`，描述性占差值 `44.2%`）；剔除 Llama-3.1 降至 `+.0196`（$p=.087$ / 共享请求 $.122$），剔除 `FiDAL` 降至 `+.0250`（$p=.130$ / 共享请求 $.103$）；18 次单面板剔除均保持正值（`+.0268`–`+.0406`） | **写入 Appendix D 探索性小节**，不提升为正文主结论，防止过度宣称 |
| **2. 低全局 KL 局部知识损伤（9,600 次实证编辑）** | `8,650` 例 `Eff=1` 编辑中，`8,643` 例在 24 条合成参考序列上的平均前向 `KL <= .02`；其中 **`2,077` 例（`24.03% → 24.0%`）仍存在 `Loc <= .5`**（`964` 例即 `11.2%` 出现 `Loc = 0`）。分编辑器：`ROME 30.3%`、`AlphaEdit 17.0%`；分模型：`GPT-J 27.5%`、`Llama 20.2%`、`Qwen 24.6%` | 人群为全层扫描成功端点（与 `Fixed` 300 编辑区分） | **写入正文 §3.2 `From diagnosis to design`、Ethics 与 Appendix D**，彻底补齐 Spillover 设计的实证桥接 |
| **3. 十库 `OpRank-Static − Fixed` 分模型拆解** | `CF-Conf` / `ZsRE-Conf`：`Llama-3.1 +.0656 / +.1666`（`+.066/+.167`）、`GPT-J +.0164 / -.0261`（`+.016/-.026`）、`Qwen3 -.0135 / -.0020`（`-.013/-.002`）；剔除 `Llama/AlphaEdit` 为 `+.0170 / -.0123`（`+.017/-.012`）；剔除整个 Llama-3.1 为 `+.001 / -.014`；实证扫描可复用层提升空间（$\max_\ell \bar{H}_\ell - \text{Fixed}$, R/A）：GPT-J `.0011/.0159`、Llama `.1120/.1016`、Qwen `.0168/.0000` | 确认增益高度集中于预设失配最严重的 Llama-3.1（尤其 `Llama/AlphaEdit` 在 `ZsRE-Conf` 贡献 `+.3384`） | **写入正文 §5.2**，清晰刻画方法获益条件与架构边界 |
| **4. 十库 `Dynamic OpRank` 完整置换可行性** | `CF-Conf` 缺失 `3,412 / 13,303` 唯一 donor 端点，`ZsRE-Conf` 缺失 `5,826 / 30,171` 唯一 donor 端点 | 无法从现有缓存离线构造完整十库置换 | **不启动新 GPU 实验**；在正文 §5.3 显式披露“完整十库置换因缓存缺失不可得，十库逐请求匹配机理仍未决” |

---

## 四、图表视觉精修汇总（`scripts/make_acl_oprank_figures.py`）

全部 7 张矢量图均保持原精确印刷尺寸、零光栅图（`images: 0`）、零文字重叠（`overlaps: 0`）、零裁切（`clipped: 0`）、零禁用词（`forbidden: 0`）、最小字号 `>= 7.5 pt`：

- **Figure 1（`fig1_empirical_curves.pdf`）**：放大 Llama-3.1 `Early − Mid` 注释并明确标注 `(band means)`，与单层峰值清晰区分；图注说明 `Early/Middle/Late` 分别对应 $[0,25\%)$、$[25\%,75\%)$、$[75\%,100\%)$。
- **Figure 2（`fig2_swap_decomposition.pdf`）**：移除左图底部冗余公式，右图底部加入清晰异质性徽章 `Per-setting spread: 8/18 negative · mean |Δ| = .028`，呼应 Appendix Figure 6。
- **Figure 3（`fig3_oprank_framework.pdf`）**：延续简洁的三栏柔和卡片图式，强化 `Offline: OpRank-Static`（`Only layer index ℓ̂ reused`）与 `Online: Dynamic OpRank` 标题与输出徽章，简化微缩网络细节，图注注明示例票数与分数为示意值。
- **Figure 4（`fig4_static_vs_dynamic.pdf`）**：略微增大十库蜂群点与原始库空心三角线宽，顶栏图例注明 `Mean and conditional 95% request CIs`，右列标题改为更直观的 `ΔH > 0`。
- **Figure 5（`fig5_efficiency.pdf`）**：展开缩写 `resident + preload` 与 `editor-agnostic`，将在线行名称统一为 `Dynamic OpRank`，图注注明不含共享因子初始构建时间且显存为峰值分配张量显存。
- **Figure 6（`fig_app_swap_panels.pdf`）**：保持原高清晰度版本不变。
- **Figure 7（`fig_app_editor_interaction.pdf`）**：在左右两个子图各自 x 轴下方分别标注 `← larger gain: ROME | larger gain: AlphaEdit →`，彻底消除“跨面板比较”的误读风险。

---

## 五、盲审独立评估与最终零容忍审计总结

### 1. 盲审独立评估（`p31-blind-review`，零历史上下文）
- **评分**：Soundness **4/5** | Excitement **4/5** | Presentation/Readability **3/5** | Overall **4/5（Weak Accept）**。
- **11 项问题核心反馈**：审稿人认可“94.7% 置换分解 + 编辑器深度反转 → 20 条无标签提示离线选层”是一条非常连贯且有说服力的 ACL 主会科研故事，实证控制与负结果披露异常诚实；同时针对摘要命名指标、引言 RQ2 过渡、Finding 2 抵消说明、Method 代理假设与多数投票启发式定性、§5.2 原始库与十库敏感性分离、§5.3 ZsRE 前缀保留与 `Random` 参照、Table 3/4 符号统一以及 15 张附录表术语规范提出了极高价值的精修建议——上述建议已在第 6 步 **全量批判性落地**。

### 2. 最终零容忍事实、数学、统计与合规审计（`p31-final-audit`）
- **独立程序化复现结果**：
  - 两个冻结文件 SHA-256 100% 匹配；
  - 全部 19 张表中 **1,689 项数值字段 0 误差**；
  - Table 9 全部 **98 个 Holm 校正 $p_{\text{H}}$ 值 100% 匹配**；
  - Eqs. (1)–(9) 与 `oprank_frozen.py` / `rome_editor.py` / `alphaedit_editor.py` 完全一致；
  - 33 篇参考文献（含 `CaKE`、`CAKE`、`Hase et al. 2023`、`Yan et al. 2025`、`Datta et al. 2026`、`Xu et al. 2026`）全部核验准确且全部交叉引用解析无误。
- **检出并已 100% 修复的 3 项阻断与 6 项微调**：
  1. **Blocking 1**：补全 Appendix Table 8（新增 empirical `Random` 独立 6 对比家族、探索性编辑器分组置换、动态置换 10k/9,999+1 与 seed 2027、以及脚注列明所有未校正测试）。
  2. **Blocking 2**：在 Appendix D 探索性编辑器分组置换段落中显式披露模型内独立重采样与跨模型共享请求重采样（seed 42）两组 CI 与 $p$ 值。
  3. **Blocking 3**：将 §5.3 的 `2,744 requests` 精确更正为 `2,744 moves off L0--L1 (186/200 requests)`，并明确 `.330→.368` 与 `.866 vs. .867` 是全量 12,000 次匹配分配的总体指标。
  4. **Minor 1–6**：同步补齐 `Limitations` 中 `WikiRec` 数值优势（$p_{\text{H}}=.065$）与 `Random` 显著性限定、缓和 §5.4 与 Conclusion 的因果措辞、恢复 §5.2 剔除 `Llama/AlphaEdit` 单对边界（`+.017/-.012`）、将 §3.2 `87/96` 措辞精确为 `have zero paraphrase generalization`、明确 `unfiltered LGA` 限于 CounterFact / `$p_{\text{H}}\le.0052$` 限于 4 个主汇总列 / `r-ROME` 峰值显存 `49.2 GiB`、并区分 `ROME/r-ROME` 显式 $10^{-8}$ 分母守卫与 `AlphaEdit` 自动满足。
  5. **重新全量编译**：已执行新鲜 `pdflatex → bibtex → pdflatex → pdflatex`，`main.pdf` 时间戳严格晚于所有 `.tex` 源文件，日志 **`CLEAN_LOG` / `CLEAN_BIB`**，正文精准落于 8 页以内。

---

## 六、仍存的真实科研风险与投稿前建议

以下风险源于当前冻结方法与既有实验范围的客观科学边界，而非写作或统计瑕疵：

1. **跨架构增益集中于 Llama-3.1（最重要风险）**：十库 `OpRank-Static − Fixed` 在 Llama-3.1 上高达 `+.066 / +.167`，但在 GPT-J 与 Qwen3 上平均仅 `+.001 / -.014`（因这两者预设层本身已接近最优可复用层）。**建议**：**无需为冲分强行调参或再扩新模型**——当前稿件已通过实证可复用层空间（Llama `.112/.102` vs. GPT-J/Qwen `.000–.017`）与清晰定位（*“当某模型-编辑器组合缺少可靠预设时，OpRank-Static 最有价值”*）诚实自洽地呈现该边界，强行扩模型反而引入新一轮计算与协议变更风险。
2. **ZsRE 局部保持指标依赖前缀保留且未超过 `Random`**：由于基座模型在 ZsRE 上仅 6.2%–11.1% 输出原词典别名，操作性 `Loc` 退化为前缀保留，且 `Random` 在 ZsRE-Conf 上达到 `.326`（与原库 Static `.328` 无显著差异，且显著高于十库 Static `.285`）。**建议**：**维持当前坦诚披露即可**；盲审明确肯定这一负结果披露显著提升了论文可信度（Soundness 4/5）。
3. **响应匹配对照表明“响应缩放”而非“精确对偶方向”承载了大部分收益**：`Matched key` 与 `Matched swap` 在 `CF-Conf` 与动态 `ZsRE-Conf` 上恢复了绝大部分性能，仅在原库 `OpRank-Static / ZsRE-Conf` 上精确方向保留显著优势。**建议**：**保持当前克制主张**（主张“编辑器条件化响应排序”而非宣称“精确方向处处必要”），避免被理论型审稿人抓过度解读。
4. **单层秩一编辑范围与十库动态置换缓存缺口**：当前范围限定在单层单请求秩一编辑（ROME、r-ROME、单层 AlphaEdit），且十库动态选层未做完整置换检验。**建议**：**均已在 Limitations 与 §5.3 透明界定，投稿前无需补跑大规模 GPU 实验**；仅在收到 Camera-ready 或审稿 Rebuttal 明确要求时，再优先考虑在第四个开源模型（如 Mistral/Gemma）上做轻量验证。

### 匿名投稿打包提醒
上传 ACL 2027 匿名压缩包时，请仅保留当前稿件所需文件（`main.tex`、`acl.sty`、`acl_natbib.bst`、`references.bib`、`sections/*.tex`、`figures/fig1_empirical_curves.pdf`、`fig2_swap_decomposition.pdf`、`fig3_oprank_framework.pdf`、`fig4_static_vs_dynamic.pdf`、`fig5_efficiency.pdf`、`fig_app_swap_panels.pdf`、`fig_app_editor_interaction.pdf`），**务必排除**任何历史遗留旧图、`main.log`、`main.aux`、`main.blg` 及 `FREEZE_MANIFEST.json`。
