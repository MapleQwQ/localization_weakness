# CCF-A 论文大纲规划（阶段三 · 步骤 1 定稿）

> **目标版式**：`acmart [sigconf,screen]` 双栏顶会模板（直接复用 `latex paper/`，10 页正文含摘要/图表/数据可用性 + 约 2 页参考文献，具体页限按目标会届 ASE / ICSE / FSE 微调）。  
> **核心主线**：定位阶段观测到的代理信号，能否可靠预测完整编辑后的收益与回归损伤？

---

## 一、推荐英文题目

1. **首选推荐**：**Selecting Layers for Model Editing: An Empirical Study and a Calibration-Free Online Approach**  
   （在摘要首次出现 *calibration-free* 时明确限定为 *without labeled layer calibration for each model–task pair*，避免与冻结全局超参混淆。）
2. **备选（实证优先）**：**When Localization Scores Mislead: Evaluating Layer Selection Across Three Model Editing Tasks**
3. **备选（方法优先）**：**Smooth F-PER: Selecting Edit Layers with Short-Run Updates and Semantic Witnesses for Factual Edits**

正文方法命名统一沿用 **`Smooth F-PER`**（三任务主干）与 **`Witnessed Smooth F-PER`**（事实编辑自见证否决分支），不再新造缩写。

---

## 二、四个核心研究问题（RQ1–RQ4）

| 部分 | RQ 中文原意 | 英文原稿标题 | 核心判据 |
|---|---|---|---|
| **Part I · 实证** | **RQ1**：已发表定位器能直接支持哪些编辑任务？ | *Which Editing Tasks Can Existing Localizers Support?* | 6 种方法的输入先验、原生结构兼容性与实际运行覆盖 |
| **Part I · 实证** | **RQ2**：定位器选中的层能否为当前请求带来更好的编辑–回归权衡？ | *Do Localizers Select Layers That Improve the Edit–Regression Trade-off for Individual Requests?* | 同编辑器换层、全层实测编辑、保留选层分布的跨请求 1,000 次置换检验 |
| **Part II · 评估** | **RQ3**：免逐配置离线标注校准的在线选层，在三类任务上取得怎样的收益与回归？ | *How Well Does Online Layer Selection Balance Edit Success and Regression Across Tasks?* | 主干相对 `Native`、`G-only` 消融与冻结 `Strong-Fixed` 的配对效应、覆盖率、灾难落点与耗时 |
| **Part II · 机制与成本** | **RQ4**：事实语义见证何时能减少邻域误迁移，其收益对参考库与计算预算有多敏感？ | *When Do Semantic Witnesses Reduce Factual Spillover, and at What Cost?* | `Witnessed` 相对 `Smooth` 与同规则虚构对照 `Witnessed-Control` 的配对增量、逐案改选审计、换库稳定性与热定位延迟 |

---

## 三、分节大纲与页数预算（正文 10.00 页）

| 节与英文标题 | 页数 | 核心论点、小节结构与模块映射（`catalogue/`） |
|---|---:|---|
| **§1 Introduction** | 0.90（含摘要） | `abstract.tex` + `introduction.tex`。**1.1 一次选层如何改变一次修复**（Fig. 1 用官方 DINM 在 L31 vs L24 的实测对照开篇）；**1.2 问题与贡献**（引出 Fig. 2，明确声明 `Strong-Fixed` 的离线标注信息优势与见证的事实任务范围）。 |
| **§2 Problem Formulation and Study Scope** | 0.65 | `background.tex`。**2.1 受控干预定义**（固定请求、初始权重与编辑算子，仅替换定位器）；**2.2 评测指标与有效分母**（定义 `Eff`、`Gen`、`Loc-Reg`、`Gen-Reg-K/C` 与综合 `H`，明确基线答对条件与防止综合分掩盖单项损伤）。 |
| **§3 An Empirical Study of Six Published Localizers** | 2.15 | `empiricalstudy.tex`。**3.1 RQ1 结构先验与覆盖**（Table 1，剖析 4/6 方法仅原生支持单任务）；**3.2 RQ2 预期层与实测层**（Table 2 + Fig. 3，对照固定层、随机层与置换层，保留 `ROME-CT` 胜过随机等反向证据）；**3.3 失败根因与设计需求**（DINM 边界偏好、CREME 平局、早主体脆弱性；以设计探针 ESL 105/105 换库一致却仍选错说明“稳定性 $\neq$ 正确性”）。 |
| **§4 Online Layer Selection with Smooth F-PER** | 1.35 | `method.tex`。**4.1 统一主干 `Smooth F-PER`**（$\mathcal{C}_8(L)$、短程 $m=\min(T,\max(3,\lceil T/4\rceil))$、24 条合成三域全词表 $K_\ell$、$S_\ell=[G_\ell]_+/(1+K_\ell/0.02)$、弃权与破平局规则）；**4.2 事实自见证否决 `Witnessed Smooth F-PER`**（零新目标暴露贪心生成、$W_0$ 有效性过滤、短程内嵌零翻转顺位否决与 $K_\ell \le 0.02 \land S_\ell \ge 0.5 S_{\ell_1}$ 安全平台回退）；**4.3 观测范围与适用边界**（以 Fireworks/Photoshop 说明语义子空间盲区，说明 Safety/Code 直接复用主干）。 |
| **§5 Evaluation Protocol** | 0.85 | `experimentsetup.tex`。**5.1 数据、模型与基线**（列出实际任务–模型矩阵、划分与资格规则、离线冻结 `Strong-Fixed` 来源）；**5.2 统计检验、自然重合审计与统一计时口径**（明确探索/独立开发确认/一次性封存盲评三层区分，冻结弃权、灾难定义、主体块 Bootstrap 与统一热计时边界）。 |
| **§6 Evaluation Results** | 2.15 | `results.tex`。**6.1 RQ3 三任务权衡**（Table 3 跨双栏主表，含 `G-only` 消融与灾难落点）；**6.2 RQ4 事实见证增量与机制**（Table 4 + Fig. 4，整体/分模型区间、相对虚构对照、逐案救回/误伤审计与自然重合敏感性）；**6.3 稳定性与在线成本**（Table 5，原样报告 G4 换库波动、G5 实测延迟与端到端 P95）。每个 RQ 以 `\faLightbulbO` / `Answer to RQk` 收束。 |
| **§7 Discussion and Threats to Validity** | 1.15 | `discussion.tex`。**7.1 失败剖析**（并列剖析事实语义碰撞与 Safety 600-token 自回归复读坍塌）；**7.2 实践启示**（有历史标注 vs 无校准场景的选型指南、安全编辑长生成验收）；**7.3 有效性威胁**（见证自然重合、共同合格主体选择效应、模型规模、单次与连续编辑外推限制）。 |
| **§8 Related Work** | 0.55 | `relatedwork.tex`。**8.1 显式定位与模型编辑**；**8.2 编辑后回归与行为测试**（界定全局参考句、自见证近邻与独立评测邻居的三层角色；6 种已发表定位器为实证对象）。 |
| **§9 Conclusion & Data Availability** | 0.25 | `conclusion.tex` + `dataavailability.tex`。三句话精准收束实证发现、通用主干与事实见证边界，附开放数据/冻结配置/复现脚本声明。 |

---

## 四、正文图表清单（4 图 + 5 表）

| 编号与英文标题 | 位置 | 结构与核心职责 |
|---|---|---|
| **Fig. 1 · One Safety Edit, Two Layer Choices** | §1 / RQ2 | 官方 DINM 复核（Llama $n=8$ 子集）：同请求同编辑器在 `L31` vs `L24` 的 `Gen-Reg-C` 对比（100% vs 3.1%）。 |
| **Fig. 2 · From Short-Run Edits to a Layer Decision** | §1 / §4 | ❶ 8 层短程试写并还原 → ❷ 进展 $G_\ell$ 与全词表 $K_\ell$ 平滑排序 → ❸ 事实自见证零翻转否决或直接沿用主干 → 一次完整编辑；虚线区分仅评估端可见的邻域标签与长生成指标。 |
| **Fig. 3 · Localization Scores versus Realized Edit Outcomes** | §3 / RQ2 | 按任务分面，横轴层号，双纵面板对齐定位信号/频率与全层实测 $H$；代码面板显式标出平局。 |
| **Fig. 4 · What Happens When a Witness Changes the Layer?** | §6 / RQ4 | 左：盲评计数流（总请求 → 有效见证 → 首选翻转 → 实际改选）；右：逐案 $\Delta\text{Loc-Reg}$ 排序棒图（标模型、零差值与自然重合）。 |
| **Table 1 · Task Compatibility of Published Localizers** | §3 / RQ1 | 6 种已发表定位器 × 3 任务兼容性与输入先验矩阵（Phase 1 已有）。 |
| **Table 2 · Per-Request Layer Choice and Edit Quality** | §3 / RQ2 | Phase 1/1.5 受控实证汇总（有效 $n$、相对固定层 $\Delta H$ [95% CI]、Top-20% 命中、`dSwap1k` [CI]）。 |
| **Table 3 · Cross-Task Effectiveness and Regression** | §6 / RQ3 | 跨双栏盲评主表：实际任务–模型组合 × (`Native` / `Strong-Fixed` / `PER-R1` / `Smooth-G-only` / `Smooth F-PER`)，含合格 $n$、有效返回率、全部指标、灾难计数与配对 CI。 |
| **Table 4 · Incremental Effect of Semantic Witnesses** | §6 / RQ4 | 封存盲评（并附 `dev_r4` 预注册开发确认对照）：`Witnessed` 减去 `Smooth` / `Witnessed-Control` / `ROME-CT` / `Strong-Fixed` / `PER-R1` 的两模型及等权配对差与 95% CI（含剔除自然重合敏感性行）。 |
| **Table 5 · Reference-Bank Sensitivity and Online Cost** | §6 / RQ3–4 | Panel A：两套独立参考库换库一致率与端点漂移；Panel B：统一计时口径下的热定位 P50/P95 与含完整写入的端到端 P95。 |

---

## 五、步骤 2（实验设计）交接清单
- **Phase 1 / 1.5 已有可直接起稿**：Table 1、Table 2、Fig. 1、Fig. 3（全层扫描无需在封存集重做）。
- **步骤 2–4 须通过一次性封存 `test.json` 盲评产出的正式论文数据**：
  1. **Table 3（RQ3 跨三任务盲评 + `Smooth-G-only` 消融）**：覆盖 Factual（Llama-3.1 & Qwen3）、Safety（Llama-3.1 & Qwen3，含冻结定义的 600-token 复读率统计）、Code（MBPP 封存原题，DeepSeek-Coder & Qwen2.5-Coder）。
  2. **Table 4 & Fig. 4（RQ4 事实见证盲评）**：在封存 `CounterFact test.json` 上做跨 Llama-3.1 & Qwen3 的配对主体盲评（与 `dev_r4` 开发确认并列但严格分开标注），含 `Witnessed-Control`、自然重合审计与敏感性分析。
  3. **Table 5（稳定性与统一计时口径）**：在同硬件、同预热、同重复策略下统一采集所有方法（包括 `Native`）的热定位 P50/P95、完整写入与端到端 P95，以及两套独立参考库换库一致率与逐案漂移。
