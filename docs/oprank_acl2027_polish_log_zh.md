# OpRank ACL 2027 论文深度重构与投稿前精修完整报告

> **目标会议**：ACL 2027 Main Track（官方未修改 `acl.sty` `[review]` 匿名模板、正文严格 $\le 8.00$ 页、摘要 $\le 200$ 词、独立 `Limitations` + `Ethical Considerations`）
> **冻结核验**：[oprank_frozen.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase21_oprank/oprank_frozen.py) SHA-256 = `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`（字节级零改动）；论文展示命名统一为 **`OpRank`**（动态）与 **`OpRank-Static`**（零标签静态发现）。
> **最终编译核验**：[paper_ACL/main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/main.pdf)（SHA-256 `59b21ba2c3942172cde89e209dccdfbdd2ab83650ef2a41b1f634854d5629f35`），共 17 页（**正文精确 8.00 页**，`7 Conclusion` 止于第 8 页末行 Line 554，`Limitations` 始于第 9 页首行 Line 555），摘要 **178 词**，**0 Error / 0 Warning / 0 Overfull hbox / 0 负 `\vspace`**。

---

## 一、全流程执行总览

| 阶段 | 状态 | 核心产出与核验结果 |
|---|---|---|
| **Phase A**：四路独立 Codex 并行诊断 + 参考论文学习 | 已完成 | `p25-t1-story-novelty`、`p25-t2-writing-ref`、`p25-t3-figures-visual`、`p25-t4-rigor-checks`（全部 `gpt-6.3-astra · high`、`read_only`） |
| **Phase B**：已有缓存补充分析（第一轮 + AC P0/P1 第二轮） | 已完成 | [run_polish_analyses.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase21_oprank/run_polish_analyses.py) → [polish_analyses_report.json](file:///data0/shuhanliu/code/localization_weakness/results/phase21_oprank/polish_analyses_report.json) |
| **Phase C**：4 张 1:1 物理尺寸矢量图概念重构与精修 | 已完成 | [make_acl_oprank_figures.py](file:///data0/shuhanliu/code/localization_weakness/scripts/make_acl_oprank_figures.py) → `paper_ACL/figures/fig1..4.pdf`（印刷字号 ~7.5–9.0 pt，高对比度无重叠） |
| **Phase D**：全稿深度重写、去防御化与 8 页精准收束 | 已完成 | 重写 `paper_ACL/sections/*.tex` 全部 10 个章节文件，移除正文冗余 Table 3，清理所有内部代号 |
| **Phase E**：独立三审 + 独立 Area Chair 模拟评审 | 已完成 | R1（知识编辑 `3.0`）、R2（实验统计 `3.0`）、R3（通用 NLP `3.5`）→ AC 元评审（修订前 `3.0` Borderline Reject，落实 P0+P1 后预期 **`3.5–4.0` Accept**） |
| **Phase F**：落实全部 10 项 AC P0+P1 修订并全页视觉终检 | 已完成 | 全部 7 项 P0 与 3 项 P1 闭环落地（零新 GPU 实验、零修改冻结算法），终版 PDF 逐页渲染视觉通过 |

---

## 二、科研主线重构与故事演进

### 1. 贯穿全文的核心主线
- **核心论点**：**Where to edit depends on how we edit.**（在单层秩一知识编辑中，有效编辑层是模型架构与具体配置编辑器的联合性质，而非孤立的事实存储位置。）
- **三大可记忆结论**：
  1. **存储定位 $\neq$ 有效可编辑性**：现有定位方法罕有显著超越 20 样本校准固定层（`0/24` 显著优胜、`6/24` 显著落后），且条件换层检验仅见 `1/18` 全局显著（且落于已坍缩策略内）和 `0/18` 关系内显著，说明其主要作用在于深度区段发现而非可靠的逐请求匹配。
  2. **有效层强烈依赖配置编辑器**：固定模型与 50 条相同请求，在 Llama-3.1 上将 `ROME` 切换为单层 `AlphaEdit` 时，`L0` 从 `.701` 骤降至 `.000`，而 `L21` 为 `.507` vs `.484`（配对交互 `+.678 [.538, .819]`，$p=.0001$）。
  3. **秩一预编辑几何驱动零标签深度发现**：在不看目标答案 $y^*$、不算梯度、不做试探编辑的前提下，利用秩一更新输入侧对偶向量 $d_\ell$ 的跨查询相对扰动恒等式，$\mathbf{OpRank\text{-}Static}$ 仅凭 20 条无标签提示即可在 `CounterFact` 上逼近需 560–720 次标注编辑的 `Strong-Fixed`（十组无标签集均值差 `-.004 [-.012, +.005]`），动态 $\mathbf{OpRank}$ 在四数据集与 400 未编辑确认主体上平均超越全部四类已发表定位器（增益主要集中于 Llama-3.1/`AlphaEdit`），并在 `ZsRE-Conf` 上充当脱离极早层的深度保护机制。

### 2. 三个精炼后的 Empirical Findings（§3）
- **Finding 1**：现有定位器极少超越经校准的固定层（`17/24` 数值高于 `Random`、`14/24` Holm 显著，但对 `Strong-Fixed` 仅 `3/24` 数值领先、`0/24` 显著领先、`6/24` 显著落后；明确列出每对 6 比较族 Holm 校正与 `WilKE` 20/25 步协议敏感性）。
- **Finding 2**：逐请求匹配贡献远低于预期（先以自然语言 + 三请求置换例子直观解释 `Conditional Layer Swap`，再呈现 `1/18` 全局、`0/18` 关系内、`0/36` `Loc` 显著，以及去层均值后 12 组 `CT`/`FiDAL` 相关性均跨零）。
- **Finding 3**：有效编辑层取决于配置编辑器（Llama-3.1 双向 `L0`/`L21` 2×2 交叉表 + `+.678` 交互 CI；严格区分**校准选出共享层 `L25`**（`.489`）与**事后最优共享层 `L5`**（`.555`），并报告 10k 联合校准重采样及缓存的更新范数/NLL 增益剖面）。

---

## 三、代表性段落改写前后对比与修改理由

| 章节 | 改写前问题 | 改写后形态与理由 |
|---|---|---|
| **Abstract** | 233 词偏长；开篇冗长；混用 `OpRank-AllL`、`10-bank` 等内部术语；未提前点明增益在 Llama/`AlphaEdit` 的集中性及 `H` 含义。 | 压缩至 **178 词**；首句直击 *"Changing the update rule can turn an effective knowledge-editing layer into one where edits fail completely."*；直观定义 `H` 为综合调和编辑分数；将 **`OpRank-Static`** 前置为实用核心，并诚实披露 Llama-3.1/`AlphaEdit` 集中性与 `ZsRE` 同主体保持边界。 |
| **Introduction (§1)** | 开篇单点 `.701 vs .000` 易被误读为 `AlphaEdit` 本身不行；与 Hase/FiDAL/WilKE/LGA/Yan 的对比推迟至第 8 页；贡献列表偏长且防御性重。 | 第 1 段即给出双向反转（`L0: .701/.000` vs `L21: .507/.484`）；第 2 段精准建立与 5 篇核心文献的互补位置（承认 Hase et al. 2023 的跨方法深度差异、Datta et al. 2026 的多指标/多编辑器固定层发现、Yan et al. 2025 的固定层耦合理论）；第 4–5 段按“零标签静态发现为主、动态为条件扩展”清晰收束三项贡献。 |
| **Empirical (§3)** | `Strong-Fixed` 定义偏晚；Swap 检验堆砌统计术语；将校准选出的 `L25` 误称为“最佳共享层”；`Empirical` 含两处负 `\vspace`。 | 在 §2 显式定义 `Strong-Fixed` 公式；§3 Finding 2 用三请求置换直觉替代枯燥统计列表；Finding 3 严格区分校准共享 `L25` 与事后共享 `L5` 并附联合重采样和 `L0/L21` 更新范数与 NLL 增益；彻底移除全部负 `\vspace`。 |
| **Method (§4)** | 相对扰动比 $\frac{\|\Delta h_\ell(q_1)\|_2}{\|\Delta h_\ell(q_2)\|_2} = \frac{|d_\ell^\top k_\ell(q_1)|}{|d_\ell^\top k_\ell(q_2)|}$ 埋在附录；将投影收缩说成过于确定的因果解释；专业词（`dual`、`subject-last key`）缺少铺垫。 | 将 Eq. (4) 提至 §4.1 正文并显式界定单层恒等式与跨层启发式设计（Eqs. 6–7）的边界；将投影+岭衰减改为与优化器差异并列的“合理解释之一”；首次出现即用平实语言定义 `dual` 与 `subject-last key`。 |
| **Evaluation (§5)** | 存在工程流水账（`Bank 0`、`10-Bk`、`LOMEO`、`6-cell`、`Bare-Del.`）；Table 2（原始单组 Bank）与 Fig 3b（10 组新 Bank）在 `ZsRE-Conf` 上看似矛盾；缺少共享算子直接对照、LOMO 剔除 Llama 与 `ZsRE` 分项拆解；`"nominally positive"` 措辞不准确。 | 删除冗余 Table 3；清理全部内部代号；§5.1 直接展示 `ZsRE-Conf` `H=0` 比例（`62.8% vs 48.3%`）及 CounterFact/KnowEdit 旧答案筛选口径差异；§5.2 新增**共享 `AlphaEdit`/共享 `ROME` 几何直接对照**与**剔除整个 Llama 的 LOMO 检验**，将 `"nominally positive"` 修正为 `"positive with unadjusted p < .05"`；§5.3 正面调和原始 Bank（Llama/ROME 选出异常 `L23`）与 10 组新 Bank（`+.034`，10/10 胜），并给出 `Eff/Gen/Loc/KR`、`H_no_Loc`、去冠词检查与截断敏感性；§5.4 诚实报告匹配控制 CI 与选层一致率（`45.7%–48.5%`），将精确对偶方向的增量贡献界定为“尚待确定”。 |

---

## 四、四张核心矢量图概念重构与最终选择

全部 4 张图均由 [make_acl_oprank_figures.py](file:///data0/shuhanliu/code/localization_weakness/scripts/make_acl_oprank_figures.py) 从缓存 JSON/JSONL 动态生成，**按 ACL 双栏真实物理宽度 `6.30 in` 以 `1:1` 比例绘制**（根治旧版 9.6–11.2 in 画布缩放导致 197/198 标签低于 7 pt 的问题），采用色盲友好 Okabe-Ito 高对比度配色（全部文字对比度 $\ge 4.5:1$）：

1. **Figure 1 (`fig1_empirical_curves.pdf`, `6.30 × 2.08 in`)**：三模型全层 `ROME`（实线蓝）vs 单层 `AlphaEdit`（虚线橙）曲线 + `Strong-Fixed` 三角标注；移除原图冗余 `LGA` 竖线；在 GPT-J 直接标注 `SF: L0 (both)`；在 Llama-3.1 高亮 `L0–L3` 早期分歧带与 `L0: .701 vs .000`，将徽章修正为精确的 `ρ=−0.29 (divergence)`。
2. **Figure 2 (`fig2_oprank_overview.pdf`, `6.30 × 2.95 in`)**：彻底重绘为三段式方法图——**(a) Request & Probes**（使用与 §4.2 完全一致的逐字前缀、非重叠 `Tower` 高亮药丸）；**(b) Dual Geometry (illustrative)**（真实 2D 向量几何示意，使用非因果过载的 `"AlphaEdit (L1: contracted d_l)"`）；**(c) Llama-3.1 Scores**（`WikiCF` 实测 `OpRank` 曲线，将 `Static mode L22` 移至空白区短箭头指向绿线，彻底消除曲线遮挡；底部条显式说明 `Dyn: argmax S_l · Stat: 20-prompt mode`）。
3. **Figure 3 (`fig3_editor_and_stability.pdf`, `6.30 × 2.72 in`)**：左两栏 `(a1) CF-Conf (orig.)` 与 `(a2) ZsRE-Conf (orig.)` 坡度图（加深 `Native`/`WilKE`/`FiDAL` 标签色彩确保高可读性，图注明确说明 `LGA` 省略原因）；右栏 `(b) Dynamic − Static (10 new sets)` 改为**10 组配对差值 $\Delta H_i$ 散点 + 均值 95% CI + 胜场标注**（`4/10`、`1/10`、`9/10`、`10/10`），一目了然地区分原单组与 10 组新集。
4. **Figure 4 (`fig4_mechanism_efficiency.pdf`, `6.30 × 2.82 in`)**：左栏按 `AlphaEdit` / `ROME` **分面**展示 5 组消融 95% CI（隔离 `0.415` 极值使主消融清晰展开，x 轴附方向提示 `→ full OpRank`）；右栏展示 6 对中位数均值耗时柱状图（统一两位小数精度 `0.21s/1.73s`、`2.70s/4.28s`、`6.53s/8.12s`、`21.2s/22.7s`，图注明示 `30–49 GiB` 驻留显存与 `<19 GiB` 流式权衡）。

---

## 五、缓存补充分析汇总（全部零新 GPU 训练，固化于 `polish_analyses_report.json`）

| 分析项目 | 核心可复现数值 | 论文落点 |
|---|---|---|
| **16 组编辑器交互 $I$**（16-test Holm） | **16/16 全部为正且显著**（`+.044` 至 `+.154`，最大 $p_{\text{H}}=.0079$）；48 组模型级检验中未校正 $p<.05$ 且为正：Llama `15/16`、Qwen3 `7/16`、GPT-J `1/16`（点估计 $>0$ 为 `16/16`、`13/16`、`12/16`） | §5.2、App. Table 7 |
| **共享几何直接对照**（AC P0-1） | `CF-Conf`：接收编辑器 **`.660`** > 共享 AE `.640`（`+.020 [.009,.031]`）> 共享 ROME `.586`（`+.074 [.061,.087]`）；`ZsRE-Conf`：接收编辑器 `.322` vs 共享 AE **`.334`**（`-.013 [-.028,+.002]`）> 共享 ROME `.264`（`+.058 [.043,.072]`） | §5.2、App. Table 11 |
| **剔除整个 Llama 的 LOMO**（AC P0-5） | `OpRank - WilKE`：`CF-Conf` `+.007 [-.012,+.026]`（$p=.453$），`ZsRE-Conf` `+.004 [-.025,+.032]`（$p=.800$）；`OpRank - CT`：`+.023`（$p=.041$）/ `-.007`（$p=.671$） | §5.2、App. Table 7 |
| **Llama 2×2 交叉 + 共享层 + 10k 联合重采样**（AC P0-3） | 2×2 交互 `+.678 [.538,.819]`（$p=.0001$）；独立校准 `.592` vs **校准共享 `L25`** `.489`（`+.103 [.031,.175]`）vs **事后共享 `L5`** `.555`（`+.037`；事后独立 `L0/L15` `.652` vs `L5` `+.096`）；10k 联合校准+实证重采样 `+.056 [-.044,+.167]`（`L0` 复现率 `30.4%`，`L21` `63.1%`）；缓存 `L0` 范数/NLL 增益 `3.95/9.03`（ROME）vs `0.07/0.83`（AE），`L21` 为 `3.63/9.11` vs `1.97/9.10` | §3 Finding 3、App. D |
| **`ZsRE-Conf` 10 组匹配银行分项、前缀与截断分析**（AC P0-2） | 分项（Dyn vs Stat）：`Eff .924/.937`（`-.012`）、`Gen .652/.648`（`+.005`）、`Loc .396/.361`（`+.035`）、`KR .985/.984`（`+.001`）、**去 `Loc` 调和均分** `.646/.642`（`+.004 [-.014,+.022]`）；单词别名（$n=97$）`+.037`，多词 `+.032`，剔除全部 77 个含 `"a"/"the"` 前缀主体后仍为 **`+.037 [.016,+.058]`**；早层迁出占比：`L0` `27.7%`、`L0–L1` `76.7%`、`L0–L2` `82.1%` | §5.3、App. Table 11 |
| **匹配控制 CI 与选层一致率**（AC P0-6） | AE 下 `OpRank - PlainKey(matched)`：`CF-Conf` `+.012 [-.007,+.031]`（一致 `274/600 = 45.7%`），`ZsRE-Conf` `+.007 [-.021,+.034]`（一致 `291/600 = 48.5%`）；`Swapped(matched)`：`+.005`（`73.7%`）/ `+.018 [-.001,+.038]`（`74.0%`） | §5.4、App. Table 10 |
| **平局、聚类、跨组与旧答案核查**（AC P1-8） | `7,650` 动态分数向量中 `1,221` 数学平局、`83` 改动（52 主编辑器，最大 $|\Delta H|\le .0016$）；`299` 主体聚类下四项 KnowEdit 交互均显著（$p\le .008$）；剔除 Björk 致 `CT` 交互 `+.0013`、主 `OpRank` 差值 `<.001`；Table 8 `+.036` 跨组检验 $p=.0011$（已补 `*`）；10-set `Static - SF` on `CF-Conf` `-.004 [-.012,+.005]`；旧答案底座通过率：`CF` `350/350`，`ZsRE-Conf` `0/18/0` per 200 | App. A、App. C、Table 8 |

---

## 六、ACL 2027 模拟审稿团意见（R1 / R2 / R3 / AC）与闭环修订记录

### 1. 评审团评分总览（独立无诱导盲审）

| 评审角色 | 审稿任务 ID | Soundness | Excitement / Impact | Repro. / Clarity | Overall | 推荐结论（修订前） |
|---|---|---:|---:|---:|---:|---|
| **Reviewer 1**（知识编辑专家） | `p26-rev1-ke` | 3.5/5 | 3.0/5 | 3.5/5 | **3.0/5** | Borderline（落实主要问题可升至 3.5） |
| **Reviewer 2**（实验与统计方法学） | `p26-rev2-exp` | 3.0/5 | 3.0/5 | 4.0/5 | **3.0/5** | Borderline, leaning Reject（全部数值复算 100% 通过） |
| **Reviewer 3**（通用 NLP 与表达） | `p26-rev3-nlp` | 4.0/5 | 4.0/5 | 3.0/5 | **3.5/5** | Borderline, leaning Accept（修订清晰度后可升至 4.0） |
| **Area Chair**（独立元评审） | `p26-ac-meta` | 3.5/5 | 3.5/5 | 4.0/3.0 | **3.0/5 → 3.5–4.0/5** | 修订前 Borderline Reject；**完成全部 10 项 P0+P1 修订后预期 Accept (3.5–4.0/5)** |

### 2. AC 10 项 P0 + P1 修订逐项落实核对

| 编号 | AC 要求 | 本轮落实情况 |
|---|---|---|
| **P0-1** | 补充接收编辑器 vs 共享 `AlphaEdit` vs 共享 `ROME` 几何直接对照 | **已完成**：写入 `run_polish_analyses.py`、§5.2 正文与 App. Table 11，诚实呈现 `CF-Conf` 胜出（`+.020`）与 `ZsRE-Conf` 略低于共享 AE（`-.013`）。 |
| **P0-2** | 揭示 `ZsRE` 动态增益构成（分项指标、去 `Loc` 调和均分、别名长度与去 `"a"/"the"`、原集 `H=0` 率） | **已完成**：写入 §5.1（`62.8% vs 48.3%`）、§5.3（分项、`H_no_Loc` `+.004`、去冠词 `+.037`）与 App. Table 11。 |
| **P0-3** | 修正 `L25` vs `L5` 表述错误并补充 10k 校准重采样及 Qwen `LGA` 稳定性 | **已完成**：§3 Finding 3 严格区分校准共享 `L25` 与事后共享 `L5` 并附联合重采样 `+.056 [-.044,+.167]`；App. D 报告 `L0`/`L21` 复现率与 Qwen `LGA` `L34` `26.6%` 稳定性。 |
| **P0-4** | 以编辑器依赖深度发现与 `OpRank-Static` 为核心重构主线，调和原单组与 10 组结果 | **已完成**：Abstract、Intro、§5.3 与 Conclusion 全面以 `OpRank-Static` 为默认实用方案、动态 `OpRank` 为深度脱离保护，并明确 `CounterFact` 与 `Strong-Fixed` 的描述性接近及 CI。 |
| **P0-5** | 暴露架构集中性（完整 LOMO 剔除 Llama 并写入摘要与 §5.2） | **已完成**：Abstract 明确点出 Llama-3.1/`AlphaEdit` 集中性；§5.2 与 App. Table 7 报告剔除 Llama 后的完整 LOMO 区间。 |
| **P0-6** | 收窄机制归因（加入缓存更新范数/NLL 增益、优化器差异、匹配控制 CI 与选层一致率，去除 Fig 2 因果暗示） | **已完成**：§3 加入 `L0/L21` 范数与 NLL 增益；§4.1 与 Fig 2b 转为非因果示意；§5.4 报告 `Plain Key`/`Swapped` 匹配控制 CI 与 `45.7%–48.5%` 一致率，明确精确对偶方向增量贡献“尚待确定”；App. B 补全 hook/clamp 参数。 |
| **P0-7** | 修正全部事实与统计表述（筛选来源与旧答案通过率、`"nominally positive"`、Table 1 6-test Holm、Table 8 `*`、深度范围 `L14.3–L19.0`、层均 `KR`、全层因子体积） | **已完成**：全部 8 处精准修正并逐项核对通过。 |
| **P1-8** | 补齐 299 聚类、7,650 平局、跨组检验与 `10^6` 抽样可执行脚本及文档 | **已完成**：全部固化入 `run_polish_analyses.py` 与 `docs/REPRODUCE_OPRANK.md`；App. A/B/C/E 补齐种子、严格不等号、fallback 与路径说明。 |
| **P1-9** | 精炼创新边界与基线公平性（Hase/Yan/Datta/WilKE/FiDAL 边界、§3 补充 WilKE 敏感性、截断敏感性） | **已完成**：§1、§3、§5.3、§6 全部到位。 |
| **P1-10** | 图表与排版终极打磨（Fig 1–4 精修、Table 2/5/12 修正、移除两处负 `\vspace`、摘要精简、精确 8.00 页） | **已完成**：全部落地，0 Warning / 0 Overfull / 0 负 `\vspace`，精确 8.00 页！ |

---

## 七、仍客观存在、需后续工作（新实验）解决的局限

以下边界在论文正文与 `Limitations` 中均已如实披露，不能也不应通过文案包装掩盖：
1. **研究范围边界**：仅涵盖独立、单请求、单层秩一编辑（`ROME`、`r-ROME`、独立单层 `AlphaEdit`）；原生多层批量/顺序编辑（`MEMIT`、顺序 `AlphaEdit`）与梯度编辑（`LoRA`）需推广输入侧对偶定义并另行验证。
2. **架构泛化集中性**：相对已发表定位器的主要净优势集中于 Llama-3.1/`AlphaEdit`（剔除 Llama 后相对 `WilKE` 的差值跨零）；若未来追求更广泛的跨架构普适主张，需增加第四个架构家族验证。
3. **投影 vs 优化器因果分离**：缓存范数与 NLL 剖面确认了 Llama `L0` 在配置版 `AlphaEdit` 下的强烈衰减，但严格隔离零空间投影 $P_\ell$、岭系数 $\lambda$、干预挂载点与范数裁剪需新的受控消融 GPU 实验。
4. **`ZsRE` 局部保持代理的效度**：虽然去冠词敏感性排除了单纯“a/the”伪增益，但 `ZsRE` 底座很少输出逐字别名，真正意义上的同主体正确邻近事实保持仍需更强基准或新型关系感知算子。
5. **动态测速与准确率执行路径**：静态选层在两条路径上 6/6 完全一致，而既有测速日志未记录逐请求动态选层，故动态路径严格逐请求一致性需在新测速日志中显式落盘。
