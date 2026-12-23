# OpRank ACL 2027 论文深度修改与独立审稿报告（Phase 30）

- **最终稿件**：`paper_ACL/main.pdf`（20 页；正文精确 ≤ 8.00 页，`7 Conclusion` 收束于第 8 页第 516 行，`Limitations` 起于第 8 页末第 517 行；Abstract 渲染词数 **172 词**；`main.log` 0 Overfull / 0 Warning / 0 Error / 0 Undefined）
- **方法与模板冻结核验**：
  - `src/locweak/phase21_oprank/oprank_frozen.py` SHA-256：`6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`（100% 未修改）
  - `paper_ACL/acl.sty` SHA-256：`19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de`（100% 未修改）
  - `scripts/make_acl_oprank_figures.py` SHA-256：`326248b2ff3a905e1b5c1a124c85442b31d33006d5d1e11bb56f80ae9a87819d`
- **基线与匿名性核验**：正文、附录与 7 张活跃矢量图均已统一采用 `Fixed` 基线，0 处 `Strong-Fixed` / `sfixed` / `cf_sealed_` / `??` 残留，PDF 作者元数据为空。

---

## 一、逐章节修改总结

### 1. Abstract（`paper_ACL/sections/abstract.tex`）
- **原有问题**：末句堆砌原始 bank 与 10-bank 两套数值、多组对比与长从句，初次阅读不易迅速抓出核心方法贡献；字数多次逼近 185 词。
- **具体修改**：重写为结构清晰的 **172 词**两段式摘要：第一段提出选层问题与 9,600 次编辑的三大发现（含 94.7% 的有符号均值限定与个体差异提示、Llama-3.1 编辑器反转）；第二段自然引出 `OpRank` 预目标输入侧向量直觉，突出 `OpRank-Static`（20 条无答案标签提示、零在线选择开销）并报告 10-bank 确认集主结果（CounterFact `+.023`、超 Dynamic `+.017` 并注明集中在 Llama-3.1；ZsRE `+.046`，Dynamic 增益 `+.034` 但在去掉前缀保持局部性后基本消失，且完整 ZsRE 指标上两者均未超过 Random）。
- **修改后的科研逻辑**：问题 → 实证洞察 → 数学直觉 → `OpRank-Static` 与 Dynamic 统一框架 → 确认结果与诚实边界，一气呵成。

### 2. Introduction（`paper_ACL/sections/intro.tex`）
- **原有问题**：开篇示例（埃菲尔铁塔）与 Figure 3（Ferrari 333 SP）脱节；“the same update”措辞不够准确；现有三类方法（预设层、动态定位、LGA 有标签静态定位）与研究缺口过渡偏快；实证段落偏统计报表；`OpRank-Static` 的独立价值展开不够充分。
- **具体修改**：
  - 统一使用 CounterFact 4628 实例（*“Ferrari 333 SP is produced by”* → 反事实 *“Honda”*）贯通引言、方法与 Figure 3；修正为“applying the same request at different layers”。
  - 按六段式重构：背景与动机 → 三类已有方法（显式展开 `Layer Gradient Analysis, LGA`）与双核心研究问题 → 三条实证洞见（仅保留 `94.7%` 为核心记忆点，将繁杂数字留给 §3）→ 秩一更新预目标直觉与 `OpRank` → 重点突出 `OpRank-Static`（20 条带主体跨度的无答案提示、复用既有全层编辑器因子、零在线选层开销，在线仍对每个请求独立执行编辑）与 `Dynamic OpRank`（作为检验请求级增值的受控实验）→ 三条紧扣核心科学问题的贡献。
- **修改后的科研逻辑**：明确区分预设固定层、有标签梯度发现（LGA）与无标签编辑器感知发现（OpRank-Static），彻底确立 `OpRank-Static` 作为一等方法贡献。

### 3. Problem Formulation（`paper_ACL/sections/formulation.tex`）
- **原有问题**：对单层 AlphaEdit 与原始多层 AlphaEdit 的边界需更显式；四种选层范式（preset / offline static / dynamic / post-hoc oracle）及 $H$ 首次出现时的定义可更紧凑直观。
- **具体修改**：明确限定研究对象为独立、单请求、单层秩一编辑（显式区分单层适配版 AlphaEdit 与多层批量版）；先回答输入、决策与难点，再在 Eq. (2)–(3) 前清晰界定 $H_{\mathcal{E}}(r,\ell)$ 与四种选层范式，并以承上启下的过渡句自然引入 Empirical Study。

### 4. Empirical Study（`paper_ACL/sections/empirical.tex`）
- **原有问题**：
  - Table 1 标题 “0/24 beat FIXED” 与表格中两项数值更高的单元格容易引起误解；Oracle 列与可部署方法视觉未分隔。
  - Finding 2 到 `OpRank-Static` 之间缺少直接的数学桥梁；“only .004” 低估了跨设置正负抵消（8/18 为负，均值绝对值 `.028`）。
  - Finding 3 中极具说服力的跨编辑器层迁移崩塌（Llama 上 ROME `.701→.435`、AlphaEdit `.603→.000`）原被埋在附录；`Fixed` 预设来源表述可更严谨；`LGA` 措辞 “20 disjoint labeled gradients” 不够自然；Design Takeaway 到 Transfer/Spillover 的过渡略显突兀。
- **具体修改**：
  - 修正 `LGA` 描述为 “gradients on 20 held-out labeled requests”；准确区分 GPT-J/ROME `L5` 为原生默认，其余为协议迁移与单层窗口中点适配；为 Table 1 增加竖线分隔 `Oracle` 列，并将标题改为精确的统计显著性表述（“none of 24 tests significantly favored a localizer over Fixed, and 8/24 favored Fixed”）。
  - **核心强化 Finding 2**：引入经有理数精确核验的有限样本置换上界（Eq. 5）：
    $$\mathbb{E}_\pi[\bar{H}_\pi] = n^{-2}\sum_{i,j} H_{\mathcal{E}}(r_i, \hat{\ell}_j) = \sum_{\ell \in \mathcal{L}} p_\ell \bar{H}_\ell \le \max_{\ell \in \mathcal{L}} \bar{H}_\ell$$
    并准确限定该界仅适用于允许自映射的 ordinary permutation 与当前有限样本，不宣称固定层必然优于观测动态选择器或自动泛化；将 `mean |\Delta| = .028` 与 `8/18` 负值紧贴 `94.7%` 呈现，同时提升“事后最优单层在 18/18 个组合上均高于观测动态方法（均值 `.650`）”至正文，并新增 Appendix Figure 6 展示全部 18 组分布。
  - **强化 Finding 3 与 Design Takeaway**：将 Llama-3.1 跨编辑器层迁移骤降（`.701→.435` / `.603→.000`）提升至正文；明确 `.987` 均值为 300 次 `Fixed` 结果（50 请求 × 6 组合）的均值，并将 Transfer/Spillover 定位为受秩一恒等式与泛化/保持目标启发的可检验设计选择。
- **进一步核验的关键实验结论**：18 组置换恒等式在有理数精度下全部零误差成立（最大浮点差 `2.22e-16`），且 18/18 均严格满足不等式；`Random=.4511`、`Permuted=.5205`、`Observed=.5244`、`Preference=+.0694 (94.738%)`、`Matching=+.0039 (5.262%)`、`Mean |Δ|=.0281` 全部独立复现。

### 5. Method（`paper_ACL/sections/method.tex`）
- **原有问题**：部分术语（如 “MLP input” 应精确为 “input to $W_\ell$”）及无标签提示假设（需要主体跨度与既有全层编辑器因子）不够直观；模态投票的直观理由不足；Figure 3 顶部共享区曾包含 Ferrari 案例导致读者误以为 Static 读取当前请求。
- **具体修改**：精确定义 subject-last key 为进入 $W_\ell$ 的输入向量；补充“理想层应对语境变化强响应、对无关事实弱响应”的直觉句；将 20 条提示明确表述为 “answer-unlabeled prompts with marked subject spans”；解释众数投票是抗离群值的启发式聚合（非数学等价于最大化 $\mathbb{E}[H]$），且在线阶段仅复用层索引 $\hat{\ell}_{\mathrm{static}}$、每个请求仍独立执行编辑；全面同步重绘后的四区域 Figure 3 文本引用。

### 6. Evaluation（`paper_ACL/sections/evaluation.tex`）
- **原有问题**：
  - 未显式说明 §3 与 §5 中 `Random`（期望 vs. 确定性抽样）和 `WilKE`（20 步 vs. 25 步衰减）的协议差异；`KE Avg.` 组成在正文中易被误读为含 `CF-150`。
  - §5.2 段落标题偏实验日志风，缺少剔除 Llama 后的架构范围披露；子指标变化上限一度误写为 `≤.003`（实测 Gen 变化 `.00375`，应为 `≤.004`）；10-bank Static-vs-Fixed 的 Holm 族口径曾误标注为 4-split（实际报告的 `p_H` 来自 7-comparator/split 族）。
  - §5.3 未直接以 Static vs. Dynamic 对比开篇，且缺少对 `ZsRE-Conf` 跨 bank 排名反转来源的逐组合定量归因；原正文将 `L1`/`L2` 均值 `.234` 紧跟在 `L2` 后易产生误解。
  - §5.4 控件表分组不够直观，未说明 `Shared-ROME + Shared-AE = Swapped raw` 的代数关系，Q2 “Component necessity” 弱化了单编辑器例外，Table 4 符号约定易被误读为全正。
  - §5.5 未明示 `0.69–2.15 s` 为 `Fixed` 仅编辑参考区间，也未说明 `OpRank-Static` 离线耗时已包含 20-prompt 键提取。
- **具体修改**：
  - **§5.1**：显式交代 `Random`/`WilKE` 协议差异、明确 `KE Avg.` 仅均分 `WikiCF`/`WikiRec`/`ZsRE` 三项、清楚区分 10 组额外 bank 复用同一批 200 确认主体（非 10 个独立测试集）。
  - **§5.2**：改用结果导向小标题（*Confirmation gains coincide with improved locality*）；修正子指标变化上限为 `≤.004`、10-bank Holm 族为 `7-comparator Holm/split`；正面披露架构集中度（剔除 Llama/AlphaEdit 后 10-bank `+.017/-.012`，剔除全部 Llama 对后约 `+.001/-.014`）；审慎措辞 `WikiRec` 边界（*plausibly because...*）。
  - **§5.3（核心重构）**：新增独立 4 行确认对照表 **Table 3**（直接呈现 `CF-Conf` / `ZsRE-Conf` 在原始 bank 与 10-bank 下的 Static vs. Dynamic 及 nominal 95% CI 与各自 Holm 族）；将 `FiDAL all@1` 敏感性与 7-comparator Holm 主声明分离；首次系统揭示 `ZsRE-Conf` 反转根因——Across banks 时 Dynamic 几乎不变（`.322→.319`，`-.002`），而 Static 下降 `-.043`（`.328→.285`），其中 **Llama-3.1/ROME 描述性贡献了 `99.1%` 的 Static 降幅与 `60.5%` 的 10-bank Dynamic 优势**（原 bank 以 5/20 多数选 `L23` 得 `.487`/Loc `.548`，10-bank 中 9/10 选 `L1` 得 `.232`/Loc `.268`、1/10 选 `L2` 得 `.249`/Loc `.278`，加权均值 `.234`；剔除该对后 Static 降幅消失为 `-.0005`，仍留 `+.016` Dynamic 优势），并在附录新增完整 6 组合明细表 **Table 14**。
  - **§5.4**：按三问（Q1 编辑器依赖 / Q2 各组件贡献 / Q3 方向 vs. 响应尺度）重组 **Table 4** 与正文；明确 `Shared-ROME + Shared-AE = Swapped raw` 与 `positive favors full`；诚实指出 Q2 存在单编辑器例外（如 `Spillover only` 在动态 ROME CF-Conf 上反升 `.026`）；在 Q3 前先定义独立捕获的裸探针 $\tilde{\mathbf{k}}_\ell^{\mathrm{bare}}$ 并注明排除 4 条 Qwen/AE 项。
  - **§5.5**：将 `0.69–2.15 s/req` 标明为 `Fixed` 仅编辑参考区间；明确 `OpRank-Static` 离线耗时已包含 20-prompt 键提取（`4.20 s` 热驻留 / `19.63 s` 含 `15.43 s` 预加载 / `19.45 s` 流式），并始终将 `84×/18×` 限定在当前内存受限、逐块重算的 `LGA` 实现口径下。

### 7. Related Work（`paper_ACL/sections/related.tex`）
- **原有问题**：存在明确时间倒置（将 2024 年 `Mishra et al.` 写在 2023 年 `Hase et al.` 之前）；`WilKE`、`Yan et al. (2025)` 与 `Hase et al. (2023)` 描述不够精准；`Yao et al. (2025)` 的 `CaKE` 曾被误归入层选择类别。
- **具体修改**：改为**按四大研究主题组织**（Attribution / Editability vs. Storage / Adaptive & Static Layer Selection / Editor Key Geometry），彻底消除时间倒置；将 `CaKE`（`Yao et al., 2025`）移入 Knowledge Editing 段落作为 circuit-guided LoRA 范式，与 `CAKE`（`Liu & Zhang, 2026`，因果残差加权选层）清晰区分；修正 `Hase et al.`、`WilKE` 与 `Yan et al.` 的原文献表述。

### 8. Conclusion & Limitations（`conclusion.tex`, `limitations.tex`）
- **原有问题**：Conclusion 对 `OpRank-Static` 的默认推荐过于宽泛，未点出收益集中在 Llama-3.1 及零在线**选层**开销限定，且曾将 response-matched 控件过度表述为因果机制；Limitations 略显防御式。
- **具体修改**：Conclusion 精准回应引言双问题，限定 `zero-online-selection-cost` 与 Llama-3.1 集中度，客观陈述 “while response-matched controls recover much of full OpRank's performance”；Limitations 保持四段式客观阐述，补充“与零成本预设及非编辑选择器比较，而非穷举编辑结果校准”的效度边界（不重新引入被移除基线标识符）。

### 9. Appendix（`paper_ACL/sections/appendix.tex`）
- **具体修改**：补充 Eq. (5) 等号条件、leave-self-out 缩放因子 $n/(n{-}1)$ 与 18/18 事后最优固定层说明；显式记录 Llama-3 到 Llama-3.1-Instruct 的预设迁移；拆分超长统计协议段并对齐 7-comparator/split 与 `FiDAL all@1` 敏感性口径；新增 **Figure 6**（18 组 Swap 匹配分布图）与 **Table 14**（6 组合 ZsRE-Conf 反转明细表）；将单栏 **Table 15** 与 **Table 16** 以全栏宽并排放置于第 19 页，消除第 20 页孤立半空页，整篇压缩为清爽的 **20 页**。

---

## 二、7 张纯矢量图更新清单

全部由 `scripts/make_acl_oprank_figures.py` 动态生成，均通过内建质检（0 栅格、0 重叠、0 裁切、0 禁用词、最小字号 `7.5 pt`），校验值记录于 `results/phase29_figs/verified_values.json`：

1. `paper_ACL/figures/fig1_empirical_curves.pdf`（`453.54 × 132 pt`）：图例显式标注 `±1 SE` 阴影带，优化四分深度分隔线与 Llama-3.1 反转标注位置。
2. `paper_ACL/figures/fig2_swap_decomposition.pdf`（`453.54 × 114 pt`）：**重点重绘**——Panel (a) 彻底移除易误导的 Iraq/Portugal 零分坍塌案例，改为抽象 3 请求置换示意图并附 Eq. (5) 频率守恒与上界公式；Panel (b) 升级为 4 位小数端点（`.4511` / `.5205` / `.5244`）与精确增量（`+.0694` / `+.0039` / `+.0733`），算术一眼透明。
3. `paper_ACL/figures/fig3_oprank_framework.pdf`（`453.54 × 222 pt`）：**最高优先级重绘**——严格分离四区域：`(a)` 共享评分改用通用符号 $(q, s_q)$ 与加粗向量 $\mathbf{k},\mathbf{d}$；`(b)` 离线 `OpRank-Static`（20 条无标签提示 1-vs-19 投票，真实 `13/20` 柱图与 `0 s online`）；`(c)` 在线 `Dynamic OpRank`（Ferrari 请求与 0–2 比例横条 `1.935 / 1.871 / 1.806`）；`(d)` 知识编辑仅接收选定层索引 $\hat{\ell}$ 并在此处首次引入反事实目标 `y* = "Honda"`。
4. `paper_ACL/figures/fig4_static_vs_dynamic.pdf`（`453.54 × 150 pt`）：副标题明确 `(10 banks, same subjects)`，右栏表头由 `Wins` 改为中性的 `Positive`。
5. `paper_ACL/figures/fig5_efficiency.pdf`（`453.54 × 126 pt`）：展开缩写，Panel (a) 新增 `OpRank-Static (res.+preload) = 19.63 s` 行，Panel (b) 直接标明 Dynamic `OpRank` 驻留（`30–48 GiB`）与流式（`<19 GiB`）显存对照。
6. `paper_ACL/figures/fig_app_swap_panels.pdf`（`453.54 × 154 pt`）：**新增 Appendix Figure 6**——展示全部 18 组实证设置的请求匹配效应点图（`-.08` 至 `+.08`，零参考线、有符号均值 `+.0039`、均值绝对值 `.028`、8/18 为负）。
7. `paper_ACL/figures/fig_app_editor_interaction.pdf`（`453.54 × 168 pt`）：Appendix Figure 7，新增底部双向坐标说明（`← Larger advantage under ROME | Larger advantage under AlphaEdit →`），并已同步脚本 `--figs 6/7` 编号。

---

## 三、三轮独立 Codex 审稿与事实核验轨迹

1. **基线独立审稿（`p30-baseline-review`，改前）**：Soundness 4/5、Excitement 3/5、Presentation 3/5、Overall **3/5（borderline，偏 Findings）**。核心批评集中在：`OpRank-Static` 突出不足、Finding 2 缺凸组合数学桥、Table 1–3 分组与口径混杂、Related Work 时间倒置、Figure 2/3 数据流隐患。
2. **改后独立审稿（`p30-revised-review`，改后全新会话）**：Soundness **4/5**、Excitement **3.5/5**、Presentation/Readability **4/5**、Overall **3.5/5（borderline accept，倾向 ACL Main Track）**。审稿人高度评价研究问题、Eq. (5) 证明、ZsRE 反转归因和 7 张矢量图，同时给出 6 项 MUST-FIX（架构集中度校准、Q2 单编辑器例外与 Table 4 符号说明、`L1`/`L2` 数值精确区分、`Fixed` 编辑耗时参考口径、`KE Avg.` 与 Holm 族明晰、Empirical→Method 衔接）与 6 项 NICE-TO-FIX，**全部 12 项均已逐条落地**。
3. **最终零容忍事实核验（`p30-final-audit`，全新只读会话）**：
   - 全部 17 张表数值、7 张图字节级复现、Eq. (1)–(9)、9,600 次实证编辑、91,284 条主评估缓存、7,650 个动态评分向量、18 组置换统计、Llama/ROME `99.1%/60.5%` 分解、20 页版式、172 词摘要、匿名性与冻结哈希 **100% PASS**。
   - 捕获 3 处阻塞性微瑕与 4 处报告/脚本细节（Gen 变化 `≤.004`、10-bank Static-vs-Fixed 为 `7-comparator Holm/split`、`CaKE` 移出层选择、`FiDAL all@1` 口径分离、Conclusion 避免因果宣称、Limitations 明确预设 vs. 结果校准边界、`--figs 6/7` 编号对齐）——**现已全部修复、重绘、重编并复验零警告通过**。

---

## 四、当前剩余科研风险及投稿前处理建议

按审稿人实际追问概率排序，当前仍客观存在 5 项科研局限（均已在正文与 Limitations 中诚实披露）：

| 风险项 | 实质内容 | 是否值得投稿前继续大改？ |
|---|---|---|
| **1. 收益集中在 Llama-3.1** | 剔除 Llama 后，10-bank `OpRank-Static − Fixed` 在 CF-Conf 约 `+.001`、ZsRE-Conf 约 `-.014`。 | **不建议为凑分改动方法或筛选模型**；但若后续有充裕 GPU 预算，增加第 4 个开源模型（如 Mistral/Gemma）是最具增值的补充实验；若按当前冻结范围直接投稿，现有坦诚披露已足够严谨。 |
| **2. 精确对偶方向未独立胜出** | `Matched key` / `Matched swap` 恢复了 CF-Conf 与动态 ZsRE-Conf 大部分性能，难以宣称精确对偶方向普遍不可替代。 | **无需补新方法**；论文已准确收束为“editor-conditioned response ranking heuristic”，并将该阴性机制对照转化为论文的重要科学发现。 |
| **3. ZsRE 前缀保持与 Random 竞争力** | ZsRE-Conf 上 `Loc` 为前缀保持代理，去掉 `Loc` 后 Dynamic 相对 Static 优势从 `+.034` 降至 `+.004`，且两种模式均未显著超过 `Random`。 | **不可回避、无需掩盖**；已在摘要、§5.1、§5.3、结论和局限中完全透明呈现，审稿人普遍认可该边界诊断的科学诚实度。 |
| **4. 仅覆盖单层秩一编辑器** | 未覆盖多层批量（MEMIT、顺序 AlphaEdit）或梯度编辑（LoRA）。 | **维持当前范围冻结投稿更稳妥**；强行扩展多层会打破当前简洁统一的秩一数学框架，作为明确 Scope 留在未来工作更合适。 |
| **5. 匿名源码包清理** | `paper_ACL/figures/` 目录仍留存 4 个未引用的历史遗留图文件（含旧版图例）。 | **投稿打包前务必处理（1 分钟）**：仅打包 `docs/REPRODUCE_OPRANK.md` §5 列出的 7 张活跃矢量 PDF 与 `.tex`/`.bib`/`acl.sty`，排除历史旧图、`main.log`、`main.aux` 与 `FREEZE_MANIFEST.json`。 |
