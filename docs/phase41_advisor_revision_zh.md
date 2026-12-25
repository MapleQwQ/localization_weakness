# Phase 41：OpRank 论文导师级逐章修改与英文精修日志

- **修改日期**：2026-12-24
- **目标稿件**：`paper_ACL/main.pdf`（ACL 2027 匿名投稿格式，17 页总长，**严格 8.00 页正文**）
- **冻结约束核验**：
  - `paper_ACL/acl.sty` 未修改（SHA-256：`19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de`）
  - `src/locweak/phase21_oprank/oprank_frozen.py` 未修改（SHA-256：`6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`）
  - 未开展新 GPU 实验，未修改冻结方法公式、超参数及统计协议，全文零提及已替换的 6B GELU 模型或历史 `ROS` 研发线。

---

## 一、参考论文写作风格吸收

本轮参考了 `reference_paper/软工论文/` 中六篇成熟论文的叙事节奏与学术英文习惯：

1. **BOUND（Introduction & Problem Formulation）**：先通过具体反事实编辑示例（Ferrari → Honda）说明任务与直觉，再引出“模型与事实不变、仅更换编辑器时层选择是否仍然适用”的核心问题，将问题定义与事后 Oracle 清晰分离。
2. **CREME（Method Overview）**：在进入数学推导前，先用简明英文交代 OpRank 与 OpRank-Static 的输入、响应估计逻辑与离线投票流程，再展开公式。
3. **CleanTest（Empirical → Method 过渡）**：由实证中观察到的编辑器依赖性、平均请求匹配收益有限，以及成功改写后仍大量出现释义失败与无关事实受损的现象，自然引出从更新规则出发构造 Transfer 与 Spillover 离线选层。
4. **OSS / LLM Vulnerability（实证段落结构）**：先阐明研究问题与实验方式，再给核心发现与代表性数值，最后作机制解释，消除在首句一次性堆砌多项指标与置信区间的报告感。
5. **RACE-bench（指标与结论边界）**：严格区分原始提示改写（Eff）、释义泛化（Gen）、无关知识保持（Loc）、主体 token 局部响应（$g_\ell$）、最终综合编辑质量（$H$）以及编辑器向量方向与响应尺度的各自贡献。

---

## 二、逐章节修改记录

### 1. Abstract（`sections/abstract.tex`）
- 开篇改为直接切入核心科学现象：*"A layer that works well for one knowledge editor can perform poorly for another."*，删除 `target-free`、`editor-conditioned`、`underexplored`、`zero online cost`、`beats` 等不自然或易误读表达。
- 明确说明 $H$ 为四项指标的调和平均（harmonic mean），将 `0.558 → 0.219` 明确界定为 Llama-3.1 上使用 ROME 在 9 个关系上的得分选层并迁移到剩余关系的留一关系结果。
- 摘要中不提前引入 `Transfer`/`Spillover` 术语，用自然英文说明估算候选更新在同主体新语境与其他主体上的响应；以 `OpRank-Static` 为主语，明确其按模型、编辑器与数据集家族离线选择可复用层，并对 ZsRE 结果如实交代 Llama-3.1 主导及与 Random 差异不显著。

### 2. Introduction（`sections/intro.tex`）
- 重构为 6 个职责单一的自然段：
  1. 反事实编辑案例（Ferrari 333 SP → Honda）及层选择与更新方式的双重影响；
  2. 精炼梳理因果追踪、梯度与试更新三类已有信号（避免与 Related Work 重复），提出核心问题 *"For a fixed model and fact, does a layer chosen for one editor also work for another?"*；
  3. 简要说明 ROME（协方差调整）与单层 AlphaEdit（零空间投影）的差异，直接呈现 100 条请求全层扫描中的编辑器依赖性与 `0.558 → 0.219` 跨编辑器迁移现象（删除与标题重复的句子）；
  4. 新增关键逻辑桥接段：以 Finding 2 的条件层置换结果（`0.475 → 0.472`）说明为何离线共享层是合理的出发点，同时说明即便已按编辑器区分的预设层仍可能非最优；
  5. 以通俗英文介绍秩一更新双向量直觉、编辑器输入向量的编辑前可计算性，以及 OpRank / OpRank-Static 的工作流程；
  6. 简洁交代 held-out CounterFact 主结果（`0.640 → 0.676`）并以两句独立完整的贡献句收尾（严格区分 OpRank 与 OpRank-Static 的职责）。

### 3. Related Work（`sections/related.tex`）
- 保持位于 Introduction 之后，控制在约 220 词。
- 删除与 Introduction 重复的开篇定义句，删除生硬的临时分类标签与结尾的防御性对比清单（*"Our work differs along three axes..."*），改以自然演进逻辑依次阐述归因定位、编辑相关信号（WilKE、FiDAL、CAKE）、离线共享层（LGA）与 key 几何研究（Yan et al.），准确说明 WilKE 已使用试更新、LGA 已实现离线选层，并清晰落脚到本文的编辑器更新规则视角。

### 4. Problem Formulation（`sections/formulation.tex`）
- 明确编辑目标是“期望产出更新参数 $\theta'$”，避免将编辑成功写成既定前提；用自然语言解释单请求独立秩一更新（式 1）。
- 删除 *"Because $H_{\mathcal{E}}$ depends on $\mathcal{E}$, effective layers may vary across editors"* 的循环论证句。
- 明确式（2）–（3）定义的是**事后 Oracle（hindsight oracles）**，而实际选择器需在不观测 $H_{\mathcal{E}}$ 的前提下近似选层；将 Fixed 与 Oracle 的具体实验配置迁移至 Section 4.1。

### 5. Empirical Study（`sections/empirical.tex`）
- **4.1 Experimental Setup**：删除冗余章节导语，拆分为三个清晰的短模块（Models/editors/procedure、Evaluation metrics、Selection methods）；用完整句子定义 Eff/Gen/Loc/KR，明确采用标准化词边界前缀匹配及**先逐编辑计算调和平均 $H$ 再取均值**；修复 Eq.（4）编号换行错位问题（改写为 $\mathcal{M}=\{\texttt{Eff},\texttt{Gen},\texttt{Loc},\texttt{KR}\}$ 的紧凑分式形式）；明确 Random 在 Section 4 取全层均值、在 Section 6 做逐请求均匀抽样。
- **Finding 1**：补充说明仅按 Eff 重新优化时两个 Oracle 均达 `1.000`、Fixed 达 `0.987`，但 Fixed 600 次编辑中有 211 次 $H=0$（其中 191 次全部释义失败）；将与已有研究的对应引用由 Hase et al. 修正为更贴合共享/动态改写准确率对比的 Datta et al. (2026)；自然引出 Finding 2。
- **Finding 2**：先用通俗语言解释 `layer preference` 与 `request matching`，再给条件层置换与式（5）；将总体均值（`0.475 → 0.472`，`+0.003` vs `+0.035`，补充排除 FiDAL 后的 `CT+WilKE` 匹配收益 `+0.001`）与探索性分编辑器拆解（ROME `-0.013` vs AlphaEdit `+0.018`，并如实指出 AlphaEdit 收益集中在前 50 条请求 `+0.035 vs. +0.003`）分为两段；自然过渡至 Finding 3。
- **Finding 3**：明确留一关系折（LORO）为 10 折均值并注明每折独立校准，补充折级一致性（Llama-3.1/AlphaEdit 10/10 折下降、DeepSeek/AlphaEdit 8/10 折下降），并准确区分 Qwen3 上两个编辑器的微弱反向变化（ROME `0.530 → 0.557`，AlphaEdit `0.567 → 0.554`）。
- **Implications for layer selection**：补回关键的无关事实受损证据（全层 17,217 次成功改写中有 4,239 次至多保留一半受测无关事实），使“同主体跨语境响应 + 降低无关主体干扰”两大设计动机在正文中闭环。

### 6. Method（`sections/method.tex`）
- 精炼开篇总览并与 Figure 3 对齐；调整符号顺序，先定义源提示 $x$ 与探针 $q$，并用自然语言定义 subject *key* $\mathbf{k}_\ell(q)$。
- 删除 `shared axis`、`Crucially` 等不准确或生硬表达；在 §5.1 中**坦诚明确跨层比较的启发式假设**（采用各编辑器原生归一化下的响应 $g_\ell$ 作为跨层排序启发信号，因为拟合后的 $\mathbf{v}_\ell$ 与后续层也会影响最终编辑）。
- 补全 ROME 分子 $(C_\ell+\rho I)\tilde{\mathbf{u}}_\ell=\bar{\mathbf{k}}_\ell^{\mathrm{R}}$ 与单位归一化说明，精确区分 ROME 在裸提示上的响应恒为 1 与 AlphaEdit 在平均主体 key 上的响应 $a/(\lambda+a)$。
- 在 Eq.（9）中显式写出 $\mathcal{Q}^-(x)=\mathcal{U}\setminus\{x\}$（清晰区分新请求用 20 条与参考提示留一用 19 条），并明确 Transfer 是针对前文语境敏感度的代理指标。
- 保留 Figure 3 的具体数值示例走查（13/20 票选 L1 vs Dynamic 选 L4），并在 §5.3 中以一句话关联附录 Table 6 中投票与均值聚合在 CounterFact 6/6 组合一致的对照结果。

### 7. Evaluation（`sections/evaluation.tex`）
- 删除冗余的评估章节导语，精炼 §6.1 Setup；在 §6.2 中分别聚焦 CF-Conf（突出 Loc `0.891 → 0.938`、补充按模型拆分：Llama-3.1 `+0.067`、DeepSeek `+0.040`、Qwen3 `+0.003`）、ZsRE-Conf（指出收益几乎全部来自 Llama-3.1，同时补充去 Loc 三项调和分 `0.549 → 0.586` 证明收益并非仅源于特殊 Loc 指标，并交代与 Random 差异不显著）、WikiRec（修正原先“编辑器 vs 定位器”的混用表述，改为“使用 ROME 时 OpRank-Static 低于 Fixed，使用 AlphaEdit 时持平或高于 Fixed”）及 r-ROME（补全 KE Avg. `0.256 vs. 0.276` 与 ZsRE-Conf Random `0.382` 的边界）。
- **§6.3（编辑器更新规则分析，核心机制改进）**：调整为 `Swap vectors` → `Rescaled swap` 与 `Rescaled key`（以**绝对分数**直观呈现：CF-Conf 上 Rescaled key 对 ROME 为 `0.710 vs. 0.714`，对 AlphaEdit 为 `0.611`，接近 Fixed `0.615` 且低于完整 OpRank `0.639`；并明确 ZsRE-Conf 上精确方向对 ROME 的帮助是**在匹配源响应尺度条件下**成立，而未缩放交换反而提高 ROME `0.078`）→ `Remove Transfer` / `Remove Spillover`（精确修正为 ROME 裸提示响应恒为 1、AlphaEdit 平均主体 key 响应随零空间投影缩小，并谨慎表述 `0.000` 为报告精度内无变化）。
- **§6.4（Static vs. Dynamic）**：将 185 条 CF-Conf 请求的置换测试准确命名为 **within-relation layer permutation**，明确写出四项汇总数据集名称（`CF-150`, `KE Avg.`, `CF-Conf`, `ZsRE-Conf`）及观测/置换绝对分数（`0.642 vs. 0.635`）。
- **§6.5（Computational Efficiency）**：明确预计算因子构建时间未计入在线/离线选层耗时，并点出 OpRank 需全层因子而预设层仅需单层因子。

### 8. Conclusion、Limitations、Ethical Considerations（`conclusion.tex` / `limitations.tex` / `ethics.tex`）
- **Conclusion**：重塑为简洁、有边界的总结，首句直接呼应核心科学发现，将正向优势严格限定在三个模型与两个主编辑器的 held-out CounterFact 上，坦承其他基准与参考提示依赖性，并留出静态/动态 Oracle 差距作为未来研究问题。
- **Limitations**：拆分长句，清晰收敛为四点科学边界（单层范围与机制边界、模型/基准与单层 AlphaEdit 差异、参考提示敏感性与 ZsRE 指标特性、全层预计算因子与显存开销），彻底清除历史 6B 模型替换过程与无根据的“小票差”因果猜测。
- **Ethical Considerations**：将“每次编辑都可逆”修正为“我们在每次实验编辑后恢复原始模型参数”，删除重复的 24.6% KL 统计。

### 9. Appendix 与图表（`appendix.tex` & `scripts/make_phase40_figures.py`）
- **修复 Table 5（原拆分列语义错位）**：将原展示 `D = Preference − Matching` 的分半列替换为真实从缓存核验的 **Split-Half Matching（Init-50 / New-50 / 95% CI of New−Init）**，与正文 AlphaEdit `+0.035 vs. +0.003` 完全一致。
- **精简与增强复现性**：移除与正图重复的 `fig_app_swap_panels.pdf`、Table 7 中冗余的 Fixed 列及次级 Dynamic 消融表（附录收敛为 8 张表：Tables 4–11）；在 Appendix A/B 中补齐 AlphaEdit 5 条完整前缀原文、组件并列排序规则与全层失效兜底规则、明确差异均基于未舍入数值且 bootstrap 区间为未校正区间（检验采用 Holm 校正）、说明 Table 8 的名义样本量与逐模型有效过滤口径、在 Table 6 消除双重负号表述；在 Appendix D 中补充 10 组独立 20 条参考提示集的简明量化摘要（CF-Conf `0.668` 仍领先 Fixed `0.640` 和 Dynamic `0.631`；ZsRE-Conf 降至 `0.268`，低于 Dynamic `0.294` 与 Random `0.295`），使 Limitations 中的敏感性陈述可被审稿人核验且不恢复冗长大表。
- **Figure 3**：将面板 (b) 中略带预设倾向的标签 `"Primary"` / `"Control"` 更新为中性描述 `"Offline"` / `"Per request"`，重新运行脚本并通过 0 重叠、0 裁切校验。

---

## 三、英文表达专项清理与独立盲审结果

### 1. 英文表达专项检查
- 对全部 `.tex` 文件执行程序化扫描，以下 13 组重点表达及多余连接词/历史术语全部清零（0 命中）：
  `target-free`、`editor-conditioned`、`zero online cost`、`silent locality damage`、`zero-paraphrase edits`、`tiny global drift`、`beats`、`trails`、`headline scores`、`bare scale`、`shared axis`、`efficacy-drift audit`、`frozen comparator family`、`Crucially`、`Notably`、`Remarkably`、`underexplored`、`Moreover`、`Furthermore`、`Several qualifications`、`caveats`、`For completeness`、`It is important to note`、`gpt-j`、`6B`、`GELU`、`ROS`。
- 逐段抽取 Sections 1–7 全部段落首句检验叙事主线连贯性，确认无逻辑跳跃、无突然结论与重复定义。

### 2. 独立盲审（`phase41-independent-review`，Codex `gpt-6.3-astra · high`）
- 在完全屏蔽本轮修改指令、历史文档、缓存与脚本的只读盲审条件下，独立审稿人完整审阅了 17 页编译 PDF 并逐项回答了第 14 节全部 9 个问题。
- **正面评价**：认为核心问题精准、实证发现（编辑器依赖性与跨编辑器不对称迁移）有说服力、CounterFact held-out 结果扎实、所有主要表格均数与分半数值在舍入精度内一致。
- **本轮已采纳并落实的关键修正**：
  1. 摘要与引言中明确定义调和平均得分、留一关系迁移口径、按模型/编辑器/分布选层及 ROME vs. AlphaEdit 的更新差异；
  2. 将 Eq.（4）的换行错位彻底修复，并明确 $H$ 先逐编辑计算再平均；
  3. 在正文中明确跨层比较的启发式假设、补全 4,239/17,217 无关事实受损动机、补全 CT+WilKE 匹配收益 `+0.001` 及 LORO 折级胜率；
  4. 在 §6.3 用绝对分数清晰展示 `Rescaled swap` 与 `Rescaled key` 结果，严格限定 ZsRE-Conf 方向作用的“尺度匹配条件”，修复 ROME 裸提示与 AlphaEdit 平均 key 的对应表述；
  5. 在 §6.4 准确区分 within-relation permutation 与全局置换，补齐四项汇总集名称；
  6. 在 Appendix B/D 中补齐 AlphaEdit 五条模板、未舍入差值与未校正 CI 说明、10 组参考提示集量化摘要，并修正 Figure 3 的 `"Offline"` / `"Per request"` 标签。
- **未在纸面扩写但需客观认识的边界（避免过度膨胀篇幅或超出无新 GPU 实验约束）**：
  - 未新增 GPU 实验去跑全层范围 WilKE、无协方差归一化 key 在线基线或实测冷启动全层因子构建耗时；
  - 未新增 Transfer 与 Gen、Spillover 与 Loc 的层内直接相关性表格（正文与 Limitations 已如实说明二者为局部响应代理指标，通过最终编辑质量与消融评估）。

---

## 四、最终编译核验与仍需正视的科学问题

### 最终编译状态
- `paper_ACL/main.pdf`：**17 页**，**0 Warnings**，**0 Overfull `\hbox`**。
- 正文（Title/Abstract 至 Section 7 Conclusion）严格占满 **第 1–8 页（8.00 页）**，Figure 4 位于第 8 页顶部，Conclusion 恰好收束于第 8 页底部第 548 行，**Limitations 从第 9 页第 1 行开始**。

### 尚未完全解决、投稿前需坦诚面对的科学问题
1. **机制解释的边界（尺度 vs. 方向）**：在 CounterFact 上，`Rescaled swap` 几乎完全消除了交换编辑器向量的损失，且 `Rescaled key` 在 ROME 上已接近完整 OpRank（`0.710 vs. 0.714`）。这表明在 CounterFact 上，编辑器原生响应尺度（而非精确的协方差逆/零空间方向）承担了大部分收益；正文已据此将主张准确收敛于“基于编辑器更新规则与原生归一化的响应排序”。
2. **跨基准与参考提示敏感性**：OpRank-Static 的稳定优势主要体现在 CounterFact（10 组参考提示均分 `0.668` 仍优于 Fixed `0.640` 和 Dynamic `0.631`）；在 ZsRE 上，优势几乎全部来自 Llama-3.1，与 Random 差异不显著，且更换 20 条参考提示可使静态落后于动态与随机；在 WikiRec（ROME）与 r-ROME（ZsRE-Conf）上亦低于预设层。
3. **单层与多编辑推广性**：当前实验全部围绕单请求、单层秩一更新及单层适配版 AlphaEdit 展开，尚未覆盖多编辑批处理、连续编辑或原版多层 AlphaEdit。
4. **中间代理的直接相关性**：Transfer 与 Spillover 目前主要通过端到端编辑质量与消融验证，尚未给出与释义泛化率、局部保持率的直接层内相关系数检验。
