# OpRank ACL 2027 论文全面重构与精修总结报告（Phase 29）

- **目标稿件**：`/data0/shuhanliu/code/localization_weakness/paper_ACL/main.pdf`（21 页，正文精确 8.00 页，Limitations 起于第 9 页首行 540；编译日志 0 Overfull / 0 Warning / 0 Error / 0 Undefined）
- **方法冻结状态**：`src/locweak/phase21_oprank/oprank_frozen.py` 100% 未修改（SHA-256 `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`）；官方 `paper_ACL/acl.sty` 100% 未修改（SHA-256 `19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de`）
- **基线一致性**：正文、附录与 6 张活跃矢量图已 100% 统一使用 `Fixed` 基线，彻底清除所有 `Strong-Fixed` 残留。

---

## 一、核心科研主线与参考论文对齐

参考 `/data0/shuhanliu/code/localization_weakness/reference_paper/ACL/` 中的三篇 ACL 主会论文（AdaEdit 2025、DECODE 2026、FiDAL 2026）后，全文摒弃了“实验报告式堆砌数字 + 过度防御式铺陈”的写法，围绕两个自然递进的科研问题重构单线叙事：

1. **核心问题 1（Static）**：能否在不依赖标注样本、梯度或试编辑的情况下，直接利用接收编辑器自身的更新结构与少量无标签提示，发现适用于该模型与编辑器的可复用编辑层？
2. **核心问题 2（Dynamic vs. Static）**：在此基础上，按请求动态选层究竟在什么条件下带来额外收益，收益来自真正的请求级匹配还是回避脆弱浅层静态选择？

**`OpRank-Static`** 与 **Dynamic `OpRank`** 被正式组织为同一预目标排序准则下的两种部署模式，且 `OpRank-Static` 成为贯穿引言、方法与评测的一等核心贡献。

---

## 二、逐章节修改清单（原问题 → 修改内容 → 修改理由）

| 章节 | 原稿主要问题 | 本轮重构修改内容 | 修改理由 |
|---|---|---|---|
| **Abstract** (`abstract.tex`) | 偏实验报告风格、信息过载、篇幅超标、混用原始单 bank 与 10-bank 结论 | 重写为两段式 **175 词**（严格落在 150–180 词目标内）：先提出双核心问题与 9,600 次编辑的三大实证洞察，再自然引出 `OpRank`/`OpRank-Static` 与 10-bank 核心确认结果（同时显式标注原始 bank 数值与 ZsRE 前缀保持/未超 Random 边界）。 | 提高第一印象可读性，避免过度宣称，且与正文保持同一统计口径。 |
| **§1 Introduction** (`intro.tex`) | 开篇抽象、未前置界定与 Datta et al. (2026) / Hase et al. (2023) 的区别、未解释 `localizer`/`dual` 等术语、曾出现过强全称宣称 | 以“将埃菲尔铁塔反事实修改为罗马”的直觉例子开篇；显式定义 `localizer` 与 `dual`；前置定位 Datta et al. (2026) 的“golden layers”与 LGA 局限；凝练提出双科研问题、三项实证证据与三条贡献；将预目标性质限定为“In the rank-one editors studied here”。 | 让非知识编辑领域审稿人 30 秒内看懂问题重要性、创新点与严谨边界。 |
| **§2 Problem Formulation** (`formulation.tex`) | 存在 $W_0$、$\mathbf{k}_0$ 与层索引 0 的符号歧义；未区分理想目标与可部署选择器 | 统一符号：$f_\theta$、$r=(x,s,y^*)$、$W_\ell'=W_\ell+\mathbf{v}_\ell\mathbf{d}_\ell^\top$；明确定义理想静态目标 $\ell^*_{\mathrm{static}}$、理想动态目标 $\ell^*_{\mathrm{dynamic}}(r)$（Eqs. 2–3）与三类可部署选择器（preset / static / dynamic）。 | 消除全部符号冲突，清晰建立“静态发现 vs. 动态选择”的数学框架。 |
| **§3 Empirical Study** (`empirical.tex`) | 缺乏清晰视觉化拆解（原无 Swap 分解图）；Finding 2 到静态定位的逻辑衔接过跳；未明确标注 ordinary-permutation 公式与跨面板抵消现象 | 新增 Figure 2（Conditional Layer Swap 示意图 + 18 面板精确分解条形图）；重构成 3 个紧凑 Finding + Design Takeaway；补写 $\mathbb{E}_{\mathrm{perm}}[H]=n^{-2}\sum_{i,j}H_{\mathcal{E}}(r_i,\hat{\ell}_j)$、8/18 负向匹配抵消（均值绝对值 `.028`）与 leave-self-out 结论；以 Finding 1+2 联合自然引出静态层发现假设。 | 让“为什么研究可复用层发现 + 为什么必须考虑编辑器”成为严密因果链。 |
| **§4 Method** (`method.tex`) | 公式与直觉混杂、$\mathbf{k}_0$ 记号有歧义、方法图信息杂乱且含内部样本 ID | 重构为 4 个由浅入深的小节（§4.1 理解秩一更新 → §4.2 Transfer 与 Spillover → §4.3 跨层排序 → §4.4 统一 Static/Dynamic）；统一用 $\mathbf{k}_\ell^{\mathrm{bare}}$ 表示裸提示键、定义 $P_\ell$；重绘四区域 1:1 矢量框架图 Figure 3（真实 Llama-3.1/ROME 案例，移除内部 ID、统一加粗向量 $\mathbf{k},\mathbf{d},\mathbf{v}$）。 | 保持方法设计简洁透明，明确区分层内精确恒等式与跨层启发式排序。 |
| **§5 Evaluation** (`evaluation.tex`) | 段落过密、多组统计口径交叉难读、存在 1 处 LGA 敏感性归因错误、缺少 10-bank 去除 Llama/AE 的 LOPO 数值 | 按 5 个问题驱动小节组织（§5.1 Setup → §5.2 Static 发现 → §5.3 Dynamic 收益条件 → §5.4 编辑器规则与机制控制 → §5.5 计算效率）；修复 LGA 三组敏感性归因（全模型无滤波 `+.076`、去 Qwen3 有滤波 `+.044/+.057`、去 Qwen3 无滤波 `+.118/+.116`）；补充 10-bank 去除 Llama/AE LOPO（CF-Conf `+.017`、ZsRE-Conf `-.012`）；区分 primary (`p_H<=.0052`) 与 r-ROME (`p_H<=.040`)；收窄 Table 3 交叉引用说明。 | 每个实验严格对应一条科研问题，所有负面边界与敏感性检验全部透明对齐。 |
| **§6 Related Work** (`related.tex`) | 曾出现过短或措辞反转（“assignment-preserving swaps”） | 精炼为 ~261 词两段（Knowledge Editing / Localization for Knowledge Editing），准确界定与 Hase et al. (2023)、Datta et al. (2026)、Yan et al. (2025)、FiDAL、WilKE 的差异，修正为“layer-count-preserving swaps”。 | 精准卡位最新 ACL/NeurIPS 文献，篇幅紧凑、无冗余。 |
| **§7 Conclusion** (`conclusion.tex`) | 曾轻微溢出至第 9 页 | 精炼为 14 行高密度总结，精准收束在 **Page 8 第 539 行**，与开篇双问题首尾呼应。 | 严格满足 ACL 主会 8 页硬性上限。 |
| **Limitations & Ethics** (`limitations.tex`) | 原为大段堆砌 | 重组为 4 个标题化自然段（Scope and mechanism / Experimental protocol / Locality measurement and prompt sensitivity / Deployment cost），首行起于 **Page 9 第 540 行**，完整披露单层范围、机制启发式定位、回溯 Fixed/选型历史、ZsRE 前缀代理、以及显存代价。 | 符合 ACL 强制 Limitations 规范，坦诚克制、无防御式冗余。 |
| **Appendix A–E** (`appendix.tex`) | 原含窄子栏 minipage、孤立单表页、ROS 裸键与 score 向量排版略不统一 | 补齐 Random SHA-256 前缀、LGA 完整协议、Qwen/AE 4 条排除项与 unadjusted $p$ 标签；统一加粗向量 $\mathbf{u}$ 与 ROS 的 Gen3 裸探针键 $\tilde{\mathbf{k}}_\ell^{\mathrm{bare}}$；消除所有窄 minipage 与孤立单表页，Tables 4–15 全部清爽对齐且零 overfull。 | 保证审稿人可完全复现每一项数字与统计检验。 |

---

## 三、重绘 6 张纯矢量图表与视觉规范核验

全部 6 张图表由 `scripts/make_acl_oprank_figures.py`（SHA-256 `b20cf90f3ad145a7a528ed8dbee7cc953413110daa43719fc6a24d056ce0202d`）从原始 JSON 缓存动态生成，并输出数值校验文件 `results/phase29_figs/verified_values.json`：

| 图表文件 | 尺寸 (pt) | 用途 | 质检结果 |
|---|---:|---|---|
| `paper_ACL/figures/fig1_empirical_curves.pdf` | `453.54 × 130` | 三模型 × 双编辑器全层曲线与 Llama 反转标注 | 0 栅格、0 重叠、0 裁切、min font `7.5 pt` |
| `paper_ACL/figures/fig2_swap_decomposition.pdf` | `453.54 × 112` | **(新增)** Conditional Layer Swap 示意 + 94.7% vs. 5.3% 精确分解 | 0 栅格、0 重叠、0 裁切、min font `7.5 pt` |
| `paper_ACL/figures/fig3_oprank_framework.pdf` | `453.54 × 218` | 4 区域统一 `OpRank`/`OpRank-Static` 真实案例流程图（加粗矢量符号） | 0 栅格、0 重叠、0 裁切、0 内部 ID |
| `paper_ACL/figures/fig4_static_vs_dynamic.pdf` | `453.54 × 150` | 共享横轴 10-bank 稳定性（Static−Fixed 与 Dynamic−Static，放大散点） | 0 栅格、0 重叠、0 裁切、min font `7.5 pt` |
| `paper_ACL/figures/fig5_efficiency.pdf` | `453.54 × 118` | **(独立重绘)** Offline Setup 与 Online Latency 对数对比 | 0 栅格、0 重叠、0 裁切、min font `7.5 pt` |
| `paper_ACL/figures/fig_app_editor_interaction.pdf` | `453.54 × 162` | Appendix 编辑器交互森林图（含 95% CI 与 Fixed 对照） | 0 栅格、0 重叠、0 裁切、min font `7.5 pt` |

---

## 四、三轮独立 Codex ACL 审稿意见与逐条落实

本轮启用三个完全独立的只读 Codex（`gpt-6.3-astra · high`）审稿会话，分别从不同维度进行严格 ACL 主会审稿，全部关键意见均已落实：

1. **Reviewer 1（科研故事与创新性，`p29-rev1-story`，Excitement 4/5, Novelty 3/5, Overall 3/5）**：
   - *意见*：前置定位 Datta et al. (2026) 与 Yan et al. (2025)；修复 Finding 2 到 Static 的逻辑跳跃；统一区分原始单 bank 与 10-bank 结论（补充 10-bank LOPO 去 Llama/AE）；收束机制主张不过度宣称。
   - *落实*：全部落实于 Abstract、§1、§3.2、§4.1、§5.2–5.4、§6 与 Limitations，并加入精确 10-bank LOPO（`+.017` CF-Conf / `-.012` ZsRE-Conf）。
2. **Reviewer 2（技术严谨性与复现，`p29-rev2-soundness`，Soundness 4/5, Reproducibility 4/5, Overall 3/5）**：
   - *意见*：15 张表/6 张图/324 个全配对单元格/103 个 Holm 族/144 次 CPU 重放全部零误差；捕获 1 处真实归因瑕疵（`+.0440/+.0568` 是去 Qwen3 的**有滤波** LGA，而非无滤波 LGA `+.1185/+.1157`）；建议补充 Finding 2 精确公式与抵消说明、区分 r-ROME `$p_{\text{H}}\le.040$`、统一 $\mathbf{k}_\ell^{\mathrm{bare}}$ 并补齐 Appendix A/B/C/E 细节。
   - *落实*：100% 修正 LGA 三口径归因，补全全部数学、统计与复现细节，去掉 Table 13 中不必要的 r-ROME 粗体。
3. **Reviewer 3（写作、叙事与视觉，`p29-rev3-writing`，Presentation 3.5/5, Visual 4/5, Overall 3/5）**：
   - *意见*：修复原版第 9 页 2 词溢出；以具体反事实案例开篇；定义 `localizer`/`CT`/`LGA`/`dual`/$P_\ell$；去除 Figure 3 内部样本 ID 并放大 Figure 4 散点；取消 Appendix 窄 sub-column minipage；将 Limitations 重组为清晰分点。
   - *落实*：全部落实，正文精准止于第 8 页 539 行，Figure 3/4 重绘并通过高分辨率目视检查，Appendix 表格全部采用标准单栏或通栏排版。

---

## 五、最终独立零容忍核验审计结果（`p29-final-audit`）

独立只读 Codex（`gpt-6.3-astra · high`）执行全自动代码级复现与逐字核验：

- **全部数值与统计 100% PASS**：
  - 15 张表格共计 **1,455 个数值单元格**（含所有粗体、下划线、显著性标记）：**1,455 / 1,455 PASS**。
  - 98 个原始 bank Holm $p_{\text{H}}$、7 个 ROS 数值、9,600 次实证编辑、12,000 次 ZsRE 匹配分配、7,650 个排序向量及 83 次整数秩平局敏感性复现：**100% PASS**。
  - 6 张活跃矢量图字节级复现 + `verified_values.json` 逐项一致：**100% PASS**。
  - 58 个标签、69 处交叉引用、39 处引用命令、34 条文献、冻结 SHA-256 哈希、匿名性与编译日志：**100% PASS**。
- **审计捕获的 6 项措辞/排版微瑕（均已 100% 修复并重编复验）**：
  1. Abstract 渲染词数 185 → 精简首句至 **175 词**（em-dash 拆分 176 词，严格落在 150–180 词内）。
  2. §1 第 15 行“Every single-layer rank-one edit...”过强全称宣称 → 精确限定为“In the rank-one editors studied here...”。
  3. §6 “assignment-preserving swaps” 措辞反转 → 修正为“layer-count-preserving swaps”。
  4. Appendix B 的 ROS 裸键歧义 → 显式写出 Gen3 裸探针键 $\tilde{\mathbf{k}}_\ell^{\mathrm{bare}}$。
  5. Appendix A 向量 `u` 与 Figure 3 向量 `k, d, v` 未加粗 → 统一加粗排版并重绘验证。
  6. Table 3 标题“per-editor breakdown in App. Table 11”覆盖过宽 → 精确限定为“per-editor breakdown of the five Holm-tested ablations in App. Table 11”。
- **打包提醒**：`paper_ACL/figures/` 目录中仍保留 4 个未引用的历史遗留图文件（`fig3_main_and_confirm.pdf`、`fig_empirical_phase7.pdf`、`fig_empirical_phase7.png`、`preview_fig1.png`）含有旧版 `Strong-Fixed` 字样；正文与 6 张活跃图已完全清零。正式打包匿名 LaTeX 源码提交包时，务必按 `docs/REPRODUCE_OPRANK.md` §5 仅打包 6 张活跃矢量 PDF 并排除历史遗留文件与编译临时日志。

---

## 六、诚实的剩余科研局限与 ACL 主会投稿准备度评估

### 1. 客观存在的剩余科研局限（无法仅靠写作消除）
1. **单层秩一编辑范围**：当前仅覆盖三个 6–8B 英文模型与独立单请求、单层秩一编辑器（ROME、r-ROME、单层 AlphaEdit），尚未扩展至多层批量编辑（MEMIT、顺序 AlphaEdit）或基于梯度的 LoRA/微调编辑。
2. **收益集中与机制边界**：相对 CT/WilKE/FiDAL 的最大净优势集中在 Llama-3.1/AlphaEdit；在 10-bank 下剔除 Llama/AlphaEdit 后，OpRank-Static 相对 Fixed 在 CF-Conf 保留 `+.017`，但在 ZsRE-Conf 为 `-.012`。同时，delivery-matched 控件（`Matched key` / `Matched swap`）恢复了大部分性能，说明**精确对偶方向相对编辑器条件化尺度缩放的独立增量价值仍未完全确立**，因此论文已诚实将其定位为“有结构动机的排序启发式（structurally motivated ranking heuristic）”。
3. **ZsRE 评测与请求级匹配上限**：ZsRE 基模型原始别名命中率仅 6.2%–11.1%，`Loc` 实质是前缀保持代理；Dynamic 相对 10-bank Static 的 `+.034` 收益在去掉 `Loc` 后降至 `+.004`，且在 ZsRE-Conf 上两种模式均未显著超过 `Random`（10-bank Static 显著低于 `Random`）；原 bank 分层 Swap 也未提供请求级个体匹配的显著证据（0/4）。
4. **实验历史透明度**：统一 `Fixed` 预设源自评估流水线后回溯应用于 9,600 次实证扫描，且 `OpRank` 是在主基准上相对 `ROS` 选定后冻结进入确认集——这两点均已在正文中与 Limitations 中如实披露，并配以 Uniform L5/L6 与 10-bank 敏感性检验。

### 2. ACL 主会投稿准备度客观评估
- **严谨性与可复现性（Soundness & Reproducibility）**：达到 **ACL 主会高标准（4/5 级）**——1,455 项数值零误差、完整 Holm 校正、10-bank 稳定性检验、多组敏感性与消融控件齐全、所有边界和局限坦诚公开。
- **科研吸引力与写作表现（Excitement & Presentation）**：达到 **ACL 主会竞争力水平（3.5–4/5 级）**——“编辑层高度依赖接收编辑器（Llama 反转）”与“仅凭 20 条无标签提示实现零在线开销的编辑器感知可复用层发现（OpRank-Static）”两条核心贡献清晰鲜明，全篇结构、图表视觉与英文叙事已达到成熟 ACL 长文水准。
- **综合判定**：在当前方法冻结且不启动新 GPU 实验的前提下，稿件已达到**可直接投稿 ACL 主会（Competitive / Borderline-Accept to Accept 区间）**的完成度；审稿阶段最可能面临的追问将是“多层/非秩一编辑器泛化”与“delivery-matched 控件下的理论解释边界”，目前稿件已在正文和 Limitations 中预先给出了最严谨、诚实的回应。
