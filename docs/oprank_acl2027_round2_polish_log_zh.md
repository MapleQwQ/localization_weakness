# OpRank ACL 2027 第二轮深度打磨与投稿前精修报告

> **核心约束确认**：本轮深度打磨**严格冻结** `OpRank` 与 `OpRank-Static` 的核心方法代码（`src/locweak/phase21_oprank/oprank_frozen.py`, SHA-256 `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`）、超参数、数据划分与正式评测结果，**零新增 GPU 实验**，在守住 **Soundness（科学严谨性）** 与 **ACL 2027 8.00 页主文硬性规范** 的前提下，全面升级论文的 **科研故事（Excitement）**、**写作逻辑（Presentation）** 与 **图表视觉（Visual Design）**。

---

## 一、全流程执行状态总览

| 阶段 | 状态 | 核心产出与验证结果 |
|---|---|---|
| Step 1：参考论文学习与双路设计蓝图 | 完成 | 视觉精读 3 篇 ACL 主会参考论文（AdaEdit 2025、DECODE 2026、FiDAL 2026）；基于缓存补算 $\mathbb{E}[H]=P(H{>}0)\,\mathbb{E}[H\mid H{>}0]$ 精确分解；并行派发双路 Codex（`p27-story-writing` 与 `p27-fig-design`）制定叙事重构与图表视觉方案 |
| Step 2：四张 1:1 矢量图重构与方案比选 | 完成 | 重写 `scripts/make_acl_oprank_figures.py`（固定画布、禁用 `bbox_inches='tight'`，精确 453.6 pt / 6.30 in 物理宽度）；原型对比 Figure 2 Option A（4 阶段水平数据流 + 嵌入式概念几何 + Static/Dynamic 双分叉）与 Option B，视觉选定更清晰的 **Option A**；将 Figure 3a 重构为编辑器交互森林图，将 Figure 4b 升级为对数尺度配对点图 + 浅绿 `OpRank-Static · 0 s online localization` 卡片 |
| Step 3：全文重写与主表简化 | 完成 | 围绕单一核心主张 **“Where to edit depends on how we edit”** 与三层贡献结构全面重写 `abstract.tex` 至 `conclusion.tex` 及 `appendix.tex`；简化 Table 3 主表（加入 `Selection Inputs`、将 `ROS` 迁至附录并在正文透明披露）；将首页 Llama-3.1 `L0`/`L21` 对比与 `ZsRE-Conf` 因子分解转为规范全栏编号表（Table 2、Table 4） |
| Step 4：PDF 编译与逐页视觉审查 | 完成 | 首次完整编译 17 页、0 错误/0 警告/0 溢出，逐页审阅渲染 PNG |
| Step 5：四位独立 Codex ACL 盲审专家团 | 完成 | 并行启用 4 位全新只读 Codex（`gpt-6.3-astra · high`）：Reviewer A（知识编辑，**3.5/5 Weak Accept**）、Reviewer B（通用 NLP，**4.0/5 Accept**）、Reviewer C（实验统计，**3.0/5 Borderline，Excitement 4.0**）、Reviewer D（视觉排版，**4.0/5，11/11 ACL 规范全通过**） |
| Step 6：盲审意见批判性裁决与修订 | 完成 | 修复全部 2 项严重技术/文字失误（`LGA` 跨层 1-IQR 规则描述与敏感性披露、`Native` Holm 显著性拆分与完整 $p_{\text{H}}$ 披露）、补齐首页叙事闭环（`OpRank-Static` 在 Llama CounterFact 上零标签选中 `L1`/`L24`）、修复 9 项图表微调、精炼至精确 **8.00 页正文** |
| Step 7：独立 Codex 最终事实与规范一致性审计 | 完成 | 全新只读 Codex（`p27-final-audit`）独立核验 **1,388 项表格数值、13,440 次实证编辑、56 组配对 Holm 检验、7,650 组选择向量、4 份 PDF 矢量流与官方 `acl.sty` SHA-256**，结论 **`PASS WITH MINOR FIXES`（0 Critical）**；随即全部修复 4 项 Moderate 与 6 项 Minor 精准措辞，复编验证 0 溢出且正文严守 8.00 页 |
| Step 8：最终文档、校验码与交付汇总 | 完成 | 更新 `docs/REPRODUCE_OPRANK.md` SHA-256 校验码与权威路径清单，沉淀本终版中文报告 |

---

## 二、科研故事重构与关键写作升级

1. **贯穿全文的单一主线**：**“Where to edit depends on how we edit.”**
   - **开篇强钩子与闭环**：摘要与引言第一段直击同一 Llama-3.1 50 条 CounterFact 请求的戏剧性反差——`L0` 上 ROME 达 $H=.701$（62% 释义准确率）而单层 AlphaEdit 跌至 $H=.000$（0% 释义准确率）；在 §5.1 中完成叙事闭环：零标签 `OpRank-Static` 在不执行一次校准编辑的情况下独立选中 `L1`（ROME）和 `L24`（AlphaEdit），紧密追踪校准层 `L0`/`L21`。
   - **三层贡献结构**：
     1. *Editor-dependent editability*（§3）：受控全层扫描与条件层置换剥离“有效深度发现”与“逐请求匹配”，揭示配置编辑器对可行深度的显著重塑。
     2. *Label-free layer discovery*（§4）：由秩一更新恒等式 $\Delta h_\ell(q)=v_\ell(d_\ell^\top k_\ell(q))$ 自然推导出编辑前可见的输入侧对偶向量 $d_\ell$，通过有符号 Transfer 与绝对值 Spillover 的跨层序数秩和实现无标签、无梯度、无试编辑选层。
     3. *Static and dynamic layer selection*（§5）：重点抬升 **`OpRank-Static`** 的科研与实用价值——仅需 20 条无标签提示完成一次性离线投票，在线选层成本为 `0 s/req`，在 10 组独立无标签提示集上的 CounterFact 平均分与需 560–720 次完整编辑校准的 `Strong-Fixed` 差距在 `.004` 以内（$.662$ vs. $.665$；$.671$ vs. $.675$）；同时客观呈现动态 `OpRank` 在 4 个已发表定位器上的显著领先、在 `ZsRE-Conf` 10 组配对上 10/10 逃离劣质浅层的保护价值，以及在同主体保持上的边界。
2. **去防御化与可读性提升**：
   - 将正文从“按科研试错时间线堆砌统计报告”转为“问题 → 实证诊断 → 机制推导 → 受控验证 → 清晰边界”的经典 ACL 逻辑流。
   - 简化主表（Table 3）：移除旧版复杂冗余列，新增直观的 `Selection Inputs` 列凸显零标签优势；将早期参数化方案 `ROS` 移入附录并在 §5 开篇透明披露其开发阶段筛选背景与两类基准上的权衡（CounterFact 更高 `.664`/`.673`，KnowEdit Avg. 与 ZsRE-Conf 显著落后 `.217`/`.260`）。
   - 在 §5.4 明确引入精确分解 $\mathbb{E}[H]=P(H{>}0)\,\mathbb{E}[H\mid H{>}0]$（Table 4），清楚区分非零率 $P(H{>}0)$（`.372` vs. `.517`）、非零子集条件均值（`.865` vs. `.895`）以及全样本无 `Loc` 三指标调和均值（`.649` vs. `.704`），并明确区分 `ZsRE` 的“输出前缀保留代理”与“事实正确性”。

---

## 三、四张核心矢量图的重设计与视觉规范

全部 4 张图由 `scripts/make_acl_oprank_figures.py` 直接从权威 JSON/JSONL 产物动态绘制，采用统一色板（ROME 蓝 `#2166AC`、AlphaEdit 橙 `#D95F02`、Static 绿 `#1B7837`、Dynamic 紫 `#762A83`、基准对比中性炭黑/灰蓝），**精确 1:1 物理宽度 `453.60 pt`（`6.30 in`）**，无任何位图嵌入：

1. **Figure 1（`fig1_empirical_curves.pdf`, 453.6×146.2 pt）**：三模型全层 $H$ 曲线（$\pm 1$ SE 阴影），顶部以对齐三角形标注校准 `Strong-Fixed` 位置，相关系数 $\rho$ 融入子图标题，右移 `L0–L3` 高亮标签消除与纵轴碰撞。
2. **Figure 2（`fig2_oprank_overview.pdf`, 453.6×185.8 pt，选定 Option A）**：4 阶段水平数据流管线（1. Inputs no $y^*$ → 2. Keys & Editor Dual → 3. Transfer & Spillover + 嵌入式概念几何图 → 4. Layer Ranking）配底部绿色 `OpRank-Static` 与紫色 `Dynamic OpRank` 双模式分叉卡片；简化 Stage 2 公式（`d_l = u_l / (k_0^T u_l)` 与 `d_l ∝ P_l k̄_l^A (ridge λ)`），消除过小双层下标。
3. **Figure 3（`fig3_editor_and_stability.pdf`, 453.6×170.6 pt）**：(a) 中性炭黑/灰蓝配色的编辑器交互森林图（95% 置信区间，明确标注正值表示 `OpRank` 相对基线的优势在 `AlphaEdit` 下扩大）；(b) 10 组新无标签提示集上的 Dynamic − Static 蜂群点图（紫色圆点 `Dyn > Stat` vs. 青绿方块 `Stat ≥ Dyn` 双重形状+颜色编码 + 黑色菱形均值与 CI + 右侧胜场列）。
4. **Figure 4（`fig4_mechanism_efficiency.pdf`, 453.6×193.0 pt）**：(a) 分编辑器消融森林图（`AlphaEdit` vs. `ROME`，匹配基线统一标注裸探针键 $d_\ell^\top \tilde{k}_0$）；(b) 对数尺度配对点图（实心=定位、空心=端到端；纵轴明确为 `Mean of medians (s/req, log)`，对近邻点施加垂直微偏移避免重叠）+ 底部浅绿 `OpRank-Static · 0 s online localization` 总结卡片。

---

## 四、四位独立 Codex ACL 盲审团结果与修订响应

| 审稿人视角 | 任务 ID | 综合评分 | 核心肯定 | 关键批评与我方采纳修订 |
|---|---|---|---|---|
| **Reviewer A**（知识编辑领域专家） | `p27-revA-ke` | **3.5 / 5（Weak Accept）**<br>Sound 3.5 / Excite 3.5 / Repro 3.0 | 问题定义清晰、控制变量严谨、无标签预编辑思路有启发 | 指出附录 `LGA` 1-IQR 规则描述与执行代码顺序不符 → **已完全按 `lga_loc.py:78–86` 重写并补充三模型层内过滤敏感性**（GPT-J `L2`、Llama `L1`、Qwen3 `L6: .584/.599`） |
| **Reviewer B**（通用 NLP 审稿人） | `p27-revB-nlp` | **4.0 / 5（Accept）**<br>Sound 4.0 / Excite 4.0 / Clarity 4.0 | 叙事清晰易读、图表信息密度得当、静态与动态权衡清楚 | ① 首页 `L0`/`L21` 钩子应在 §5.1 闭合 → **已补充 `OpRank-Static` 独立选出 `L1`/`L24`**；② `ZsRE` 因子分解措辞过强 → **改为精确报告 `.865` vs. `.895` 及无 `Loc` 的 `.649` vs. `.704`**；③ 结论精修 `depth-escape safeguard` 与前缀保留界定 → **已全部落实** |
| **Reviewer C**（实验设计与统计专家） | `p27-revC-stats` | **3.0 / 5（Borderline）**<br>Sound 3.0 / **Excite 4.0** / Repro 3.0 | 核心洞见令人兴奋、主结果可信、若修复以下问题支持录用 | ① `appendix.tex:139` 错将 `Native` 归入 4 项全显著列表 → **已严格拆分并公开全部 56 组 8-comparator Holm $p_{\text{H}}$**；② `LGA` 协议与敏感性 → **已修复并在 `run_polish_analyses.py` 重算 10k 抽样（26.3%, `.411/.345`）**；③ `ROS` 开发筛选透明披露 → **已补充完整对比说明**；④ Fig 4b 统计口径实为中位数的算术均值 → **已修正坐标轴与图注**；⑤ 收窄 §5.2 结论至所测三架构的观察关联、修正 §5.3 标题与摘要措辞 → **已全部落实** |
| **Reviewer D**（视觉与 ACL 排版专家） | `p27-revD-visual` | **4.0 / 5**<br>Visual 4.0 / Layout 4.0 / Pres 4.0 | **11/11 项 ACL 2027 规范全通过**、四图清晰度极佳 | ① 9 项图表微调（Fig 1 `L0–L3` 位移、Fig 2 公式简化、Fig 3a 色板中性化、Fig 3b 形状冗余编码、Fig 4b 轴标签与防重叠偏移）→ **全部完成重绘**；② 两处行内无编号小表转为全栏编号表（Table 2 & Table 4）且统一紫色行底色 `F5F1FA` → **已完成**；③ 附录表注精简与符号对齐 → **已完成** |

---

## 五、最终独立 Codex 事实、统计与规范一致性审计结果

- **审计任务**：`p27-final-audit`（全新只读 `gpt-6.3-astra · high` 会话）
- **总体裁决**：**`PASS WITH MINOR FIXES`（0 项 Critical 问题）**
- **独立量化核验通过项**：
  - 冻结代码 `oprank_frozen.py` SHA-256 `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5` 完全一致。
  - **1,388 / 1,388 项表格数值**（正文 126 项 + 附录 1,262 项）、**13,440 次实证编辑**、**56 组配对 Holm 检验**、**16 组编辑器交互检验**、**7,650 组选择向量与并列审计**、**4 份 PDF 矢量图形流与坐标点**全部复现核验通过。
  - 官方 `acl.sty`（SHA-256 `19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de`）一字未改，`[review]` 匿名模式生效，零作者泄露，43 种字体全部嵌入。
- **审计检出并已立即修复的全部 4 项 Moderate + 6 项 Minor 细节**：
  1. 补齐附录 D 中 `WikiCF`、`WikiRec`、`ZsRE` 三个单数据集的全部 8-comparator Holm $p_{\text{H}}$（使全部 56/56 检验完整披露）。
  2. 在 §5.4 明确区分条件均值（$H{>}0$ 子集 `.865` vs. `.895`）与无条件三指标均值（全 1,200 样本无 `Loc` `.649` vs. `.704`）。
  3. 在 §6 Related Work 中精准拆分两篇 CAKE 论文：将 `Liu and Zhang (2026)` 归为 *causal layer weighting*，将 `Yao et al. (2025)` 归为 *circuit-aware fine-tuning*。
  4. 在 §5.4 与附录 E 明确权威计时来源（`fixed_efficiency_*.json`）并区分 `5.8–24.8 min` 累计纯编辑算力与 `16.5–126.2 min` 含评测总算力（及并行挂钟时间）。
  5. 细化 6 项措辞与复现说明：引言将 `"fail completely"` 改为 `"yield zero harmonic score across all requests"`；明确 CF-150 的 `99.7%` 为主体字符串缺失率（词法代理）；`ZsRE` 改为 `"up to k normalized words"`；附录 A 写明浮点并列取最低物理层、静态跳过非有限值与兜底 `L0`；附录 B 注明 `LGA` 四个数据集各自选中层；附录 C 注明 `seed 202705` 双脚本微差及严格错排置换为探索性诊断；同步更新 `docs/REPRODUCE_OPRANK.md`。
- **终版编译确认**：正文精确止于 **第 8 页第 561 行**（`Conclusion` 完整收束于第 8 页），`Limitations` 起于第 9 页第 562 行，全稿 18 页、摘要 194 词、**0 错误 / 0 警告 / 0 溢出 / 0 负 `\vspace`**。

---

## 六、仍客观存在的科学局限与投稿风险（诚实评估）

以下局限均已在论文 `Limitations`、§5 与附录中如实透明披露，投稿前建议作者心中有数：

1. **收益集中于 Llama-3.1 / 单层 AlphaEdit**：虽然 16 组聚合交互检验全部显著，但相对 `WilKE`/`CT` 的大部分净增益来自 Llama-3.1/AlphaEdit（剔除 Llama-3.1 后，`CF-Conf`/`ZsRE-Conf` 上相对 `WilKE` 差值为 `+.007`/`+.004` 且置信区间跨零）。审稿人可能要求在更多架构（如 Mistral、Gemma）上验证或进一步剥离零空间投影与优化器配置（干预位点、范数裁剪）的各自贡献。
2. **精确对偶方向的增量贡献仍未定论**：在 `AlphaEdit` 激活强度匹配消融（`Matched key` / `Matched swap`）中，精确 $d_\ell$ 方向相对匹配后的普通键/交换对偶的差值较小且不显著（$|\Delta H|<.019$，尽管改变了超过一半的普通键选层），说明当前增益主要来自编辑器条件化的响应尺度缩放与 Transfer/Spillover 排序的联合作用，精确方向本身的独立贡献仍待未来工作检验。
3. **同主体知识保持边界（`WikiCF` / `ZsRE`）**：在局部保持测试探针与编辑主体相同的基准上，无标签无关背景池 $\mathcal{Q}^-$ 未能直接建模同主体兄弟事实干扰，导致 `OpRank` 与 `OpRank-Static` 仍显著落后于中深层校准的 `Strong-Fixed`（`.322`/`.328` vs. `.463`），且在 `ZsRE-Conf` 上未显著超过 `Random`（`.326`）。
4. **方法范围限定与开发阶段方案选择**：当前仅覆盖单请求、单层秩一编辑器（`ROME`、`r-ROME`、单层 `AlphaEdit`），尚未推广至多层批量编辑（如 `MEMIT`、序列 `AlphaEdit`）或梯度类编辑器（如 LoRA）；同时，`OpRank` 系基于 Primary 基准结果在早期参数化方案 `ROS` 与之之间选定后冻结进入 Confirmation 验证（且 Confirmation 复用了同族原始提示池与校准集）。
5. **常驻内存开销与 `ZsRE` 代理指标限制**：亚秒级动态选层（`0.11–0.34 s/req`）依赖全层因子常驻显存（`30–49 GiB`，不含预加载），低显存流式模式耗时 `8–20 s/req`（此时离线 `OpRank-Static` 更具实用性）；`ZsRE` 基础模型极少输出逐字别名（`6.2–11.1%`），其 `Loc` 反映的是输出前缀保持代理而非严格事实正确性。
6. **ARR 形式合规提醒**：正式打包匿名源码提交时，请排除 `paper_ACL/main.log` 与 `paper_ACL/main.aux`（避免 TeX 日志暴露本地路径），并在物理 A4 打印件上抽查 Figure 2 与附录 7 pt 表格的可读性；另外 ARR 独立表单、Checklist 与 ACL 2027 审稿人提名义务需在提交系统内完成。
