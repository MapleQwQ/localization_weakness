# OpRank 论文 Phase 32 逐段英文精修、去审计化与图表可读性升级日志（ACL 2027）

> **实时维护日志**（Phase 32）：本轮保持冻结方法 `oprank_frozen.py`（SHA-256 `6a9e9e04...`）与官方样式 `acl.sty`（SHA-256 `19dfeddc...`）100% 不变，不启动新 GPU 实验，聚焦将稿件从“严谨但偏实验审计报告风格”提升为**语言简明自然、故事流畅、图表一目了然的成熟 ACL 主会论文**。

---

## 一、前期准备与风格基准（Step 1）

1. **ACL 2025/2026 已发表知识编辑论文风格采样**（`AdaEdit`, `DECODE`, `FiDAL`）：
   - 抽样统计显示，成熟 ACL 主会论文各部分句长中位数约为 **Abstract 24 词、Introduction 21 词、Method 22 词、Results 20 词**（四分位区间 17–27 词），Results 段落中超过 30 词的句子极少（仅 1/17）。
   - 相较之下，修改前我方 `Evaluation` 章节 29 个正文句中有 **15 句超过 30 词**，呈现出明显的实验审计报告特征。
2. **底层缓存二次核验**：
   - 独立复算实证扫描中的 **Best Fixed**（同一样本事后最优单层上限）：
     - `GPT-J-6B`: ROME `L2 .715` vs. Fixed `L5 .714`（`+.0011`）；AlphaEdit `L6 .680` vs. `L5 .664`（`+.0159`）
     - `Llama-3.1-8B-Instruct`: ROME `L0 .701` vs. `L5 .588`（**`+.1120`**）；AlphaEdit `L15 .603` vs. `L6 .501`（**`+.1016`**）
     - `Qwen3-8B`: ROME `L7 .601` vs. `L5 .584`（`+.0168`）；AlphaEdit `L6 .599` vs. `L6 .599`（`+.0000`）
   - 核验 **Figure 3 真实缓存票数**：图中 `L1: 13, L2: 2, L5: 2, L24: 2, L21: 1` 投票分布及动态得分 `L4: 1.94, L0: 1.87, L3: 1.81` 均为 `Llama-3.1 / ROME` 在 `CounterFact` 原库及 `cf_sealed_4628`（*Ferrari 333 SP → Honda*）上的真实记录值，已在图注中准确说明。

---

## 二、核心章节修改前后对比（第一轮重写，Step 2）

### 1. Abstract
- **修改前（问题）**：首句 `Locate-and-edit knowledge editing` 语义重复；两个研究问题挤在同一句；94.7% 与跨编辑器反转未拆句；`pre-target input vector` 对初次读者门槛高；结尾堆砌三个限定词结束在局限上。
- **修改后（提升）**：
  - 开篇直截了当：*"The effectiveness of knowledge editing often depends on which layer is updated."*
  - 先提出 RQ1（是否来自逐请求匹配），给出 9,600 次编辑的清晰发现（预设具竞争力、打乱层分配保留 94.7%、许多请求可共享同一有效层但取决于编辑器）；
  - 用直白方式介绍 `OpRank` 与 `OpRank-Static`，保留十库确认集核心提升（`+.023` CounterFact、`+.046` ZsRE，集中在 Llama-3.1）与动态选层关键边界（仅 ZsRE 提升 `+.034`，依赖前缀保留且均未可靠胜过 Random），并以方法核心启示自然收束：*"These findings highlight the value of discovering a reusable editing layer directly from the editor's update rule."*

### 2. Introduction（核心逻辑补齐：Fixed 很强 → 为何仍需 OpRank-Static）
- **修改前（问题）**：三类已有方法挤在 47 词长句；破折号强行衔接 Hase et al. 与编辑器更新规则；缺少“既然预设已很强，为何还需要离线自动发现可复用层”的关键过渡；末尾 `Overall, our empirical diagnosis...` 一次性塞入章节索引、方法名、结果与双边界。
- **修改后（提升）**：
  - 三类已有方法拆为三个短句；先单独抛出 RQ1，再由 9,600 次全层扫描发现自然过渡到新段落：*"These findings suggest that a single layer can serve many requests, leaving the problem of choosing which layer to reuse. A preset borrowed from another model or editor can perform poorly even on the same model."*，以 Llama-3.1 ROME（早层）vs. AlphaEdit（中层）的反转自然引出 RQ2；
  - 用无复合名词堆叠的通俗英语解释秩一更新结构；
  - 结尾改写为三句自然凝练的发现总结，去除目录式套话与生硬术语（删除 `empirical diagnosis`、`pre-target framework`、`bank-sensitive ZsRE regime`）。

### 3. Problem Formulation & Empirical Study（Table 1 新增 Best Fixed，显著去审计化）
- **修改前（问题）**：Finding 1 首句塞入 `5/6`、`24`、`none`、`eight`；Finding 2 先抛公式再解释打乱操作，并在正文堆叠 `.5244/.5205/.4511`、`1/18 global`、`0/18 within-relation`；Finding 3 一句塞入 4 个均值 + $\rho$ + 交互项 + $p$ 值；过渡段将 300 条 Fixed 失败与 8,643 条低 KL 局部损伤挤在 47 词长句中。
- **修改后（提升）**：
  - **Table 1 升级**：新增事后参照列 **`Best`**（Best Fixed，位于竖线右侧与 `Oracle` 并列，视觉上清晰隔离可部署方法与事后上限），一眼呈现 Llama-3.1 上 `+0.112 / +0.102` 的巨大可复用层提升空间（GPT-J/Qwen3 仅 `0.000–0.017`）；
  - Finding 2 先用自然语言讲清“为何随机重排层分配”，再给 Eq. (5) 与 `94.7%` + `8/18` 负向抵消 + `18/18` Best Fixed 胜出，次级置换检验细节移入 Appendix D；
  - Finding 3 先讲清 Llama-3.1 反转与跨编辑器迁移实验动机，交互数值交给 Figure 1 caption 与 Appendix Table 5；
  - 过渡段将“87/96 零分固定层编辑泛化归零”与“24.0% 低全局漂移成功编辑局部受损”拆为清晰短句，自然引出双探针动机。

### 4. Method（标题改为 `Method: OpRank`，消除矩阵秩歧义）
- **修改前（问题）**：标题 `Operator-Aware Rank Selection` 易被误解为选矩阵秩；§4.1 过早混入数值阈值 `|denom| >= 10^{-8}` 与同层范数比细节；三层排名示例仅复述集合 `{0, 0.5, 1}`；`OpRank-Static` 段落多信息挤在一句。
- **修改后（提升）**：
  - 标题简洁定为 **`Method: OpRank`**；
  - §4.1 按直觉顺序展开（更新公式 → 输出变化 → $\mathbf{v}_\ell$ 与 $g_\ell$ 各自角色 → $\mathbf{d}_\ell$ 提前可得 → ROME vs. AlphaEdit 构造差异 → 跨层近似），将数值守卫移入 Appendix A；
  - 拆分 Transfer 保留符号与 Spillover 取绝对值的理由为两句短句；改写三层排名示例为具体决策算例（Transfer 第 1 + 低 Spillover 第 2 → $1.0 + 0.5 = 1.5$）；
  - 统一使用 `most votes` / `plurality voting`（杜绝 `majority voting` 误称），清晰分步说明 20 条提示轮流留一投票。

### 5. Evaluation（全稿去审计化力度最大的核心章节）
- **修改前（问题）**：29 句中 15 句超 30 词；§5.1 单句混杂开发选型、冻结确认、十库设计与 ZsRE 定义；§5.2 堆砌 `10/10`、`40/40`、`+.066/+.167`、`+.017/-.012`、`+.001/-.014`；§5.3 篇幅过重且出现 `Three qualifications apply` 与日志式分配计数；§5.4 三组控制实验挤在一段；§5.5 重复图 5 大量耗时数字。
- **修改后（提升）**：
  - **Table 2** 采用更直观的分组标题（`Primary Datasets` / `Confirmation Sets`）；
  - **Table 3** 直接纳入 `Random` 与 `Fixed` 参照列（`Split | Rnd | Fix | Stat. | Dyn. | ΔH [95% CI]`），使读者一眼看清绝对水平及 Abstract 所引十库均值；
  - **Table 4** 采用读者友好的三组标题（`Effect of editor-specific vectors`、`Effect of Transfer and Spillover`、`Effect of response scaling`），将加和恒等式细节移至 Appendix Table 14；
  - **§5.2** 重组为三个自然段（总体确认集提升 → CF-Conf 原库局部保持 `.883→.946` → 十库稳定性、Llama-3.1 收益集中原因与 WikiRec 假设），将全部次级统计/剔除细节完整归档于 Appendix D（确保零信息损失）；
  - **§5.3** 精炼聚焦 Static vs. Dynamic 对比，移除 `Three qualifications apply`，清晰交代提示集敏感性、前缀保留依赖、相对 Random 表现及逐请求匹配未决边界；
  - **§5.4** 拆分为**三个独立自然段**，分别回答“编辑器是否重要？”、“Transfer 与 Spillover 是否都有用？”、“输入向量提供何种信息？”；
  - **§5.5** 聚焦核心部署权衡，把明细留给 Figure 5 与 Appendix Table 19。

### 6. Related Work, Conclusion & Limitations
- **Related Work**：拆分长串方法清单，突出与 Hase et al.、FiDAL、WilKE、LGA、Yan et al. 的关系。
- **Conclusion**：去除内部术语与括号实验细节，回归“问题 → 核心实证发现 → OpRank-Static 贡献 → 边界与未来启示”的成熟学术收尾。
- **Limitations**：按三大清晰主题组织，去除重复 p 值，完整保留全部科学边界。

---

## 三、图表视觉简化与表格可读性升级（Step 3）

全部 7 张矢量图均通过独立几何与排版核验（精确尺寸不变、0 光栅图、0 文字重叠、0 裁切、0 禁用词、最小字号 `>= 7.5 pt`；`scripts/make_acl_oprank_figures.py` SHA-256：`0a55ff7d86bffe30a03b91ce6a61294fa6cdc96466ef9b5d4cee2fd3b12fe93e`）：

- **Figure 1（`fig1_empirical_curves.pdf`）**：删除 Llama-3.1 面板内繁琐的算术推导公式 `Early − Mid +.100 − (−.144) = +.244`，改为清晰醒目的区域标注 `ROME favors early layers` 与 `AlphaEdit favors middle layers`（720 dpi 检查确认零曲线/误差带遮挡）。
- **Figure 2（`fig2_swap_decomposition.pdf`）**：移除右图多余的绿色统计框，突出 `94.7% Layer preference` 与 `5.3% Request matching` 的视觉焦点，在图注清晰说明聚合均值与跨设置异质性。
- **Figure 3（`fig3_oprank_framework.pdf`）**：大幅去除装饰性雪花/火焰与微缩网络节点堆叠，改用干净的 5 步编号流程（`1 Editor-specific response` → `2 Transfer and Spillover` → `3 Layer ranking` → `4 OpRank-Static Offline` → `5 Rank-one update`），突出 `OpRank-Static` 为主路径并保留真实缓存数据（`L1: 13` 票、`L4: 1.94`）。
- **Figure 4（`fig4_static_vs_dynamic.pdf`）**：全图统一采用 `prompt set` 术语（`10 prompt sets, same subjects`、`Original set`、`ΔH > 0`），图注改为完整自然英文句子。
- **Tables 1–4 同步升级**：
  - **Table 1**：新增事后参照列 **`Best`**（Best Fixed），并加双层分组头 **`Before Editing | Hindsight`**，彻底避免将事后参考误读为可部署基线。
  - **Table 2**：简化 `Selection Inputs`、去除冗余的 `Summary` 顶栏、图注首句明示使用原始 20 条提示集。
  - **Table 3**：直接纳入 **`Rnd`** 与 **`Fix`** 参照列，轻底纹区分十库确认行，清晰区分未校正 bootstrap CI 与 Holm 校正星号。
  - **Table 4**：全面改用自解释控制名称（`Use ROME vector`、`Use AlphaEdit vector`、`Swap editor vectors`、`Remove Transfer`、`Remove Spillover`、`Rescale prompt key`、`Rescale swapped vector`），并突出正值符号含义。

---

## 四、独立英文与叙事评审及二次精修（Steps 5–6）

独立 Codex（`gpt-6.3-astra · high`，只读零历史）`p32-english-review` 给出 **Presentation / Readability 4.0/5**（较 Phase 31 基线 3.0/5 显著跃升），评价正文整体已接近成熟 ACL 作者水准，同时给出 8 项收口建议以冲刺 4.5–5/5，均已落地：

| 精修项 | 修改前 | 修改后（关键改善） |
|---|---|---|
| **Abstract（177 词）** | 先介绍 `OpRank` 通用规则再引出 `OpRank-Static`，且结尾留有套话句 | 以问题开篇，**直接将 `OpRank-Static` 作为主方法推出**，明示 3 个动态基线与 `0--1` 调和分，删去套话收束 |
| **Introduction 关键动机补齐** | 仅说预设借自其他模型/编辑器可能表现差，未在引言量化代价 | 直接补入：**On Llama-3.1, choosing the best single layer in hindsight improves editing quality by more than 0.10 over the preset for both editors.** |
| **Empirical → Method 过渡** | `From findings to method design` 略带写作元叙事口吻 | 改为直观问题标题 **`What should a layer selector measure?`**，直连 87/96 复述归零与 24.0% 低漂移局部受损两大失败模式 |
| **§5.2 信息层级** | 先写原库表 2 再写十库结果，与摘要顺序不一致 | **十库确认集结果前置**（`+0.023` / `+0.046`），随后给出原库表 2、CF-Conf 局部保持（`0.883 → 0.946`）与 Llama-3.1（`+0.066/+0.167`）解释 |
| **§5.3 零分分解语义修复** | `raises nonzero scores from 0.330 to 0.368` 易被误读为分数均值 | 精准改为：**the fraction with $H>0$ rises from $33.0\%$ to $36.8\%$, while mean $H$ among those edits changes little ($0.866$ vs. $0.867$)** |
| **§5.4 机制消融可读性** | 重复 `First, does... Second, are...` 问句结构 | 改为简洁描述性段首（`Editor-specific vectors`、`Transfer and Spillover`、`Response scale versus direction`）与自解释 Table 4 |
| **Conclusion** | 偏总结复述，且仍含抽象套话 | 围绕**实用起点建议**收束：先按模型与编辑器离线选出可复用层，再评估具体任务是否值得付出逐请求定位成本 |
| **口语/硬拗词清零** | 多处残留 `beats`、`deployable`、`where it edits best`、`second in low Spillover` | 统一替换为 `outperforms` / `scores higher than`、`methods that select layers before editing`、`second-lowest Spillover` 等地道学术英语 |

---

## 五、另一名独立审稿人九项科学准确性审计与修复（Step 7）

全新独立 Codex（`gpt-6.3-astra · high`，`p32-scientific-audit`）逐项核查 9 项科学准确性要求及全部底层缓存（9,600 次实证编辑 + 91,284 条主编辑器端点 + 19 张表共 **1,703 项数值**）：

- **1,703 项表格数值**：**0 误差**（Table 1 新增 Best Fixed 列、Table 3 参照列、Table 4 及附录 Tables 5–19 全部 100% 复现）。
- **7 张矢量图**：逐字节可复现，494 个图内词零重叠/零裁切，Figure 3 票数与分数与 `oprank_static_llama3.1.json` / `oprank_cf_sealed_llama3.1.jsonl` 完全一致。
- **9 项科学核查**：8/9 项直接 PASS，仅检出 **1 项措辞阻断 + 3 项精度微调**，已全部修复并新鲜重编：
  1. **Blocking（`evaluation.tex` §5.4）**：将 `"while keeping the actual edit unchanged"` 修正为 **`"while keeping the editor used for the update fixed"`**（因为替换评分向量会改变所选层从而改变实际权重更新，保持不变的是执行编辑的编辑器本身）。
  2. **Minor 1（`method.tex` §4.1）**：将 `"MLP input"` 精确为 **`"input to the MLP output projection"`**（与 $d_{\mathrm{ff}}$ 维度及 `down_proj`/`fc_out` 捕获位置完全一致）。
  3. **Minor 2（`appendix.tex` Table 8）**：明确标出 `10k boot./9,999 ord. (+1; 42)` 与源码 `statistics.py` 精确一致。
  4. **Minor 3（`evaluation.tex` Table 3 caption）**：明示原始提示集调整 $p_{\text{H}}$ 对应 7 列 Holm 家族（`original-set 7-column Holm p_H`）。

---

## 六、最终编译与交付核验（Step 8）

- **最终 PDF**：`paper_ACL/main.pdf`（SHA-256 `b93ad8d3705aef965570f19713765b1beeff0de8ec1db4e1fe49c1e7b277d5dc`）
- **日志与篇幅**：`CLEAN_LOG` / `CLEAN_BIB`（0 Warning、0 Overfull、0 Error）；正文严格止于**第 8 页末尾（第 518 行）**，`Limitations` 从**第 9 页首行（第 519 行）**开始，总计 21 页；摘要 **177 渲染词**；零负 `\vspace`、零字体/边距压缩。
- **冻结文件校验**：
  - `src/locweak/phase21_oprank/oprank_frozen.py`: `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`（未改）
  - `paper_ACL/acl.sty`: `19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de`（未改）
  - `scripts/make_acl_oprank_figures.py`: `0a55ff7d86bffe30a03b91ce6a61294fa6cdc96466ef9b5d4cee2fd3b12fe93e`（已同步至 `docs/REPRODUCE_OPRANK.md`）

