# Phase 38：论文科研叙事重构、英文深度润色与关键实证补强（中文日志）

> 范围：只改写论文、图表与基于已有缓存的分析；OpRank / OpRank-Static 方法、超参数、模型、编辑器、100 条 Empirical 与正式 Evaluation 数据划分全部冻结；无新的 GPU 实验。
> 新增代码：`src/locweak/phase38_paper_refinement/analyze_cached.py`；新增绘图脚本：`scripts/make_phase38_figures.py`（Phase 36/37 脚本保持不变）。
> 结果文件：`results/phase38_paper_refinement/phase38_cached_analyses.json` 与 `.md`。

---

## 一、本轮确定的论文核心科研主线

1. **背景**：locate-and-edit 只改一层，层选择同时影响成功率、泛化与知识保持。
2. **核心问题**：动态定位的收益来自哪里？——（a）偏好对很多请求都好的层（layer preference），还是（b）把请求匹配到合适的层（request matching）。
3. **Empirical（三个递进 Finding）**
   - Finding 1：预设层已能与四种定位方法竞争；Static Oracle (.620) 与 Dynamic Oracle (.784) 存在差距，但两个 Oracle 都在被评估请求上选出，存在乐观偏差（跨半迁移的层只有 .573）。
   - Finding 2：打乱已选层后平均分只从 .475 降到 .472，保留 92.7% 的相对 Random 增益；匹配效应随编辑器变化（ROME −.013，AlphaEdit +.018），并在两个不重叠的 50 条子集中方向一致。
   - Finding 3：有效共享层依赖编辑器（Llama-3.1 跨编辑器迁移 AlphaEdit .558→.219）。
4. **方法动机**：能否不用标注编辑、不做试编辑，直接为特定模型+编辑器找到可复用层？
5. **方法**：秩一更新的输入侧响应 g = dᵀk 可在拟合目标前计算；ROME 原提示响应恒为 1 无法区分层 → 引出 Transfer（同主体新语境）与 Spillover（其他主体）→ 20 条无标签提示投票得到 OpRank-Static。
6. **Evaluation**：依次回答 (1) 无标签提示能否找到可复用层；(2) 同一评分规则下逐请求选择是否有额外收益；(3) 编辑器向量、Transfer、Spillover 的作用；(4) 计算成本。
7. **Conclusion**：回应科学问题，指出两个 Oracle 的差距仍给逐请求选择留下研究空间。

---

## 二、新增缓存分析 1：Finding 2 的跨样本稳定性（探索性）

**协议**：Initial-50（Phase 36 原 50 条）与 New-50（Phase 37 新增 50 条）各自独立按请求 ID 重采样（10,000 次，seed 38），ID 在模型/编辑器/定位器间共享；每次重采样内重新计算层频率与置换期望。D = 偏好收益 − 匹配收益，仅为描述性量，不替代原指标。

| 设置 | Initial-50 偏好 / 匹配 / D [95% CI] | New-50 偏好 / 匹配 / D [95% CI] | D(New) − D(Init) [95% CI] | Combined-100 D |
|---|---|---|---|---|
| 全部 18 个设置 | +.0446 / +.0121 / **+.0325** [−.0012, +.0688] | +.0256 / −.0067 / **+.0323** [+.0052, +.0599] | −.0003 [−.0456, +.0436] | +.0323 [+.0107, +.0549] |
| ROME（9） | +.0831 / −.0108 / +.0939 [+.054, +.135] | +.0556 / −.0162 / +.0718 [+.042, +.100] | −.022 [−.072, +.026] | +.0814 |
| AlphaEdit（9） | +.0061 / +.0349 / −.0288 [−.069, +.013] | −.0043 / +.0028 / −.0072 [−.044, +.031] | +.022 [−.035, +.077] | −.0169 |
| CT+WilKE（12） | +.0984 / +.0084 / +.0900 | +.0832 / −.0059 / +.0891 | −.001 [−.049, +.046] | +.0896 |
| CT+WilKE · ROME | +.1186 / −.0083 / +.1269 | +.1027 / −.0076 / +.1102 | −.017 | +.1170 |
| CT+WilKE · AlphaEdit | +.0781 / +.0251 / +.0530 | +.0637 / −.0043 / +.0680 | +.015 | +.0622 |
| FiDAL · ROME | +.0121 / −.0158 / +.0279 | −.0386 / −.0335 / −.0051 | −.033 | +.0103 |
| FiDAL · AlphaEdit | −.1380 / +.0546 / −.1926 | −.1405 / +.0172 / −.1576 | +.035 | −.1749 |

**回答四个问题**
1. **层偏好相对匹配的优势是否在两个不重叠子集中一致？** 总体上是：D 分别为 +.0325 与 +.0323（舍入后约 .032），但两半之差的 CI 很宽（−.046 ~ +.044），只能说“方向与大小一致”，不能宣称等价。ROME、以及 CT+WilKE 在两个编辑器下两半均为正。**合并 AlphaEdit 不成立**（D 为负），原因是 FiDAL 的强负偏好。论文附录 D.1 如实写出。
2. **ROME 与 AlphaEdit 的匹配差异是否在新 50 条上复现？** 方向复现但变弱：AlphaEdit − ROME 匹配差 Initial +.046 [+.024, +.066]，New +.019 [−.003, +.041]（P(>0)=0.95），Combined +.031 [+.015, +.046]；两半差 −.027 [−.056, +.004]。
3. **原 50 条中显著的 Llama/AlphaEdit/FiDAL 匹配效应？** 不复现：Initial +.076（p_H=.0018），New −.006 [−.045, +.035]，Combined +.035（p_H=.194）。
4. **总体匹配接近零有多少来自正负抵消？** Combined 中 10 正 8 负，平均绝对匹配 .0196，带符号平均 .0028，**86% 的绝对匹配在平均中相互抵消**（Initial 60%，New 65%）。

**结论**：Finding 2 的“平均意义”结论稳定；编辑器差异方向稳定但幅度在新样本中减半；单个设置的显著匹配不可复现。正文 Finding 2 增加一段两句话说明，详细表格放附录 D.1（Table 10 后新增 `tab:app_f2_halves`）。

---

## 三、新增缓存分析 2：跨样本固定层迁移

**协议**：对每个模型×编辑器，在一半请求上选平均 H 最高的层，用于另一半，再交换方向；所有方法在同一 100 条请求上评分；bootstrap 每次重新选层（含选择不确定性）。

| 模型 / 编辑器 | Initial 最优层 | New 最优层 | Fixed | 跨半迁移层 | OpRank-Static | CT | WilKE | FiDAL | LGA | 半内 Static Oracle |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek / ROME | 2 | 4 | .631 | .642 | .686 | .616 | .660 | .530 | .453 | .714 |
| DeepSeek / AlphaEdit | 5 | 7 | .599 | .628 | .638 | .597 | .575 | .271 | .116 | .655 |
| Llama-3.1 / ROME | 0 | 18 | .573 | .573 | .641 | .627 | .571 | .320 | .648 | .666 |
| Llama-3.1 / AlphaEdit | 15 | 16 | .511 | .506 | .474 | .316 | .263 | .084 | .324 | .592 |
| Qwen3 / ROME | 7 | 5 | .575 | .571 | .574 | .541 | .514 | .492 | .049 | .583 |
| Qwen3 / AlphaEdit | 6 | 9 | .592 | .520 | .579 | .509 | .564 | .504 | .000 | .596 |
| **平均** | | | **.580** | **.573** | **.599** | .534 | .525 | .367 | .265 | .634 |

- 两半选出的最优层**在 6 对中全都不同**，bootstrap 中两半选出同一层的概率仅 4–23%（Llama/ROME 甚至是 L0 vs L18）。
- 层曲线在峰值附近平坦，但迁移仍有损失：跨半层 .573 vs 半内 Oracle .634（差 −.061 [−.111, −.035]）。
- 跨半层 vs Fixed：−.007 [−.039, +.030]（不显著）；vs CT +.039、vs WilKE +.049（显著）。
- 无标签 OpRank-Static vs 跨半层：+.026 [−.008, +.055]（不显著）；vs Fixed：+.019 [−.004, +.041]（不显著）。去掉 Llama：Fixed .599 / 跨半 .590 / OpRank-Static .620。
- 数据与成本：跨半校准需要 50 条请求×全部层（每个模型×编辑器 1,500–1,800 次编辑并评估），OpRank-Static 不需要任何编辑结果。

**放置位置**：作为辅助诊断，详细表格放附录 D.2（`tab:app_transfer`）；正文 Finding 1 用一句话说明 Oracle 的乐观偏差，§5.2 用一段话比较“无标签 vs 有标签校准”，并明确差异不显著。没有恢复 Strong-Fixed 体系。

**对主线的影响（独立判断，未额外调用 Codex）**：两项结果都不改变核心结论；它们把 Finding 1 的表述从“存在更好的固定层”修正为“Static Oracle 偏乐观、从少量标注请求中选层噪声很大”，反而强化了“需要一种有原理、不依赖标注的可复用层选择方法”的动机。

---

## 四、各章节原有问题与修改

| 章节 | 原有问题 | 修改 |
|---|---|---|
| Abstract | 句子过长，堆叠 signed gain、multiple-testing correction；以局限收尾 | 按“为何层选择→核心问题→发现→方法→结果与边界→启示”重写，删除检验协议，以贡献收尾，保留 ZsRE 不超过 Random 的边界 |
| Introduction | 第二段像相关工作清单；第三段含 Holm 细节；结尾只总结结果 | 改为“两种策略→背后的假设→研究缺口（偏好也能解释收益）→研究问题”；删除 Holm；用 Llama 跨编辑器迁移说明为何要考虑编辑器；新增三点贡献 |
| Problem Formulation | 未明确单请求单层设定；Oracle 用语重复 | 明确 single-request, single-layer；一句话说明两个 Oracle 基于观测结果 |
| Empirical Setup | 较拥挤 | 按“模型/编辑器→100 条请求→逐层编辑并恢复→指标→对比方法”组织，说明 19,600 次编辑让任意层选择可直接评估 |
| Finding 1 | 结尾混淆“更好固定层”与“逐请求潜力” | 分开陈述 Static/Dynamic Oracle，补充 Oracle 乐观偏差（.573），自然引出 Finding 2 |
| Finding 2 | 一段内含 92.7%、多个 CI、0/18、upper-tail LSO、122.9%、7.3%、shared-ID 等，接近审计报告 | 拆成“为何置换→置换保留什么→主要结果→编辑器差异→两半稳定性”五小段；标题改为 *Layer preference explains most of the average gain*；检验细节移入附录 |
| Finding 3 | 结论顺序不清 | 以“不同编辑器能否共享层”提问，以 Llama 迁移为核心证据，DeepSeek/Qwen 放补充 |
| 过渡段 | 较突兀 | 先说明“原提示成功不够”，再给出两种失败模式并对应 Transfer/Spillover，明确只是设计动机 |
| §4.1 | “所有输入沿同一方向变化”易误解 | 改为“沿同一轴，g 决定大小与正负”，并说明为何 d 可在拟合目标前算出 |
| §4.2 | Transfer/Spillover 像经验组合 | 先突出 ROME 原提示响应恒为 1 无法区分层，再分别解释两个探针；明确它们是选层的局部信号，而非 Gen/Loc 本身 |
| §4.3 | 像简单 plurality voting 技巧 | 先说明“许多请求可共享层”的依据，再介绍投票；强调复用的是层索引，每个请求仍计算自己的更新 |
| §5.1 | 开发日志式叙述 | 三段：数据划分与用途→原始提示集与十组附加提示集（非独立测试集）→基线、指标与统计 |
| §5.2 | “40/40、34/40 Holm-significant” | 先回答问题，再给数字；新增“与有标签校准的比较”；第三段集中讨论 Llama 集中、WikiRec、ZsRE 低于 Random |
| §5.3 | “active jointly valid strata decomposes …” 难读，两个小标题像连续解释负面结果 | 直接引用 Section 3 的置换分析；CounterFact 与 ZsRE 各一段；Table 3（Static vs Dynamic）移入附录以保证篇幅 |
| §5.4 | 逐项汇报 | 每段回答一个问题；把 response scale 结论并入编辑器向量段；Spillover 稳定性并入 Transfer/Spillover 段 |
| Related Work | 方法名罗列 | 按“存储位置→存储≠可编辑→动态打分→静态选择”组织，并用一句话说明本文两点差异 |
| Conclusion | 重复摘要与统计 | 四句话：问题→发现→方法→实践启示与未来方向 |
| Limitations | 重复数字，部分偏防御 | 按方法范围、模型与数据、评估设计、计算四类集中说明；加入“跨半标注校准未超过预设层” |

---

## 五、代表性英文改写

| 原句 | 改写后 | 原因 |
|---|---|---|
| Pooled across editors, three dynamic selectors retain 92.7% of their signed gain over random selection when we shuffle their layer choices across requests, with no individual setting showing significant per-request matching after multiple-testing correction, though matching varies by editor. | When we shuffle the layers chosen by three dynamic methods across requests, they keep 92.7% of their average gain over random selection, and the best shared layer depends on the editor. | 摘要中删除检验协议，一句一个观点 |
| Existing work selects layers in three ways. | Two strategies for choosing this layer are common. … Per-request selection assumes that different requests benefit from different layers … However, a dynamic selector may also perform well simply because it often chooses layers that work well for many requests. | 从方法清单转为“假设与研究缺口” |
| Across all 18 settings, shuffling retains 92.7% of the signed pooled gain over random selection (+.0350 of +.0378; shared-request bootstrap 95% CI 70.0–142.0%), with mean request matching +.0028 … and 0/18 settings detected under upper-tail leave-self-out Holm tests. | Across the 18 settings, shuffling lowers the average score only from 0.475 to 0.472, so the shuffled choices keep 92.7% of the gain over Random. Existing selectors improve over random selection mainly by choosing good layers more often, not by matching individual requests to layers. | 先给可直观理解的变化，再解释意义 |
| OpRank-Static numerically beats Fixed in 40/40 comparisons … (34/40 Holm-significant within split …). | OpRank-Static finds layers that improve over the preset across prompt sets. Averaged over the ten additional sets, it raises the editing score by 0.028 on CF-Conf and 0.045 on ZsRE-Conf … | 先回答研究问题 |
| Swapping Dynamic OpRank's original-set picks on the active jointly valid strata decomposes … | The layer-swap analysis of Section 3 explains why. With the original prompts, matching requests to layers adds only 0.007 … while OpRank-Static gains 0.044 from its choice of a shared layer. | 去掉重复公式与内部术语 |
| Every input shifts the MLP output along the same direction v. | The update moves the output of every input along the same axis v, and the scalar response g decides how far and in which direction it moves. | 避免忽略负响应 |
| For ROME, the update rule ensures that dᵀk(x)=1 at every valid layer, so the response to the original prompt cannot distinguish candidate layers. | Why not rank layers by the response to the original prompt? For ROME, this response equals one at every valid layer by construction, so it carries no information for ranking layers. | 用问题引出 Transfer/Spillover 的必要性 |

---

## 六、移入附录的统计细节

- Finding 2：leave-self-out 检验、Holm 家族、各定位器组合保留比例、FiDAL 贡献、bootstrap 协议（附录 C、D、Table 9–10）。
- 新增：两半稳定性表（D.1，`tab:app_f2_halves`）、跨半迁移表（D.2，`tab:app_transfer`）。
- Static vs Dynamic 的 Table（`tab:static_vs_dynamic`）从正文移至附录 D 的控制实验段；正文以 Figure 4b 和文字给出主要数字。
- 正文不再出现 40/40、34/40、0/18 Holm-significant、shared-ID contrast、upper-tail LSO、active jointly valid strata 等表述。

## 七、图表修改

- **Figure 2**：右图标题改为 *Sources of Gain over Random*；行名改为 ROME / AlphaEdit / Average；底部改为 “Shuffled layers keep 92.7% of the average gain”，删除 “0/18 Holm-sig.”；caption 明确参照 Random、样本量。
- **Figure 3**：基于原始生成器重绘，仅改文字：`(a) Pre-Target Scoring` → `(a) Layer Scoring`，`Editor-specific response` → `Editor response`，`Reuse only layer index L1` → `Reuse layer 1 for future edits`；投票与动态得分仍读取真实记录。
- **Figure 1 / 4 / 5**：图形不变，caption 精简并明确单位、排除共享因子构建时间。
- **Table 1**：列组改为 Oracles（Static / Dynamic），caption 改为 “Both oracles use observed editing outcomes.”；OpRank-Static 的 .599 与排名信息移到 §5.2。
- **Table 2**：列名统一为 CF-150 / … / CF-Conf / ZsRE-Conf，分组为 Primary / Held-out Splits。
- **Table 3（消融）**：行名改为 Use ROME vector / Use AlphaEdit vector / Swap vectors 等；caption 写明 “Positive values favor the full method”。
- **Table 10**：修正 Leave-one-relation-out 行最后一列（原为 Retained 信息 “10/10 > 84%”，与表头 95% CI (Match) 不符），改为 “all include 0”（已核对 10 组 CI 均跨零）。

## 八、版面

- 正文严格 8 页：Conclusion 结束于第 8 页，Limitations 从第 9 页开始；零 Overfull / 零 LaTeX 警告；未改 `acl.sty`、字号、边距或负间距。
- 为控制篇幅：删除正文与表格重复的数字、合并短段落、精简图注、将 Static vs Dynamic 表移入附录。

## 九、仍然存在的真实科研局限

1. 三个 7–8B、架构相近的模型；模型集合在评估后确定。
2. OpRank-Static 的增益集中在 Llama-3.1；在 100 条扫描上它相对 Fixed 与跨半有标签校准的优势均不显著。
3. ZsRE 上两个 OpRank 变体都不可靠地优于 Random，十组提示集下 OpRank-Static 显著低于 Random；ZsRE 局部性为输出前缀保持而非事实保持；WikiRec 局部性问题多针对被编辑主体本身。
4. 十组附加提示集复用相同请求；十组上的动态匹配机制尚未用置换分析验证。
5. AlphaEdit 下的匹配效应在新样本中减弱，单个设置的显著匹配不可复现；两半稳定性分析是探索性的。
6. 响应尺度对照恢复了大部分性能，证据支持“按编辑器响应排序层”，而非完整的跨层可编辑性理论。

## 十、独立 ACL 审稿与处理

审稿由一个全新、无历史上下文的 Codex（gpt-6.3-astra · high）完成（本轮唯一一次 Codex 调用；主线讨论调用判断为不必要而跳过）。

**评分**：Soundness 3，Excitement 3.5，Overall 3（borderline，倾向 Findings）。

### 10.1 必须修改项及处理

| # | 审稿意见 | 处理 |
|---|---|---|
| 1 | Finding 2 被过度概括为普遍规律 | 已改。标题改为 “Layer preference dominates the pooled gain, but editors differ.”；正文与 Fig 2 caption 同时给出 ROME 122.9%、AlphaEdit 7.3%、总体 92.7%（bootstrap 95% CI 70–142%）；说明 AlphaEdit 的低保留率部分来自 FiDAL，CT+WilKE 为 98.7%/88.2%；摘要与贡献 (2) 加入 “benefit of matching differs by editor”。 |
| 2 | 模型选择过程未披露 | 已改。App. C 新增 `Model selection` 段：OpRank 在 Llama-3.1、Qwen3 和一个较早的 6B GELU 解码器上开发；DeepSeek 在两个选择器冻结后加入，并在评估后替换旧模型；不报告被替换模型的结果，结论以最终三模型集合为条件。§5.1 与 Limitations 交叉引用。 |
| 3 | ZsRE-Conf 段混用不同聚合口径 | 已改。明确区分单个设置（Llama/ROME .487→.234）与六设置宏平均（.319→.268），并说明该设置贡献 84% 的下降；补充主 ZsRE 划分上十组均值相近；去掉局部性后动态优势减半至 0.013，来源仍待解释。 |
| 4 | “编辑器专属向量必要”主张过强 | 已改。改为：交换向量在 4 个设置中 3 个降低分数，但把提示键或另一编辑器向量重缩放到相同响应尺度后大部分损失消失，因此编辑器依赖主要来自响应归一化；精确方向只在 OpRank-Static/ZsRE 上明显有用。Limitations 同步说明。 |
| 5 | 缺少更强的静态校准对照（在 held-out 上做有标签静态校准） | 未新增实验（本轮禁止新 GPU 实验）。正文用 100 条扫描上的跨半迁移结果（0.573 vs 0.599，差异不显著）作为现有证据，并在 Limitations 明确列为未检验项。 |
| 6 | 无依据的 82% 归因；swap 样本量不清 | 已删除 82% 句；写明 CF-Conf 中 185 个可做关系内置换的请求，领先 0.037 = 0.044 − 0.007。 |
| 7 | 先决条件不清（预计算因子、u_ℓ 定义） | 已改。Method 写明 “Given the editor's precomputed covariance or projection factors”；给出 ROME u_ℓ 为主体键乘以岭正则键协方差逆；Fig 5 caption 与 Limitations 说明计时不含一次性因子构建。 |

### 10.2 其他意见的处理

- 摘要首句限定为 single-layer；摘要如实说明十组提示集下 ZsRE 上 OpRank-Static 低于 Random。
- Finding 3 去掉 “must”：Qwen3 上两编辑器偏好相近，改为 “can matter substantially, especially on Llama-3.1 and DeepSeek”。
- 局部性措辞：删除 “most of the gain comes from locality” 类表述，子指标放附录表。
- 投票规则：Method 说明 plurality 投票在票差小时可能不稳定，并指向 §5；Limitations 写明未与 mean-rank 聚合比较、未直接验证 Transfer/Spillover 与 Gen/Loc 的对应关系。
- Caption：Fig 2 给出编辑器分解；Fig 3 写明只有最终编辑器看到目标答案；Fig 4 写明区间以这十组提示集为条件；Fig 5 写明 OpRank-Static 按模型–编辑器对、LGA 按模型（服务两个编辑器）；Table 1 定义 Random/Fixed。
- Random/WilKE 在 Empirical 与 Evaluation 之间的协议差异在 §5.1 明确说明。
- 附录日志式句子改写：BF16 批处理（15/805）与 GPU 独占性检查改为自然叙述，并说明其余计时可能含干扰。
- Conclusion 收窄：改为 “在 held-out 数据上平均优于所测预设层，主要来自 Llama-3.1；在 ZsRE 上不能稳定优于随机选择”，删除 “strong default” 表述。

### 10.3 审稿后版面调整

审稿后的补充使正文溢出约 18 行。通过以下方式压回 8 页（未改字号、边距或间距）：合并 §5.1 冻结说明句；删去与附录表重复的 CF-Conf 局部性数字；将有标签校准对比压缩为一句；合并 swap 解释句与 ZsRE-Conf 归因句；精简 Fig 5 caption、Method 投票段、Related Work 末句、Finding 1/2 中的辅助句和 Conclusion。最终：25 页，0 警告 / 0 Overfull，Conclusion 结束于第 8 页，Limitations 从第 9 页开始。

### 10.4 数字核验

审稿后新增或改动的数字均已对照 `results/phase37_empirical_expansion/phase37_emp100_summary.md`、`results/phase38_paper_refinement/phase38_cached_analyses.md` 与附录表核验：0.038/0.035、92.7%（CI 70.0–142.0%）、122.9%、7.3%、0.018/0.020、98.7%、88.2%、+0.033/+0.032、0.573/0.634/0.599、CI −0.008…+0.055、185/0.037/0.044/0.007、.487→.234、84%、.319→.268、0.013。正文无 GPT-J、Strong-Fixed、Best Fixed、9,800 等残留。
