# Round 1 Senior NLP Advisor Critique (phase47-round1-advisor)

## 总体摘要
Round 1 最值得保留的贡献是通过全层配对实验，区分编辑器依赖的层选择、跨请求复用和逐请求匹配的实际价值。建议将论文定位为一篇由实证发现驱动、提出可复用选层方法的研究，并把 OpRank-Static 在 CounterFact 上的有效性作为方法验证的核心。我已使用唯一允许的额外诊断预算，复用 19,600 个缓存编辑结果完成排除 L0–L3 的双向 LORO 分析，发现 AlphaEdit 借层损失从 0.154 降至 0.046，约七成点估计损失随极早层排除而消失。Round 2 应据此调整科学解释、突出置换诊断和可靠的正面结果，停止扩充实验，不需要重新设计方法。

一、最有价值的科研贡献与论文定位

我认为贡献的优先级应当是以下三个层次。

第一，19,600 次配对编辑形成了能够回答反事实问题的实验设计。相同模型、相同请求和相同候选层经过两个编辑器，允许作者直接检验一套层选择决策能否复用。这比再提出一个定位分数更有长期价值。

第二，Eq. (5) 的保频置换诊断是全文最值得传播的方法论贡献。它揭示动态定位的整体成绩可以来自偏好某些层，也可以来自正确匹配具体请求。二者在已有工作中很容易被混淆。即便将来出现更好的定位器，这个诊断仍然有用。

第三，OpRank 将编辑器更新规则转化为拟合目标答案前可用的选层信息。OpRank-Static 只需 20 个参考提示，在 CF-Conf 上达到 0.676，超过 Fixed 的 0.640 和 Dynamic 的 0.641，具备明确的方法价值。尺度干预则进一步解释了为什么编辑器信息值得考虑。

目前摘要和引言给予第三项最多空间，第二项被压成 0.475 与 0.472 两个数字，读者不容易意识到作者提出了一个能够诊断其他动态定位器的通用工具。我建议提高第二项的叙事地位，同时保留 OpRank 作为完整方法贡献。

二、科研故事是否清晰

现有 F1 → F2 → F3 → OpRank 的顺序成立，不建议重排整篇论文。真正的问题是引言提出编辑器依赖性，实证中间讨论请求匹配，随后方法又转向向量响应，读者需要自行理解这些问题之间的关系。

建议用一个贯穿全文的问题统领三个部分。

When can an editing layer be reused across requests, and when does changing the editor make that choice unreliable?

沿着这个问题组织四步推理。
① 预设层很有竞争力，但全层扫描显示仍有提升空间。
② 动态 Oracle 的潜力很大，但现有定位器很少通过逐请求匹配兑现该潜力，因此值得研究可复用层。
③ 跨请求复用有吸引力，跨编辑器直接复用却可能付出显著代价，尤其涉及极早层时。
④ 秩一更新在拟合答案之前就确定了输入侧响应，因此可以从编辑器本身构造离线选层信号。

建议保留现标题 Where to Edit Depends on How You Edit 的记忆点。若希望更准确地覆盖置换诊断与新增发现，也可采用 When Can We Reuse an Editing Layer? Evidence from Rank-One Knowledge Editing。无需为了修改而更换标题。

三、Introduction、Empirical Study、Method 和 Evaluation 的证据链

① Introduction → Empirical Study。基本成立。Ferrari 案例具体易懂，值得保留。建议接着明确同一个编辑请求使用不同更新规则时，适合修改的层可能变化。当前第 43–49 行对此解释偏抽象。

② F1 → F2。全文最自然的一段。Static Oracle 为 0.620，Dynamic Oracle 为 0.784，说明存在逐请求优化空间。真实定位器的平均匹配收益只有 +0.003，95% CI [−0.007,+0.013]。把两个结果放在一起，读者才能看到有趣的科学反差。不要写成逐请求定位没有价值。Oracle 是同一样本上的事后上界，真实方法尚未利用这部分潜力。

③ F2 → F3。Eq. (5) 说明置换后的分数是各层均值的凸组合，同一样本上的最佳共享层至少与其一样好。它不能保证任意 20 个参考提示选出的共享层都好，也不能证明静态策略必然优于动态策略。建议用一句话说明这段推理只提供研究静态选择的动机。

④ F3 → Method。这是最需要补强的逻辑环节。两个编辑器除了输入向量，还有优化位置、超参数和模板等差异。跨编辑器迁移结果只能证明编辑器选择会影响效果。Eq. (6) 才提供了选择输入向量作为可用信号的独立数学依据。建议明确区分经验动机与代数依据。

⑤ Method → Evaluation。有效性证据充分，机制证据需要收窄。Eq. (6) 精确描述局部投影输出，Transfer 和 Spillover 则是基于该表达式构造的代理量。Table 3 支持这些代理量改变了最终选层和结果，尚未验证它们是 Gen、Loc 或 H 的逐层预测器。保留现有公式，不添加新的理论保证。

⑥ Evaluation → Conclusion。应让 CF 的稳定性和 ZsRE 的策略反转在主结果首次出现时同步可见，避免读者读到第 8 页才重新理解第 7 页 Table 2。

四、Reviewer 意见的独立优先级判断

P0，直接影响录用。

4.1 极早层问题。完全成立。它影响标题、Figure 1、Finding 3 和机制归因。新增诊断已经确认其重要性，具体结果见第六项。

4.2 完整 OpRank 的增量贡献。成立，但不接受必须证明每个组件在所有场景都不可替代的要求。Table 3 与 13 已经揭示向量方向未必是主要贡献。应主动解释这个发现，并恢复已有裸响应辅助对照。

4.3 ZsRE 的可靠性。完全成立。主参考集上的平均优势不能直接转换为部署建议。十组参考集结果必须进入主结果。

4.4 分别选层的优势。完全成立。应优先报告包含重新选层过程的不确定性。尤其注意双向损失差 +0.138 的重选区间为 [−0.002,+0.205]，连方向不对称本身都不宜写成已确证的普遍规律。

参考集筛选。虽被列为 Minor Comment，我认为重要程度高于若干 Major Comment，因为它决定 target-free 主张是否准确。

P1，有价值但可以通过已有证据解决。

4.5 调和平均与零分问题。合理。保留主指标，解释它衡量四项要求同时满足的程度。已有数据足以说明 ZsRE 排序对 locality 定义敏感，暂无必要消耗额外预算统计全部零分交集。

P2，复现与文字修正。

Figure 1 注释、KnowEdit 命名、两个前缀的选择理由、最后一层解释和过密图注均应处理。因子构建耗时仅在已有可靠计时记录时补入。不能将 preload 时间当作从头构建时间。

五、无需新实验即可解决的科研问题

1. 编辑器依赖性的准确结论。

现有证据支持 ROME 选出的层用于 AlphaEdit 时可能发生严重失败。原始 LORO 平均损失为 +0.154 [+0.029,+0.240]，反向为 +0.017 [−0.031,+0.096]。分别选层比联合选层高 +0.030 [−0.028,+0.061]，比共享 AlphaEdit 层仅高 +0.008 [−0.016,+0.048]。

建议将主张改为 Cross-editor reuse can be costly, particularly when ROME selects very early layers for AlphaEdit. 避免使用 Independent selection is generally superior to shared selection。

2. AlphaEdit 尺度贡献的准确结论。

在保持每层 bare-key 方向相同的条件下，Key-AE 相对 Key-ROME 在额外十组参考集的两项评价中分别提升 +0.253 和 +0.213，均为 10/10 组胜出。这是很好的受控计算干预证据。与此同时，Full 与 Key-AE 的均值分别为 0.635 对 0.637、0.302 对 0.299。完整方向没有表现出稳定的额外优势。

特别要区分三个概念。固定 bare-key 方向后使用编辑器尺度，仍然计算两个探针及秩聚合。直接按裸响应大小选层则省略这些步骤。前者有效不能推出后者有效。Eq. (8) 的 a/(λ+a) 针对平均键，也不等于 Appendix A 的裸提示响应 c₀。建议在 §6.3 用两句话把这三个概念分开。

3. 恢复已有裸响应对照，不新增实验。

我核对了 results/phase36_deepseek_paper/phase36_master_report.json 中 evaluation.full_valid.app_controls 的 bare_ae，以及对应的实现。单层 AlphaEdit 逐请求按带符号裸响应最大值选层时，CF-Conf 得分 0.126，Dynamic OpRank 为 0.605。ZsRE-Conf 为 0.163 对 0.293。该结果直接回应评审对简单尺度选择器的一部分质疑。

这里我不同意写作指南最后一行将此控制判为极低价值。它不值得独占正文表格，但在当前评审提出明确问题后，值得恢复为附录两句。必须明确它是动态对照，不能用来证明静态投票版本也失败，亦不能将其解释为任何单一组件的因果贡献。

4. 参考集筛选可以通过代码审计回答。

src/locweak/phase16_eval/datasets.py、ros_frozen.py 和 phase21_oprank/run_multibank_stability.py 表明，CounterFact 主参考集来自原始提示，WikiCF 来自训练侧提示，ZsRE 来自经过字段完整性解析及主体去重的候选池。ZsRE 的解析要求包括非空目标字段、释义与 locality 条目。参考提示选取不依据模型是否答对旧事实、是否已预测新目标或编辑效果。额外参考集还检查主体分词有效性。

因此可以可靠地说选层不使用目标答案内容或编辑结果。不要宣称所有数据加载过程从未接触目标字段。建议在 Appendix B 单列 Reference prompt construction。

5. 需要恢复一句关于模型选择的透明披露。

Phase 36 主报告 provenance.model_selection 明确记录最终模型组合在更广泛的探索性评估后确定，OpRank 的打分和投票在 DeepSeek 之前已经冻结。当前 Round 1 删除了该信息。无需恢复研发历史、全部 GPT-J 实验或扩充模型，但建议在 Appendix B 交代最终模型组合的确定时点，以免 held-out 被误读为模型组合也在所有探索前确定。

六、唯一新增诊断及实际结果

诊断问题是极早层是否解释了主要跨编辑器迁移损失。现有 Appendix C 只重新计算秩相关与深度带均值，无法回答删除这些候选层后，实际重新选层和留出关系表现会怎样。这个差别使限制候选层的 LORO 具有不可替代的信息价值。

我已完成这项分析。使用两编辑器共同的候选集合 {4,…,L−1}，在各训练折重新选择 ROME、AlphaEdit 和 Joint 的层。沿用九个训练关系按请求等权、十个留出关系按关系等权的原协议，使用随机种子 202706，按关系分层进行 2,000 次配对 bootstrap，每次重新选层。全部采用原始缓存和原有 _loro_eval 函数。

三模型平均结果，依次为全层与排除 L0–L3 后的分数。

• AlphaEdit 借层损失，+0.154 → +0.046，限制后 95% CI [−0.041,+0.070]。
• ROME 借层损失，+0.017 → +0.011，限制后 [−0.040,+0.086]。
• 双向损失差，+0.138 → +0.036，限制后 [−0.093,+0.070]。
• 分别选层，0.583 → 0.580。
• 联合选层，0.553 → 0.553。
• 共享 AlphaEdit 层，0.575 → 0.575。
• 共享 ROME 层，0.506 → 0.557。
• 分别选层减联合选层，+0.030 → +0.027，限制后 [−0.032,+0.054]。
• 分别选层减共享 AlphaEdit 层，+0.008 → +0.005，限制后 [−0.020,+0.043]。

分模型的 AlphaEdit 借层损失为 DeepSeek +0.112 → +0.026，Llama-3.1 +0.339 → +0.100，Qwen3 +0.012 → +0.012。

最重要的是配对比较。排除极早层使 AlphaEdit 的借层损失平均减少 0.108，95% CI [+0.027,+0.212]，约占原始点估计的 70%。这里的 70% 是两种候选集合下损失点估计的相对变化，不能作为因果解释比例。Llama-3.1 的 ROME 在原始十折中七次选择 L3、三次选择 L0，限制后八次选择 L4，另两次选择 L18 和 L19。AlphaEdit 始终选择 L16。DeepSeek 的 ROME 限制后十次都选择 L4。

推荐科学解释。

The largest transfer losses arise when ROME selects layers near the input. Excluding layers 0–3 reduces AlphaEdit’s mean transfer loss from 0.154 to 0.046. The estimated advantage of separate over joint selection changes little, from 0.030 to 0.027, although both re-selection intervals include zero.

建议将完整结果放入 Table 4 第二面板，正文只写上述三个句子。原始全层结果仍为主要结果，限制候选层属于审稿后探索性敏感性分析，不能重新定义主协议。

成本为 19,600 个既有端点的 CPU 重算和两套配对重选，约数十秒量级，零 GPU、零新增编辑。复现可在原 Phase 46 分析中将每个编辑器的 profiles[m][ed] 切为 [:,4:,:] 后传入 _loro_eval，输出物理层号加 4，并在原 bootstrap 循环内对两种候选集合复用同一组请求权重。

这项诊断已经用完本轮预算。它没有检验限制候选层后 OpRank 的尺度优势是否仍然存在，因此文中不能声称已经排除了简单深度规避对尺度收益的解释。

七、哪些建议留给未来工作

① 不增加顺序编辑、多层编辑、批量编辑、新模型、新数据集或多语言任务。现有单层独立秩一编辑足以支撑文章的具体问题。

② 不再增加静态裸响应选择、不同深度阈值、前缀数量和聚合规则的组合扫描。静态裸响应对照确有价值，但在本轮预算中优先级低于已完成的迁移敏感性分析。现有动态裸响应结果和固定方向尺度对照已经允许作者给出有信息量的回答。

③ 不追加逐层预测相关性研究。它可以检验 Transfer、Spillover 是否分别预测 Gen、Loc，但需要明确控制层深度、请求和模型因素。它适合进一步的代理指标研究。当前论文只需将这些量准确写为设计动机和选层代理。

④ 不要求统计 ZsRE 全部零分原因交集。若已有汇总可以直接引用，否则暂不新增诊断。现有无 Loc 的三指标结果足够揭示指标敏感性。

⑤ 不增加新的显著性检验家族，也不重新搜索更有利的 aggregation。现有多重比较与重选区间已经足够。

八、过度修改、解释与防御性写作

存在一定程度的过度修改，主要表现为证据的重复摆放和过度压缩。当前正文整体英文已经达到较好的科研论文水平，不值得全面推倒重写。

第一，第 1 页摘要包含扫描规模、Llama 迁移、置换、编辑器异号、方法设计、参考提示、两个基准和尺度结论，承担的信息过多。只保留一个迁移例子、置换核心发现、方法和一组主要结果。尺度与 ZsRE 边界各用一个短句即可。

第二，第 4 页 Finding 3 将多个差值和分项指标连续报出，削弱了最重要的发现。保留 Llama 的失败模式，DeepSeek 和 Qwen 的完整数字进入 Table 4。

第三，第 7–8 页 §6.3 的尺度结论重复出现四次。可以将主参考集和十组参考集写成一个完整段落，后面集中解释方向与尺度的区别。

第四，第 8 页结论重新罗列多个机制边界。结论首要任务应是让读者记住新的研究认识，即编辑层可以跨请求复用，而跨编辑器复用具有明确的失败条件。

第五，避免把所有负面结果都写成段末免责声明。保留会改变解释的负面证据，如极早层效应、Joint 的区间和 ZsRE 的反转。删去重复的自我限定。建议让精确的主语和明确的实验条件承担限定功能。

我同意写作指南关于删除审计式细节的总体方向，但不同意删去与科学解释直接相关的历史信息，包括已有裸响应对照和模型组合选择时点。这两项应以最短可核验形式恢复。

九、建议删除、合并或移位的实验、图表和段落

保留 Figure 1、Figure 2、Figure 3 和 Table 1。它们分别建立现象、诊断、方法和实验依据。Figure 2 尤其不应让位于额外方法图。

Figure 1 建议删除 AlphaEdit favors middle layers 这一概括。可直接标记 L0–L3，配合短注 Low AlphaEdit scores at L0–3。DeepSeek 的实际峰值是 L5。Qwen 保留 Similar layer rankings。

Table 2 建议增加两个窄列或紧邻的两行小表，报告两个 held-out split 上十组参考集的均值和范围。开发集三列如导致版面不足，可移至已有 Table 10。优先保留 held-out 结果及其敏感性。

推荐主表中的关键数字，分别按主参考集、额外十组 Static 均值与范围、对应 Dynamic 均值、Fixed、Random 排列。

CF-Conf，0.676，0.668 [0.651,0.682]，0.631，0.640，0.492。
ZsRE-Conf，0.319，0.268 [0.242,0.286]，0.294，0.223，0.295。

从已有逐参考集汇总可以直接确认，CF 十组 Static 均超过 Fixed 和 Dynamic，增益范围分别为 +0.011 至 +0.041、+0.019 至 +0.048。ZsRE 十组 Static 均超过 Fixed，但十组均低于 Dynamic 和当前 Random 估计。这组对照比主参考集的一排显著性星号更有解释价值。

Reviewer Question 4 的逐模型结果也已有缓存。CF 十组 Static 对 Fixed 的胜/平/负依次为 DeepSeek ROME 10/0/0、DeepSeek AlphaEdit 10/0/0、Llama ROME 10/0/0、Llama AlphaEdit 8/2/0、Qwen ROME 4/2/4、Qwen AlphaEdit 0/5/5。对 Dynamic 分别是 10/0/0、10/0/0、10/0/0、7/0/3、9/0/1、8/0/2。建议附录只增加两列 W/T/L。Qwen 的结果说明总体稳定优势不能解释为每个模型都稳定超过预设层。

Table 3 保留所有核心对照。将两个 Key 控制相邻排布，表注明确两者仍使用 Transfer、Spillover 和静态投票。正文优先解释控制变量，减少重新抄写表内数字。

Table 4 增加限制候选层面板，将主要重选区间移入表体。原表注中两套权重敏感性及固定 OOF 检验可移至 Appendix B/C 的统计说明。表注只解释策略和正负号。

Table 5 保留 overall、两个编辑器、三个定位器、CT+WilKE 和模型维度。若版面拥挤，可以删除 CT+WilKE 分编辑器的两行，保留其总体结果。第 13 页第 990–1002 行多套 donor-frequency 区间和边缘 p 值可压缩为两句。

Table 6 的 cross-half 校准保留在附录。投票与均分的六组 CounterFact 结果完全相同，可以删除重复的两个数字列，改成一句结果及 ZsRE 特例。

Table 7 可与 Table 12 合并简化。Table 8 的 r-ROME 是独立外延证据，保留附录，正文一句足够。Tables 9、10、12、13 分别承担指标解释、逐模型表现、机制复核和参考集稳定性，不建议整体删除。

Figure 4 是首选移至附录的正文图。Table 11 已包含更完整的时间和显存结果。正文保留 3.84 秒驻留因子、16.64 秒含预加载及不含因子构建这三个关键信息。如果版面仍然宽裕，可以保留 Figure 4。

§6.2 与 §6.4 有明显重复。建议合并为 6.2 Editing quality and reference-set sensitivity，将 policy comparison 与主结果放在一起。§6.3 保留机制解释，最后用短 §6.4 报告效率。这样能为新增的实质性解释腾出约半页。

十、具体英文修改建议，以下页码与行号均对应 Round 1 PDF

1. 第 1 页，L2–13。原句 A layer that works well for one knowledge editor can perform poorly for another. 开头有力，建议保留。后文过快堆入单模型数值和置换异号。建议接写 We evaluate two rank-one editors at every layer of three language models, yielding 19,600 edits on the same 100 CounterFact requests. Reusing ROME’s selected layers substantially reduces AlphaEdit’s performance on two models, largely because ROME often selects very early layers.

2. 第 1 页，L9–13。原句 Across three dynamic selectors, shuffling chosen layers among requests changes the mean score from 0.475 to 0.472, with opposite signs for ROME and AlphaEdit. 数字先于研究意义，且异号限定抢占摘要空间。建议 A permutation test that preserves how often each layer is selected reveals little average benefit from matching layers to individual requests. 异质性留在 Findings。

3. 第 1 页，L43–49。原句 However, different editors modify the same layer in different ways. 语义正确但缺乏解释力。建议 Even at the same layer, editors differ in how they construct a weight update. These differences can determine whether the edit generalizes to new prompts or disrupts unrelated predictions.

4. 第 1 页，L54–61。原句 On DeepSeek and Llama-3.1, ROME scores higher in early layers than in middle layers, whereas AlphaEdit shows the reverse pattern. 容易让人以为发现了稳定的早层与中层分工。建议 ROME often selects one of the first four layers on DeepSeek and Llama-3.1. At these layers, AlphaEdit frequently fails to install the requested fact. On Llama-3.1, reusing ROME’s choices reduces AlphaEdit’s score from 0.558 to 0.219.

5. 第 1 页，L62–70。原句 Even when two editors prefer different layers, each editor may still reuse one layer across requests. 建议强化跨请求和跨编辑器复用的区别。Cross-editor transfer is only one form of reuse. For a given editor, a single layer may also work well across many requests. We test this possibility by separating a selector’s preference for particular layers from its ability to match layers to requests.

6. 第 2 页，L85–91。原句 OpRank-Static outperforms presets, four localizers, and per-request OpRank across both the main and ten additional reference sets. 容易误读为所有模型组合都获胜。建议 On held-out CounterFact, OpRank-Static achieves the highest average score with the main reference set and retains its advantage over preset and per-request selection across ten additional sets. On ZsRE, the relative performance of the two policies changes with the reference prompts.

7. 第 2 页，L113–131。Related Work 过于集中于方法清单。建议在已有 Hase 与 Yan 对比之间增加一句更有辨识度的定位。Prior work asks whether a localization signal identifies editable layers. We ask how much of a dynamic selector’s performance depends on assigning those layers to the right requests.

8. 第 3 页，L209–213。原句 Among the six selection methods in Table 1, Fixed achieves the highest mean score of 0.580 and ranks first in four of the six combinations. 建议直接写 Preset layers achieve the highest average score (0.580) and outperform all four learned or signal-based localizers in four of the six model–editor pairs. 若不希望将 CT 等归类为 learned，直接用 all four localization baselines 更简洁。

9. 第 4 页，L241–250。原句 On average across the three selectors, layer preferences gain 0.035 over uniform selection, while global request matching adds 0.003. 建议 The three selectors gain 0.035 on average by favoring particular layers. Assigning those layers to their original requests adds only 0.003 (95% CI [−0.007, 0.013]). The matching effect varies across editors and selectors. 可接一句 The mean absolute effect across the 18 settings is 0.020. 该数字已在 Table 5，能防止平均抵消被误读为所有局部效应都很小。

10. 第 4 页，L251–257。原句 Equation (5) also explains why a shared layer is worth considering. 建议 Equation (5) gives a useful benchmark for static selection. On the observed requests, the best single layer scores at least as highly as the expected shuffled assignment. The remaining question is how to choose such a layer before observing editing outcomes.

11. 第 4 页，L258–263。原题 Finding 3: Effective editing layers depend on the editor. 建议 Finding 3. Transferring a selected layer across editors can be costly. 这一标题更贴近实验实际检验的干预。

12. 第 4–5 页，L279–287。原句 Because layers that work for one editor can fail sharply for another, selection should account for the editor. 建议替换整个收尾段。Across models, AlphaEdit loses 0.154 when it uses ROME’s selected layers, compared with a loss of 0.017 in the reverse direction. Excluding layers 0–3 reduces these losses to 0.046 and 0.011. Selecting a layer separately for each editor also yields a higher mean score than joint selection (0.583 vs. 0.553), although the re-selection interval for this difference includes zero. 具体区间放 Table 4。

13. 第 5 页，L288–301。原句 Can the editor’s update rule guide this choice before any trial edits? 前文已有类似问题。建议直接建立方法桥梁。An exhaustive search over 50 labeled requests requires 1,500–1,800 trial edits per model and editor. We instead exploit a property of rank-one updates that is available before fitting the target answer. The input vector determines how the update responds to different subject representations.

14. 第 5 页，L315–322。原句 At the edited projection, gℓ gives the signed coefficient of vℓ. 与前一句重复。建议 For a given update, gℓ determines the direction and relative magnitude of the local response along vℓ. Comparing responses across layers additionally requires a normalization convention, which we take from each editor. 保留后续重缩放恒等式，它是机制贡献的重要基础。

15. 第 5 页，L346–351。建议在现有前缀后补一句 We use two generic prefixes to vary the preceding context while preserving the subject and the factual relation. 这解释选择原则。若没有可核验的历史记录，不要补写 randomly chosen 或 never tuned。

16. 第 6 页，L396–408。原句 After fixing the scoring rule, we draw 200 new subjects each for two held-out splits. 建议 After fixing the scoring and voting rules, we evaluated OpRank on two held-out sets of 200 subjects each. Each model was evaluated on all requests that met its eligibility criteria. 明确实际覆盖人数，并在 Appendix B 区分 held-out editing outcomes 与早期资格筛查。

17. 第 6 页，L421–427 与第 8 页，L515–522。建议合并为一个段落。On ZsRE-Conf, OpRank-Static scores 0.319 with the main reference set, compared with 0.223 for Fixed and 0.290 for Dynamic OpRank. The gain over Fixed is concentrated on Llama-3.1. Across ten additional reference sets, the static policy averages 0.268, below Dynamic OpRank (0.294) and Random (0.295). On Llama-3.1 with ROME, the main set selects layer 23, whereas all ten additional sets select layer 1 or 2. 此处无需再追加防御性总结。

18. 第 7 页，L445–455。原句 Swap vectors ranks layers using the other editor’s input vector ... 以控制名称充当谓语主语，略显实验记录化。建议 We first rank layers with the other editor’s input vector while keeping the final editing procedure fixed. On CF-Conf, this substitution lowers ROME’s score from 0.714 to 0.597 and AlphaEdit’s from 0.639 to 0.411.

19. 第 7–8 页，L464–492。原句 Notably, this fixed-direction control reaches mean scores close to Full OpRank-Static ... showing that AlphaEdit’s response scale is itself a strong target-free localization signal. 容易被理解为裸尺度足以独立选层。建议 With the key direction held fixed at each layer, using AlphaEdit’s response scale improves the score in all ten reference sets on both benchmarks. This control retains OpRank’s contextual probes and achieves nearly the same mean score as the full selector. The results identify response normalization as an important source of editor-specific information. 这是我认为全文最重要的机制表述修改。

20. 第 8 页，L493–505。原句 Transfer is critical for AlphaEdit, while Spillover protects ROME on CF-Conf and AlphaEdit on ZsRE-Conf. protects 暗示直接保护 locality，但移除 Spillover 后有时 locality 反而上升。建议 The two ranking criteria affect the editors differently. Removing Transfer sharply reduces AlphaEdit’s score on both held-out splits. Removing Spillover hurts ROME on CF-Conf and AlphaEdit on ZsRE-Conf, primarily through changes in the selected layer. 删除末句 Both criteria shape layer choice and thus affect multiple editing metrics，信息增量很低。

21. 第 8 页，L524–530。建议 With precomputed factors resident on the GPU, selecting one layer takes 3.84 seconds per model–editor pair on average. Loading the factors increases this time to 16.64 seconds. Subsequent edits reuse the selected layer. These timings exclude factor construction. 不必再宣称整体编辑流程零成本。

22. 第 8 页，L532–547。建议结论重写为 Our exhaustive study separates two decisions in knowledge editing: which layers an editor favors and which requests benefit from a particular layer. Existing dynamic selectors gain little on average from request-specific assignment, while transferring very early layers across editors can substantially reduce editing quality. OpRank uses the input vector of a rank-one update to select a reusable layer before fitting the target answer. This approach improves held-out CounterFact performance across reference sets. On ZsRE, the choice between static and dynamic selection remains sensitive to the reference prompts. 可将原有未来工作最后一句留在 Limitations。

23. 第 12 页，L896–937。建议增补 Reference prompts were sampled from subject-disjoint candidate pools without screening for base-model correctness or editing success. For ZsRE, candidate records passed the dataset parser’s field-completeness checks. Layer selection used only the prompts and marked subjects. Additional reference sets also passed subject-tokenization checks. 同时首次出现时写 WikiCF (the WikiDataCounterfact subset of KnowEdit)，随后统一使用 WikiCF。

24. 第 12 页，L897–901。建议增加 We finalized the three-model suite after exploratory evaluations on a broader set of models. The OpRank scoring and voting rules were fixed before evaluating DeepSeek. 这句可以避免重新引入冗长的选型历史。

25. 第 13 页，L1022–1026。原句 ... because editing at the subject’s last token has no subsequent attention layer to propagate the update to the prediction token. 该因果解释过强。建议 At the final block, both editors obtain zero efficacy and generalization in our scan. A perturbation applied to a nonfinal subject position during value fitting has no subsequent attention layer through which to influence the prediction position. The resulting weight update, however, applies at all positions. 如果附录需要压缩，保留第一句观察即可。

十一、建议直接采用的摘要草稿

A layer that works well for one knowledge editor can perform poorly for another. We study when editing layers can be reused across requests and editors through 19,600 edits on three language models. By shuffling selected layers while preserving their frequencies, we find that three dynamic localizers gain little on average from matching layers to individual requests. Reusing ROME’s choices for single-layer AlphaEdit can be costly, particularly when ROME selects very early layers. We introduce OpRank, which uses the input vector of a rank-one update to compare candidate layers before fitting the target answer. OpRank-Static aggregates rankings from 20 unlabeled prompts and reuses one layer for subsequent edits. On held-out CounterFact requests, it improves the mean editing score from 0.640 to 0.676 over preset layers and retains its advantage across ten additional reference sets. On ZsRE, the relative performance of static and dynamic selection depends on the reference prompts. Controlled comparisons further show that AlphaEdit’s response normalization contributes substantially to layer selection even when the input direction is held fixed.

这版摘要将实证诊断、方法动机、主要效果和适用边界串在一起。若篇幅继续受限，我会优先删除最后一个尺度句，将机制贡献留在引言末段，而保留置换诊断。

十二、参考论文的借鉴方式与最终修改边界

DECODE（2026.acl-long.456）的长处是先使读者看到一种可理解的编辑失败，再通过 §3 的分析引出方法。建议 OpRank 同样围绕具体的借层失败展开，Figure 1 不必承担证明整个深度分工理论的任务。

FiDAL 的长处是把定位描述为一个明确的决策问题。OpRank 可以更进一步，明确区分一次选择可复用层与针对每个请求选择层的决策。无需直接否定 FiDAL 的研究动机。

AdaEdit 与 BOUND 的结构值得借鉴，摘要集中于一个主要困难、一个核心方法直觉和少量代表性结果。不要把全部控制实验塞进摘要。

Less Is More（3715778.pdf）从现象、方法有效性到组件作用逐步推进。OpRank 的 F1–F3 已具备这个骨架，最有价值的调整是在结果中解释哪一条经验发现支撑哪一个设计选择。

RACE-bench 和 CREME 将能力、泛化、组成因素与失效边界分开讨论。建议借鉴这一点，将十组参考集结果放到策略有效性旁边，机制消融集中在一个独立小节。两篇软工实证论文采用的清晰问题分解也值得借鉴，但没有必要把 ACL 论文整体改写成冗长的 RQ 模板。

最终建议按三个优先事项收尾。第一，修改 Finding 3、Figure 1 和 Table 4，准确呈现极早层造成的迁移风险。第二，将 CF 稳定收益、ZsRE 策略反转和尺度与方向的区别提升至正文。第三，恢复已有裸响应对照和必要的实验来源说明，精简重复图表与统计段落。

完成这些修改后应停止本轮实验扩张。现阶段最有希望提升论文说服力的工作，是让读者明确区分作者已经发现的规律、由规律启发的实用方法，以及仍待验证的机制解释。