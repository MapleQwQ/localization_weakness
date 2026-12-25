# Phase 48 Round 2 资深博士生导师综合建议 (`phase48-r2-advisor`)

## 总体摘要

已完成19页PDF、LaTeX源码、三份盲审、相关分析代码及磁盘缓存的只读核查，并在CPU上复算关键统计量。Round 3建议只保留两项核心验证，即跨编辑器增量信息验证，以及静态聚合与决策稳定性验证。现有结果已经足以形成更有说服力的论文叙事，但必须修正Table 15、Table 7及若干机制表述。全程未修改文件，未运行GPU实验。

## 核查范围说明

核心核验通过。扫描矩阵完整，19,600个H均与四项指标重新计算的调和平均一致，132个原始静态选层全部复现。CF-Conf三个模型的合格请求实际为187/200/200，交集187，关系内置换子集185。Table 15存在统计口径混用和一处额外舍入错误。跨编辑器相对评分在C0/C1/C2上的平均Spearman相关为+.663/+.523/+.528。共同投票请求对照中，OpRank为.596，CT为.551，WilKE为.530，FiDAL为.408。十组参考集的平均排名评价在ZsRE-Conf完整，CF-Conf仅缺6个端点，可给出宽度仅.0005的严格得分界。所有新增复算均为探索性分析。未编译修改后的论文，页数建议依据当前PDF实际分页及文字预算制定。

---

一、总裁决与三位审稿人的独立准确性评估

我的建议是冲击三位同时Accept，但不要再把论文包装成完整编辑器向量具有不可替代性的机制论文。最有竞争力的定位是，一篇提出可复用定位诊断、揭示编辑器间迁移风险，并由更新规则导出实用无标签选层方法的实证研究。

Reviewer A的判断基本准确。他真正要求的是更新规则相对一般深度偏好的增量信息。E1优先级最高，E2值得与C的要求合并。W2关于局部响应到最终行为的数学缺口成立，但没有必要证明跨层生成质量定理。W4可以通过收窄措辞解决，E3无需执行。A提出的方向简化问题值得正面接受，MeanSc的表现确实削弱了完整投影方向不可替代的解释。

Reviewer B的4.0来自已经成立的两项独立贡献。第一，保持层频率的置换揭示了现有定位器的平均请求匹配净收益。第二，留一关系验证及重新选层bootstrap建立了真实的跨编辑器迁移风险。B认可作者披露GPT-J、ZsRE和R-ROME负面结果，也明确允许通过收窄机制主张免除更多实验。他最重要的提醒是，Key-AE相对Key-R的+.253不能被用来解释Full相对Fixed仅约+.020的收益。这个判断完全正确，应贯穿全文。

Reviewer C的核心要求也准确。既然论文发现动态定位器主要依靠层偏好，就应检验已有定位信号经过相同投票后表现如何。现有Table 6的有标签校准无法替代这个对照。C对摘要、召回与编辑区别、式(8)和§6.3阅读负担的批评也值得全部采纳。唯一需要校正的是，已有确认集定位器缓存不能直接视为原20条参考提示上的定位器运行结果。

三人都已给各分维4.0，说明当前瓶颈集中在方法贡献的独立性和适用边界。继续扩充模型或复杂消融的预期收益很低。

二、P0-Bug之一，Table 15必须采用单一统计口径

已查明根因。analyze_phase48_round2.py约299–376行中，macro_means按各模型自己的合格请求计算，contrasts_joint_req及scale_reduction按三模型共同请求计算。还有一个需要纠正的前提，实际样本数是DeepSeek 187、Llama-3.1 200、Qwen3 200，并非187/198/200。两编辑器合计1,174个实例，恰好与附录一致。

C1的真实全合格均值为.639471和.598160，差值+.041311。PDF的.640还存在独立的舍入错误。交集187条上的均值为.639779和.595837，差值+.043942。
C2的全合格均值为.637417和.598160，差值+.039257。交集均值为.637901和.595837，差值+.042064。

首选修正方案是统一采用与Tables 2、3、14b一致的全合格请求宏平均。每个模型先在自己的合格请求上求均值，再等权平均三个模型。每条请求先平均十组参考集，bootstrap在200个请求ID的并集上共享抽样，每个模型在每次抽样中重新计算自己的有效分母。代码直接参考Phase 46的req_paired_exact实现。

我按该协议、seed 202710、10,000次共享请求bootstrap重新计算的Table 15中CF-Conf三行如下，列顺序为Full、Key-AE、Key-R、MeanSc、Bare-T、BareOnly、Δscale及95% CI。
C0　.635　.637　.384　.644　.450　.107　+.253 [.227,.279]
C1　.637　.639　.598　.644　.449　.107　+.041 [.021,.062]
C2　.636　.637　.598　.643　.476　.214　+.039 [.020,.059]
三行W/T/L均为10/0/0。C0−C1配对缩减改为+.212 [.187,.238]，C0−C2为+.214 [.189,.239]。C2的Full−Bare-T为+.160，原文+.159需要同步修改。新协议下CF的C1、C2尺度检验均约p=.0002，因此删除表注中所有检验均为.0001的笼统描述。

若统一三组候选集的随机种子与抽样，ZsRE的C0/C1/C2区间分别为[.187,.240]、[.152,.200]、[.149,.199]，C0−C1为+.038 [.020,.057]，p约.0003。扫描集沿用原始完整100条即可。

建议表注直接写入下列英文。
“All means and paired contrasts use the same model-eligible requests. We average over reference sets within each request and weight models equally. Bootstrap draws resample request IDs jointly across models, retaining each model’s eligibility mask. Differences are computed before rounding.”

另一种可接受方案是整张Table 15改为187条交集，但需要同步改变Full、Fixed等所有列，并解释与Table 14的差异。首选全合格方案更自然，也能让Table 14b与Table 15 C0完全对齐。禁止只修改Δ列，或只添加一句口径不同的脚注。

三、P0-Bug之二，全文其他事实性问题与过度表述

① Table 7表注另有两处明确错误。JSON显示所有候选集及信号组合的有效请求数范围是71–96，C2下Llama-3.1/AlphaEdit的−B与Loc只有71条。原文72–96应修正。表注中的“pooled double-demeaned rank residual checks agree within .01”也不成立。S与H的双重去均值汇总相关在C0/C1/C2为.0693/.0706/.0686，而原残差相关为.0510/.0540/.0513，差距约.017–.018。建议直接删去within .01，保留原残差定义与2,000次bootstrap说明。Top1和Top3列是选中层的平均H，不是命中率，列标题应写Top-1 H / Top-3 mean H / Uniform H。

② 第7页471–475行的directly explaining必须删除。层均值相关与请求残差相关衡量评分信号，不能直接推出离散投票优于逐请求argmax。Phase 37报告已提供同一185条CF-Conf请求上的结果，Static=.678901，Dynamic=.641911，关系内置换=.635132。因此静态层相对置换分布高+.043769，动态匹配追回+.006779，净差+.036990。这是更直接、更有说服力的解释。务必明确185条子集，避免与Table 2的.676/.641混用。

③ 第1页73行Static presets are therefore competitive逻辑不成立。式(5)只保证样本内最佳共享层不低于置换期望。Fixed的竞争力由Table 1独立支持。拆成两个事实即可。

④ 第2页119–121行isolate应改为比较两套已配置编辑流程。两者的优化位置、学习率、范数限制、权重衰减和模板均不同。标题可以保留，Finding 3使用configured editors限定一次即可。

⑤ 第3页Loc首次定义必须注明ZsRE保留原始输出前缀，可保留原本错误答案。KR则是原本答对的MMLU子集。式(4)无需变化。

⑥ 第8页以及Abstract、Introduction、Conclusion中反复出现的“accounts for most of its selection gains”“ranking viable layers”应全部撤下。Full与MeanSc在CF-Conf分别为.634618与.644381，全合格配对差Full−MeanSc约−.0098，95% CI [−.0157,−.0039]。使用scores similarly或a simpler control scores slightly higher比matches Full更准确。正文不要暗示等效性检验已经成立。

⑦ 第8页excluding L−1 leaves both unchanged应改为changes little。Table 15受限候选集包括表现很差的其他层，不宜称为viable layers。ZsRE受限尺度差与Key-R集中于L4同时出现，建议用coincides with，避免完整因果解释。

⑧ 附录D主ZsRE分解的显示式−.028=−.030+.001存在舍入后不相等的问题。原始值为−.028458=−.029926+.001469。建议写成“a distribution term of −.0299 and a matching term of +.0015 give a net difference of −.0285”，或使用近似符号。保留未校正CI与Holm校正p值的明确区别。

⑨ Table 2及Table 10主要数值复核一致，不能将十组额外参考集描述为十次独立测试。第6页Each dataset family has ... ten additional ...应限定CF和ZsRE，WikiCF没有相应十组确认分析。Table 11的标题建议用five reported splits限定，避免掩盖附录已披露的WikiRec。

⑩ 附录B写All experiments edit mlp.down_proj与历史GPT-J使用fc_out不完全一致，改为All three primary models。§5补充请求级严格并列选较浅层、投票并列先均分后层号。161/1,174和159/1,200是模型–编辑器评估实例，避免称为独立请求数。

四、候选A的七问裁决与实测结果，P0，正式核心验证一

1. 科学问题是什么？更新规则的评分差能否追踪同一层上两个编辑器的相对质量，以及真实尺度是否优于简单深度趋势。
2. 服务哪条主张？标题中的编辑器依赖性，以及从秩一局部响应得到跨层评分的经验依据。
3. 现有证据够吗？Table 7只有编辑器内部相关，Table 15主要比较真实尺度与近似常数尺度，缺口真实存在。
4. 有多影响接收？这是A最明确的升级条件，也直接回应B对共同深度趋势的担忧。
5. 缓存够吗？完整够用。三份exp2分别提供100×30、100×32、100×36的T/B/S/c0，exp1每模型含242个数组。扫描端点来自Phase 7、36、37，19,600格全部完整。扫描集验证零GPU。
6. 能改变科学判断吗？能。以下复算已经显示正面结果和重要限制同时存在。
7. 值多少篇幅？正文60–85英文词，扩充Table 7并在Table 15附近增加一个小型对照面板即可。

A1建议作为最重要的新结果。对每个模型和候选集，先限制原始T、B再按冻结式(10)重排，分别对两个编辑器的层均分进行跨层z标准化。用Xℓ=z(平均S_R)−z(平均S_AE)，Yℓ=平均H_R−平均H_AE，计算跨层Spearman相关。H保持原始单位，避免改变相对质量问题。共享重采样100个请求ID，每次重新求层均值、标准化及相关，三个模型等权。实测10,000次bootstrap，seed 202749。

候选集　DeepSeek　Llama-3.1　Qwen3　三模型平均及95% CI
C0　+.592　+.756　+.640　+.663 [.515,.695]
C1　+.488　+.621　+.460　+.523 [.325,.586]
C2　+.551　+.582　+.450　+.528 [.334,.596]

这是本轮最值得写进正文的结果。三个模型均为正，排除首四层及末层后仍保留相当关联。它说明评分包含与编辑器相对层偏好一致的信息。不要将其解释为逐层准确判断哪一个编辑器获胜，也不要宣称证明了输入向量导致质量差异。两个编辑器各自的深度趋势仍可能不同。

A2作为同一分析的匹配尺度对照。对十组CF参考集固定裸键方向、前缀、负例、排名及投票，只变化MeanSc的逐层尺度。在100条完整扫描请求上计算AlphaEdit的H。我复算了不使用编辑器因子的固定曲线sqrt((ℓ+1)/L)、保持每组尺度分布的1,000次层置换，以及对真实MeanSc作递增保序回归的趋势对照。

候选集　MeanSc　固定深度曲线　层置换均值　保序趋势
C0　.5723　.3533　.4007　.5736
C1　.5717　.3461　.5595　.5737
C2　.5712　.3461　.5600　.5736

层置换C0的中央95%范围约[.325,.506]，C1为[.544,.577]，C2为[.545,.577]。这是置换分布范围，不是请求bootstrap CI。真实尺度相对保序趋势的配对差在C0/C1/C2为−.0013/−.0020/−.0024，区间均包含零。

最有价值的解释是，编辑器给出的尺度轮廓有用，尤其是避免错误地偏好极早层。平滑后的真实尺度保留了效果，尚无证据证明细微逐层起伏不可替代。保序趋势仍使用编辑器因子，必须与完全无因子的固定深度曲线分开标注。固定曲线只是一种探索性先验，不足以排除所有深度模型。这一诚实的简化结论比宣称完整方向与尺度均不可替代更可能同时赢得A和B。

五、候选B的七问裁决与实测结果，P0，正式核心验证二的第一部分

1. 科学问题是什么？已有动态定位器经相同投票后，是否可以消除OpRank的优势。
2. 服务哪条主张？区分评分信号的贡献与离线聚合的贡献。
3. 现有证据够吗？不够，Table 2、Table 6及频率置换都不能直接回答。
4. 有多影响接收？C明确将其列为首要条件，是本轮必须正面回答的问题。
5. 缓存够吗？扫描集完整，原论文参考集上的外部定位器记录缺失。确认集只有评估请求自身的外部定位结果，不能冒充同一参考提示协议。
6. 能改变判断吗？能。静态聚合确实有收益，但不足以消除评分信号间差距。
7. 值多少篇幅？正文约45–60英文词，Table 6附加一个小面板。

缓存实查。Phase 7/36/37合并后，三个模型各有100条CT、WilKE、FiDAL记录，合计900条。CT和FiDAL具备全层scores，WilKE具备15/16/18个候选层的scores。全部900条均可由原始分数argmax复现选层。注意analyze_emp100.py虽然没有把WilKE分数加入返回的scores字典，但原始JSONL中实际存在。

推荐零GPU设计。每次打乱100条扫描请求，划分五个20条组。每组作为投票来源，另外80条作为评价集。所有方法共享完全相同的投票请求和测试请求，使用各自冻结的逐请求最高分、票数众数、均分与较小层号的并列规则。重复200次划分，共1,000组，seed 202751。六个模型–编辑器组合等权。CT无需编辑目标，FiDAL使用目标和Fisher探测，WilKE需要ROME试更新，必须保留输入差异说明。

实测结果如下，依次是原动态H、共同投票后的H、增量。
CT　　　　.5343 → .5512　+.0169
WilKE　　 .5245 → .5302　+.0057
FiDAL　　 .3668 → .4077　+.0409
OpRank　　.5740 → .5961　+.0221
另有Fixed=.5803，原始独立主参考集OpRank-Static=.599。

最直接的结论是，共同投票提高了四个选择器的平均表现。OpRank在投票后仍领先CT约.045，领先WilKE约.066。相对于CT，动态差距约.040，投票后差距约.045，因此简单聚合不能解释全部差距。

必须披露一个重要限制。exp2中的OpRank分数使用外部固定20条CF参考提示计算Spillover，投票请求本身并未重新互作19条负例。因此该实验是共同投票请求、共同评价请求及共同聚合规则的比较，建议命名为“Voting over the same calibration requests”。不能写成原始OpRank-Static完整协议的严格复制，也不能宣称所有方法拥有完全相同的无标签输入预算。1,000组相互重叠，只能用于分割敏感性描述，不能当作1,000个独立实验做显著性检验。

关于确认集，Phase 21和35的CT/WilKE/FiDAL缓存与原始及额外参考集220个ID均无直接重合，而且确认集层端点不完整。例如CF-Conf中Llama的CT全体众数L2缺6个ROME端点及90个AlphaEdit端点。直接用测试请求投票再评价自己会改变研究协议，不推荐。

若未来允许极低GPU成本并坚持严格回应C，唯一优先补充的是在两个主参考集上为CT运行3×2×20=120次定位，然后检查其12个获胜层对应的真实评价端点，按需补缺。获胜层尚未知，无法承诺零新增编辑。本轮只读约束下无需执行，也不建议为WilKE和FiDAL追加完整GPU定位。

六、候选C的七问裁决与实测结果，P1，并入核心验证二的第二部分

1. 科学问题是什么？静态结果对投票数量和聚合目标的敏感性，尤其能否解释ZsRE反转。
2. 服务哪条主张？式(2)的期望质量目标与式(10)代理投票之间的差距。
3. 现有证据够吗？Table 6只报告选层一致性，Table 14只报告固定20条的稳定性，缺少实际H比较。
4. 有多影响接收？A的E2与C的第二项必要实验重合，B也认可其价值。
5. 缓存够吗？固定20条参考集的两种聚合可以精确复算。真正改变参考集规模时，现有缓存不能重新计算全部Spillover。
6. 能改变判断吗？能。增加投票数量可以让某些错误选择更加稳定。
7. 值多少篇幅？正文一句，详细结果放Table 6或Table 14附加面板。

首先做严格可复现的20条聚合比较。保持每条提示的T、B及S完全一致，比较原众数投票与argmax层均分，即max mean rank score。后者与Table 6的口径一致，不要对最终S再额外做一轮排名。

实测结果，依次为投票H、平均排名H、两规则选层一致数。
CF主集　.6765 / .6765，6/6。
CF十组　.66835 / [.677265,.677765]，39/60。
ZsRE主集　.31859 / .27195，4/6。
ZsRE十组　.26817 / .27545，33/60。

分编辑器十组均值进一步说明问题。CF的ROME为.7021 / [.7067,.7077]，AlphaEdit为.6346 / .6478。ZsRE的ROME为.2343 / .2331，AlphaEdit为.3020 / .3178。ZsRE六格宏平均的跨组SD从投票的.0158降至平均排名的.0053，但两者仍落后Dynamic的.2944。CF投票SD为.0093，平均排名只缺一个组的一格，不能直接报告未经说明的精确SD。

CF十组仅有bank_01的Llama-3.1/ROME平均排名选择L2时缺6条评价端点。H属于[0,1]，因此总均值的严格识别界宽度只有6/(200×6×10)=.0005。无须补GPU即可确定平均排名在这十组上的均值略高于投票。不能用194条可用请求替代200条后给出伪精确值。该区间是缺失端点界，不是置信区间。

最重要的缓存限制是exp1_raw保存了每条参考提示的已聚合B，即同组其他19个负例响应绝对值的均值，没有保存任意两条提示之间的响应矩阵。改变参考集到5、10、40、100条会改变式(9)本身。因此无法仅从这些NPZ精确重建真正不同大小的OpRank-Static参考集。这个限制必须在执行方案中写明。

可以零GPU完成的是固定每条提示原有Spillover，改变参与聚合的已评分提示数。探索性复算采用5/10条组内无放回抽样，每组100次，seed 202752。20条使用原十组，40条枚举45种两组组合，100条枚举252种五组组合。Llama-3.1/ROME在ZsRE上，5、10、20、40、100名投票者选L1的比例分别为56.2%、73.6%、90%、100%、100%，对应平均H约.283、.255、.234、.232、.232。主参考集L23则为.487，且仅获5/20票。平均排名在主集已经选择L1，L1平均S为1.524，L23为1.397。

这个结果可直接回答A和C。有限票数方差确实存在，而增加已评分提示数量会使代理偏好收敛到低质量早层。在已观察的参考提示池中，决策稳定并不保证质量好。不能据此证明任意新参考分布上的系统性失配，也不能建立无标签可靠性阈值。

建议论文只保留20条完整比较及Llama/ROME的40、100票诊断。5/10票全模型结果涉及更多缺失端点，容易稀释叙事。不要将平均排名改成新的默认方法，冻结原公式及投票规则。

七、实验取舍、P3拒绝项与保护Reviewer B的策略

正式新增实验严格控制为两项。
实验一为编辑器相关评分的信息量。A1是主结果，A2是同一问题的尺度对照。
实验二为静态聚合带来的收益及局限。B是跨定位器比较，C是冻结OpRank评分后的聚合敏感性。两个面板共同回答静态收益究竟来自哪里。

P0数值修复不计为新增科研实验。现有缓存足以完成以上推荐版本，全程零GPU。不要声称已经完成原参考集上的CT严格对照，也不要把固定负例的投票数量实验写成真正的参考集规模实验。

明确拒绝以下P3项。
A的E3要求统一目标拟合后改变编辑器输入向量。该实验将产生新的编辑器配置，成本和解释复杂度明显增加，且审稿人已明确允许收窄措辞。无需执行。
前缀语义搜索、随机自然前缀和长度调参会引入新的设计自由度。当前两前缀作为固定上下文扰动已经足够。
新增模型、MEMIT、多层AlphaEdit、连续编辑、批量编辑超出论文范围。保留现有GPT-J和R-ROME负面结果即可。
动态Oracle容量约束最优分配、Top-k regret、新可靠性阈值、随机并列处理及全层因子首次构建成本均有研究价值，本轮不作为新增核心验证。
AlphaEdit投影能量、裸键与平均键对齐、正则项三者的独立归因无法由c0单值唯一恢复。不要把c0相关性写成已识别某一因素。

保护B的关键是保留Finding 2现有正反结果、Finding 3重新选层区间、ZsRE反转、GPT-J选择过程及效率成本条件。将机制总结改为“评分构件在哪些条件下有效”，并允许更简单的评分复现部分表现。不要新增正文主表，不把新结果挤入Table 2，不扩大原Holm检验家族。额外分析统一标为exploratory，使用配对区间或描述性结果。

八、逐章节逐段落修改与八页预算

当前PDF共19页，Conclusion结束于第8页565行，Limitations已于第8页566行开始。现有版面有约十余行右栏缓冲。正文主要风险来自§6.3和双栏浮动体重新排版。以下均为替换和删减方案，预计净减少约180–260个英文词，实际分页仍须在获准修改后编译验证。

Abstract，第1页2–35行。当前约216个源码词，压到145–160词。删除四项指标枚举、四个基线枚举及最后五行机制细节，保留两个问题、19,600、CF主结果及ZsRE反转。预计节省约8–11行。

§1第一段保留Ferrari例子。第二段增加一句召回与修改的直觉，删除原来Yet a useful editing layer may depend...的泛泛表述。第三段保留.558→.219和Qwen异质性。第四段将therefore改为两个独立观察，删掉a fixed preset cannot adapt across models and editors。最后一段删除99–103行机制总括，用一句相对优势结果替换。净节省约3–5行。

§2第一段替换isolate一句。第二段目前128–131行的召回解释已提前至引言，可以删除。保留Hase与Yan的具体区别。净节省约2行。

§3不新增公式。式(2)、式(3)及样本内Oracle边界原样保留。末句可以压缩为“Our goal is to select a shared layer without target answers or trial edits.”

§4.1第188–196行重写Loc/KR定义，使用下文替换句，加约1行。删除Selection methods末尾We also report the Static and Dynamic Oracles，前文已定义，抵消新增行数。WilKE第一半层和试更新协议必须保留。

§4.2保留Finding 1–3结构、Figure 2及254–259行过渡。Finding 3末段压缩联合选择与共享层的数字，正文保留+.030与+.008及区间跨零，受限+.027移回Table 4。Implications段删除重复的1,500–1,800成本句，Table 6已有。腾出的约4–6行用于§6.2的共同投票比较。

§5.1式(8)前增加一句直觉，同时将326–337行的单位归一化、a/(λ+a)和完整对齐表达移至已有附录A。保留ROME裸响应等于1和AlphaEdit响应随层变化。净节省约5–7行。式(6)–(10)全部冻结。

§5.2保留因果注意力与两条前缀的Ferrari解释。将356–362行两句正负响应说明合成一句。§5.3用简短并列规则替换重复的20条说明，保留代理投票与期望H并不相同的关键限定。净节省约2行。

§6.1保留更广泛模型评估后确定三模型套件的披露。把主参考集与额外十组拆清楚。Table 2列组改为“Held-out, main prompts”“Same tests, 10 new prompt sets”“Development”。若列宽不足，采用“Main prompts”“10 new prompt sets”“Development”，并在表注中说明前两组共享测试请求。表格不加行。

§6.2保留CF主增益、十组范围、零分率及ZsRE反转。将421–424行的Loc/Gen分编辑器细节移至Table 13，腾出约4行用于共同投票结果。将443–445行的64%缺失端点界移回附录D，换成Llama/ROME增加票数仍选低质量层的一句。保留主集5/20票和十组L1–2事实。446–452行压缩为两句。

§6.3彻底重写为下文三个直观问题，控制在约220–250个英文词。用相对编辑器相关结果替代逐信号全部置信区间枚举，用185请求直接分解替代directly explaining，用分编辑器消融替代原有三个重复机制总结。预计节省约15–22行。Table 3保持原位置与规模。

§6.4保留3.84秒、预加载条件、无在线选择成本及构建成本排除条件。Streaming具体时间、所有基线时间区间已经在Figure 4和Table 12，可删约3行。

§7由当前约134个源码词收缩至85–100词。删除重复算法流程和accounts for most of its gains。预计节省4–6行。Limitations增加一句，稳定投票不足以验证编辑质量，抵消办法是合并重复的ZsRE结果描述。Ethics不动。

附录A保留归一化推导和完整并列规则。附录B补充全合格请求宏平均及共享ID抽样定义。Table 6增加共同投票小面板，Table 7增加三模型相对相关小面板，Table 14加入20条聚合和Llama票数诊断，Table 15统一口径并补尺度趋势对照。优先压缩现有长表注，避免重复正文结论。附录是否增加一页不作为正文成功标准。

最终排版验收要求为Conclusion完整结束于第8页，最好预留至少5–8行弹性，Figure 1–3和Table 1–3无异常漂移，零未解析引用、零新增溢出。不得调整acl.sty、字体、行距或以负间距挤版。

九、可直接替换的英文稿

Abstract建议全文替换

“A layer that works well for one knowledge editor can perform poorly for another. We study whether editing layers can be reused across requests and editors through 19,600 edits on three language models. Shuffling selected layers across requests while preserving their frequencies reveals little average benefit from request matching for three dynamic localizers. In contrast, reusing very early layers selected for ROME can substantially reduce editing quality for single-layer AlphaEdit. We introduce OpRank, which scores layers using the input vector of a rank-one update before fitting the target answer. OpRank-Static selects one reusable layer from 20 unlabeled prompts. On held-out CounterFact, it improves the mean editing score from 0.640 to 0.676 over preset layers and retains its advantage across ten additional reference sets. On ZsRE, changing the reference prompts reverses the ordering of static and dynamic selection. OpRank scores track average layer quality more closely than request-specific variation.”

§1第二段，接在已有定位器引用句后

“A layer may help retrieve a fact while responding poorly to a particular weight update. We therefore ask two questions. Can one editing layer be reused across requests? Does a layer chosen for one editor transfer to another?”

§1第四段

“Shuffling the layers chosen by three dynamic localizers changes their mean score only from 0.475 to 0.472. In a separate comparison, preset layers outperform all four existing localization methods on average. Can we identify a useful shared layer from the editor’s update rule before fitting the target answer?”

§1最后一句

“Across layers, differences in OpRank scores also track differences in editing quality between the two editors.”

§2第一段末句，直接解决A的W4

“We compare ROME and single-layer AlphaEdit as configured editing procedures to examine how layer preferences vary across editors.”

§4.1指标定义

“Locality (Loc) measures retention of correct answers on unrelated factual prompts. On ZsRE, it instead measures preservation of the model’s original output prefix, which may be incorrect. Knowledge retention (KR) measures accuracy on initially correct MMLU-500 questions.”

§5.1式(8)前后

“ROME normalizes the update to give unit response on the original prompt. AlphaEdit projects the key into a null space, allowing the response to vary across layers.”

式(8)后接

“Here, u is the normalized covariance-adjusted key, P is the null-space projector, and λ is the regularization strength. We retain each editor’s normalization convention (Appendix A). Since ROME’s original-prompt response is constant, we probe how the response changes across contexts and subjects.”

§5.3投票说明

“Each prompt votes for its highest-scoring layer, with exact ties favoring the lower layer index. We resolve tied vote counts by mean score and then by layer index. Voting estimates how often a layer ranks first under the proxy score. This objective can differ from maximizing expected editing quality in Eq. (2).”

Table 2表注新增句，替换原有Additional Sets长句

“The first two column groups use the same held-out requests. The second reports the mean and range over ten additional, mutually disjoint reference sets.”

§6.2新增共同投票对照

“Does voting alone account for the gain? On the CounterFact scan, we let each localizer vote over the same 20 calibration requests and evaluate the selected layer on the remaining 80. Across repeated splits, OpRank scores 0.596, compared with 0.551 for CT, 0.530 for WilKE, and 0.408 for FiDAL (Appendix C).”

该段附录必须补充

“OpRank uses the fixed external reference prompts for Spillover. We vary the requests that cast votes while keeping all cached request scores unchanged.”

§6.2 ZsRE末句

“For Llama-3.1/ROME, pooling votes from five additional sets selects layer 1 in all 252 combinations, yielding 0.232 compared with 0.487 at layer 23 on the main set. A stable vote can therefore favor a poor editing layer.”

§6.3建议标题为“What Do OpRank Scores Capture?”，以下三段整体替换现有455–531行。

“Do scores track editing quality? Across the six model–editor pairs, the mean Spearman correlation between layer-average scores and editing quality is +0.799. After removing layer means, the average within-request correlation falls to +0.051 (Table 7). The scores also distinguish the editors. Within each model, the difference between standardized ROME and AlphaEdit scores correlates with their difference in mean editing quality across layers (mean ρ = +0.663, or +0.528 after excluding layers 0–3 and the final layer).”

“Why can a shared layer work? On the 185 CF-Conf requests eligible for within-relation shuffling, Dynamic OpRank scores 0.642, compared with 0.635 after shuffling. OpRank-Static scores 0.679 on these same requests. Here, the selected shared layer improves more over the shuffled assignment than request matching does.”

“Which parts of the update matter? For ROME, the original-prompt response is fixed at one. Removing Spillover lowers its CF-Conf score from 0.714 to 0.637, while removing Context Transfer leaves it unchanged. AlphaEdit depends more strongly on Context Transfer (Table 3). At a fixed key direction, replacing ROME’s response scale with AlphaEdit’s raises AlphaEdit’s CF-Conf score by 0.253 across ten reference sets. Excluding layers 0–3 reduces this gap to 0.041. A monotone approximation to AlphaEdit’s layer scales also performs comparably on the scan (Table 15). These controls support the use of contextual responses and layer-dependent scaling, with limited evidence for an additional benefit from the full projected direction.”

如希望三个小问题严格围绕方向、尺度和上下文组织，可将上述第一、二段合并为短引导段，后三个加粗问题依次使用“Does the full direction matter?”、“Does scale mainly exclude poor early layers?”、“Which contextual signals matter?”。不要同时保留两套标题。我的首选仍是上面的三段完整叙事，因为它同时解决相关性、静态复用及机制边界。

§7 Conclusion建议替换

“Layer selection in knowledge editing involves both finding effective layers and matching them to individual requests. The three dynamic localizers we study gain little on average from request matching, while transferring early layers selected for ROME can substantially hurt single-layer AlphaEdit. OpRank uses the editor’s input vector to estimate layer preferences before fitting the target answer. Across three models, its static variant consistently improves held-out CounterFact editing over presets. On ZsRE, even stable layer preferences can yield poor edits, highlighting the limits of unlabeled selection.”

Limitations补充一句

“Agreement across reference prompts can reveal a consistent preference, but it cannot establish that the selected layer will edit well on a new distribution.”

十、冲击平均4.0的现实判断与最终执行顺序

先纠正评分算术。当前总分为11.0，目标总分为12.0。在B维持4.0、没有人超过4.0的前提下，A和C必须同时从3.5升到4.0。仅一人升级时均值为3.83。分维得分已经全部4.0，也不会自动决定Overall。

我认为达到4.0具有现实可能，尤其A1的新结果比预期更有价值。三个模型的跨编辑器评分差与真实质量差均正相关，排除首四层和末层后宏平均仍达+.528，直接回应A的首要问题。A2中保序趋势复现MeanSc的表现也能形成清晰的科学结论，前提是主动承认完整方向及细微尺度变化的证据有限。

C是最大的剩余风险。共同投票实验已经显示聚合本身带来收益，评分信号之间仍有明显差距。不过，现有缓存无法完成原始20条参考提示上的严格CT对照，不能把这一点写成已经完全解决。若下一阶段允许极低成本GPU补充，优先级最高的唯一追加工作是主参考集CT定位及必要端点。当前零GPU版本仍然值得投稿式冲刺。

B的最大风险来自继续强化机制归因，或者为了逐条回应审稿人而破坏正文。保留三个Finding、三幅核心图和方法推导，正文只呈现每项新验证最有解释力的一条结果。不要增加大段条件免责声明。

建议执行顺序如下。
第一步，统一Table 15与Table 14b的全合格样本统计，修复Table 7、舍入、Loc和正文引用数字。为每一行建立未舍入均值差等于配对点估计的自动断言。
第二步，固化A1和A2的CPU复算，优先展示+.663与+.528，同时保留趋势近似结果。
第三步，固化共同投票对照和20条平均排名结果，补上Llama/ROME固定评分的投票稳定性诊断。所有缺失端点使用显式界限。
第四步，用替换式写作完成Abstract、§1、§2、§5及§6.3，删除过强的统一机制结论。
第五步，检查原始公式、超参数、测试划分、Holm家族均未改变，再编译检查八页正文及交叉引用。

最后一轮最值得争取的印象是，作者不仅提出了一个选层方法，还证明了现有动态定位器主要利用什么信息、不同编辑器何时不能共享层，以及无标签静态决策何时会稳定地出错。这三点共同构成比单一榜单提升更耐久的ACL主会贡献。

