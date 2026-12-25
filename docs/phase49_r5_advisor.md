# Phase 49 Round 5 Step 1 — Senior PhD Advisor Plan

## 1. Round 4 三审共性诊断与 Condition C 决策

**建议执行 Round 5，作为最后一次零 GPU 科学精修，完成后无条件结束 Phase 49。** 四轮 Overall 均为 3.50，确实已满足考虑 Condition C 的条件，但本轮独立复算发现了此前尚未利用的部分识别证据、确认性检验族的历史差异，以及若干必须修正的统计口径，仍有实质科研增量。最强投稿定位是单层秩一知识编辑的层复用诊断研究，OpRank 作为更新规则驱动的探针与离线基线。预计最可信的改善是 Soundness 和 Presentation，3.67–3.83 可作为争取目标，4.00 的主要障碍仍是独立跨编辑器验证覆盖不足，不能承诺通过文字精修突破。

**两项重要核验结论**：十组 Dynamic 的实际得分完整，但全局保频重分配所需交叉端点并不完整，CF 为 0/60、ZsRE 为 14/60 个完整组合，因此无法诚实提供完整全局分解的点估计。现有缓存仍能严格证明，在已观察的 ZsRE 六对十组宏平均优势中，层频率变化至少贡献 65.46%，并能通过共同支持子集进一步检验匹配收益。另一个关键发现是未舍入的 84% 归因应写为 83.7%，其中 L1 为 75.8%、L2 为 7.9%。

## 2. 全部零 GPU 实测核验结果

### 2.1 统计协议和数据来源

以下 DS、LL、QW 分别表示 DeepSeek、Llama-3.1、Qwen3，R、AE 表示 ROME 和单层 AlphaEdit。六对顺序固定为 DS/R、DS/AE、LL/R、LL/AE、QW/R、QW/AE。

扫描结果来自 `phase37_empirical_expansion` 的 combined_100，信号来自 `results/phase48_experiments/exp2_emp100_signals_*.npz`。确认集选择来自 `phase36_deepseek_paper.analyze_evaluation.complete()`，端点合并 Phase 16、21、28、35、36、46、48 缓存。参考提示信号来自 `exp1_raw_*.npz`。未执行任何包含写盘逻辑的 run_all，也未加载模型或执行前向传播。由于只读环境会阻止 PyTorch 间接创建临时目录，分析进程仅在内存中禁用了未使用的 Transformers 模型加载入口，冻结评分函数、数据读取和统计函数均使用仓库原实现。

- 单位为请求，六对等权。CF 每对有效 n 为 187/187/200/200/200/200，ZsRE 均为 200。
- 十组比较使用原 prepared JSON 测试顺序，`default_rng(202761)`，先抽 10 个参考组索引，再抽 200 个请求索引，共 10,000 次。所有策略和六对共享索引，DeepSeek 在抽样后按有效掩码重新归一化。
- 扫描全局匹配使用 seed 202752、10,000 次共享请求 bootstrap，关系内匹配使用相同 seed、5,000 次分层抽样。每次重估频率和层均值。
- 以下普通区间均为双侧 percentile 95% CI。缺失值识别界限另行标注，不能混称为 CI。

### 2.2 P0-1 — Table 7 相关性统计口径

#### 原始 .051 究竟是什么

现有 `run_round6_analyses.py::compute_table7_unified_and_nonconst` 的算法是，先在每对内减去各层跨请求均值，再逐请求跨层计算 Spearman，最后对请求及六对分别等权平均。

令 X=S、Y=H，定义 Xʳᵢₗ=Xᵢₗ−X̄·ₗ，Y 同理。当前统计量为 meanᵢ ρₗ(Xʳᵢₗ,Yʳᵢₗ)。它回答去掉层均值之后，同一请求对不同层的相对排序还能否对应，而非某个固定层对不同请求的排序能力。

真正固定层统计量为 meanₗ ρᵢ(Xᵢₗ,Yᵢₗ)。每层有 100 条请求，先在每对内平均可定义相关的层，再平均六对。

双中心化定义为 Xᵈᵈᵢₗ=Xᵢₗ−X̄·ₗ−X̄ᵢ·+X̄··。在每对内将交互残差矩阵展平后计算 Spearman，再平均六对。若在双中心化后仍逐请求跨层计算 Spearman，结果数学上与原 Residual 相同，因为减去同一行常数不会改变该行排序。

#### 实测宏平均

|统计对象|C0 全层|C2 内部层|
|---|---:|---:|
|Layer-Mean|.799465 [.721089,.816980]|.787820 [.685042,.808161]|
|原始逐请求跨层|.320820 [.284827,.357372]|.278822 [.242279,.315606]|
|原 Residual|.051031 [.019657,.086683]|.051296 [.018447,.087122]|
|原 Residual，仅原始相关可定义请求|.082793 [.051024,.115066]|.081013 [.046435,.115504]|
|**固定层跨请求**|**.059923 [.036569,.082518]**|**.052928 [.030007,.075398]**|
|删除零恒定层后重新计算 S 的固定层相关|.056710 [.035506,.078479]|.051478 [.028878,.073544]|
|**双中心化，按对展平**|**.069275 [.034836,.104146]**|**.068567 [.030837,.107035]**|
|双中心化，再逐层跨请求|.072406 [.039104,.104463]|.072633 [.037883,.107673]|

Layer-Mean 和原始逐请求结果使用原 10,000 次缓存。新增固定层、重排及双中心化采用与原 Residual 一致的前 2,000 个共享请求抽样，seed 202749。双中心化点估计沿用原实现的数组顺序，独立向量化实现因浮点并列排序会产生小于 .00003 的差异，三位小数完全一致。

#### 固定层跨请求，逐对复核

|组合|C0 有效层|C0 ρ [95% CI]|C2 有效层|C2 ρ [95% CI]|
|---|---:|---:|---:|---:|
|DS/R|29/30|.073880 [.027295,.120046]|25/25|.071901 [.025972,.118446]|
|DS/AE|29/30|.042629 [−.004561,.089761]|25/25|.025841 [−.020810,.072087]|
|LL/R|31/32|.006987 [−.027978,.040713]|27/27|.003735 [−.036951,.040276]|
|LL/AE|30/32|.073587 [.026903,.122145]|27/27|.085001 [.038691,.133473]|
|QW/R|35/36|.092838 [.064364,.119609]|31/31|.082767 [.052317,.112638]|
|QW/AE|31/36|.069615 [.023510,.115385]|27/31|.048325 [.000590,.097274]|

**恒定层处理是本次必须写清楚的细节。** C0 共 196 个组合层，其中 185 个相关可定义。DS 两编辑器 L29、LL/R L31、LL/AE L0 和 L31、QW/R L35、QW/AE L31–35 的 H 全为零。C2 仍有 QW/AE L31–34 四个恒定层，因此有效层为 162/166。

主结果保留原候选域计算 S，相关阶段跳过恒定层。删除恒定层但不重新计算 S，结果与主结果完全相同。重新排序属于使用结果决定候选域的事后敏感性分析，不能作为部署策略。将未定义相关硬填零得到 .056431/.051889，不建议发表。

**科学判断**：三审有关口径的批评成立，但核心现象得到更直接支持。新的 .060/.053 仍是较小的正相关，不能描述为不存在请求级信号，也不能从相关大小推出动态选择没有价值。

### 2.3 P0-2 — 十组 Dynamic 与 Static 保频分解

#### 首先纠正缓存完整性假设

真实政策得分完整只要求 Hᵢ,ℓᵢ 存在，式（5）的均匀重分配却要求每位接收请求在所有被选过的层上都有结果。

|数据集|十组实际选择|完整 pair × bank|必要唯一请求层端点|已缓存|缺失|
|---|---:|---:|---:|---:|---:|
|CF-Conf|全部完整|0/60|27,576|17,455|10,121|
|ZsRE-Conf|全部完整|14/60|29,800|25,222|4,578|

ZsRE 的完整组合为 LL/R 的 bank_03、05，LL/AE 全十组，QW/R 的 bank_07，QW/AE 的 bank_10。DS 两编辑器均无完整十组面板。CF 在共同 185 请求的关系内重排下，主参考集六对全部完整，但十组的 60 个面板仍各自存在缺失。

因此不能直接声称已经得到十组全局 Shuffle 的精确点估计。均值填补、缺失项置零、只平均缓存存在的交叉单元、拿主参考集匹配收益代替十组，都会改变估计对象。

#### 可直接发表的严格部分识别

定义 D 为 Dynamic 的观察分数，V 为 Static 投票分数，Q 为全局置换期望，F=Q−V，M=D−Q，则 D−V=F+M。

令 Aᵢⱼ=Hᵢ,ℓⱼ，K 为可观测单元。利用 0≤H≤1，可得 Q₋=Σ_K Aᵢⱼ/n²，Q₊=Q₋+|Kᶜ|/n²。频率项范围为 [Q₋−V,Q₊−V]，匹配项范围为 [D−Q₊,D−Q₋]。计算在每对、每组分别执行，再平均。重复 donor 按实际选层频率计权，不能使用唯一物理端点缺失率代替加权缺失率。

|数据集|V|D|D−V [双向95% CI]|Q 识别范围|F 识别范围|M 识别范围|
|---|---:|---:|---:|---:|---:|---:|
|CF|.668349|.630667|−.037682 [−.054234,−.021984]|[.587359,.670660]|[−.080990,+.002311]|[−.039993,+.043308]|
|ZsRE|.268170|.294364|+.026194 [+.005471,+.047043]|[.285317,.294182]|[+.017147,+.026012]|[+.000182,+.009047]|

**ZsRE 的重要新发现**：即使所有缺失的编辑得分任意落在 [0,1]，样本中的频率变化仍解释 Dynamic 总优势的 65.46%–99.30%。匹配收益最多 .009047。因而，可以严谨地写“优势主要来自选层频率的变化”，但不能写成“全部来自频率变化”或“匹配收益为零”。CF 的范围较宽，无法对原全局置换作同样判断。

上下界本身的双向 bootstrap 如下。每次重新计算 donor 频率、已知成绩质量和缺失质量。

|数据集|F 下界的 CI|F 上界的 CI|M 下界的 CI|M 上界的 CI|
|---|---:|---:|---:|---:|
|CF|[−.096832,−.065783]|[−.008524,+.012772]|[−.055640,−.025402]|[+.031445,+.055346]|
|ZsRE|[+.004190,+.030359]|[+.012434,+.039435]|[−.014643,+.015214]|[−.005824,+.023927]|

这些是各识别端点的未校正 percentile CI。ZsRE 的 65.46% 是观察样本的确定性比例下界，不能将其表述为总体 95% 下置信限。

#### 六模型编辑器对完整细分

|数据集/组合|V|D|D−V [95% CI]|F 识别范围|M 识别范围|
|---|---:|---:|---:|---:|---:|
|CF DS/R|.727135|.698792|−.028343 [−.056300,−.001949]|[−.060542,+.014945]|[−.043288,+.032199]|
|CF DS/AE|.689570|.608913|−.080657 [−.121300,−.041894]|[−.172787,−.002985]|[−.077672,+.092130]|
|CF LL/R|.743435|.704811|−.038624 [−.062250,−.016551]|[−.051062,−.024484]|[−.014140,+.012438]|
|CF LL/AE|.598000|.586012|−.011988 [−.047675,+.025412]|[−.043256,+.021531]|[−.033519,+.031269]|
|CF QW/R|.635671|.584764|−.050907 [−.090508,−.013452]|[−.102407,−.000525]|[−.050382,+.051501]|
|CF QW/AE|.616284|.600708|−.015576 [−.043934,+.013318]|[−.055885,+.005383]|[−.020959,+.040309]|
|ZsRE DS/R|.217085|.202286|−.014798 [−.053585,+.021563]|[+.018271,+.034854]|[−.049652,−.033070]|
|ZsRE DS/AE|.163227|.182042|+.018815 [−.044013,+.082160]|[+.044305,+.049573]|[−.030758,−.025490]|
|ZsRE LL/R|.233508|.357198|+.123690 [+.076522,+.172841]|[+.107985,+.117705]|[+.005985,+.015705]|
|ZsRE LL/AE|.530264|.497927|−.032337 [−.075126,+.009312]|−.060636|+.028299|
|ZsRE QW/R|.252351|.296850|+.044499 [+.001101,+.087295]|[−.003985,+.006140]|[+.038360,+.048485]|
|ZsRE QW/AE|.212584|.229879|+.017295 [−.020009,+.055604]|[−.003058,+.008435]|[+.008860,+.020352]|

LL/AE 在 ZsRE 上完整，F 的精确双向 CI 为 [−.087467,−.035382]，M 的 CI 为 [−.005697,+.060994]。

**不要忽视 QW/R 这个反例**。其 ZsRE 匹配项即使取最不利的编辑结果仍有 +.038360，频率项却跨零。论文可以因此同时解释平均优势和个别真实匹配潜力，避免从总体平均推出普遍结论。

#### 十组逐组宏平均

|Bank|CF D−V|CF F 范围|ZsRE D−V|ZsRE F 范围|ZsRE M 范围|
|---|---:|---:|---:|---:|---:|
|01|−.045042|[−.085992,−.005239]|+.021169|[+.012205,+.022380]|[−.001211,+.008964]|
|02|−.020203|[−.057504,+.005982]|+.014781|[+.009824,+.018466]|[−.003684,+.004957]|
|03|−.043115|[−.089505,+.005172]|+.014880|[+.006496,+.012379]|[+.002501,+.008384]|
|04|−.018598|[−.064606,+.023897]|+.052584|[+.037550,+.048567]|[+.004017,+.015034]|
|05|−.040301|[−.076093,+.002257]|+.045221|[+.033917,+.041992]|[+.003229,+.011304]|
|06|−.036103|[−.079175,+.007015]|+.010258|[−.003091,+.011121]|[−.000863,+.013349]|
|07|−.047885|[−.096934,−.005200]|+.021721|[+.008511,+.015211]|[+.006510,+.013210]|
|08|−.047297|[−.091401,−.014245]|+.040937|[+.033095,+.041633]|[−.000696,+.007842]|
|09|−.035667|[−.083293,+.006269]|+.008229|[+.001658,+.009591]|[−.001363,+.006571]|
|10|−.042612|[−.085397,−.002801]|+.032159|[+.031306,+.038777]|[−.006618,+.000852]|

CF 各组 M 界限可直接由该行 D−V 减去 F 上下界反向得到。十组没有任何一组发生 CF 与 ZsRE 的策略排序反转，但九组 ZsRE 的频率项在所有允许的缺失结果下均严格为正。

#### 补充的精确保频重排敏感性

还可以构造有明确估计对象的受限置换。对于某一对和某一参考组，只在被分配到全请求均有结果的层的请求之间置换，其余请求保持原分配。该方法严格保持完整策略的层计数，原始请求总数和 D−V 也不变，但置换集合比全局均匀置换小。以下用 F*、M* 标记，不能替代上面的全局界限。

|组合|可参与重排比例|F* [双向95% CI]|M* [双向95% CI]|
|---|---:|---:|---:|
|CF DS/R|90.11%|−.023378 [−.045918,−.002084]|−.004965 [−.021187,+.010478]|
|CF DS/AE|65.19%|−.085385 [−.119700,−.052284]|+.004729 [−.012427,+.022077]|
|CF LL/R|96.35%|−.043064 [−.063683,−.024276]|+.004440 [−.012009,+.020231]|
|CF LL/AE|85.60%|−.012126 [−.036418,+.014263]|+.000138 [−.026169,+.027132]|
|CF QW/R|83.50%|−.063455 [−.094581,−.033213]|+.012549 [−.009649,+.034415]|
|CF QW/AE|89.20%|−.025588 [−.051706,+.000824]|+.010012 [−.007913,+.026767]|
|**CF 宏平均**|**84.99%**|**−.042166 [−.056282,−.029064]**|**+.004484 [−.003418,+.012039]**|
|ZsRE DS/R|98.10%|+.019741 [−.004987,+.043436]|−.034539 [−.064663,−.003713]|
|ZsRE DS/AE|99.45%|+.045694 [−.008798,+.101562]|−.026879 [−.059318,+.006057]|
|ZsRE LL/R|98.90%|+.112355 [+.079157,+.148484]|+.011335 [−.022351,+.046188]|
|ZsRE LL/AE|100%|−.060636 [−.087467,−.035382]|+.028299 [−.005697,+.060994]|
|ZsRE QW/R|98.80%|+.003857 [−.022621,+.030649]|+.040642 [+.006059,+.075436]|
|ZsRE QW/AE|98.70%|+.001598 [−.017805,+.019904]|+.015697 [−.016379,+.048905]|
|**ZsRE 宏平均**|**98.99%**|**+.020435 [+.007223,+.033719]**|**+.005759 [−.008796,+.020264]**|

受限置换的 F* 含保持原分配部分的贡献，宜称 reference contrast，不能直接当作纯频率效应。优先发表全局识别界限，受限置换仅用于敏感性分析。

#### 直接回答“是不是分散选层避开 L1”

LL/R 的额外十组 Static 有九组 L1、一组 L2。Dynamic 的 2,000 个分配中仍有 695 个 L1，占 34.75%，另有 264 个 L24、181 个 L2、148 个 L23。该对 Dynamic 总增益为 .123690，其中频率项至少 .107985、至多 .117705，解释该对样本优势的 87.30%–95.16%。该对贡献六对合计 Dynamic 优势的 78.70%。

删除 LL/R 后，五对 D−V 为 +.006695 [−.015336,+.028736]，F 范围为 [−.001020,+.007673]，M 范围为 [−.000978,+.007715]。因此最合适的结论是，减少对 L1 的集中使用与主要收益一致，尚不能把剩余变化因果归于 L1 或排除其他模型的请求匹配。

主参考集 ZsRE 的全局分解确实完整。D−V=−.028458，Q−V=−.029926，D−Q=+.001469。使用 seed 4904 与 prepared 顺序，三项 CI 依次为 [−.052779,−.004479]、[−.046434,−.014013]、[−.014668,+.017466]。这正是连接 Finding 2 和 §6.2 的理想对照。

### 2.4 比原计划更有价值的新增证据 — 原定位器确认集

#### 36 个面板的真实覆盖

每格依次为唯一选层数 K、R 缺失、AE 缺失、每编辑器必要物理端点数 nK，以及两编辑器共同可完全重排的请求数。最后一列是事后共同支持子集，不能冒充完整面板。

|数据集|模型|定位器|K|R 缺失|AE 缺失|nK|共同 n|
|---|---|---|---:|---:|---:|---:|---:|
|CF|DS|CT|15|900|508|2805|166|
|CF|DS|WilKE|12|478|256|2244|183|
|CF|DS|FiDAL|5|281|0|935|108|
|CF|LL|CT|14|1050|861|2800|161|
|CF|LL|WilKE|12|1031|952|2400|141|
|CF|LL|FiDAL|9|385|110|1800|99|
|CF|QW|CT|19|1309|1356|3800|139|
|CF|QW|WilKE|14|1123|1095|2800|119|
|CF|QW|FiDAL|18|1142|1089|3600|144|
|ZsRE|DS|CT|19|1176|324|3800|147|
|ZsRE|DS|WilKE|12|695|0|2400|191|
|ZsRE|DS|FiDAL|3|122|0|600|134|
|ZsRE|LL|CT|21|1016|805|4200|142|
|ZsRE|LL|WilKE|14|659|805|2800|102|
|ZsRE|LL|FiDAL|13|510|294|2600|191|
|ZsRE|QW|CT|25|1253|1818|5000|157|
|ZsRE|QW|WilKE|14|183|887|2800|147|
|ZsRE|QW|FiDAL|17|680|900|3400|142|

缺失率可由两列缺失数直接除以 nK。36 面板中只有三个零缺失，确实全部在 DS/AE。历史计划按策略实际选择及指定控制的并集执行，未系统完成所有 donor–recipient 交叉编辑。已计划结果完成性检查通过，缺口主要来自未执行的交叉端点，没有证据将其归为统一的数值失败。由于覆盖依赖策略、选择层及后续缓存补充，不能假设随机缺失，也不能证明缺失与潜在编辑质量无关。

#### 全局匹配的范围和同模型对称检查

|数据集|全 18 面板 M 范围|全 18 面板 AE−R 范围|共同支持 M [95% CI]|共同支持 AE−R [95% CI]|
|---|---:|---:|---:|---:|
|CF|[−.077348,+.057877]|[−.117495,+.152956]|+.001397 [−.004998,+.007815]|+.005334 [−.009390,+.020112]|
|ZsRE|[−.087362,+.034051]|[−.131807,+.111018]|−.002596 [−.011064,+.005906]|−.006898 [−.022350,+.008850]|

共同支持检查对每个模型、定位器保留其所选层在该模型两编辑器全部请求均可用的请求，再在这一相同子集上重新计算两编辑器自己的频率、均值和匹配。每个数据集涵盖九个模型×定位器组合、两编辑器。10,000 次共享请求 bootstrap，seed 4904，按子集重新归一化。CF 每组 n=99–183，ZsRE n=102–191。它能缓解只有一个模型和编辑器有结果的阅读印象，但属于明显的事后选样敏感性检验，不构成独立代表性复现。

**最值得写入正文的额外发现**：在 CF-Conf 的 LL/FiDAL 上，两编辑器实际分配完全一致。R 的观测 H=.327617，允许的 Shuffle 为 [.364917,.604842]，因此 M∈[−.277225,−.037300]。AE 的观测 H=.061598，Shuffle 为 [.043337,.046087]，因此 M∈[+.015511,+.018261]。编辑器差值范围为 [+.052811,+.295486]，该下界的请求 bootstrap CI 为 [+.021270,+.083012]。这表明即使未执行交叉结果取最不利值，这个特定确认面板也仍有编辑器方向差异。

该面板有 99/200 次选末层 L31。排除这些请求后，剩余 101 个请求重新置换得到 R 的 M∈[−.016010,−.001698]，AE 的 M∈[+.012401,+.017106]。这是删除末层选择请求的事后控制，不等同于禁止末层后重跑 FiDAL。QW/AE 在 CF 上的 FiDAL M 范围为 [−.148954,−.003804]，与扫描的正向收益相反，必须同时披露以免选择性报告。

#### Table 6(b) 还有一个可修复的复现差异

`phase49_r4_summary.json` 的全局 held-out CI 使用 prepared 顺序，现稿使用按 case_id 字符串排序的重采样。两种顺序的点估计相同，有限 bootstrap 的端点略有变化。独立复算已找到现稿的精确来源。

|面板|M|现稿排序复算 CI|R4 脚本顺序 CI|
|---|---:|---:|---:|
|CF FiDAL DS/AE|+.038207|[+.008572,+.066885]|[+.008235,+.067615]|
|ZsRE WilKE DS/AE|−.004163|[−.027703,+.020762]|[−.028794,+.021876]|
|ZsRE FiDAL DS/AE|−.003315|[−.015536,+.009955]|[−.015479,+.009766]|
|ZsRE Dynamic 六对|+.001469|[−.014994,+.017701]|[−.014668,+.017466]|

建议保留现稿数字，在 App. B 明写这些面板按 case_id 排序、seed 4904。CF 的共同 185 请求关系内 Dynamic 为 +.006779 [−.003516,+.016601]，FiDAL 为 +.027831 [+.000348,+.048823]，按关系分块、逐组生成 10,000 次抽样可复现。现稿的 .0004 建议改为 .00035，避免双重舍入。

### 2.5 P0-3 — 两个百分数和 ZsRE 语义

#### 84% 归因

主参考组和十组的六对宏平均分别为 .318585768322 和 .268169727347，宏平均下降 .050416040976，六对差值和为 .302496245853。

|LL/R 项目|精确 H 或差值|占六对净降幅|
|---|---:|---:|
|主集 L23|.486626795001|—|
|额外组 L1|.231817500900|—|
|额外组 L2|.248725379521|—|
|十组平均|.233508288762|—|
|九次 L1 加权降幅|.229328364692|75.8119705%|
|一次 L2 加权降幅|.023790141548|7.8646072%|
|整个组合净降幅|.253118506240|83.6765777%|

审稿人估算的 83.6% 和 75.7% 来自三位小数的表格。用原缓存时应分别写 **83.7%、75.8%、7.9%**。其他组合存在正负抵消，分母必须称 net decline。

#### Table 8(a) 的 77.5%

比较方向为主参考集 OpRank-Static 减 Fixed，逐配对编辑合并求和。

|转移|配对数|ΣΔH|
|---|---:|---:|
|0→+|84|+70.529501927348|
|+→0|46|−37.512764754248|
|0→0|230|0|
|+→+|814|+9.582415702644|
|全部|1,174|+42.599152875743|

净跨零贡献为 33.016737173099。33.016737173099 / 42.599152875743 = .775056191127，即 **77.5056%**。共同正分的六对宏平均增益 .009428645721 也独立通过，不应拿它乘以 814 重建 pooled sum。

#### ZsRE 错题纠正核查

三模型编辑前正确数从原始 screening 和 prepared 数据重新读取，确为 14、27、16 / 400。LL/R 的 L1 保留 107 个前缀，L23 保留 219 个，净增加 112。

`phase16_eval/datasets.py::evaluate_post_edit_unified` 在 ZsRE 的 base-preservation 路径中，`fidal_rsa` 和 `loc` 都来自是否匹配原有输出前缀。实查 L1 与 L23 的全部 400 条编辑记录，二者完全一致，且 `fidal_rsa_n=2`。缓存只保存每请求保留数量及聚合指标，没有编辑后预测字符串、逐提示正确标记或逐提示命中向量。因此**无法核算错误变正确、错误变另一错误、正确变错误的确切数量**。

不过，可以利用每个请求的初始正确数量 c 和保留数 k 得到更强的无假设界限。初始错误提示的保留数在 max(0,k−c) 和 min(k,2−c) 之间。逐请求求和后，L1 为 94–104，L23 为 197–211。因此净增加的 112 个保留前缀中，至少 93 个来自原本回答错误的提示，比例至少 83.04%。这比单纯引用 27/400 更有说服力。它衡量行为稳定性，无法判断正确知识保留或纠错。

### 2.6 Table 9 — 七项 Holm 校正与原始冻结协议

主参考组现行代码 `phase28_fixed/analyze_fixed_revision.py::BASES` 精确列出七个比较对象。`phase35_deepseek/statistics.py::comparison` 对每个数据集、每个 focal policy 分别校正。Static 和 Dynamic 是两个独立七项族，Dynamic−Static 是单独比较。Static-CT、Scan-best、FiDAL-all@1、共享策略和 Simplified 不在该七项族内。

独立调用 paired_inference，并与 Phase 35 缓存交叉核验完全一致。seed 2027、10,000 个请求级共享符号翻转，双侧加一校正。

|比较对象|CF Static−对照 [95% CI]|CF p_H|ZsRE Static−对照 [95% CI]|ZsRE p_H|
|---|---:|---:|---:|---:|
|Random|+.184468 [.157626,.211456]|.000699930|+.023895 [−.003784,.051360]|.088791121|
|Fixed|+.036350 [.019924,.053006]|.000699930|+.095502 [.068367,.123111]|.000699930|
|LGA|+.357576 [.328405,.386363]|.000699930|+.168017 [.141051,.195492]|.000699930|
|CT|+.102025 [.081254,.123159]|.000699930|+.094275 [.067144,.122021]|.000699930|
|FiDAL-down@1|+.288611 [.255235,.323009]|.000699930|+.193074 [.162597,.223344]|.000699930|
|WilKE|+.095661 [.076940,.114961]|.000699930|+.096751 [.068919,.124040]|.000699930|
|ROS|+.010515 [−.002650,.023391]|.118788121|+.093105 [.066602,.119579]|.000699930|

Dynamic 的独立七项族也应注明。

|比较对象|CF Dynamic−对照|CF p_H|ZsRE Dynamic−对照|ZsRE p_H|
|---|---:|---:|---:|---:|
|Random|+.149172|.000699930|−.004562|.759524048|
|Fixed|+.001054|.895310469|+.067044|.000699930|
|LGA|+.322280|.000699930|+.139559|.000699930|
|CT|+.066730|.000699930|+.065817|.000699930|
|FiDAL-down@1|+.253315|.000699930|+.164616|.000699930|
|WilKE|+.060366|.000699930|+.068294|.000699930|
|ROS|−.024781|.005599440|+.064647|.000699930|

主集六对 Dynamic−Static 为 CF −.035296 [−.051712,−.019450]，未校正 p=.000099990，ZsRE −.028458 [−.052604,−.004945]，p=.019998000。由未舍入差值计算，ZsRE Static−Dynamic 为 +.028458，三位小数应为 +.028，直接用 .319−.290 会出现 +.029 的双重舍入。

#### 必须补充的历史证据层级

原始 `results/phase21_oprank/FREEZE_MANIFEST.json` 将 Dynamic OpRank-AllL 列为主方法，Static 为 source-of-gain control，冻结模型为 GPT-J、LL、QW，比较族包含八个对象，额外包含有监督的 Strong-Fixed。后来的七项族不能追溯称为当时预先指定的确认性统计协议。

原始 Dynamic 的八项 Holm 结果直接来自 `oprank_complete_report.json`。

|原始对照|CF Δ [95% CI]|CF p_H8|ZsRE Δ [95% CI]|ZsRE p_H8|
|---|---:|---:|---:|---:|
|Strong-Fixed|−.014966 [−.029077,−.000524]|.089791|−.141016 [−.172625,−.109116]|.000800|
|Native|+.011417 [−.001756,.024889]|.092991|+.082373 [.055797,.108321]|.000800|
|Random|+.155959 [.130611,.181363]|.000800|−.004358 [−.034709,.025878]|.775122|
|CT|+.067916 [.050741,.085098]|.000800|+.063833 [.034523,.093562]|.000800|
|WilKE|+.061051 [.045052,.077348]|.000800|+.058977 [.032255,.085697]|.000800|
|FiDAL|+.193888 [.168160,.217295]|.000800|+.137605 [.107217,.167896]|.000800|
|LGA|+.215537 [.193555,.238483]|.000800|+.126384 [.101298,.150482]|.000800|
|ROS-Unit-AllL|−.013856 [−.026352,−.001595]|.083992|+.061134 [.038075,.083791]|.000800|

Strong-Fixed 使用 20 条带标签校准编辑的全层扫描，原始 CF 得分 .674593、ZsRE .462612。该结果能直接支持实践建议，小规模有监督校准在某些分布上很有价值。必须清晰区分原套件与现套件，不能跨套件把 .462612 与 .337 作正式配对比较。

### 2.7 Table 6 — 18 个逐面板实测摘要

P 为 Shuffle−全层均匀，M 为全局匹配，W 为关系内匹配，U 为固定频率最大指派增益，L_eff 为频率熵的指数。M 和 W 带共享请求 bootstrap 95% CI。双侧检验使用 9,999 次相同的全局均匀排列、seed 42、关于精确置换期望的绝对偏差、加一校正、18 项 Holm。

|面板|L_eff|P|M [95% CI]|W [95% CI]|U|p_H|
|---|---:|---:|---:|---:|---:|---:|
|DS/R CT|9.72|+.099|−.005 [−.046,.036]|+.006 [−.026,.035]|.211|1|
|DS/R WilKE|5.18|+.146|−.007 [−.039,.024]|−.015 [−.039,.011]|.137|1|
|DS/R FiDAL|2.34|+.039|−.030 [−.080,.021]|−.001 [−.033,.030]|.205|1|
|DS/AE CT|9.72|+.164|+.010 [−.021,.040]|+.013 [−.012,.038]|.158|1|
|DS/AE WilKE|5.18|+.111|+.041 [.005,.077]|+.033 [.0001,.060]|.184|.7548|
|**DS/AE FiDAL**|**2.34**|**−.189**|**+.037 [−.005,.077]**|**+.018 [−.008,.040]**|**.149**|**1**|
|LL/R CT|9.60|+.078|+.016 [−.018,.052]|+.017 [−.012,.042]|.176|1|
|LL/R WilKE|7.79|+.070|−.032 [−.075,.012]|−.019 [−.050,.013]|.196|1|
|LL/R FiDAL|3.12|−.180|−.032 [−.072,.009]|−.006 [−.026,.016]|.186|1|
|LL/AE CT|9.60|−.094|+.006 [−.038,.052]|−.006 [−.044,.032]|.283|1|
|LL/AE WilKE|7.79|−.140|−.001 [−.048,.049]|+.004 [−.032,.040]|.339|1|
|LL/AE FiDAL|3.12|−.355|+.035 [.001,.071]|+.023 [−.003,.046]|.083|.2538|
|QW/R CT|11.74|+.119|+.019 [−.015,.054]|+.014 [−.018,.045]|.174|1|
|QW/R WilKE|6.27|+.146|−.034 [−.071,.001]|−.021 [−.049,.010]|.143|.9504|
|QW/R FiDAL|7.60|+.100|−.010 [−.053,.032]|−.006 [−.040,.027]|.191|1|
|QW/AE CT|11.74|+.167|+.001 [−.041,.039]|−.008 [−.041,.026]|.169|1|
|QW/AE WilKE|6.27|+.222|+.001 [−.035,.036]|+.005 [−.023,.032]|.103|1|
|QW/AE FiDAL|7.60|+.126|+.036 [−.003,.074]|+.030 [.004,.051]|.206|1|

DS/AE FiDAL 的实际来源为 CF-Scan 观察 .271104、Shuffle .234217、M=.036886、W=.017755、U=.149220。未经校正的双侧 p=.0913，Holm 后为 1。对应 CF-Conf 为 .267182−.228975=.038207。两者点估计相近，扫描的单面板区间跨零，不能称两次独立显著复现。

逐模型、定位器的 AE−R 匹配差和置信区间如下。

|模型|CT|WilKE|FiDAL|
|---|---:|---:|---:|
|DS|+.014667 [−.030290,.059685]|+.048813 [.004554,.091083]|+.067095 [.009391,.122626]|
|LL|−.010130 [−.063398,.043306]|+.030947 [−.034937,.096492]|+.066545 [.019399,.111165]|
|QW|−.018728 [−.070947,.031030]|+.034721 [−.007216,.082471]|+.045978 [.007801,.083142]|

18 面板宏平均 P=.035037 [.014053,.057250]，M=.002761 [−.007728,.012862]，W=.004439 [−.002983,.011083]，U=.182849。U 重新求解 2,000 次最大指派，bootstrap 2.5–97.5% 范围为 [.158105,.195693]。关系内 U=.119790。所有面板 Holm 后 0/18 显著，最小 .2538。

若补充材料需要 P 和 U 的单面板区间，按每行 CT / WilKE / FiDAL 顺序列出，U 为重抽样最优值范围。

|组合|P 的三个 95% CI|U 的三个 95% 范围|
|---|---|---|
|DS/R|[.070,.129] / [.101,.189] / [−.012,.089]|[.155,.246] / [.089,.172] / [.155,.245]|
|DS/AE|[.129,.199] / [.073,.151] / [−.254,−.123]|[.107,.201] / [.120,.213] / [.105,.198]|
|LL/R|[.051,.107] / [.044,.095] / [−.255,−.109]|[.130,.218] / [.141,.235] / [.140,.226]|
|LL/AE|[−.144,−.041] / [−.189,−.093] / [−.415,−.296]|[.215,.333] / [.270,.367] / [.044,.121]|
|QW/R|[.093,.147] / [.116,.177] / [.064,.138]|[.125,.224] / [.094,.182] / [.135,.229]|
|QW/AE|[.133,.202] / [.185,.259] / [.076,.178]|[.122,.214] / [.067,.141] / [.139,.261]|

### 2.8 额外核验和可直接补入 Table 2 的数字

|方法|主集 CF|主集 ZsRE|十组 CF|十组 ZsRE|
|---|---:|---:|---:|---:|
|Dynamic|.641195|.290128|.630667|.294364|
|Static|.676491|.318586|.668349|.268170|
|Simplified|.665389|.257144|.675036|.264076|
|Max-Mean|.676491|.271948|.677462|.275447|
|Scan-best|.667690|.260938|.667690|.260938|

现稿 Table 2 已有 Simplified，缺失的是 Max-Mean。此次额外补算了 Max-Mean 的主参考集，无须保留横杠。其主集 CF 六对选层为 2/7/1/24/6/7，与 Static 完全一致，ZsRE 为 2/22/1/23/6/7。十组 Max-Mean−Static 为 CF +.009113 [.001908,.017111]、ZsRE +.007277 [−.004638,.019832]。Full−Simplified 为 CF −.006687 [−.016804,.003130]、ZsRE +.004093 [−.009006,.017451]。选择规则不具备可证明的统一优势。

Table 14 的 C0 Quad 确实无法补齐。CF 缺 DS/AE L13、17、22 的 133、169、105 个端点，共 407 个。ZsRE 缺 DS/AE L16 的 192 个和 QW/AE L12 的 165 个，共 357 个。应保留缺失符号并写明原因。

Figure 3 的 Ferrari 333 SP 案例来自 `cf_sealed_4628`，LL/R 在 L1 和 L4 的 H 分别为 .908498 和 .750000，Eff、Gen 均为 1，Loc 分别为 .714286、.428571，可以直接加入图注，明确这是开发集示例。

### 2.9 复算核心逻辑，供只读复核

```python
# H shape (n, L), picks shape (n,), static_layer is scalar
# Missing alternative edits are represented by NaN.
A = H[:, picks]
d = np.diag(A)
v = H[:, static_layer]
assert np.isfinite(d).all() and np.isfinite(v).all()
D, V = d.mean(), v.mean()
q_lo = np.nan_to_num(A, nan=0.0).mean()
q_hi = np.nan_to_num(A, nan=1.0).mean()
F = (q_lo - V, q_hi - V)
M = (D - q_hi, D - q_lo)
assert np.isclose(F[0] + M[1], D - V)
assert np.isclose(F[1] + M[0], D - V)

# One common request bootstrap draw, with pair-specific mask
w = request_counts[eligible].astype(float)
w /= w.sum()
p = w @ np.eye(H.shape[1])[picks]
q_lo_b = (w @ np.nan_to_num(H, nan=0.0)) @ p
q_hi_b = (w @ np.nan_to_num(H, nan=1.0)) @ p
D_b, V_b = w @ d, w @ v

# Restricted permutation, with the incomplete columns fixed
ok = np.isfinite(H).all(axis=0)[picks]
u = w * ok
mass = u.sum()
if mass > 0:
    u /= mass
    M_star = mass * (u @ d - u @ np.nan_to_num(A) @ u)
else:
    M_star = 0.0
F_star = D_b - V_b - M_star
```

所有报告中的新增数字均由已有缓存或实际源码、PDF 直接核验。没有以推测值替代缺失实验。

## 3. 逐意见分流与最终轮取舍

### Condition C 的正式裁决

项目的 Condition C 是连续两轮边际收益明显不足。若只看 Overall，提前停止完全合理，尤其上一轮导师已经明确提出 R4 仍为 3.50 时应考虑停止。但本轮刚发现的全局缺失值界限、历史八项族以及 LL/FiDAL 的双编辑器方向差异，构成了新的实证增量。基于此，我建议使用剩余最后一轮，限制为一次整合、一次排版验收、一次独立盲审。此后即使仍为 3.50，也不再通过同一批结果堆叠审稿轮次。

三位评审中 A、B 的 Presentation 已经是 4.0，C 是 3.5。目标应是让 C 达到 4.0 并保住 A/B 的 4.0，同时主要争取 Soundness。若一位审稿人升到 4.0，Overall 均值为 3.67，两位为 3.83，三位为 4.00。这是评分算术，不是概率预测。没有足够数据估计独立盲审的实际升分概率。

|评论|裁决|最终处理|
|---|---|---|
|A W1/E1/Q1，B M1/N1/Q1，C W1/N1/Q1|部分采纳，最高优先级|保留准确 3/36，新增全范围界限、LL/FiDAL 双编辑器反例、共同支持敏感性，明确未获得代表性独立复现。|
|A Q2，B Q2|采纳|18 扫描面板精确结果压缩进 Table 6，至少直接列出 DS/AE FiDAL 的 .036886。|
|A Minor 1/Q3，B M5/Q5，C Minor 3|完全采纳|Table 7 重命名，新增固定层相关及双中心化，报告恒定向量处理。|
|A Opt 2，C N2/Q2|采纳可识别部分|发表十组全局识别界限、主集精确分解和受限置换复核。明确交叉端点缺失。|
|B Minor 1–2/Q8|完全采纳|83.7%=75.8%+7.9%，补充零转移三项 score-sum。|
|A W4/Opt 4，B M4/N3，C W3/Q4|部分采纳|改成 prefix stability，给出初错提示保留界限。没有预测字符串，不能报告纠错率。|
|B M2/N4/Q3，C Q6|完全采纳|恢复原始八项冻结协议和 Static 对照身份，分离现行七项族、事后模型套件和十组敏感性。|
|A W2/Q4，C W2|完全采纳|将 OpRank 定位为更新规则探针和低在线开销基线，投票为历史规则，Max-Mean 为探索性选择。|
|A Minor 2，C Table 2|完全采纳|将已有 Simplified 与新增 Max-Mean 放进探索性组，主集列前置。|
|A Minor 3，B Minor 4|完全采纳|报告配对差和 CI，明确没有等效性界值。|
|A W3/E3/Q5，B M3/Q6，C Q5|部分采纳|收缩到跨编辑器配置迁移和选择信号，拒绝对最终编辑失败机制作因果归因。|
|A E2/W5，B N2，C Opt 1|部分采纳|保留统一候选域、相对深度、已有消融及 C0 Quad 缺失披露。拒绝用缺失数据补成全量对照。|
|A Q6|暂缓|不构建事后预测参考组质量的分类器。10 组不足以支持可靠的无标签质量判别规则。|
|A Q7，C W5/Q3|完全采纳|结论明确评估、复用、验证三个层次。|
|B Minor 3、5、6、7|采纳|区分随机基准、目标重选层、并列敏感性和来源→执行编辑器。|
|A Minor 4–6|采纳|拆分时间线，补 CT 噪声、投影精度、目标答案生成及预计算前提，不增加独立表。|
|C W4、英文 Minor 1–5|完全采纳|重写摘要、§6.2–6.3，前置诊断主线。|
|C Figure 1–4、Table 1–4|采纳|补末层特殊性、负匹配解释、Ferrari 实际结果、成本前提、表头和图注。|
|A Opt 1、3、5、6，B Opt 1–6，C Opt 2–6|本轮明确暂缓|不新训练预测器，不开展同主体负探针前向计算、超参数干预、新随机编辑、跨规模模型、r-ROME 全扫描或端到端计时。已有缓存不能支撑这些完整实验，且会偏离最终轮的诊断主线。|

**优先级原则**：先保证统计定义和证据层级正确，再加入能够改变读者理解的结果，最后处理视觉平衡。不得为了增加一项较弱的附录控制而挤掉 3/36、冻结历史、方向变化、真实失败反例或方法适用边界。

## 4. 逐文件精确 Drop-in 修改方案

以下均为建议替换文本，未修改原文件。行号按当前源码，PDF 行号用于定位。英文均可直接进入现有宏体系。正文只保留必要数字，精确复核值由第 2 节提供。

### 4.1 `abstract.tex` — 整段替换

保留两问，删除过早出现的复杂深度术语，将 OpRank 转为检验复用假设的工具。

```latex
Can a knowledge editor reuse a layer across requests, and can another editor reuse that layer?
We investigate both questions through 19,600 independent rank-one edits on 100 \textsc{CounterFact} requests across three 7--8B models.
A frequency-preserving shuffle separates the benefit of favoring useful layers from that of assigning them to particular requests.
On this scan, three dynamic localizers gain only $0.003$ on average from request matching, with substantial variation across editor configurations.
Transferring layers selected from \textsc{ROME} outcomes to single-layer \aedit costs $0.154$ on held-out relations.
We use \oprank, an unlabeled probe of the editor's update rule, to test whether useful layer preferences can be estimated before editing.
Offline voting approaches supervised scan calibration on held-out \textsc{CounterFact}.
On \textsc{ZsRE}, stable votes can favor a poor layer, and changing layer frequencies accounts for most of the observed advantage of dynamic selection across additional reference sets.
```

预算为约 145–155 英文词，控制在现有摘要约 25 个排版行内。若超出，删除最后一句中的 `across additional reference sets`，在 §6 明确其探索性身份。

### 4.2 `intro.tex`

开头 Ferrari 引入、两个复用问题保留。将第一次报告匹配收益的句子改为：

```latex
On this scan, three dynamic localizers gain $0.003$ on average from matching, although the gains differ across editors and localizers.
```

末尾两段替换为：

```latex
Can we estimate these preferences before fitting an answer?
We use \textbf{\oprank} as a diagnostic probe of rank-one updates.
It measures how the editor's input factor responds to the same subject across contexts and to other subjects.
Its offline variant, \textbf{\opstatic}, lets 20 unlabeled prompts vote for one reusable layer.

The proxy ranks layers much better by their average editing quality than it ranks requests at a fixed layer.
On held-out \textsc{CounterFact}, even a simplified probe approaches supervised scan calibration.
On \textsc{ZsRE}, stable votes can favor a layer that changes many existing output prefixes.
Together, these findings motivate separate tests of request matching, cross-editor transfer, and agreement between a proxy and the evaluation objective.
```

Figure 1 图注末尾增加，用来替换已有重复的面板说明：

```latex
Final-layer scores vanish under our subject-position fitting protocol, which leaves no subsequent attention block (App.~\ref{app:emp}).
```

保留“under our protocol”限定。删除任何普遍末层规律暗示。

### 4.3 `related.tex` 和 `formulation.tex`

Related 第二段 Hase 前增加一句，压缩后面重复的解释：

```latex
Comparing a dynamic selector with a preset layer conflates its preference for particular depths with its ability to match those depths to requests.
```

Hase 后改成：

```latex
We measure the value of the resulting assignment directly by preserving the selector's layer frequencies and changing which requests receive them.
```

Formulation 公式（1）至（3）保持不变。Static/Dynamic Oracle 段末一句替换为：

```latex
Holding the observed layer counts fixed gives a complementary measure of assignment quality.
```

### 4.4 `empirical.tex` — 保留前三项发现，把外推风险写在首次出现的位置

Finding 2 小标题使用：

```latex
\paragraph{Finding 2: Small average matching gains conceal heterogeneous effects.}
```

式（5）之后至 Finding 3 前建议替换为：

```latex
We call the observed score minus this expectation \emph{request matching}.
A negative value means that random reassignment improves the score.
The shuffled score minus uniform selection measures \emph{layer preference}.

Across the 18 scan panels, matching averages $+.003$ ($95\%$ CI $[-.008,.013]$), while the mean absolute panel effect is $.020$ (Figure~\ref{fig:swap_decomp}b).
The signed mean combines negative matching for \textsc{ROME} and positive matching for \aedit.
This contrast weakens without \textsc{FiDAL} and varies between the two request cohorts (App.~Table~\ref{tab:app_f2}).

An assignment chosen with access to editing outcomes gains $.183$ over the same shuffle.
This in-sample bound shows that the observed outcomes allow much better assignments, although their predictability remains open.
For \textsc{WilKE}, restricting search to the first half of the model accounts for approximately $69\%$ of its layer preference.
```

如果希望保留明确的编辑器均值，把第二段第三句换成：

```latex
Matching averages $-.013$ for \textsc{ROME} and $+.018$ for \aedit.
```

Finding 3 后半段建议：

```latex
Selecting a layer on nine relations and evaluating on the tenth, we find that transferring \textsc{ROME}'s layer to \aedit costs $.154$ on average ($95\%$ CI $[.029,.240]$).
Llama-3.1 shows the largest loss, from $.558$ to $.219$.

Excluding layers 0--3 before selection reduces the mean loss to $.046$.
The reverse transfer costs considerably less on average, although the interval for the directional contrast includes zero.
Sharing the \aedit-selected layer remains competitive with separate calibration (App.~Table~\ref{tab:app_depth}).
These comparisons concern the complete editor configurations, including their different fitting procedures.
```

Figure 2 图注可用 `Negative matching favors the shuffle.`，若正文已出现则无须重复。Table 1 的 LGA 解释只加一句：

```latex
\textsc{LGA} is sensitive to its gradient filter and can select low-scoring layers (App.~\ref{app:exp}).
```

避免没有逐层证据时声称所有低分均由 IQR 过滤导致。

### 4.5 `method.tex` — 不改任何冻结规则或数学公式

首段首句替换为：

```latex
We ask whether an editor's input factor can reveal which layers are worth reusing.
\oprank probes this factor before fitting the target answer (Figure~\ref{fig:oprank_framework}).
```

保留原文关于 v、d 逆缩放不变性的限定。将 §5.3 的解释首句和结尾分别改为：

```latex
We use \textbf{\opstatic} as a lightweight offline baseline when all-layer editor factors are available.
Each of 20 unlabeled reference prompts votes for its highest-scoring layer under Eq.~\eqref{eq:oprank}.
```

```latex
Plurality voting favors frequent first-place finishes.
We retain this originally specified control and compare it with maximizing the mean proxy score, which rewards consistently high scores across reference prompts.
Neither aggregation rule directly optimizes the editing outcomes in Eq.~\eqref{eq:opt_static}.
```

Figure 3 caption 建议整段替换，不改图源：

```latex
\caption{Probing layer reuse on Llama-3.1/\textsc{ROME}.
\textbf{(a)} The input factor scores responses before target fitting.
\textbf{(b)} Offline voting chooses L1 and dynamic scoring chooses L4 for the Ferrari example from \textsc{CF-150}.
\textbf{(c)} After fitting the requested answer, the two edits score $.908$ and $.750$, respectively.}
```

### 4.6 `evaluation.tex` — Table 2 全表重组

现有第 1–34 行，建议将主参考组放在左边，十组放在右边。无参考组策略使用同一对数字，右边以 em dash 表示与主列相同，ROS 使用 `n/a` 表示未评估。去掉不必要的粗体竞争。此布局保留所有原策略，增加 Max-Mean，取消原来的独立 ROS 分组以抵消一行。

```latex
\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcccc@{}}
\toprule
& & \multicolumn{2}{c}{\textbf{Main reference set}}
& \multicolumn{2}{c}{\textbf{Ten additional sets}} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
\textbf{Policy} & \textbf{Selection rule} & \textbf{CF} & \textbf{ZsRE} & \textbf{CF} & \textbf{ZsRE} \\
\midrule
\multicolumn{6}{@{}l}{\textit{Reference-independent comparisons}} \\
\textsc{Random} & One draw per request and pair & .492 & .295 & --- & --- \\
\fixed & Preset L5/L6 & .640 & .223 & --- & --- \\
\textsc{Scan-best} & 100 labeled CF requests, all layers & .668 & .261 & --- & --- \\
\textsc{LGA} & 20 labeled edits & .319 & .151 & --- & --- \\
\textsc{CT} & Corrupted prompts & .574 & .224 & --- & --- \\
\textsc{FiDAL} & \texttt{down@1} Fisher probing & .388 & .126 & --- & --- \\
\textsc{WilKE} & \textsc{ROME} trial edits & .581 & .222 & --- & --- \\
\midrule
\multicolumn{6}{@{}l}{\textit{Reference-based policies}} \\
\textsc{ROS} & Standardized response margin & .666 & .225 & n/a & n/a \\
\textsc{Static-CT} & Offline CT voting & .630 & .171 & .582 & .195 \\
Dynamic \oprank & Per-request scoring & .641 & .290 & .631 & .294 \\
\opstatic & Per-editor voting & .676 & .319 & .668 & .268 \\
\midrule
\multicolumn{6}{@{}l}{\textit{Exploratory alternatives}} \\
\textsc{Simplified} & Bare key with editor-specific scale & .665 & .257 & .675 & .264 \\
\textsc{Max-Mean} & Highest mean proxy score & .676 & .272 & \textbf{.677} & .275 \\
\textsc{Share ROME} & Reuse the \textsc{ROME} vote & .562 & .288 & .541 & .160 \\
\textsc{Share AE} & Reuse the \aedit vote & .618 & \textbf{.357} & .624 & \textbf{.337} \\
\bottomrule
\end{tabular*}
\caption{Held-out $H\uparrow$ averaged equally across six model--editor pairs.
Each reference set contains 20 unlabeled prompts.
The ten-set means reuse the same test requests.
Dashes repeat the main-column score and n/a indicates unavailable results.
Comparisons and reference sensitivity appear in App.~Tables~\ref{tab:app_cells} and~\ref{tab:app_ten_set_zsre}.}
\label{tab:main_results}
\end{table*}
```

主集 CF 的 Static 和 Max-Mean 实际相等。若保留粗体规则，应同时加粗二者的 .676，并在图注明确 bold marks column maxima。更推荐四列全部取消粗体，通过分组和正文解释避免读者把探索性赢家误读为冻结方法。`` 不应出现在实际 LaTeX 源码中。

### 4.7 §6.1 — 第 36–44 行

保留原数据集引文和 eligibility 数字，替换其余说明：

```latex
The reference prompts choose a layer.
A separate set of held-out requests evaluates that choice.
We use 200 new subjects per benchmark, with 187 eligible \textsc{CF-Conf} requests on DeepSeek and 200 in every other model--dataset cell \citep{meng2022locating,levy2017zero,wang2024easyedit}.

The original protocol specified Dynamic \oprank and its offline voting control before confirmation.
We subsequently finalized the present model suite after examining results that included GPT-J.
The main reference set retains the original 20 prompts.
Ten additional disjoint sets of 20 assess sensitivity on the same test requests (App.~\ref{app:exp}).

\textsc{CF-Conf} measures neighborhood specificity on other subjects.
\textsc{ZsRE-Conf} measures whether the model preserves its existing output prefixes on two other prompts about the edited subject, including initially incorrect answers.
```

这里不用 `confirmatory evidence` 概括现行三模型套件。建议使用 `original protocol`、`main-reference evaluation`、`exploratory sensitivity` 三个稳定名称。

### 4.8 §6.2 — 第 48–89 行整体重写

本节是 Round 5 最重要的正文重构。保留 Table 3 浮动体与标签，将下列文字按段落放在其前后。

```latex
\paragraph{Matching depends on the panel.}
Only three of 36 held-out panels for the original localizers support every reassignment, all on DeepSeek/\aedit.
There, \textsc{FiDAL} gains $+.038$ on \textsc{CF-Conf}, close to its scan estimate of $+.037$ (App.~Table~\ref{tab:app_f2}).
The available panels cannot establish replication across the full suite.

Incomplete panels can still constrain the sign of matching.
On Llama-3.1/\textsc{FiDAL}, every completion of the missing \textsc{CF-Conf} scores in $[0,1]$ gives negative matching for \textsc{ROME} and positive matching for \aedit.
The pattern differs on Qwen3, where \aedit matching is negative (App.~\ref{app:emp}).

\paragraph{Offline reuse works well on CounterFact.}
Across ten additional reference sets, per-editor voting and supervised \textsc{Scan-best} both average $.668$ on \textsc{CF-Conf} (Table~\ref{tab:main_results}).
Their paired difference is small, although we did not specify an equivalence margin.
A simpler probe and mean-score aggregation are also competitive.

\paragraph{Reference prompts can reverse the comparison.}
On \textsc{ZsRE-Conf}, offline voting leads Dynamic \oprank on the main reference set but trails it on every additional set.
The reversal is concentrated in Llama-3.1/\textsc{ROME}, where nine additional sets select L1 in place of the main set's L23 (Table~\ref{tab:zsre_case}).

\paragraph{What does dynamic selection gain?}
We apply the frequency-preserving comparison from Finding~2 to \oprank itself.
Across the ten additional sets, dynamic selection gains $+.026$ on \textsc{ZsRE-Conf}.
Even allowing every missing reassignment score to range from zero to one, changing layer frequencies explains at least $65\%$ of this observed gain (App.~Table~\ref{tab:app_ten_set_zsre}).
```

Table 3 后使用：

```latex
\paragraph{Stable votes can miss the evaluation objective.}
Spillover probes other subjects, while \textsc{ZsRE} rewards stable output prefixes on other prompts about the edited subject.
A layer can therefore score well on the probe while changing these prefixes.
Moving from L1 to L23 improves both prefix retention and generalization (Table~\ref{tab:zsre_case}).
Most of the additional retained prefixes come from prompts answered incorrectly before editing (App.~Table~\ref{tab:app_submetrics}).

The evaluation objective also matters.
The voting deficit narrows from $.026$ under the harmonic score to $.005$ under arithmetic averaging.
A deficit remains when locality is omitted, so prefix stability alone cannot explain the reversal (App.~Table~\ref{tab:app_six_obj}).
```

如果只允许一个额外句子处理 84%，推荐放入 Table 3 caption，而非恢复正文中的密集数字。

```latex
Llama-3.1/\textsc{ROME} accounts for $83.7\%$ of the six-pair net decline from the main-set score to the ten-set mean, including $75.8\%$ from nine L1 selections and $7.9\%$ from one L2 selection.
```

更节省篇幅的 Table 3 caption 为：

```latex
\caption{Llama-3.1/\textsc{ROME} on \textsc{ZsRE-Conf}.
Votes and $\bar S$ use 200 additional reference prompts.
The remaining columns evaluate 200 separate test edits per layer.
This pair accounts for $83.7\%$ of the main-to-ten-set decline (App.~Table~\ref{tab:app_ten_set_zsre}).}
```

将 75.8% 和 7.9% 放到 Table 10(c)，正文仅保留一个百分数。Table 8 的零转移、ROS 的 p、删除 Llama、共享策略的多个 CI 完整保留在附录，不再在同一正文段落逐项列举。

### 4.9 §6.3 — 第 112–126 行整体替换

```latex
\paragraph{The probe captures layer preferences.}
On the scan, the correlation between mean proxy scores and mean editing quality across layers is $.799$.
At a fixed layer, the correlation across requests averages only $.060$ (App.~Table~\ref{tab:app_layer_val}).
Thus the clearest signal concerns which layers tend to work well for an editor.

\paragraph{Response scale guides selection.}
We hold the final editor fixed to \aedit and vary the probe's direction and response scale (Table~\ref{tab:mech_summary}).
With a bare-key direction, replacing unit response with the layer mean improves $H$ by $.260$ on \textsc{CF-Conf} and $.215$ on \textsc{ZsRE-Conf}.
At a fixed scale, the benefit of the projected direction remains uncertain.

\paragraph{Simple depth trends recover much of this signal.}
We compare all layers ($\mathcal C_0$), layers from L4 onward ($\mathcal C_1$), and interior layers excluding the final block as well ($\mathcal C_2$).
On interior layers, a quadratic fit to the reference responses approaches the measured layer means on \textsc{CounterFact} and exceeds them on \textsc{ZsRE} (App.~Table~\ref{tab:app_depth_scale}).
This control still uses editor-specific responses.

Across both editors, \textsc{Simplified} performs competitively with the full probe (Table~\ref{tab:main_results}).
The evidence identifies information used for selection.
It leaves open how value fitting, regularization, and downstream propagation determine whether the resulting edit succeeds.
```

Table 4 header 将 `CF`、`ZsRE` 改为 `CF $H\uparrow$`、`ZsRE $H\uparrow$`。图注补一句 `Layer-mean scaling is competitive with native scaling on both datasets.`，用它替换部分附录索引。删除原始关于 null-space projection 和 ridge denominator 共同导致早层实际失败的直觉句。

若排版允许，保留下面一句作为连接 Table 7 与 Table 14 的补充：

```latex
Removing quadratic depth trends reduces the interior-layer correlation from $.788$ to $.182$.
```

### 4.10 §6.4 和 `conclusion.tex`

效率段前提已经基本正确，建议保留。最后一句改为：

```latex
These comparisons assume shared, precomputed all-layer factors and exclude their construction and the subsequent edit.
```

Conclusion 整体替换如下，直接面向实践者，避免恢复方法宣传式结论。

```latex
Layer reuse depends on both the editor and the evaluation objective.
On our complete scan, small average matching gains coexist with substantial differences across localizers and editors.
Transferring a layer selected for another editor can also be costly, particularly at early depths.

We draw three practical lessons.
First, evaluate dynamic localizers against frequency-preserving shuffles and test transfer in both directions.
Second, when all-layer factors are available and requests come from a familiar distribution, offline selection offers a low-online-cost baseline worth comparing with a preset layer.
Third, when the editor, prompt distribution, or evaluation objective changes, validate candidate policies on a small labeled sample.
Stable votes alone cannot tell practitioners whether to reuse a shared layer, select separately for each editor, or localize each request.
```

标题目前已经是 `Diagnosing Layer Reuse in Rank-One Knowledge Editing`，无需更换。

### 4.11 `limitations.tex`

第一段增加或替换原有 coverage 解释：

```latex
Complete reassignment was available for three of 36 original-localizer panels on held-out requests.
Other panels lack alternative request--layer edits, and coverage depends on the layers selected by the evaluated policies.
Bounds and common-support analyses describe the observed requests but do not establish representative cross-editor replication.
```

第三段加入：

```latex
Our cached \textsc{ZsRE} outcomes record prefix retention without identifying which changed predictions became correct.
```

保留原有模型套件事后选择、输出向量拟合混杂及因子构建成本限制。不要声称缺失完全随机或三定位器已在所有模型上复现。

### 4.12 `appendix.tex` — 精确补丁

#### App. A 排名与匹配

第 20–25 行末增加：

```latex
The exploratory \textsc{Max-Mean} rule selects the layer with the highest mean $S_\ell$ over the same reference prompts, breaking exact ties by the lowest layer index.
```

第 36 行后增加新段，建议与 App. C 共同支持讨论相邻：

```latex
\paragraph{Incomplete reassignment support.}
Let $K$ index the observed entries of $A_{ij}$ and let $Q$ denote the global shuffle expectation.
Since $0\leq H\leq1$, its sample bounds are
$Q_-{=}n^{-2}\sum_{(i,j)\in K}A_{ij}$ and
$Q_+{=}Q_-+1-|K|/n^2$.
For dynamic score $D$ and static score $V$, the frequency contrast lies in $[Q_--V,Q_+-V]$ and matching lies in $[D-Q_+,D-Q_-]$.
We compute bounds per pair and reference set before averaging.
They describe missing-outcome uncertainty separately from request sampling uncertainty.
```

如担心 `Q_--V` 的数学排版，实际落地使用 `{Q_{-}}-V` 和 `{Q_{+}}-V`。

#### App. B 实现细节

现有 CT 句替换为：

```latex
\textsc{CT} adds Gaussian noise with standard deviation three times the population standard deviation of the subject embeddings (10 samples, seed 42).
For each centered 10-block restoration window, clipped at model boundaries, it takes the largest recovery across subject positions in the clean model's top next-token probability.
```

在投影描述之后补充：

```latex
We accumulate second moments in FP32 and use a symmetric eigendecomposition, retaining eigenvectors whose absolute eigenvalues are below $.02$.
```

目标答案来源补一句：

```latex
\textsc{CF-Conf} uses the supplied replacement string.
For \textsc{ZsRE-Conf}, we flatten supplied aliases, normalize whitespace, and remove case-insensitive duplicates.
```

数据时间线段用以下文字替换原本笼统的规则冻结表述：

```latex
The original evaluation specified Dynamic \oprank as the focal policy and offline voting as a control, using GPT-J, Llama-3.1, and Qwen3.
Its eight-comparator family included the preset and a supervised layer calibrated on 20 labeled requests per model and editor.
Against this calibrated baseline, Dynamic \oprank scored $.660$ versus $.675$ on \textsc{CF-Conf} ($p_{\rm H}{=}.090$) and $.322$ versus $.463$ on \textsc{ZsRE-Conf} ($p_{\rm H}{<}.001$).
The present model suite, seven-comparator reanalysis, additional reference sets, and alternative objectives were determined subsequently.
```

原套件、历史 GPT-J、四模型平均的旧数字可保留一行或移到 Table 9 development 区域。明确 `Strong-Fixed`、`Fixed`、`Scan-best` 是预算和含义均不同的三个基线。

第 75–85 行统计协议更新：

```latex
For each two-way draw, we resample ten reference-set indices and the union of 200 test IDs jointly across policies and pairs, renormalize within each pair's eligibility mask, and average pairs equally (10,000 draws, seed 202761, prepared test order).
Held-out global reassignment intervals use sorted case IDs and seed 4904.
Scan matching uses seed 202752 and the two-sided conditional permutation tests use 9,999 draws with seed 42.
```

```latex
For the present main-reference comparisons, we apply Holm correction separately within each dataset and focal policy across \textsc{Random}, \fixed, \textsc{LGA}, \textsc{CT}, \textsc{FiDAL}, \textsc{WilKE}, and \textsc{ROS}.
We use 10,000 two-sided paired sign flips with one shared sign per request (seed 2027).
Dynamic versus static is a separate contrast.
```

第 85 行相关性定义整段替换：

```latex
For Table~\ref{tab:app_layer_val}, we recompute proxy ranks within each candidate domain and average correlations equally across model--editor pairs.
\emph{Layer-Mean} ranks layers by their request means.
\emph{Per-Request} ranks layers separately for each request.
\emph{Centered} first subtracts each layer's request mean from both variables, then ranks layers within each request.
\emph{Fixed-Layer} ranks requests separately at each layer and averages over layers.
\emph{Interaction} pools entries within each pair after removing both request and layer means and adding back the grand mean.
Spearman correlations use average ranks for ties and omit constant vectors.
We resample requests jointly across pairs and recompute centering and defined correlations in each draw.
```

保留原有 quadratic depth 回归定义。非恒定请求敏感性说明为 `The nonconstant subset is defined by the uncentered within-request correlations and indexed within each bootstrap draw.` 全体请求仍参与层均值的重估。

#### Table 5

把两类迁移损失行统一命名 `ROME $\to$ AE` 和 `AE $\to$ ROME`，源编辑器在前、实际执行在后。Table 5 caption 中原 `transferring ROME to AlphaEdit's layer` 改为 `AE-to-ROME transfer reduces Loc from .874 to .731`。保留按 H 选层后查看指标，与 Table 12 每个目标分别重选层的差异。

#### Table 6

保留 (a) 的 Overall、ROME、AE、CT+WilKE 四个主要行，现有分定位器三行可改成紧凑的九行面板区，每行列出同一模型和定位器的 R/AE 结果。建议表头：

```latex
\textbf{Model} & \textbf{Locator} & \textbf{Eff. L}
& \textbf{Pref. R/AE} & \textbf{M R/AE}
& \textbf{Within R/AE} & \textbf{U R/AE}
& \textbf{AE$-$R [95\% CI]} \\
```

九行数据直接取第 2.7 节。这样 18 面板只占九行，M 的各面板置信区间留在复核记录或补充材料。现有 (b) 不删。图注将 Holm 结果压缩为：

```latex
Across the 18 scan panels, adjusted permutation $p$ values are $.254$ for LL/AE FiDAL, $.755$ for DS/AE WilKE, $.950$ for QW/R WilKE, and $1$ otherwise.
```

更准确地保留四位 p 值 `.2538, .7548, .9504` 可避免 .9504→.950 的排版歧义。DS/AE FiDAL 在扫描中的 +.037 可以直接在九行表内找到。

App. C 建议加入以下正文，优先占用第 14 页右栏：

```latex
\paragraph{What incomplete panels establish.}
The held-out cache covers the policies evaluated and selected controls, leaving alternative request--layer edits unobserved.
Across all 18 panels, global matching lies in $[-.077,.058]$ on \textsc{CF-Conf} and $[-.087,.034]$ on \textsc{ZsRE-Conf}.
For Llama-3.1/\textsc{FiDAL} on \textsc{CF-Conf}, the corresponding bounds are $[-.277,-.037]$ for \textsc{ROME} and $[.016,.018]$ for \aedit.
After dropping the 99 requests assigned to the final layer, the signs persist on 101 requests.
Qwen3/\aedit instead yields $[-.149,-.004]$.
```

```latex
As a sensitivity check, for each model and localizer we retain requests whose selected layers have complete outcomes for both editors across the original eligible requests.
We shuffle within these common-support subsets ($99$--$183$ requests on CF and $102$--$191$ on ZsRE).
Mean matching is $+.001\,[-.005,.008]$ and $-.003\,[-.011,.006]$, respectively.
The subsets depend on observed coverage and need not represent the full panels.
```

第二段若拥挤可移除，只保留第一段的确定性界限和 3/36。这里的区间为 95% CI，必须与前段 bounds 标签清晰区分。

#### Table 7

不要横向再塞两列。保留当前六列，将 `Residual` 改为 `Centered`，新加两行 S↔H 的第二小节，使用以下两行及表头：

```latex
\midrule
\multicolumn{6}{@{}l}{\textbf{Fixed-layer and interaction diagnostics for $S_\ell$ and $H$}} \\
\textbf{Candidates} & \textbf{Valid layers}
& \textbf{Fixed-Layer [95\% CI]} & \textbf{Re-ranked}
& \textbf{Interaction [95\% CI]} & \textbf{Pairs} \\
$\mathcal C_0$ & 185/196 & $.060\,[.037,.083]$ & $.057$
& $.069\,[.035,.104]$ & 6 \\
$\mathcal C_2$ & 162/166 & $.053\,[.030,.075]$ & $.051$
& $.069\,[.031,.107]$ & 6 \\
```

替换原来很长的 caption：

```latex
\caption{Spearman correlations on the 100-request scan.
Centered ranks layers within requests after subtracting layer means.
Fixed-Layer ranks requests within layers.
Re-ranked excludes constant-outcome layers before recomputing proxy ranks.
Interaction removes both main effects (App.~\ref{app:exp}).
Shared-request intervals use 10,000 draws for layer means and depth controls, and 2,000 for centered, fixed-layer, and interaction correlations.}
```

原本 .083/.081 的非恒定请求敏感性结果放 App. B，删去图注上三个模型交叉编辑器相对优势的重复数字，避免图注继续扩张。

#### Table 8

保留 (b) 所有分母已修正的行。caption (a) 替换为：

```latex
\textbf{(a)} On 1,174 paired \textsc{CF-Conf} edits, the pooled score changes for $0\!\to\!+$ ($84$), $+\!\to\!0$ ($46$), and $+\!\to\!+$ ($814$) are $+70.5295$, $-37.5128$, and $+9.5824$, respectively.
The other 230 stay at zero.
Net zero transitions contribute $(70.5295-37.5128)/42.5992=77.5\%$.
```

caption (b) 或 App. B 加入：

```latex
Of the 112 additional prefixes retained at L23 relative to L1, at least 93 belong to prompts answered incorrectly before editing.
For a request with $c$ initially correct prompts and $k$ retained prefixes, the number of retained initially incorrect prefixes lies between $\max(0,k-c)$ and $\min(k,2-c)$.
```

不要把保留原错误前缀写成“错误答案保持正确”或“遗忘事实”。

#### Table 9

最经济方案是在 12 列主体后增加四行 Holm 矩阵，利用已有七个对照列，Static-CT 列用横杠，最后两列合并说明。无需新增浮动表。

```latex
\midrule
\multicolumn{12}{@{}l}{\textit{Main-reference Holm-adjusted $p$ values, seven comparators per row}} \\
CF & Static & .0007 & .0007 & .0007 & .0007 & .0007 & .0007 & --- & .1188 & \multicolumn{2}{c}{---} \\
CF & Dynamic & .0007 & .8953 & .0007 & .0007 & .0007 & .0007 & --- & .0056 & \multicolumn{2}{c}{---} \\
ZsRE & Static & .0888 & .0007 & .0007 & .0007 & .0007 & .0007 & --- & .0007 & \multicolumn{2}{c}{---} \\
ZsRE & Dynamic & .7595 & .0007 & .0007 & .0007 & .0007 & .0007 & --- & .0007 & \multicolumn{2}{c}{---} \\
```

严格沿用现有列次序 Random、Fixed、CT、WilKE、FiDAL、LGA、St.-CT、ROS。删除 caption 中仅单列 ROS 的句子。若第 16 页放不下四行，可用下面两句替代表格扩展，并保留所有七项信息：

```latex
For Static, $p_{\rm H}{=}.0007$ except against ROS on CF ($.1188$) and Random on ZsRE ($.0888$).
For Dynamic, the exceptions are Fixed ($.8953$) and ROS ($.0056$) on CF and Random ($.7595$) on ZsRE.
```

#### Table 10

新增 (d) 两行，使用 `Bounds` 与 `95% CI` 明确不同含义。建议替换原来 Table 10 大段 caption 中重复的分模型删除结果。

```latex
\midrule
\multicolumn{8}{@{}l}{\textbf{(d) Dynamic versus voting across ten additional sets}} \\
\textbf{Split} & \textbf{Complete}
& \multicolumn{2}{c}{\textbf{Dynamic$-$Static [95\% CI]}}
& \multicolumn{2}{c}{\textbf{Frequency bounds}}
& \multicolumn{2}{c}{\textbf{Matching bounds}} \\
CF & 0/60 & \multicolumn{2}{c}{$-.0377\,[-.0542,-.0220]$}
& \multicolumn{2}{c}{$[-.0810,.0023]$}
& \multicolumn{2}{c}{$[-.0400,.0433]$} \\
ZsRE & 14/60 & \multicolumn{2}{c}{$+.0262\,[.0055,.0470]$}
& \multicolumn{2}{c}{$[.0171,.0260]$}
& \multicolumn{2}{c}{$[.0002,.0090]$} \\
```

这里四位小数用于描述近似端点，正文推断比例必须用原始未舍入值。若希望印刷区间始终向外保守扩张，可以在图注注明 `Bounds rounded outward` 并按向下、向上规则重新显示，不能一边普通舍入一边声称向外取整。

建议 caption 后半段：

```latex
\textbf{(c)} The Llama-3.1/\textsc{ROME} contribution to the net decline comprises $75.8\%$ from L1 and $7.9\%$ from L2.
\textbf{(d)} Complete counts pair--set combinations with all reassignment outcomes.
Bounds permit every unobserved score in $[0,1]$.
On the main ZsRE reference set the exact frequency and matching contrasts are $-.0299$ and $+.0015$.
```

Table 10 保留删除 LL/R 后五对差异和 Max-Mean 的未校正 CI，因为它们直接约束正文主张。删除重复的 252/252 五组重叠子集统计是首选减负项，若保留则必须注明并非独立重复。

#### Tables 11–14 与 Figure 4

- Table 11 保留 C0 2×3 方向尺度对照、C1 去 LL 控制及 Full−T-only。若缩减，先删 rank-shift 的重复图注数字，保留实际转移路径。Bare/Mean 仍使用编辑器尺度，禁止称为完全无投影信息的裸键基线。
- Table 12 保留六个目标和无 Loc 结果。新增一句 `Table 5 fixes the H-selected layers, whereas panel (a) reselects them for each objective.`
- Table 13 明确 Full−Scan-best 区间 [−.012,.013] 未建立等效性，保留 Relative preset。Simplified 的 `.675` 不应被表述为完整策略集合中唯一最佳值。
- Table 14 保留 C0 Quad 的横杠，将 `Dashes mark cells with uncached held-out endpoints.` 改为 `C0 quadratic controls lack 407 CF and 357 ZsRE request--layer outcomes across the three models.` 其他缺失格继续由通用注释解释。
- Figure 4 将 `Timings exclude one-time factor construction.` 移至 caption 第一句。若不改图片，图注前置已经足够。

### 4.13 正文预算

当前源文件词数由 `wc -w` 实测，含 LaTeX 命令。以下目标属于排版预算，尚未经过新稿编译。

|文件或段落|现有规模|推荐预算|调整方向|
|---|---:|---:|---|
|abstract|156 词|145–155|约减 1–2 行|
|intro|488 词|470–490|约持平|
|related|184 词|185–195|约增 1 行|
|formulation|251 词|245–251|持平|
|empirical|1121 词|1050–1100|减 3–7 行|
|method|729 词|710–730|持平或减 2 行|
|evaluation §6.1|约 143 词|125–150|持平|
|evaluation §6.2 文字|约 454 词|340–390|减 8–14 行|
|evaluation §6.3 文字|约 308 词|220–255|减 6–10 行|
|conclusion|170 词|135–155|减 2–5 行|
|Table 2、3、4|现有三表|净增不超过 3 个排版行|新行由分组压缩抵消|

这是有意留出回填空间的首轮预算。如果结论提前落到第 8 页右栏上部，优先恢复关键证据和解释，而非恢复所有审计数字。

## 5. 附录视觉平衡与最终验收清单

### 5.1 当前版面实测

Round 4 快照与工作区 main.pdf 字节一致。实际 PDF 18 页，正文第 8 页最后一个排版行号为 556，第 9 页首行 557 为 Limitations，附录始于第 11 页。共有 4 张正文表、10 张附录表和 4 幅图。已有 main.log 没有 Overfull。

|页码|当前的实际排布|核验观察|
|---|---|---|
|14|Table 5 + 左栏剩余说明及 App. D 开头|右栏几乎整栏空白，左栏有效文字至约 y=679 pt。|
|15|Tables 6、7、8|有效内容约 y=79–768 pt，接近全部可用高度，最不适合直接加行。|
|16|Tables 9、10|第一个表注底约 y=337，第二表开始约 y=405，存在约 68 pt 分隔空间。|
|17|Tables 11、12、13|三张宽表，内容约 y=90–757，表间两处间隔约 43 pt。|
|18|Table 14、Figure 4|Table 14 表注底约 y=346，图内主要内容从约 y=509 开始，约 163 pt 空隙。|

### 5.2 推荐的最小排版调整

**第一步，利用第 14 页右栏。** 将新增的缺失值界限、原定位器共同支持、七项与八项时间线中的简短方法解释，安排在 `appendix.tex` 第 128–137 行的 Table 5 后续说明附近。保持双栏普通段落流动，目标增加约 25–32 个单栏排版行。优先从这里吸收新文字，不让 Table 6 和 Table 7 的图注承担整套推导。

**第二步，保护第 15 页。** Table 6 和 Table 7 不能在现有尺寸下各自净增多个长行而保持 Table 8 原位。优先采用九行 R/AE 成对摘要，替换 Table 6 的重复分组行，删掉表注里可由正文得到的统计定义。Table 7 将新增两项放在横跨原六列的小节，缩减原长图注。Table 8 的三类 score-sum 替换旧解释，避免重复列出已在表中的所有分母。

若第 15 页仍放不下，最稳妥的次选方案是把 Table 6 的逐面板结果改成 App. C 双栏正文中的紧凑描述，每个模型一个短段，Table 6 仍只保留汇总与确认面板。在未复编前，不建议无条件要求一张原已接近整页的浮动布局再增加 15 行。

**第三步，利用第 16 页的剩余间距。** 将七项校正的四行小矩阵和 Table 10(d) 同时试排。若溢出，优先使用 Table 9 两句式 Holm 图注，保留 Table 10(d)。后者直接形成新的科学结论，优先级高于重复单元格。

**第四步，将 Table 13 移入第 18 页。** 按现有源码顺序，Table 13 已经在 Table 14 之前。先尝试将 Table 13 的 `[tp]` 改为 `[p]`，并仅在确有必要时于 Table 12 后执行 `\clearpage`，使 Table 13、14 和 Figure 4 形成深度基线、尺度控制、计算成本的连续阅读顺序。`[p]` 本身不保证移到指定页面，必须以最终 PDF 为准。第 17 页减为两张宽表后，可以适当提高 Table 11、12 的行距或缩短多行表头，提高可读性。

**第五步，保持模板和字号。** 不修改 `acl.sty`，不使用全局负 `\vspace`、缩页、压缩页边距、全文缩字或比当前 scriptsize 更小的表格字号。可以局部使用现有的 `tabular*`、`\extracolsep{\fill}` 和较短表头。避免为了消除留白而制造新的缩写。

### 5.3 正文精确回填顺序

现有第 8 页正文底部约 y=775 pt，已抵近模板正文区域底部。精修后应以最终 PDF 右栏最后一个正文基线和第 9 页 Limitations 起点验收。

若正文偏短，依次恢复以下经过核验且具有解释价值的短句：

1. `The paired difference from supervised scan calibration is $+.001\,[-.012,.013]$, with no prespecified equivalence margin.`
2. `On interior layers, removing quadratic depth trends reduces the layer-mean correlation from $.788$ to $.182$.`
3. `Without Llama-3.1/\textsc{ROME}, the dynamic advantage falls to $+.007$, with an interval spanning zero.`
4. `The main-set comparison is sensitive to tie-breaking on DeepSeek/\aedit, while the Llama-3.1/\textsc{ROME} example persists.`
5. `Sharing the \aedit-selected layer is competitive on the scan, so separate calibration need not always be necessary.`

若正文偏长，优先删 Figure 1/3 重复说明、§6.3 额外深度数值、§6.2 已入附录的完整区间。不可删除覆盖范围、初始错误提示、原始统计协议身份和因果解释限制。必要时在结论后、Limitations 前采用自然分页控制，前提是实际内容已充实占据第 8 页。

### 5.4 最终提交前硬验收

- [ ] 正文第 8 页右栏自然收束，第 9 页第一节为 Limitations，全稿不超过 18 页。
- [ ] 正文 4 表，附录 10 表，所有标签唯一，四图均可读。
- [ ] 编译日志无 Overfull hbox/vbox、未定义引用和未完成浮动体。
- [ ] 冻结文件三项 SHA-256 完全保持本报告中的值。
- [ ] 全文搜索 `within layers`、`within-layer`、`Residual`，确保 .051 从未被描述为固定层相关。
- [ ] 全文搜索 `overwrites`、`forgetting`、`preserves other facts`，ZsRE 解释限定到可观察的输出前缀稳定性。
- [ ] 83.7% 明确指整个 LL/R，75.8% 和 7.9% 为其分项。
- [ ] Table 8 的 pooled score-sum 与 .0094 宏平均分开。
- [ ] 所有十组全局识别界限、bootstrap CI 和受限置换结果明确区分。
- [ ] 3/36 作为完整覆盖数量保留，不能因事后共同支持分析改称 36/36。
- [ ] Table 9 当前七项族与原始冻结八项族分开，未经调整的探索性区间不承担确认性推断。
- [ ] Table 2 主集 Max-Mean 的 .676/.272 与十组 .677/.275 不错列。
- [ ] CF 完整主集关系内重排的 185、确认有效的 187、原始 200 不混用。
- [ ] Table 5 固定 H 选层后检查分量，Table 12 为按每个目标分别重选层。
- [ ] 复用成本保留全层因子已预计算的限定。
- [ ] 所有测试脚本明确记录 seed、ID 顺序、候选层掩码、宏平均权重和未定义向量处理。

**最终导师意见**：这篇稿件真正可以争取 ACL 主会接收的理由，是让读者学会如何识别动态定位策略的收益来源、如何发现危险的跨编辑器迁移，以及如何解释无标签代理与实际目标发生偏离。十组 ZsRE 的部分识别和 LL/FiDAL 方向反例值得进入最后一轮。不要再把完整 OpRank 的独特算法优势作为必须证明的中心命题。完成一次上述精修和独立验收后停止，即使评分未突破目标，也应交付该版本。

**尚未完成的验证边界**：因为用户明确要求只读，未实际应用上述补丁，也没有编译新稿，所以 8.00 页、全稿 18 页与零 Overfull 只能确认 Round 4 当前版本，不能对尚未编译的 Round 5 作虚假保证。十组完整全局置换点估计、ZsRE 逐提示纠错率、确认集 C0 Quad 全量结果均受已有缓存缺失限制。已尽可能提供严格界限及可复算替代证据。
