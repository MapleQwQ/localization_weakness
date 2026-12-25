# Phase 49 Round 3 精修指南

## 一、导师总裁决

**建议保留标题、核心研究问题、前三个 Finding、Figures 1–3 和诊断优先的定位。** Round 3 应围绕三个科学问题收束全文。

1. 给定已经选择的层，定位器究竟利用了多少请求匹配空间？
2. 跨编辑器复用在哪些条件下产生明显损失？
3. 未拟合目标答案的响应为什么有时能选出好层，又为什么会稳定地选错？

三位审稿人均认可前两个问题的研究价值。ZsRE 算术冲突是共同的明确错误，但三份报告没有证明只修这一句话即可获得全部 4.0。A 还要求保频上界与深度对照，B 要求联合归零及条件性解释，C 明确希望看到独立请求上的补充证据。以下方案最大限度满足这些要求，同时保留真实的研究边界。

### 1.1 三审意见裁决表

|优先级|意见来源|裁决|执行方式|
|---|---|---|---|
|P0|A W2/E3、B M1/N1、C W1/N1|全部采纳计分核验|明确 Loc 公式、联合归零、条件失败及配对转移，删除错误机制句。|
|P0|A W3/E1|全部采纳|增加全局和关系内同频率指派上界、有效层数与有符号利用比例。|
|P0|A W1/E2、B M2/N2、C W3|全部采纳可完整覆盖的对照|Scan-100 比较六种策略。留出集报告完整覆盖的两段尺度和域内拟合二次曲线。|
|P0|C W4、C Minor 1–5、8|全部采纳|十组结果先行，主参考集解释敏感性。重排 Table 2，正式介绍失败案例，分开尺度与最终策略。|
|P0|B M3/N3、A W4、C W2|采纳|加入去单一组合、去模型结果及历史模型集合敏感性，收窄外推。|
|P1|A Minor 1–2、B M4/N3|采纳|区分全层均匀、WilKE 原生域均匀和去末层后重新选层。保留具体协议名称。|
|P1|A Minor 3、B Q7|采纳文字与条件推断|明确留出 Random 只有一次固定抽样，摘要删除优劣判断，区间不涵盖重新抽层的不确定性。|
|P1|A Minor 4|采纳|解释独立前向路径、BF16/FP32，增加精确归一化敏感性。|
|P1|A Minor 5、B Minor 3|全部采纳|报告静态最低层、最高层、中秩规则及主集例外。|
|P1|A Minor 6、B Minor 5|全部采纳|Table 11 明确各目标独立重选层，Table 4 解释按 H 选层后的分量变化。|
|P1|B Minor 1–2、4、6|采纳|删除等效暗示，说明方向差异不确定，补统计族、抽样单位、参考集来源和关系构成。|
|P1|C N2|部分满足|补原始50与新增50的独立队列分析及区间，保留185条 Dynamic OpRank 验证。明确尚无三定位器完整独立留出置换。|
|P1|C N3|采纳历史可比部分|已有四模型共同48条完整扫描可做补充，另报告原始、最终及四模型留出结果。|
|P2|A Q7|采纳|补最大平均代理分的配对差异，保留冻结投票为主体。|
|P2|A Minor 7、B Minor 7、C Q6|部分采纳|保留已测存储、加载、运行时间，声明完整因子构建时间未测。|
|P2|A Minor 8、C Minor 6–7|采纳|重排附录，将密集表注改成短段落，精简 Fig. 3 左侧重复图例，用线型和文字区分路径。|
|P3|独立定位器新增3,551端点、Random重抽17,050/9,126端点|拒绝|不满足零新增端点约束。|
|P3|真实编辑 λ 干预、额外 value fitting、100-prompt Spillover、跨模型扩展|拒绝|研究范围和计算预算均不支持。|
|P3|A E3 新正确知识集、C Optional 4|拒绝新实验|现有正确率分母极小，不能据此建立可靠的正确知识保持结论。|

---

## 二、P0-1 实测结果：ZsRE 计分及归零来源

### 2.1 最终定论

真实计算路径已经核实。

- `src/locweak/eval/factual_eval.py::matches_target` 使用 casefold、空白规范化和前缀匹配。当目标末字符为字母或数字时，额外要求其后不接单词字符。
- `src/locweak/phase16_eval/datasets.py::screen_candidates_for_model` 保存编辑前非空输出，其长度按第一个正确答案别名所含词数截取。DeepSeek 的 `phase34_pilot/screening.py` 使用相同规则。
- `datasets.py::evaluate_post_edit_unified` 对保存的编辑前前缀逐条匹配，直接执行 `loc = sum(loc_hits) / n_loc`。
- Phase 21、35、48 的端点评测入口均将 `zsre_confirm` 映射至 `zsre` 评测路径，并传入 `base_loc_outputs`。
- `src/locweak/empirical/metrics_v7.py::compute_empirical_h` 对任一分量非正的请求返回零，其余请求计算四分量调和均值。

因此，对第 i 条请求，令 bᵢⱼ 为保存的编辑前前缀，Mᵢⱼ 为编辑后输出与该前缀匹配的指示变量。

**Locᵢ = (Mᵢ₁ + Mᵢ₂)/2 ∈ {0, 0.5, 1}。**

Eff 和 Gen 各为一个二值指示量，KR 是编辑后仍答对的原正确 MMLU 题目比例。在现有 ZsRE-Conf 缓存中 KR 始终为正。

当 Eff=Gen=KR=1 时，两条前缀都保留得到 H=1，只保留一条得到 H=0.8，两条均未保留才得到 H=0。

### 2.2 逐端点一致性

|核查项|实测结果|
|---|---:|
|合并端点总数|126,217|
|ZsRE-Conf 全部端点，含 r-ROME|35,400|
|三模型两主编辑器 ZsRE-Conf 端点|30,074|
|主编辑器端点 n_gen=1、n_loc=2|30,074/30,074|
|主编辑器 Loc=0 / 0.5 / 1|9,009 / 10,614 / 10,451|
|35,400 条 Loc 与 n_loc_retained/2 一致|100%|
|35,400 条 KR 与原始计数一致且为正|100%|
|35,400 条 H 重算最大绝对误差|0|
|主编辑器最小 KR|0.377451|
|两个参考前缀均存在的模型—请求|600/600|

**一个值得补充的重要事实**：400 条 ZsRE-Conf locality prompts 全部属于 `Relation_Specificity`，全部包含被编辑主体。这里测量同一主体其他关系的输出前缀稳定性。正文中把这些提示统一称作 unrelated subjects 或事实正确性保持，均会造成新的构念混淆。OpRank 的 Spillover 则使用其他主体，这一差异可以解释为什么低 Spillover 排名并不能保证 ZsRE locality，但现有数据不能证明它是唯一原因。

### 2.3 Llama-3.1/ROME 逐请求分布

主参考集 Static 选择 L23，Fixed 为 L5。前六行每行 200 个测试请求，十组行累计 2,000 个策略—请求评估，重复使用同一批测试请求。

|策略|Loc=0|Loc=.5|Loc=1|Eff|Gen|Loc|H|Zero%|Loc=0 且 E=G=1 / E=G=1|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|L1|111|71|18|.930|.640|.2675|.23182|72.5|73/128 = 57.03%|
|L2|114|61|25|.950|.715|.2775|.24873|71.0|84/142 = 59.15%|
|L23 / 主集 Static|53|75|72|.910|.775|.5475|.48663|46.0|43/151 = 28.48%|
|L5 / Fixed|120|63|17|.935|.735|.2425|.23872|71.5|89/146 = 60.96%|
|主集 Dynamic|90|80|30|.940|.720|.3500|.33671|61.0|66/144 = 45.83%|
|十组 Static|1113|700|187|.932|.6475|.2685|.23351|72.35|741/1294 = 57.26%|
|十组 Dynamic|852|811|337|.935|.7165|.37125|.35720|58.65|606/1433 = 42.29%|

最直接的算术解释是 L1 保住了 71+2×18=107 条前缀，Loc=107/400=.2675。55 条正分请求中有 43 条仅保住一条前缀，12 条保住两条。故正分率 .275 高于平均 Loc .2675 完全合理。

L5 同理，保住 63+2×17=97 条，Loc=.2425，57 条正分请求中有 46 条仅保住一条。

### 2.4 互斥归零交叉分解

下表 E、G、L 分别表示对应分量为零。每列都是互斥事件。例如 G+L 表示 Gen=Loc=0 且 Eff=1，未列出的分量均为正。

|策略|仅E|仅G|仅L|E+G|E+L|G+L|E+G+L|全部零分|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|L1|0|28|73|6|0|30|8|145|
|L2|0|24|84|4|1|24|5|142|
|L23|3|25|43|11|1|6|3|92|
|L5 / Fixed|1|16|89|6|0|25|6|143|
|主集 Dynamic|0|27|66|5|0|17|7|122|
|十组 Static|0|276|741|58|1|294|77|1447|
|十组 Dynamic|0|258|606|63|0|179|67|1173|

L1 的 145 个零分中，73 个仅由 Loc 归零，38 个涉及 Loc 和其他分量联合归零。L23 对应为 43 和 10。L1 与 L23 的零分差为 53 个，其中仅 Loc 归零的净差为 30 个。可以说 locality 是重要贡献因素，不宜断言它解释全部差距。

### 2.5 真正具有解释力的同请求配对

|L1 → L23 的变化|请求数|
|---|---:|
|H=0 → H>0|66|
|H>0 → H=0|13|
|两层均 H=0|79|
|两层均 H>0|42|
|Loc=0 → Loc>0|71|
|Loc>0 → Loc=0|13|
|Gen=0 → Gen=1|42|
|Gen=1 → Gen=0|15|

两层同时满足 Eff=Gen=1 的共同子集有 111 条。该子集内，L1 的 Loc=0 为 63/111，L23 为 30/111。39 条前缀保持从完全失败变为部分或全部成功，反方向只有 6 条。平均 Loc 从 .2613 上升至 .5586。

这是最适合替代错误机制句的证据。它避免直接比较两个分母不同的条件事件。

配对请求 bootstrap 给出 L23−L1 的 H 差 +.25481 [.18588,.32280]，Loc 差 +.280 [.220,.338]，Gen 差 +.135 [.065,.205]，零分率下降 26.5 个百分点 [18.5,34.5]。

### 2.6 六组合宏平均及完整计数

主集各策略为 1,200 个模型—编辑器—请求实例。十组累计 12,000 个评估实例。六组合样本数相等，因此下表非条件指标的合并计数比例与宏平均一致。

|策略|Loc 0/.5/1 计数|Eff|Gen|Loc|KR|H|Zero%|条件 Loc=0，合并计数|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|Random|325/450/425|.74917|.51167|.54167|.99292|.29469|66.58|206/607 = 33.94%|
|Fixed|565/444/191|.87250|.56250|.34417|.99127|.22308|73.75|346/661 = 52.34%|
|主集 Static|419/434/347|.89417|.59667|.47000|.99286|.31859|64.00|273/705 = 38.72%|
|主集 Dynamic|478/434/288|.87500|.58917|.42083|.99258|.29013|66.58|302/703 = 42.96%|
|十组 Static|4998/4249/2753|.89167|.57583|.40646|.99244|.26817|69.16|3152/6853 = 45.99%|
|十组 Dynamic|4683/4333/2984|.87417|.58883|.42921|.99268|.29436|66.18|2945/7004 = 42.05%|

条件比例须区分合并分母与先逐组合计算再等权平均。上述六行对应的六组合宏条件比例为 31.68%、47.99%、37.44%、43.56%、45.99%、41.91%。十组的宏条件比例采用每个组合先合并十组再计算。若逐 bank×pair 分别计算条件率再平均，则十组 Static/Dynamic 为 43.32%/41.92%。建议附录直接给分子和分母，避免无意切换估计量。

|策略|仅E|仅G|仅L|E+G|E+L|G+L|三者|零分合计|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Random|6|222|206|246|1|70|48|799|
|Fixed|7|233|346|80|7|153|59|885|
|主集 Static|9|247|273|93|2|121|23|768|
|主集 Dynamic|3|209|302|109|1|138|37|799|
|十组 Static|52|2322|3152|927|5|1525|316|8299|
|十组 Dynamic|51|2100|2945|1107|11|1386|341|7941|

针对 C N1，以下给出分 Loc 档的平均 H 及零分数。Loc=0 的行内 H 恒为 0，Zero% 恒为 100%。

|策略|Loc=.5 时平均 H|该档零分|Loc=1 时平均 H|该档零分|
|---|---:|---:|---:|---:|
|L1|.48420|28/71|.66587|6/18|
|L23|.56497|22/75|.76323|17/72|
|L5|.58352|17/63|.64604|6/17|
|主集 Dynamic，Llama/ROME|.52961|27/80|.83245|5/30|
|六组合 Random|.41541|216/450|.39222|258/425|
|六组合 Fixed|.42090|210/444|.42314|110/191|
|六组合主集 Static|.45287|188/434|.53533|161/347|
|六组合主集 Dynamic|.48237|172/434|.48196|149/288|
|六组合十组 Static|.44974|1857/4249|.47478|1444/2753|
|六组合十组 Dynamic|.48147|1722/4333|.48464|1536/2984|

Table 7、Table 9(c) 的所有相关数值均与缓存一致。建议保留原数值，只修正正文与附录定义，并补上归零分解。

---

## 三、P0-2 实测结果：保频最优指派与原生域

### 3.1 定义与实施

将每个原始选层复制成一个 donor slot，构造 100×100 矩阵 Aᵢⱼ=H(rᵢ,ℓ̂ⱼ)。调用 `linear_sum_assignment(A, maximize=True)`，每个 slot 恰好使用一次，所以每层使用频数严格保持。逐面板校验结果层频率与原始频率完全相同。

定义 M 为实际得分减置换期望，U 为最优指派得分减置换期望。关系内版本分别在各关系的子矩阵中求解，再按请求数加权。有效层数为 exp(−Σpℓ log pℓ)。利用比例采用 M/U，保留负号。宏比例采用宏平均 M 除以宏平均 U。

### 3.2 全部 18 个面板

D、L、Q 分别为 DeepSeek、Llama-3.1、Qwen3。R、A 分别为 ROME、单层 AlphaEdit。有效层数后括号为实际使用的不同层数。

|模型/编辑器|定位器|有效层数|全局 M|全局 U|M/U|关系内 M|关系内 U|M/U|
|---|---|---:|---:|---:|---:|---:|---:|---:|
|D/R|CT|9.72 (16)|−.00513|.21082|−2.43%|+.00578|.16619|3.48%|
|D/R|WilKE|5.18 (10)|−.00748|.13689|−5.46%|−.01497|.09751|−15.35%|
|D/R|FiDAL|2.34 (5)|−.03021|.20464|−14.76%|−.00134|.11073|−1.21%|
|D/A|CT|9.72 (16)|+.00954|.15788|6.04%|+.01337|.11411|11.71%|
|D/A|WilKE|5.18 (10)|+.04134|.18351|22.53%|+.03272|.12849|25.47%|
|D/A|FiDAL|2.34 (5)|+.03689|.14922|24.72%|+.01775|.10782|16.47%|
|L/R|CT|9.60 (13)|+.01636|.17641|9.27%|+.01671|.12835|13.02%|
|L/R|WilKE|7.79 (11)|−.03174|.19594|−16.20%|−.01876|.12988|−14.44%|
|L/R|FiDAL|3.12 (6)|−.03182|.18620|−17.09%|−.00611|.06638|−9.20%|
|L/A|CT|9.60 (13)|+.00623|.28289|2.20%|−.00587|.17150|−3.42%|
|L/A|WilKE|7.79 (11)|−.00079|.33860|−.23%|+.00374|.17713|2.11%|
|L/A|FiDAL|3.12 (6)|+.03473|.08271|41.99%|+.02320|.06718|34.53%|
|Q/R|CT|11.74 (14)|+.01934|.17402|11.11%|+.01440|.13021|11.06%|
|Q/R|WilKE|6.27 (11)|−.03422|.14278|−23.96%|−.02114|.10716|−19.73%|
|Q/R|FiDAL|7.60 (14)|−.01022|.19070|−5.36%|−.00605|.13956|−4.33%|
|Q/A|CT|11.74 (14)|+.00061|.16854|.36%|−.00812|.13510|−6.01%|
|Q/A|WilKE|6.27 (11)|+.00050|.10347|.49%|+.00465|.07980|5.83%|
|Q/A|FiDAL|7.60 (14)|+.03576|.20606|17.35%|+.02994|.09910|30.21%|

### 3.3 应当进入 Table 5 的精简版

|范围|有效层数均值|全局 M|全局 U|比例|关系内 M|关系内 U|比例|
|---|---:|---:|---:|---:|---:|---:|---:|
|全部18面板|7.04|+.00276|.18285|1.51%|+.00444|.11979|3.71%|
|ROME|7.04|−.01279|.17982|−7.11%|−.00350|.11955|−2.93%|
|AlphaEdit|7.04|+.01831|.18588|9.85%|+.01237|.12003|10.31%|
|CT|10.35|+.00783|.19510|4.01%|+.00604|.14091|4.29%|
|WilKE|6.41|−.00540|.18353|−2.94%|−.00229|.12000|−1.91%|
|FiDAL|4.36|+.00585|.16992|3.45%|+.00957|.09846|9.72%|
|Dynamic OpRank，单列补充|9.04|+.01016|.18537|5.48%|+.00601|.12937|4.65%|

Dynamic OpRank 来自已有 `exp2_emp100_signals_{model}.npz`，按冻结规则取最高分，已确认请求 ID 顺序与 Scan-100 完全一致。它不参与原三定位器的 18 面板宏平均。

**核心结论可以显著升级。** 实际得分 .47522，保频随机期望 .47246，保频事后最优 .65531。全部 18 面板的 U 均为正，最小 .08271，最大 .33860。即使保持关系内频率，平均上界仍有 .11979。

因此，选层过于集中不足以解释微小的平均匹配收益。另一方面，8/18 个面板实际匹配为负，平均绝对效应 .01960，不能把 1.51% 描述为每个定位器只利用了约 1.5% 的能力。该比例具有抵消效应，也不是可以部署的性能估计。

### 3.4 WilKE 原生域与去末层对照

|模型/编辑器|全层均匀|前半层均匀|WilKE 置换期望|相对全层偏好|相对原生域偏好|
|---|---:|---:|---:|---:|---:|
|D/R|.52144|.60371|.66726|+.14582|+.06355|
|D/A|.42302|.52685|.53383|+.11080|+.00697|
|L/R|.53201|.57213|.60224|+.07023|+.03011|
|L/A|.40397|.35494|.26410|−.13987|−.09084|
|Q/R|.40244|.49144|.54846|+.14602|+.05702|
|Q/A|.34166|.45849|.56364|+.22198|+.10515|
|六组合|.43742|.50126|.52992|+.09250|+.02866|

WilKE 搜索域为 L0–14、L0–15、L0–17。其 +.09250 全层偏好可以精确分解为 +.06384 搜索域贡献和 +.02866 域内偏好。约 69% 的全层优势来自候选域。实际匹配仍为 −.00540。

|定位器|原始偏好|只换均匀参照为去末层|去末层后重新选层的偏好|重新选层的匹配|
|---|---:|---:|---:|---:|
|CT|+.08908|+.07508|+.07508|+.00783|
|FiDAL|−.07647|−.09047|−.02493|+.01241|

去末层均匀基线为 .45143。CT 原本从未选择末层。FiDAL 在 DeepSeek、Llama、Qwen 上分别有 2、45、0 次选末层，因此必须明确区分只换参照和真正去末层后重选。后者 FiDAL 置换期望为 .42650，观测约 .43891。

### 3.5 对 C N2 的最大限度回应

只使用现有两批互不重叠请求，各自重算完整置换期望、指派上界及 10,000 次共享请求 bootstrap。

|队列|全局匹配及95% CI|保频上界|ROME 匹配及95% CI|AlphaEdit 匹配及95% CI|
|---|---|---:|---|---|
|原始50|+.0121 [−.0028,.0264]|.1734|−.0108 [−.0255,.0050]|+.0349 [.0142,.0547]|
|新增50|−.0067 [−.0207,.0074]|.1800|−.0162 [−.0319,−.0008]|+.0028 [−.0167,.0219]|

这是非常有价值的补充。两队列都存在充足的保频匹配空间，汇总匹配效应都没有清楚偏离零，AlphaEdit 的正向效应却明显缩小。结论应定位为两个队列上均观察到有限的平均匹配，并承认编辑器差异不稳定。

新增50条已经属于完整100条扫描，不能称为独立于全部扫描的确认性验证。185条 CF-Conf 关系内结果仅针对 Dynamic OpRank，必须保留此限定。

---

## 四、P0-3 实测结果：深度匹配响应尺度

### 4.1 建议采用的分析协议

使用 `exp1_raw_{model}.npz` 的 bank_01–10，排除 bank_00_orig。每个模型、参考集独立构造尺度，最终编辑器固定为 AlphaEdit。

- Unit 使用现有 unit_key_ts。
- Piecewise 分别计算 L0–3 与 L4+ 的参考集层均值，再将同一区间的层赋予相同尺度。
- Quad 在候选层域内，用归一化深度 x=ℓ/(L−1)，对 log(mean c₀) 拟合含截距的一元二次 OLS 并指数还原。
- Block 保留上述二次趋势，在连续四层块内独立置换 log 尺度残差。每个模型—参考集做256次，末块保留实际长度，先平均置换结果再做 bootstrap。
- MeanSc 使用真实逐层正 c₀ 均值。
- Full 使用原生方向与原生尺度，因此作为表现参照，不参与固定 Bare 方向的纯尺度因果解释。

上述尺度同时乘至 Bare 的 T 与 B，保持两条前缀、19条留一负探针、共同有效掩码、冻结排名和投票不变。十组中的相关数组均有限且 c₀ 为正。所有用于拟合的信息均来自20条参考提示。

主分析建议按候选域重新拟合 Quad 和 Block，使被排除层不影响保留层趋势。另报告全层拟合后裁切的敏感性，因为这两种设计实际会产生不同结论。

双向区间使用原 Round 2 的 10,000 次等权配对 bootstrap，种子202761，同一次抽样共享参考集索引与请求索引。Block 使用 NumPy default_rng，种子序列为 [202761, dataset_index, model_index, bank_index]，索引从0开始。所有新增机制结果都标为探索性。

### 4.2 Scan-100 完整六策略结果

|候选域|Unit|Piecewise|Quad|Block|MeanSc|Full|
|---|---:|---:|---:|---:|---:|---:|
|C0 全层|.35570|.55410|.51787|.55571|.57232|.56789|
|C1 L4+|.55296|.55296|.56572|.56385|.57165|.57014|
|C2 L4 至倒数第二层|.55296|.55296|.56509|.56452|.57120|.57122|

C1、C2 中 Piecewise 与 Unit 恒等，因为所有剩余候选层属于同一个尺度区间，公共正比例不改变双通道排名。可以用等号合并列，不应把它们描述成独立证据。

### 4.3 Scan-100 配对增量及双向95% CI

|候选域|MeanSc−Unit|MeanSc−Piecewise|MeanSc−Quad|MeanSc−Block|
|---|---|---|---|---|
|C0|+.21662 [.17326,.25981]|+.01822 [−.01719,.05569]|+.05444 [.02742,.08323]|+.01660 [.00224,.03190]|
|C1|+.01869 [−.01687,.05615]|+.01869 [−.01687,.05615]|+.00593 [−.01049,.02437]|+.00780 [−.00562,.02280]|
|C2|+.01824 [−.01702,.05509]|+.01824 [−.01702,.05509]|+.00611 [−.00977,.02314]|+.00668 [−.00606,.02052]|

**建议主动纠正另一处小数问题。** 当前 Table 10(a) 的 Scan C0 MeanSc−Unit 写为 +.216。未舍入数据为 .57231627−.35569600=.21662027，按三位小数应写 +.217。旧值是用显示后的 .572−.356 相减造成的误差。

### 4.4 按模型分解

|候选域/模型|Unit|Piecewise|Quad|Block|MeanSc|Full|
|---|---:|---:|---:|---:|---:|---:|
|C0 DeepSeek|.443|.610|.490|.606|.632|.638|
|C0 Llama|.037|.464|.492|.473|.496|.493|
|C0 Qwen|.588|.588|.572|.588|.589|.573|
|C1 DeepSeek|.610|.610|.624|.621|.632|.638|
|C1 Llama|.460|.460|.485|.485|.496|.493|
|C1 Qwen|.588|.588|.588|.585|.587|.580|
|C2 DeepSeek|.610|.610|.623|.621|.632|.638|
|C2 Llama|.460|.460|.485|.486|.495|.496|
|C2 Qwen|.588|.588|.588|.587|.587|.580|

|域/模型|MeanSc−Piecewise [95% CI]|MeanSc−Quad [95% CI]|
|---|---|---|
|C0 DeepSeek|+.0214 [−.0328,.0779]|+.1420 [.0692,.2195]|
|C0 Llama|+.0325 [−.0481,.1145]|+.0041 [−.0093,.0232]|
|C0 Qwen|+.0008 [−.0035,.0069]|+.0172 [−.0001,.0447]|
|C1 DeepSeek|+.0214 [−.0328,.0779]|+.0078 [−.0364,.0565]|
|C1 Llama|+.0359 [−.0449,.1185]|+.0112 [−.0100,.0406]|
|C1 Qwen|−.0012 [−.0084,.0052]|−.0012 [−.0084,.0052]|
|C2 DeepSeek|+.0214 [−.0328,.0779]|+.0089 [−.0337,.0535]|
|C2 Llama|+.0346 [−.0455,.1154]|+.0098 [−.0116,.0391]|
|C2 Qwen|−.0012 [−.0084,.0052]|−.0004 [−.0069,.0062]|

全层 MeanSc−Quad 的宏差约87%来自 DeepSeek。排除 DeepSeek 后只剩 +.0107 [−.0009,.0263]。不宜由全层正差推导出响应残差跨模型普遍有效。

### 4.5 选层深度、投票与 Full 一致性

C0 每种确定性策略共有30次参考集选层和600张提示票。下表深度为三个模型各自十组的平均物理层索引。

|策略|DeepSeek|Llama|Qwen|与Full同层 /30|早层票 /600|早层最终选择 /30|
|---|---:|---:|---:|---:|---:|---:|
|Unit|1.8|.4|5.5|3|392|20|
|Piecewise|4.0|4.1|5.6|3|1|0|
|Quad|18.7|22.0|6.7|6|7|0|
|Block|7.62|17.87|6.08|13.30（期望）|1.01（期望）|0|
|MeanSc|7.2|20.3|5.7|17|1|0|
|Full|7.0|19.6|5.9|30|18|0|

C1 的 Unit/Piecewise、Quad、MeanSc 与 Full 分别同层4、7、19次，C2 同样为4、7、19次。Block 期望分别为7.82、8.16次。

这揭示了一个值得强调的结果。Piecewise 和 MeanSc 最终分数相近时，仍可能选择完全不同的层。性能接近不能被解释为恢复了相同的定位决策。

### 4.6 留出集完整覆盖核查

下表的缺口按去重后的 dataset/model/editor/request/layer 端点计数。同一端点跨参考集不重复计数。缺失的策略只报告覆盖情况，不计算部分均值，不插值，不报告界。

|数据集/候选域|Unit|Piecewise|Quad|Block|MeanSc|Full|
|---|---:|---:|---:|---:|---:|---:|
|CF-Conf C0|.38407|.59816|缺407|缺692|.64438|.63462|
|CF-Conf C1|.59645|.59645|.64058|缺55|.64398|.63669|
|CF-Conf C2|.59645|.59645|.64024|缺55|.64325|.63571|
|ZsRE-Conf C0|.08464|.12672|缺357|缺165|.30007|.30202|
|ZsRE-Conf C1|.12672|.12672|.32033|.29753|.30236|.29589|
|ZsRE-Conf C2|.12722|.12722|.32190|.29740|.30111|.30685|

**这是本轮最有价值的额外发现。** 通过合理地在候选域内拟合深度趋势，CF-Conf 和 ZsRE-Conf 的 C1、C2 Quad 均达到完整覆盖。整个结果不需要新增任何端点。

|留出域|MeanSc−Piecewise [95% CI]|MeanSc−Quad [95% CI]|MeanSc−Block [95% CI]|
|---|---|---|---|
|CF C0|+.04622 [.02174,.07178]|不报告|不报告|
|CF C1|+.04753 [.02285,.07331]|+.00340 [−.01043,.01656]|不报告|
|CF C2|+.04681 [.02233,.07250]|+.00301 [−.01046,.01533]|不报告|
|ZsRE C0|+.17335 [.14528,.20175]|不报告|不报告|
|ZsRE C1|+.17564 [.14644,.20516]|−.01796 [−.03704,.00028]|+.00483 [−.00554,.01549]|
|ZsRE C2|+.17388 [.14444,.20355]|−.02080 [−.04179,−.00314]|+.00370 [−.00641,.01445]|

ZsRE C2 上，Quad 的 H=.32190，高于 MeanSc 的 .30111。该差异为事后、未校正的敏感性结果，不应包装成新方法胜出。

### 4.7 对拟合范围的必要敏感性

还复算了先在全层拟合再限制候选域的另一种合法设计。

|Scan域|全层拟合 Quad|域内重拟合 Quad|全层拟合下 MeanSc−Quad|
|---|---:|---:|---|
|C0|.51787|.51787|+.05444 [.02742,.08323]|
|C1|.52697|.56572|+.04468 [.01999,.07173]|
|C2|.52279|.56509|+.04841 [.02286,.07571]|

全层拟合的 Quad 在 CF-Conf C1/C2 各缺572个端点，ZsRE-Conf C1/C2 各缺192个，均不报告留出得分。全层拟合的 Block 在 CF 各缺692个，在 ZsRE 各缺165个。

这一结果说明早层会明显改变拟合曲线。应明确全文采用哪个拟合范围，并同时披露扫描上的另一版本。不能默默选择表现更有利的设计。

### 4.8 推荐科学结论

- 两段尺度恢复 Scan-100 全层 MeanSc 相对 Unit 增益的91.6%，CF-Conf 为82.2%，ZsRE-Conf 仅19.5%。
- 全层二次曲线在 Scan-100 上落后于 MeanSc，但差异集中于 DeepSeek，并且对拟合范围敏感。
- 排除极早层并在候选域内重拟合后，二次曲线在 CF 上与真实尺度表现接近，在 ZsRE C2 上甚至更高。
- 这些平滑曲线依然依赖每个模型、编辑器、参考集测得的 c₀。该实验支持尺度可以被低维深度趋势压缩，不能证明完全无编辑器信息的通用深度先验已经足够。
- 现有证据支持响应尺度作为原生归一化下的选层特征。它不能识别真实编辑成功的独立因果机制。

---

## 五、P0-4 实测结果：静态并列、去组合、模型集合及实现细节

### 5.1 静态并列规则

最低层是冻结规则。最高层仅改变每个提示最高分并列时的决定。中秩采用原始 T 和 −B 的 average ranks，再对得分并列取最低层。三者均保持最终 plurality、参考集平均 S、最低层的票数并列规则。

|数据集|规则|主集H|主集改变 /6|十组H|十组改变 /60|
|---|---|---:|---:|---:|---:|
|CF|最低层|.676491|0|.668349|0|
|CF|最高层|.676491|0|.672023|11|
|CF|中秩+最低层|.676491|0|.668349|0|
|ZsRE|最低层|.318586|0|.268170|0|
|ZsRE|最高层|.287186|1|.263462|19|
|ZsRE|中秩+最低层|.318586|0|.268170|0|

十组最高层减冻结最低层的双向 CI 为 CF +.00367 [−.00145,.00911]，ZsRE −.00471 [−.01860,.01005]。

严格浮点最高分并列在 CF 主集10/120、十组193/1200，ZsRE 主集16/120、十组180/1200。采用10⁻¹² 容差会分别变成11/120、209/1200、17/120、195/1200。应以冻结严格规则为主，避免把容差变化与中秩本身混为一谈。

**必须主动披露主集脆弱性。** ZsRE 主集有一个组合变化，DeepSeek/AlphaEdit 从 L22 改为 L27，H 从 .21733 降至 .02894，六组合主集 Static 因而降到 .28719，略低于原 Dynamic .29013。这里仅变化静态策略。Llama-3.1/ROME 主集仍选 L23，十组仍为9次L1和1次L2。主集 L23 仍有5票，L1由3票变为4票。

这区分了两件事。Llama/ROME 的失败案例对这些并列变化稳定，六组合主集的优劣排序则敏感。

还核验了最大平均代理分聚合。十组 CF 为 .67746，较冻结 plurality 高 +.00911 [.00191,.01711]。ZsRE 为 .27545，差 +.00728 [−.00464,.01983]。应在附录报告，保留原投票方案，避免将事后更优的聚合规则替换成确认性主方法。

### 5.2 ZsRE 去单一组合及其余五组合

|模型/编辑器|Static|Dynamic|Random|S−D|S−Random|删除本组合后 S−D|删除后 S−Random|
|---|---:|---:|---:|---:|---:|---:|---:|
|DeepSeek/R|.21709|.20229|.34264|+.01480|−.12555|−.03439|−.00671|
|DeepSeek/A|.16323|.18204|.22107|−.01882|−.05785|−.02767|−.02026|
|Llama/R|.23351|.35720|.41866|−.12369|−.18515|−.00670|+.00521|
|Llama/A|.53026|.49793|.30079|+.03234|+.22948|−.03790|−.07772|
|Qwen/R|.25235|.29685|.32499|−.04450|−.07264|−.02253|−.01730|
|Qwen/A|.21258|.22988|.16000|−.01729|+.05259|−.02797|−.04234|
|全部六组合|.26817|.29436|.29469|−.02619|−.02652|—|—|

Reviewer B 的手算得到精确验证。

**去 Llama-3.1/ROME 后，Static=.275102，Dynamic=.281797，Random=.269896。**

- Static−Random = +.005206，双向95% CI [−.022737,.033662]。
- Static−Dynamic = −.006695，双向95% CI [−.028736,.015336]。

在六次单组合删除中，只有删除 Llama/ROME 会翻转 Static−Random 的点估计方向。去掉这一个组合也使 Static−Dynamic 的区间跨零。

使用本轮统一种子，全部六组合 Static−Random 为 −.02652 [−.05304,.00046]，Static−Dynamic 为 −.02619 [−.04704,−.00547]。前一区间与原 Table 11 的临界差异来自 bootstrap 实现与抽样种子，不能再宣称稳定显著低于随机。留出 Random 的层抽样本身没有变化。

### 5.3 额外历史模型集合核查

从 `results/phase35_deepseek/phase35_report.json` 和历史扫描原始记录复核以下主参考集结果。每格按 Fixed / Static / Dynamic / Random 排列。

|模型集合|CF-Conf|ZsRE-Conf|
|---|---|---|
|原始 GPT-J、Llama、Qwen|.648/.676/.660/.504|.239/.328/.322/.326|
|最终 DeepSeek、Llama、Qwen|.640/.676/.641/.492|.223/.319/.290/.295|
|全部四模型|.655/.686/.664/.507|.234/.298/.288/.315|

进一步发现 GPT-J 历史全层扫描与当前100请求有48条交集，覆盖全部10个关系，原始三种定位器的记录完整。48×28×2 条 GPT-J 编辑均核对权重恢复及 H 计分。只在此共同48条上重新计算。

|模型集合|全局匹配|关系内匹配|ROME→AE 损失|AE→ROME 损失|
|---|---:|---:|---:|---:|
|原始三模型|+.00523|+.01033|.21657|.09677|
|最终三模型|+.01134|+.01501|.26489|.11486|
|四模型|+.00692|+.01120|.21417|.08529|

该结果能够直接回应 C N3，但必须标明这是历史共同子集的探索性结果。GPT-J 为 fc_out/GELU，其历史 WilKE 搜索 L0–6，其他三个模型的原生域为前半层。没有四模型共同100请求扫描。建议正文只保留原有范围界定，附录增加这段历史检查。

### 5.4 Table 11 替代目标

`src/locweak/phase48_experiments/run_round6_analyses.py::_loro_obj_eval` 确实按每个替代目标，在训练关系上重新最大化对应目标，并在留出关系评价同一目标。重采样时重新选层。

|训练及评价目标|全层 R→AE 损失|L4+ 损失|
|---|---:|---:|
|H|.15445|.04624|
|AM4|.11775|.00958|
|NZ|.10045|.03091|
|Gen|.10640|.10640|
|Loc|−.00162|.03873|
|H3|.14119|.14119|

Table 4 的 Gen 从 .535265 降至 .384470，差 .150795，来自 H 选层后查看 Gen。两者完全一致，必须在 Table 11 表注写明估计目标差别。

### 5.5 ROME normalization key 与 probe key

已经追到实际代码路径。

- `ROMEEditor.w0_cache` 对每条模板单独前向，捕获 MLP 输入并转换为 FP32。
- `_extract_duals_at_layer` 使用模板键构造协方差调整方向，再以缓存中的 bare key 计算 FP32 分母。
- `capture_keys_all_layers` 对探针采用右侧 padding、最多24条一批的独立 BF16 前向，捕获后转 FP32。
- `_compute_c0` 对探针裸键与 dual 进行 FP32 点积。

因此解析恒等式作用于归一化时的同一个键。独立批量捕获的键可以出现数值差异。没有证据将全部偏差唯一归因于某个具体 BF16 算子。

实测 ROME c₀ 范围为 CF .928356–1.029283，ZsRE .968204–1.047512。将原生 ROME 的两个响应通道同时除以测得 c₀，使探针裸响应精确归一为1，十组中 CF 有27/30次、ZsRE有26/30次保持同层。仅 ROME 三模型平均 H 变化为 CF +.00404 [−.00015,.01130]，ZsRE +.00586 [−.00716,.02575]。全部端点完整。

若比较 Bare/Key-R 与 Bare/Unit，主集加十组的选层一致性为 CF 33/33、ZsRE 28/33。不能笼统写成测量偏差对所有决策没有影响。

### 5.6 统计和拆分细节

- Table 5 全局 CI 使用10,000次共享请求 bootstrap，每次重算 donor 层频率和层均值。关系内 CI 使用5,000次分关系、固定关系样本数的共享 bootstrap。
- 主集 sign-flip 每个唯一请求只有一个符号，跨模型和编辑器共享。每个数据集和每个焦点策略分别对 Random、Fixed、LGA、CT、FiDAL-down@1、WilKE、ROS 七项比较做 Holm 校正。Dynamic−Static 另在原始七个报告列组成的族中校正。
- 扫描的四个外部定位器与某一固定参照组成24项比较族。18面板置换检验按指标和全局/关系内模式分别校正。
- 扫描关系为 P17、P27、P30、P36、P37、P103、P159、P176、P178、P937。P103、P178 各11条，P937为8条，其余各10条。CF-Conf 的16个关系与扫描共享9个。
- 使用仓库 `norm_text` 复核，CF 扫描100主体、CF-Conf 200主体、主参考集20主体、十组200主体互不重叠。ZsRE 对应200/20/200主体也互不重叠。
- 主集沿用 Phase16 已有的 CF-Sealed/ZsRE bank20。十组来自额外候选池，排除已使用的主体和ID，按确定性哈希排序，通过主体位置兼容性检查后切为连续十组。二者构造过程有差别。不要声称11组是完全同分布的独立重复。

---

## 六、逐段英文 LaTeX 修改建议

以下按现有宏及标签编写，供后续执行者直接替换。建议通过替换、合并和删减现有内容控制长度。

### 6.1 Abstract 全段替换

```latex
Can a knowledge editor reuse a layer across requests,
and can another editor reuse that layer?
We study \textsc{ROME} and single-layer \aedit through
19,600 edits on 100 \textsc{CounterFact} requests
across three 7--8B models.
For three dynamic localizers, we separate the benefit
of favoring particular layers from that of assigning
them to particular requests.
Observed assignments gain only 0.003 on average over
frequency-preserving shuffles, despite substantial
room for better assignments at the same frequencies.
Reusing layers selected from \textsc{ROME} outcomes
costs \aedit 0.154 on held-out relations, with losses
concentrated in early layers and varying across models.
We introduce \oprank to probe layer preferences before
fitting a target answer.
Across ten reference sets, unlabeled voting approaches
supervised layer calibration on held-out
\textsc{CounterFact}.
Smooth depth trends recover much of the response-scale
benefit among interior layers.
On \textsc{ZsRE}, repeated votes can favor a layer
that poorly preserves existing output prefixes,
and policy rankings depend on the evaluation objective.
```

保留 .003 和 .154 两个诊断量。删除摘要对随机基线的比较、三个近似相同的 CF 分数及 ZsRE 的多方法数字堆叠。

### 6.2 Introduction 与 Problem Formulation

替换引言关于置换方向的三句。

```latex
We define request matching as the observed score minus
its expectation after shuffling the selected layers.
The mean gain is 0.003 across three localizers,
combining positive effects for \aedit with negative
effects for \textsc{ROME}.
An outcome-informed assignment can improve substantially
even at these same layer frequencies.
```

替换 §3.2 末尾，分清无约束 oracle 与同频率 oracle。

```latex
The oracle gap measures the potential of unrestricted
request-specific selection on the observed requests.
We also ask how much improvement remains possible
when a localizer's layer frequencies are held fixed.
```

§4.1 的 locality 定义限定于 CF。

```latex
On \textsc{CounterFact}, \texttt{Loc} measures retention
of initially correct answers to neighborhood prompts.
Section~\ref{subsec:eval_setup} specifies the prefix-based
criterion used for \textsc{ZsRE}.
```

§4.1 定位器说明合并为短句。

```latex
\textsc{WilKE} searches the first half of the model with
\textsc{ROME} trial updates for both editors.
We use \textsc{FiDAL} on the edited projection
(\texttt{down@1}) and the original one-IQR filter for
\textsc{LGA}. Alternative configurations appear in
App.~\ref{app:exp}.
```

### 6.3 Finding 2 的核心替换

保留 Eq. (5) 与定义，压缩其后的原文，将最关键的新证据放在相邻三句中。

```latex
Across 18 model--editor--localizer combinations,
request matching averages $+0.003$ (95\% CI
$[-0.008,0.013]$), with a mean absolute effect of 0.020.
Holding every layer count fixed, an optimal assignment
using the observed edit outcomes gains 0.183 over the
same shuffle, or 0.120 when assignments are restricted
to each relation.
Thus, the small signed average coexists with substantial
room for better matching at the observed frequencies.

Matching averages $-0.013$ for \textsc{ROME} and
$+0.018$ for \aedit, although the latter falls from
$+0.035$ to $+0.003$ across the two request cohorts.
Layer preference contributes $+0.035$ overall.
For \textsc{WilKE}, it falls from $+0.092$ against all
layers to $+0.029$ against uniform selection within
its first-half search domain (App.~Table~\ref{tab:app_f2}).
```

建议把1.51%和3.71%放 Table 5，正文保留 .003 vs .183 和关系内 .120。若希望更强调新发现，可用下句替换第三句。

```latex
The ratio of the signed mean gain to this in-sample
upper bound is 1.5\%, with substantial variation across
editors (App.~Table~\ref{tab:app_f2}).
```

保留现有 Eq. (5) 关于最佳共享层的数学保证，删掉重复的无约束 headroom 问句。Finding 3 保留 .154、.046、去 Llama .062 和方向差区间，详细 Eff/Gen/Loc 数字留 Table 4。

### 6.4 方法部分的定义与归一化

§5.1 首次出现 r-ROME 时。

```latex
For \textsc{ROME}, \rrome (which normalizes the
average context key), and single-layer \aedit,
the input factor is available before fitting $y^*$.
```

在响应的逆缩放说明后接一句。

```latex
We therefore interpret response scale under each
editor's native normalization as a selection feature.
```

ROS 首次出现时。

```latex
\textsc{ROS}, a baseline maximizing a standardized
response margin, scores 0.666 on the main
\textsc{CF-Conf} set.
```

若正文移除单独的 ROS 比较，就在 Table 2 规则列使用 `Maximize a standardized response margin`，首次出现即完成定义。

### 6.5 §6.1 统一证据层次

```latex
Each dataset has a main reference set of 20 unlabeled
prompts and ten additional disjoint sets of the same size.
We lead with the ten-set means to assess sensitivity
to reference prompts on the same held-out requests.
The main set provides the original comparison and
illustrates how individual votes affect the result.
On \textsc{ZsRE}, locality measures preservation of two
pre-edit output prefixes, including incorrect answers.
```

保留评分冻结与模型集合事后调整的原句。将 `confirmatory evaluation` 的范围限定于冻结评分和原始留出评估。

### 6.6 Table 2 重排

建议继续使用一张跨栏表。把十组列移到主集列之前，按无参考集、仅主集、重复计算三类分段。CT、WilKE、FiDAL、LGA 均不使用 OpRank 参考集，无须误列为需要主参考集的方法。ROS 使用主参考集。

```latex
\begin{table*}[t]
\centering
\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcccc@{}}
\toprule
& & \multicolumn{2}{c}{\textbf{Ten-set mean}}
  & \multicolumn{2}{c}{\textbf{Main set}} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
\textbf{Method} & \textbf{Selection rule}
& \textbf{CF} & \textbf{ZsRE} & \textbf{CF} & \textbf{ZsRE} \\
\midrule
\multicolumn{6}{@{}l}{\textit{Independent of the reference set}} \\
\textsc{Random} & One sampled layer per request
& .492 & .295 & \multicolumn{2}{c}{same} \\
\fixed & Preset L5/L6 & .640 & .223 & \multicolumn{2}{c}{same} \\
\textsc{Scan-best} & Labeled CF scan & .668 & .261 & \multicolumn{2}{c}{same} \\
\textsc{LGA} & 20 labeled edits & .319 & .151 & \multicolumn{2}{c}{same} \\
\textsc{CT} & Corrupted prompts & .574 & .224 & \multicolumn{2}{c}{same} \\
\textsc{FiDAL} & \texttt{down@1} & .388 & .126 & \multicolumn{2}{c}{same} \\
\textsc{WilKE} & \textsc{ROME} trial edits & .581 & .222 & \multicolumn{2}{c}{same} \\
\midrule
\textsc{ROS} & Maximize a standardized response margin
& --- & --- & .666 & .225 \\
\midrule
\multicolumn{6}{@{}l}{\textit{Recomputed for each reference set}} \\
\textsc{Static-CT} & Offline CT votes & .582 & .195 & .630 & .171 \\
Dynamic \oprank & Per request & .631 & .294 & .641 & .290 \\
\textsc{Simplified} & Bare key and coarse scale
& \textbf{.675} & .264 & .665 & .257 \\
\opstatic & Share \textsc{ROME}'s layer & .541 & .160 & .562 & .288 \\
\opstatic & Share \aedit's layer
& .624 & \textbf{.337} & .618 & \textbf{.357} \\
\opstatic & Select per editor
& .668 & .268 & \textbf{.676} & .319 \\
\bottomrule
\end{tabular*}
\caption{Held-out $H$ averaged equally over six model--editor pairs.
Reference-independent scores apply to both comparisons.
The ten additional sets reuse the test requests.
\textsc{ROS} was evaluated only on the main set.
Bold marks column maxima.}
\label{tab:main_results}
\end{table*}
```

若表宽或高度不足，优先移走 LGA、CT、FiDAL、WilKE 四行至已有 Table 8，主文保留 Static-CT 和 ROS。这样可以节省四至五行，帮助正文精确卡在8页。

### 6.7 §6.2 全段建议替换

```latex
\subsection{Editing Quality and Policy Comparisons}
\label{subsec:eval_effective}

\paragraph{Separate selection works well on \textsc{CounterFact}.}
Across ten additional reference sets, \opstatic scores
0.668 on \textsc{CF-Conf}, close to the layer calibrated
using labeled scan outcomes (Table~\ref{tab:main_results}).
It improves over \fixed by $0.028$ (95\% CI
$[0.014,0.044]$), with larger gains in locality than
in generalization.
Selecting separately for each editor beats sharing
\aedit's layer or \textsc{ROME}'s layer on all ten sets.
The gain over \fixed shrinks to 0.010 without Llama-3.1
(App.~Table~\ref{tab:app_ten_set_zsre}).

\paragraph{The preferred policy changes on \textsc{ZsRE}.}
On \textsc{ZsRE-Conf}, separate selection trails
Dynamic \oprank on all ten additional sets
(0.268 vs.\ 0.294).
Sharing \aedit's layer performs best (0.337).
The main reference set gives a different comparison,
with separate selection ahead of dynamic selection
(0.319 vs.\ 0.290).
One model--editor pair explains most of this change.

\paragraph{Stable votes can favor a poor layer.}
For Llama-3.1 with \textsc{ROME}, the main set selects
layer~23, whereas nine additional sets select layer~1.
Layer~1 has the higher mean proxy score but lower
paraphrase accuracy and prefix retention
(App.~Table~\ref{tab:app_ten_set_zsre}).

Each \textsc{ZsRE} request tests two locality prompts.
Preserving one prefix gives $\texttt{Loc}=0.5$.
Locality forces $H=0$ only when both prefixes change.
Among 111 requests with successful edits and paraphrases
at both layers, this occurs for 63 at layer~1 and
30 at layer~23.
Across all 200 requests, moving from layer~1 to layer~23
rescues 66 zero scores and loses 13 positive scores.

\paragraph{The comparison depends on the objective.}
Without Llama-3.1/\textsc{ROME}, the ten-set means are
0.275 for separate selection, 0.282 for dynamic selection,
and 0.270 for the sampled random baseline.
Both paired intervals include zero.
Across all six pairs, using an arithmetic mean or omitting
locality also weakens the static--dynamic difference
(App.~Table~\ref{tab:app_six_obj}).
The failure concerns preservation of existing outputs,
which can themselves be incorrect.
```

这段同时解决 A/B/C 的计分问题、B 的单组合支配问题和 C 的叙事跳切。将原文中主集 CF 的84/46条转移、77.5%、逐模型分解、独立 r-ROME 结果留在已有附录表中即可。

### 6.8 第7页 L1/L23 小表

首选将原无编号小表整合为正式单栏表，并将后续表号交给 LaTeX 自动更新。正文表格由3张增加为4张，附录表数不受影响。若浮动体挤占正文，备用方案是删除小表，将下列两行并入附录 Table 9(c)，正文保留上面的配对统计。

```latex
\begin{table}[t]
\centering
\small
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}lrrrrr@{}}
\toprule
Layer & Votes & $\bar S$ & Loc & $H$ & Zero\% \\
\midrule
L1  & 60 & 1.579 & .268 & .232 & 72.5 \\
L23 & 20 & 1.325 & .548 & .487 & 46.0 \\
\bottomrule
\end{tabular*}
\caption{Llama-3.1/\textsc{ROME} on \textsc{ZsRE}.
Votes and mean proxy scores use 200 additional reference
prompts. Loc, $H$, and the zero-score rate use the same
200 held-out edits at each layer.}
\label{tab:zsre_case}
\end{table}
```

为保证原表号及精确页数，个人更推荐把小表直接整合进 Table 9(c)，在正文以一行 `L1 vs. L23` 的带数值句代替。

### 6.9 §6.3 重写

保留当前 Table 3 的六行方向×尺度结果。正文按代理预测、尺度控制、深度对照、最终策略四步推进。

```latex
\subsection{What Does the Response Score Capture?}
\label{subsec:eval_mech}

\paragraph{The proxy captures layer preferences.}
On the scan, layer-mean proxy scores correlate with
editing quality ($\rho=0.799$), while the correlation
after removing layer means is only 0.051.
Among interior layers, removing quadratic depth trends
reduces the layer-mean correlation from 0.788 to 0.182
(App.~Table~\ref{tab:app_layer_val}).
On 185 held-out \textsc{CF-Conf} requests, Dynamic
\oprank scores 0.642 before within-relation reassignment
and 0.635 in expectation afterward.

\paragraph{Response scale changes which layers receive votes.}
We keep the final editor fixed to \aedit and vary the
selection score (Table~\ref{tab:mech_summary}).
With the bare-key direction, replacing unit response
with the layer mean raises $H$ by 0.260 on
\textsc{CF-Conf} and 0.215 on \textsc{ZsRE-Conf}.
At a fixed scale, neither direction has a clear average
advantage.
On Llama-3.1 and \textsc{CounterFact}, switching from
\textsc{ROME} to \aedit scale lowers the early-layer
transfer rank by 0.829 while improving the low-spillover
rank by only 0.020.
Early-layer votes fall from 191 of 200 to zero.

\paragraph{How much scale information is needed?}
We approximate the layer means using only the 20
reference prompts, keeping the bare key and both probes
fixed.
On the full scan, a two-region scale separating layers
0--3 from later layers recovers 92\% of the gain over
unit response ($0.554$ vs.\ $0.572$ for the measured
layer means).
The same approximation recovers 82\% on held-out
\textsc{CounterFact} and 20\% on \textsc{ZsRE}.

On interior layers, a quadratic fit to log mean response
scores 0.640 on \textsc{CF-Conf} and 0.322 on
\textsc{ZsRE-Conf}, compared with 0.643 and 0.301
for the measured means.
Thus, much of the useful scale information can be
summarized by a smooth, editor-specific depth trend
(App.~Table~\ref{tab:app_unified_scale}).

\paragraph{Context and subject probes.}
The scale alone is insufficient.
Voting for the largest bare response gives 0.107 on
\textsc{CF-Conf} and 0.129 on \textsc{ZsRE-Conf}.
On interior layers, replacing Context Transfer with the
bare response reduces $H$ by 0.160 and 0.036.
The effect of Spillover depends on the candidate domain.

\paragraph{Implications for offline selection.}
Across both editors, \textsc{Simplified} performs similarly
to full \opstatic (0.675 vs.\ 0.668 on \textsc{CF-Conf},
0.264 vs.\ 0.268 on \textsc{ZsRE-Conf}).
Both paired intervals include zero, although the methods
choose the same layer in only 30/60 and 24/60 decisions.
```

若需要收缩，优先删除最后一段的四个 H 数字，只保留 `performs similarly to` 和同层次数。Table 2 已展示具体分数。

### 6.10 Conclusion 替换

```latex
Our scans show that dynamic localizers can leave
substantial request-matching opportunities unused even
when their layer frequencies are fixed.
Layers selected from \textsc{ROME} outcomes can also
perform poorly under single-layer \aedit, particularly
at early depths.
The size of this loss varies across models, and the
difference between transfer directions remains uncertain.

Using \oprank as a probe, we find that smooth depth
trends capture much of the useful response-scale
information among interior layers.
Offline voting approaches supervised calibration on
\textsc{CounterFact}, yet can consistently favor a poor
layer under \textsc{ZsRE}'s prefix-preservation objective.
We recommend reporting frequency-preserving assignment
controls, cross-editor transfer, and sensitivity to
reference prompts alongside editing quality.
```

### 6.11 Limitations 精简替换

```latex
\paragraph{Scope and model selection.}
We study independent single-layer edits on English
factual benchmarks.
The complete scan covers 100 requests from ten relations.
Our intervals condition on the observed relations and
models. The scoring rule was frozen before held-out
evaluation, while the three-model suite was finalized
after broader experiments including GPT-J.
The two scan cohorts provide a sensitivity check.
Independent held-out reassignment for all three original
localizers remains untested.

\paragraph{Interpreting response scale.}
Response scale depends on the editor's normalization.
Our smooth depth controls still use editor-specific
reference responses.
Selection ablations leave the final editor unchanged
and cannot isolate the contributions of value fitting,
regularization, or downstream propagation.

\paragraph{Reference prompts and objectives.}
The ten additional sets reuse the same test requests.
On \textsc{ZsRE}, locality rewards existing output
prefixes, including incorrect ones.
The comparison with \textsc{Random} conditions on one
sampled assignment.
Choosing a reuse policy for an unfamiliar distribution
remains an open problem.

\paragraph{Computational cost.}
Reported timings assume precomputed editor factors.
We measure loading and selection but lack comparable
end-to-end factor-construction timings for all-layer
and preset-only deployments.
```

---

## 七、附录精准增补

### 7.1 Appendix A 保频指派

接在现有关系内置换定义之后。

```latex
\paragraph{Matching at fixed layer frequencies.}
Define $A_{ij}=H_{\mathcal E}(r_i,\hat\ell_j)$.
We solve a maximum-weight linear assignment over its
$n$ columns, including repeated copies of each layer,
so every layer is used exactly as often as observed.
The attainable in-sample gain is
\begin{equation}
U=\frac{1}{n}\max_{\pi}\sum_i A_{i,\pi(i)}
-\mathbb E_{\pi}[\bar H_{\pi}].
\end{equation}
For the within-relation version, we solve each relation
separately and weight its gain by $n_g/n$.
We report the signed matching gain $M$, the bound $U$,
and $\bar M/\bar U$ across panels.
Effective layer count is
$\exp(-\sum_{\ell:p_\ell>0}p_\ell\log p_\ell)$.
The optimum uses observed edit outcomes and describes
opportunity on the scan.
```

### 7.2 Appendix A ROME 归一化及并列

```latex
\textsc{ROME} normalizes its direction with the bare
key captured in an individual editor forward pass.
We obtain the probe key in a separate right-padded
batch of up to 24 prompts.
Both forwards use BF16 model weights, with captured
keys and response dot products in FP32.
The unit-response identity holds on the normalization
key. Measured probe responses range from 0.928 to 1.048.
Dividing both response channels by the measured $c_0$
preserves 27/30 and 26/30 \textsc{ROME} decisions on
the additional CF and \textsc{ZsRE} sets.
```

```latex
Choosing the highest index for tied prompt scores
changes 11/60 CF and 19/60 \textsc{ZsRE} static decisions.
Ten-set $H$ changes by $+.004$ and $-.005$, with both
paired intervals spanning zero.
Average channel ranks followed by lowest-index selection
preserve all static decisions.
On the main \textsc{ZsRE} set, highest-index selection
moves DeepSeek/\aedit from L22 to L27 and lowers the
six-pair mean from .319 to .287.
Llama-3.1/\textsc{ROME} retains its main L23 choice and
nine additional L1 choices under all three rules.
```

### 7.3 Appendix B ZsRE 计分定义

替换原有一概而论的 `Eff, Gen, and Loc ... against acceptable target aliases` 与 ZsRE 两句。

```latex
\texttt{Eff} and \texttt{Gen} use casefolded,
whitespace-normalized prefix matching against target
aliases, with a word boundary after alphanumeric endings.
\textsc{CounterFact} locality checks initially correct
neighborhood answers.

\textsc{ZsRE-Conf} has one paraphrase and two
relation-specific prompts about the edited subject.
For prompt $j$, we retain the nonempty pre-edit output
prefix $b_j$ up to the word count of its first answer
alias. Let $m_j$ indicate whether the post-edit output
matches $b_j$ under the same prefix rule.
Then $\texttt{Loc}=(m_1+m_2)/2$.
A single retained prefix gives $\texttt{Loc}=0.5$ and
$H=0.8$ when the other three components equal one.
Only 14, 27, and 16 of 400 locality prompts are initially
answered correctly by DeepSeek, Llama-3.1, and Qwen3.
```

### 7.4 Appendix B 统计及参考集来源

```latex
The main reference sets reuse the original
\textsc{CF-Sealed} and \textsc{ZsRE} development banks.
For the ten additional sets, we exclude previously used
subjects, deterministically hash-order the remaining
candidates, check subject-token alignment, and partition
200 eligible prompts into successive sets of 20.
Scan and held-out CF subjects are disjoint and share
nine relation types.

Global matching intervals resample request IDs jointly
across panels and recompute donor frequencies and layer
means in each of 10,000 draws.
Within-relation intervals use 5,000 draws preserving
relation sizes.
Paired sign flips use one sign per request across all
eligible model--editor cells.
For each focal policy and split, Holm correction covers
\textsc{Random}, \fixed, \textsc{LGA}, \textsc{CT},
\textsc{FiDAL}, \textsc{WilKE}, and \textsc{ROS}.
```

若删除主文所有次级 p 值，可以同步删除无关比较族的冗长描述，只保留仍在文中报告的统计族及单位。

### 7.5 Appendix C 队列与历史模型

```latex
The initial and additional 50-request cohorts yield
global matching gains of $+.012\,[-.003,.026]$ and
$-.007\,[-.021,.007]$, with frequency-constrained
upper bounds of .173 and .180.
The \aedit contribution falls from .035 to .003.

Historical GPT-J scans cover 48 requests shared with
our current scan, spanning all ten relations.
On these requests, global matching averages .005,
.011, and .007 for the original three-model suite,
the current suite, and all four models.
Corresponding \textsc{ROME}-to-\aedit transfer losses
are .217, .265, and .214.
These exploratory comparisons retain historical editor
settings and GPT-J's seven-layer \textsc{WilKE} domain.
```

### 7.6 Appendix D 深度控制协议

```latex
\paragraph{Depth-matched response scales.}
For each model and reference set, we compute positive
mean \aedit responses $\bar c_\ell$ from 20 prompts.
Keeping the bare direction and both probes fixed,
we replace $\bar c_\ell$ by a two-region mean
(layers 0--3 and later layers), or fit
$\log\bar c_\ell=a+bz_\ell+cz_\ell^2+e_\ell$,
where $z_\ell=\ell/(L-1)$.
We fit within each candidate domain and exponentiate
the fitted values.
A local permutation control shuffles $e_\ell$ within
successive four-layer blocks, preserving the fitted
trend. We average 256 permutations per model and set
before paired resampling.
These approximations use reference responses only.
```

补充拟合敏感性。

```latex
On the full scan, the measured layer means outperform
the quadratic fit by $.054\,[.027,.083]$, driven mainly
by DeepSeek.
Fitting on all layers before restricting candidates
leaves gaps of .045 and .048 on $\mathcal C_1$ and
$\mathcal C_2$.
Refitting within each restricted domain reduces both
gaps to .006, with intervals spanning zero.
```

### 7.7 Table 9 与 Table 11 明确口径

```latex
Pooling existing votes across overlapping subsets
reuses the original leave-one-out scores.
The 252 five-set combinations share prompts and do not
constitute independent repetitions or a recomputed
100-prompt reference set.
```

```latex
For Finding~3, each row reselects both editors' training
layers using that row's objective and evaluates the same
objective on the held-out relation.
Table~\ref{tab:app_depth} instead reports component
changes after selection by $H$.
```

Random 说明。

```latex
Held-out \textsc{Random} uses one fixed uniform layer
draw per request and model--editor pair.
Intervals condition on that draw.
Changing bootstrap seeds resamples requests and
reference sets while retaining the layer assignment.
```

---

## 八、8.00 页与附录布局的执行方案

当前 PDF 的17页、正文8页已完成实地核验。第8页最后一个正文词 `quality.` 的底部约为 y=775.19 pt，属于基本没有自然余量的版式。以下为下一步排版预算，尚未实际应用或编译。

|位置|建议操作|预计正文行数变化|
|---|---|---:|
|Abstract|删除过密的策略分数，保留两个核心诊断量|−2至−4|
|§3.2 与 Finding 1|合并重复的 oracle gap 解释|−2至−3|
|Finding 2|加入同频率上界与原生域|+4至+6|
|Finding 3|迁移分量详情移回已有 Table 4|−4至−6|
|§5.1|补 r-ROME 定义|+1|
|§6.2|删除逐模型长串、独立 r-ROME、次级显著性及重复数字|−15至−22|
|§6.2|补正确归零、配对证据、去组合|+8至+12|
|§6.3|压缩既有深度基线与交互数字，增加直接深度对照|净增约2至5|
|Conclusion|强调诊断边界，删除重复分数|约持平|

建议先留出5–8行自然排版余量，最后通过补回最有价值的短句调至精确8页。可优先补回 CF 主集84/46转移、WilKE原生域贡献、方向差异区间。禁止使用负间距或改版心。

### 附录表格预算

现有附录 Table 4–12 共9张。推荐继续保留9张，必要时增加第10张。

|原表|修改方式|
|---|---|
|Table 4|保留迁移损失、方向差、L4+、去模型。将详细选层频数移入短段落。|
|Table 5|改成两个 panel。保留现有匹配 CI，新增六行指派上界表。原生域偏好用短段落。|
|Table 6|保留核心 Layer-Mean、Residual、Quad Depth。次级相关差异放表后正文。|
|Table 7|保留主集分量统计。补一个紧凑的 ZsRE 互斥归零 panel，优先L1/L23/L5/Dynamic及六组合。|
|Table 8|保留主参考集六组合，吸收从 Table 2 移出的次级定位器说明。|
|Table 9|保留十组策略、去模型结果和L1/L23，缩短每个单元格的斜杠数字。|
|Table 10|保留方向×尺度和探针消融，删除重复于正文的长表注。|
|Table 11|只改替代目标选层说明和固定 Random 条件。|
|Table 12|保留简单深度基线和监督校准。|
|新增第10张附录表|专门放深度匹配尺度，Scan三行、留出六行以及关键CI。若能合入 Table 10，则无需新增。|

第13页右栏已有空间，适合放统计单位、参考集来源、历史48条检查。第17页剩余空间适合放新增深度表。第14与16页减少长表注和重复解释。允许自然扩至18页，不建议为维持17页牺牲表格可读性。

---

## 九、Round 3 最终验收清单

### 科学正确性

- [ ] 全文搜索并清除 `a single locality failure drives` 及同义误述。
- [ ] ZsRE 明确为两个前缀的均值，一条成功得 .5，两条均失败才由 Loc 单独触发归零。
- [ ] 正文出现共同111条中63对30的配对证据，附录包含完整互斥交叉分解。
- [ ] 明确400条 ZsRE locality 为同一主体的关系特异性提示，保留14/27/16原正确数量。
- [ ] Table 7 和 Table 9(c) 原得分保持一致，L1=.23182、L23=.48663。
- [ ] Finding 2 区分无约束 oracle gap=.164 和同频率最优增量=.18285。
- [ ] 18个面板逐层频数守恒，关系内分别守恒。宏比例使用未舍入均值，保留负值。
- [ ] WilKE 同时报告全层及原生域均匀参照。FiDAL 明确是否重新选层。
- [ ] 新增50条作为独立队列敏感性，不能改称全新的独立留出验证。
- [ ] Scan C0 MeanSc−Unit 更新为 +.217。
- [ ] Quad 写明 log(mean c₀)、候选域内拟合及全层拟合敏感性，Block 写明四层块、256次、先平均再 bootstrap。
- [ ] 禁止报告任何含缺失端点的策略平均值。留出集全层 Quad 不进入结果比较。
- [ ] 接受 ZsRE 内部层 Quad 高于 MeanSc 的结果，保留探索性说明。
- [ ] 删除所有暗示等效性的经验性 `matches`。Eq. (5) 的数学保证保留。

### 统计与透明度

- [ ] 六组合宏平均使用原始资格掩码，CF 分母187/200/200，ZsRE 均200。
- [ ] 双向重采样保持政策、模型、编辑器共享索引，避免把十组重复请求当作独立样本。
- [ ] 同一比较在正文和不同表中使用一致的 CI 来源。尤其统一 CF Static−Fixed 当前存在的 .043/.044 上界差别。
- [ ] 主集静态最高层规则导致 DeepSeek/AlphaEdit L22→L27 的变化如实披露。
- [ ] 去 Llama/ROME 后 Static=.27510、Dynamic=.28180、Random=.26990 与两个跨零区间同时报告。
- [ ] Random 只抽一次，不能把 bootstrap seed 敏感性写成重新抽层。
- [ ] Table 11 替代目标重新选层说明完整。主集 Holm 族、sign-flip 单位和 Table 5 重采样方式明确。
- [ ] GPT-J 共同48条仅标为历史敏感性，注明 WilKE 搜索域与模型设置。
- [ ] 清晰区分冻结评分、原始主集、事后模型集合及探索性控制。

### 排版与工程

- [ ] 现有章节、图表标签引用完整，Table 2 分类明确，L1/L23 案例有正式表注或完整整合进 Table 9。
- [ ] 正文最后一个有效段落精确落在第8页右栏底部，Limitations 从第9页开始。
- [ ] PDF 总页数不超过18，附录表数不超过10，无字号缩减、版心调整及负间距。
- [ ] 干净编译后检查浮动体顺序、跨栏表溢出、未定义引用和灰度可读性。
- [ ] 冻结文件 SHA-256 分别保持 `19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de`、`6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`、`f306e2a31ad45f5f3af22cc9135d2350a42110a7edb0ee0f1302921a6c9cd715`。

**最终建议**：本轮最强的论文贡献是将现有的保频置换诊断推进到保频可达上界，再用候选域内平滑控制解释响应尺度的实际信息量。ZsRE 作为重要的代理失配案例保留。三者结合已经形成一条有解释力的经验研究主线，无须扩大模型规模或增加真实编辑实验。

## 附录：Open Issues

- 本任务严格只读，尚未修改或编译 Round 3 稿件。8.00 页正文、全稿不超过18页及附录不超过10表属于后续实施验收条件，当前仅已验证 Round 2 的实际版式。
- Reviewer C 所要求的三种原始定位器在完整独立留出请求上的保频置换仍未执行。现有两队列证据可加强回应，不能替代该独立验证，也无法承诺三位审稿人必然升至4.0。
- 主分析选择候选域内重新拟合平滑尺度，属于本轮探索性分析决定。已同时给出全层拟合后裁切的敏感性，建议两者共同披露。
- 完整冷启动因子构建时间无法从当前已核实的数据可靠恢复。保留现有加载时间与存储成本，不推算未经测量的端到端成本。
- 工作区存在已有的审稿报告、迭代文档及 LaTeX 构建文件状态变化，本次分析未写入或清理这些文件。
