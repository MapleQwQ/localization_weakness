# Phase 49 Round 4 Step 1 导师诊断报告

## 一、总裁决

**建议继续 Round 4。研究定位应固定为单层知识编辑的实证诊断论文。** 最值得读者记住的三项贡献依次是保频匹配诊断、跨编辑器复用风险、稳定代理偏好与真实编辑目标的错位。OpRank 负责把第三项变成可以检验的研究问题。

本轮发现足以改变修改优先级。过去版本对独立验证的描述过于悲观，但若把少数完整面板包装成全面复现，又会引入新的选择偏差。最有价值的写法是完整披露支持范围，并把独立结果当作对原发现的限定。

### 1.1 三审意见裁决表

|优先级|意见|裁决|执行理由|
|---|---|---|---|
|P0|A/B/C W1、N1，独立 matching|部分满足，必须新增|发现三个完整原始定位器确认集面板，另有完整 ZsRE Dynamic 六面板。结果具有异质性，值得公开。|
|P0|三审 Table 8 分母|完全采纳|原图注条件均值确实错置，端点和主表 H 正确。|
|P0|A W3、B W5/N2、C W2|完全采纳|补 ShAE 六目标，加入真实主体前缀核查、答案重叠敏感性和配对失败分解。|
|P0|B M3/M4、C Minor 8|完全采纳|修复 Table 5、6、8、9 的列义、统计定义和引用，统一 CI 来源。|
|P0|C W3/W4、Minor 2–7|完全采纳|重写摘要和后半正文，压缩次级数字，明确三条科学结论。|
|P1|B Q3/Q4/N3，LORO 边界|完全采纳|连续阈值出现 L6+ 回升，能够主动消除人为挑选 L4 的疑虑。|
|P1|B Q5，Projected 路径|完全采纳|全部六组的排名变化方向一致，但强度和票数不同。|
|P1|A N2/Q3，深度先验|部分满足|新增无需当前参考集尺度的主参考集迁移控制，跨模型曲线在 Scan 可算，确认集仍有缺口。|
|P1|B W2/Q2，U 稳定性|采纳并限缩|补 U 请求重采样，明确优化上界不能代表可学习收益。|
|P1|A Q5、C Q3，平均分聚合|采纳|平均代理在 CF 上有明确优势，不能继续暗示投票最优。|
|P1|A Minor 3–5、B M5–7|采纳|补前缀、随机层标识、并列、选层离散性、存储及数据形成时间线。|
|P2|A Q2、B O1、C O2，可学习保频分配|暂缓|值得研究，但需要独立训练验证设计。当前 U 不能换算为可预测收益。|
|P2|其他主体与同主体负探针对照、正确事实保留|暂缓新增编辑|现有数据可以完成结构审计，无法可靠重建所有未保存的逐提示反事实。|
|P2|随机层多次抽样、全流程成本、编辑器干预|保留限制|缓存不足以支持完整公平重复。|
|P3|扩模型、批量编辑、增加大量机制表|本轮拒绝|超出当前核心问题，容易重新造成叙事过载。|

## 二、全稿算术、引用与统计审计

### 2.1 Table 8(b) 的精确修复

直接以 `(zsre_confirm, llama3.1, rome, case_id, layer)` 取数，重新计算四项调和均值。126,217 个合并端点的已有 H 与其四个组件重算值最大绝对误差为 0。

|层|Loc|全组 n|全组平均 H|正分 n|正分平均 H|正分 H 总和|
|---|---:|---:|---:|---:|---:|---:|
|L1|0|111|0|0|无定义|0|
|L1|.5|71|.4841957035|43|.7994859290|34.3778949472|
|L1|1|18|.6658669574|12|.9988004361|11.9856052327|
|L23|0|53|0|0|无定义|0|
|L23|.5|75|.5649710078|53|.7994872751|42.3728255813|
|L23|1|72|.7632296308|55|.9991369713|54.9525334190|
|L5|.5|63|.5835193779|46|.7991678436|36.7617208078|
|L5|1|17|.6460420647|11|.9984286454|10.9827150997|

L1 的精确平均 H 为 .2318175009，Loc 为 .2675，正分率为 55/200=.275。L23 的平均 H 为 .4866267950，Loc 为 .5475，正分率为 108/200=.540。Table 3 无需改动。

**务必注意，.7994859290 保留三位小数是 .799。** 若希望直观说明其接近理论上界，可写 .7995 和 .9988，不能把前者直接写成三位小数 .800。

建议原位替换 Table 8(b) 图注尾部。

```latex
\textbf{(b)}~At L1, 71 edits retain one prefix and 18
retain both. Their mean $H$ scores, including zeros, are
$.484$ and $.666$. Among the 55 positive edits, the
corresponding counts are 43 and 12, with conditional
means $.799$ and $.999$. The remaining 111 edits retain
neither prefix. All observed \texttt{KR} scores are positive.
```

建议在表格最后增加一条 ShAE 行，直接用已有 13 列结构。

```latex
6-Pair 10-Set ShAE ($12\text{k}$)
& \multicolumn{2}{c}{4047 / 4282 / 3671}
& 52 & 2381 & 2691 & 980 & 11 & 1112 & 233 & 7460
& \multicolumn{2}{c}{2691 / 7231 (37.2\%)} \\
```

分母 7231 来自 4540 个正分结果加 2691 个仅损失 Loc 的结果。现有 Fixed、Spec、Dynamic 的 885、8299、7941 个零分及其七类互斥计数均已复核。

### 2.2 逐表审计结果

|表|核查结论|Round 4 必改或建议|
|---|---|---|
|1|六组合逐项复算通过。宏平均 .437423/.580260/.53433/.52452/.36681/.26496/.61960/.78365。Fixed 胜 4/6，Eff=.986667，191/600 的 Gen=0。|保留。明确 191 的分母为全部 600。|
|2|CF Fixed=.64014149，Spec=.66834908，Dynamic=.6306667，ShAE=.62442，ShR=.54055。ZsRE=.223084/.268170/.294364/.33653/.16035。主集与十组排序通过。|去掉 same，明确三种复用规则，收窄附录指引。|
|3|L1/L23 的 60/20 票及 S=1.578548/1.325484 通过，H、Gen、Loc 和零分率通过。|将 Votes 表头改为 Votes/200，避免把主集 5 票与额外集 20 票混读。|
|4|方向×尺度六格均与原始数组一致。Bare Mean .644381/.300073，Projected Mean .643658/.305954。|保留，定义 Unit 与实测 ROME 尺度的区别。|
|5|LORO、子指标、Spearman、删模型及删关系结果通过。Full AE 损失 .15445331，L4+ .04623818。|拆末行，增加阈值敏感性，注明训练请求等权、评估关系等权。|
|6|主结论及 U 通过，部分分定位器 CI 与声明的重采样协议不符，另有两处明确舍入问题。|见 2.3，最高优先级。|
|7|重新计算层均值、逐请求、残差及二次深度控制，核心点估计通过。.799465/.320820/.050925/.395596 和 .787820/.278822/.051308/.181795。|明确 Residual 是先逐层中心化、再逐请求跨层计算 Spearman。非恒定样本范围 C0 为 73–95，C2 为 72–95。|
|8|主集四方法组件、CF 84/46/230/814、77.5056% 和 ZsRE 联合失败计数通过。|修复分母，必要时加 ShAE 行。|
|9|逐组合主集 H 与三开发集宏均值通过。ROS 主集 CF=.66598，ZsRE=.22548。r-ROME CF .712395−.667526=.044869。|修复正文引用。说明开发集 ROS 未列示，不能暗示未曾运行。|
|10|核心均值、范围、ShAE 顺序、L1 84% 贡献均通过。存在 CI 来源混用及舍入问题。|统一重采样顺序，拆开 10(c) 四层。|
|11|Bare 排名路径完全复现，Projected 同向。部分 CI 最后一位和存档值不一致。|见 2.4 和 4.4。|
|12|六目标 F2/F3 点估计通过，NZ、Gen 必须按原始求和后 argmax 的规则复算。|补 ShAE 全目标，统一所有对照 CI。|
|13|Scan-best 层 2/5、3/16、7/6 正确。CF Full−Scan-best=.000659，显示为 +.001 合理。|ZsRE Full−Simplified 上界建议统一为 .017。区分有标签 shortlist 与无标签规则。|
|14|原始汇总与计算公式一致。Piecewise 恢复 91.59%/82.24%/19.53%，正文 92%/82%/20% 正确。|新增跨参考集尺度控制。缺端点的格子保留横线。|

### 2.3 Table 6 是本轮新增的关键统计问题

按 `phase48_experiments/run_round6_analyses.py` 的协议复算。全局共享请求 bootstrap 10,000 次，关系内固定各关系样本数 5,000 次，NumPy `default_rng(202752)`。一次抽样共同作用于全部纳入的组合，每次重估选层频率与各层均值。

|分组|全局 M [95% CI]|关系内 M [95% CI]|
|---|---|---|
|全部 18|+.003 [−.008,+.013]|+.004 [−.003,+.011]|
|ROME|−.013 [−.024,−.002]|−.003 [−.011,+.005]|
|AlphaEdit|+.018 [+.004,+.032]|+.012 [+.001,+.022]|
|CT|+.008 [−.008,+.023]|+.006 [−.007,+.018]|
|WilKE|−.005 [−.022,+.011]|−.002 [−.015,+.011]|
|FiDAL|+.006 [−.017,+.029]|+.010 [−.003,+.021]|
|CT+WilKE|+.001 [−.009,+.012]|+.002 [−.007,+.010]|

尤其 FiDAL 原全局区间 [−.008,+.020] 无法按上述协议复现。应替换整组分定位器 CI，避免只修复最显眼的一格。编辑器差异精确为 +.031101 [+.015800,+.046438]，显示为 +.031 [+.016,+.046]。去除 FiDAL 后为 +.016715 [−.002914,+.036061]。

另外两处可确定的数值错误如下。

- FiDAL 的全局 M/U 为 3.4455757%，一位小数应为 **3.4%**，原稿为 3.5%。
- Dynamic OpRank 的 Scan 偏好为 .56382881−.43742285=.12640596，应为 **+.126**，原稿为 +.127。其 M=.01015784、U=.18537498、有效层数 9.03519 正确。

WilKE 的精确分解是 .09249816=.06383678+.02866138。三个分量独立取三位小数后出现 .092 与 .064+.029 的差异，属于正常舍入。建议写成 `.0925 = .0638 + .0287`，或仅在正文写约 69% 来自搜索范围。

**Holm 检验需要明确纠正口径。** 追到 `empirical/statistics.py::conditional_swap`，历史实现计算置换得分至少达到观察得分的单侧检验，最小调整后 p=.1944。历史的 0/18 指 0 个显著正增益。三审所期待的双侧检验需要重新定义。我已对全部 18 面板独立重算，以精确置换期望为中心、9,999 次均匀全局排列、seed 42、加一校正、Holm 族大小 18。最小未校正 p=.0141，最小调整后 p=.2538，仍为 0/18。建议采用新双侧结果，并明确它属于补充分析。

Finding 1 的 2/24 也有独立的多重比较口径。历史 .0411 和 .0032 来自 Llama/ROME 这一组合内的六个比较，不能让读者理解成对全部 24 个已发表定位器比较整体 Holm 校正。建议直接写出组合内校正范围，或删除该附录句。

### 2.4 其余微小误差与统一方案

统一采用原始 prepared JSON 中 test 数组顺序、共享 bank 与 request 索引、10,000 次、seed 202761。旧脚本存在按字符串排序的 case ID 与原始顺序两种实现，部分共享策略使用 seed 202763。两者都会影响最后一位，因此不能按显著性挑选。

|位置|建议统一后的结果|
|---|---|
|Table 10(a) CF Spec−Static-CT|+.087 [+.061,+.115]，原上界 .114|
|Table 10(a) CF Spec−ShAE|+.044 [+.031,+.057]，原下界 .032|
|Table 10(b) CF 去 Llama Spec−ShAE|+.030 [+.017,+.044]，精确值 .030496596。正文反向应为 −.030。|
|Table 10(b) ZsRE DeepSeek Fixed Zero%|74.25%，建议显示 74.3% 或保留两位小数。全稿采用统一十进制 half-up 规则。|
|Table 11(a) ZsRE C0 MeanSc−Unit|+.215 [+.187,+.244]，存档上界 .244496。|
|Table 11(a) CF interaction|−.009 [−.039,+.022]，存档上界 .022462。正文同改或移除。|
|Table 11(c) CF C2 Full−Bare-T+B|+.160 [+.118,+.197]，存档上界 .196975。|
|Table 11(c)、13 ZsRE Full−Simplified|+.004 [−.009,+.017]，存档上界 .017451。|
|Table 12 CF Gen S−F|+.006 [−.007,+.019]。|
|Table 12 CF Loc S−F|+.039 [+.026,+.053]。|
|Table 12 ZsRE Loc S−D|−.023 [−.049,+.002]。|
|Table 12 ZsRE H3 S−D|−.013 [−.042,+.017]。|
|Table 12 ZsRE H3 S−Rnd|+.065 [+.030,+.101]。|
|Table 12 ZsRE NZ S−Rnd|−.026 [−.056,+.005]。|
|Table 12 ZsRE Gen S−Rnd|+.064 [+.030,+.100]。|

建议全部表格由同一未舍入数据源生成。对于在半舍入边界的 bootstrap 分位数，建议保留四位底稿并由唯一格式化函数生成发表值，避免二进制浮点造成不一致。

### 2.5 正文数字、图与交叉引用

- Abstract 和 Introduction 的 .475→.472、+.003、.154 均正确。精确值 .47522071−.47245958=.00276113。
- §4.2 的 24.6% 来自全部扫描中 17,217 个 Eff=1 的编辑，4,241 个满足 Loc≤.5。请把分母写清楚。
- §4.2 的 AE Eff .993→.759，Gen .535→.384，Loc .923→.971，ROME Loc .874→.731 均已复算。十关系损失均为正，范围 .04287–.28766。
- Figure 1 的跨编辑器秩相关为 .517686、−.051324、.862114。L4+ 为 .803761、.340996、.932062。
- Figure 2 的主分解与表 6 一致。无需改变布局。
- Figure 3 中 Ferrari 案例真实来源为 CF-Sealed。静态 L1 获 13 票，动态前三层 L4/L0/L3 分数为 1.93548/1.87097/1.80645。图中数值正确。图例改为 Input factor。
- §6.2 的 ROS 确实误指 Table 8。切换为 `\ref{tab:app_cells}`，即 Table 9。ROS=.66598，Holm p=.1187881。建议移至表 9 图注。
- §6.2 的 Llama/ROME 主集到十组净变化贡献 83.68%，可以写 84%，但应明确是六组合带符号净下降的贡献。
- §6.3 的 40/40 与 20/20 必须限定为 Bare direction 下的实测 ROME 与 AE 尺度比较。不能将其扩展为所有方向。
- Figure 4 原始均值为 3.83606、16.63598、19.25433、.190119、12.74899 秒。共同预计算条件下，盈亏平衡请求数分别为向上取整 21 和 2。缓存精确范围为 10.03–25.27 GiB。
- 53 个 LaTeX 标签全部唯一，56 处 `ref/eqref` 均有定义。Table 2 图注对主集与额外集的覆盖描述需要收窄。Appendix D 实际从第 13 页开始，当前 Tables 5–7 浮到 D 标题之后，建议调整浮动体顺序。

## 三、零 GPU 留出集保频重排实测

### 3.1 缓存验证方法

通过 Phase 36 已校验的 choices 和基础端点，合并 Phase 46、48 缺失编辑补充记录。得到 126,217 个不同的 `(dataset,model,editor,case_id,layer)` 键，其中 ROME 46,050，AlphaEdit 57,618，r-ROME 22,549。主分析仅使用前两者。三个模型固定顺序为 DeepSeek、Llama-3.1、Qwen3。

对每个面板，先固定全部合格请求和完整的选择向量，再取每个请求与该面板所有被选中层的笛卡尔积。仅当每个键都存在时计算 Eq. 5 和 Eq. 11。关系内版本对每个既定关系分别执行，按请求数合并。重复层保留原始频数。没有进行任何缓存内随机筛选。

以下所有缺口均以去重后的物理编辑端点计，不把重复 donor 列反复计入。分母是严格必要端点总数。已有端点的中位层数不能直接回答覆盖问题。

### 3.2 全局支持矩阵

每格为 **缺失数/必要数**。括号为覆盖率。Dynamic 和 ROS 使用主参考集。

|数据集与各模型 n|CT|WilKE|FiDAL-down@1|Dynamic|ROS|
|---|---|---|---|---|---|
|CF-Conf 187/200/200|5984/18810 (68.19%)|4935/14888 (66.85%)|3007/12670 (76.27%)|5933/21132 (71.92%)|1972/13727 (85.63%)|
|ZsRE-Conf 200/200/200|6392/26000 (75.42%)|3229/16000 (79.82%)|2506/13200 (81.02%)|**0/23200**|122/14400 (99.15%)|
|CF-Sealed 147/150/150|4919/13410 (63.32%)|3803/10140 (62.50%)|3193/10464 (69.49%)|4353/14283 (69.52%)|1977/10581 (81.32%)|
|WikiCF 98/100/100|3124/10724 (70.87%)|1635/6756 (75.80%)|2360/7380 (68.02%)|**0/8938**|49/4474 (98.90%)|
|WikiRecent 95/100/100|3768/11400 (66.95%)|2280/7470 (69.48%)|1823/6750 (72.99%)|**0/8765**|104/4640 (97.76%)|
|ZsRE 100/100/100|3752/12000 (68.73%)|2310/7200 (67.92%)|1387/5400 (74.31%)|**0/9600**|49/5400 (99.09%)|

### 3.3 六个组合的逐面板精确缺口

向量固定顺序为 DS/R、DS/AE、LL/R、LL/AE、QW/R、QW/AE。零表示该完整面板可用于精确保频重排和最优指派。

|数据集|定位器|六面板缺口|
|---|---|---|
|CF-Conf|CT|900,508,1050,861,1309,1356|
||WilKE|478,256,1031,952,1123,1095|
||FiDAL|281,**0**,385,110,1142,1089|
||Dynamic|1249,1055,414,727,1584,904|
||ROS|132,424,103,731,301,281|
|ZsRE-Conf|CT|1176,324,1016,805,1253,1818|
||WilKE|695,**0**,659,805,183,887|
||FiDAL|122,**0**,510,294,680,900|
||Dynamic|0,0,0,0,0,0|
||ROS|122,0,0,0,0,0|
|CF-Sealed|CT|990,699,743,658,858,971|
||WilKE|475,312,599,590,914,913|
||FiDAL|351,367,289,87,963,1136|
||Dynamic|1065,1420,692,321,373,482|
||ROS|136,655,35,604,189,358|
|WikiCF|CT|937,162,399,364,545,717|
||WilKE|328,159,378,322,226,222|
||FiDAL|230,104,418,203,770,635|
||Dynamic|0,0,0,0,0,0|
||ROS|0,49,0,0,0,0|
|WikiRecent|CT|905,271,623,468,718,783|
||WilKE|553,185,365,311,473,393|
||FiDAL|230,81,206,49,716,541|
||Dynamic|0,0,0,0,0,0|
||ROS|0,104,0,0,0,0|
|ZsRE|CT|788,487,544,568,554,811|
||WilKE|433,233,445,470,247,482|
||FiDAL|213,55,10,59,530,520|
||Dynamic|0,0,0,0,0,0|
||ROS|0,49,0,0,0,0|

因此三种原始定位器在 6×3×6=108 个全局面板中共有 **3 个完整面板**，全部是 DeepSeek/AE。CT 没有任何一个全局完整面板。

合并去重后三种原始定位器完整全局验证的缺口依次为 CF-Conf 8,831、ZsRE-Conf 7,641、CF-Sealed 7,565、WikiCF 5,566、WikiRecent 5,632、ZsRE 4,929。它们小于各定位器缺口之和，因为部分缺失端点共用。

### 3.4 CF 关系内重排与 187/185 的准确区别

|候选请求与重排范围|CT|WilKE|FiDAL|Dynamic|ROS|
|---|---:|---:|---:|---:|---:|
|CF-Conf 187 共同请求，全局|5700|4675|2827|5686|1876|
|CF-Conf 185 共同请求，全局|5631|4622|2794|5601|1848|
|CF-Conf 185 共同请求，关系内|1669|1774|790|**0**|99|
|CF-Conf 185/198/198，关系内|1818|1866|831|**0**|99|
|CF-Sealed 147 共同请求，全局|4841|3735|3140|4303|1942|
|CF-Sealed 143 共同请求，关系内|2063|1554|703|**0**|170|
|CF-Sealed 143/147/147，关系内|2082|1583|707|**0**|170|

185 共同请求、14 关系内的五个必要端点分母分别为 9558、7684、4738、8948、6655。三原始定位器关系内的缺口去重并集为 3551。

**原正文 .642/.635/.679 确认为主参考集、共同 185 请求、关系内含自身 donor 的精确期望。** 它不是全局 Eq. 5，也不是十组平均。对 187 个共同请求保留两个单例关系时，单例自身不需新增端点，但不能将此解释成 187 请求全局支持。

CF-Conf 关系内逐组合缺口如下。

|方法|185 共同请求的六组合缺口|
|---|---|
|CT|253,76,364,257,348,371|
|WilKE|59,43,350,309,542,471|
|FiDAL|192,0,113,34,223,228|
|Dynamic|0,0,0,0,0,0|
|ROS|15,84,0,0,0,0|

### 3.5 新发现的独立验证结果，建议写入 Table 6(b)

下表的 95% CI 为 M 的联合配对请求 bootstrap，10,000 次，seed 4904。关系内版本固定关系样本数。U 为使用真实结果的样本内最优指派增益。

|数据与范围|定位器/面板|n|Observed|Shuffle|M [95% CI]|U|
|---|---|---:|---:|---:|---|---:|
|CF-Conf 全局|FiDAL DS/AE|187|.26718|.22897|**+.03821 [.00857,.06688]**|.13995|
|CF-Conf 关系内|FiDAL DS/AE|185|.27007|.24224|+.02783 [.00035,.04882]|.11852|
|ZsRE-Conf 全局|WilKE DS/AE|200|.08261|.08677|−.00416 [−.02770,.02076]|.20310|
|ZsRE-Conf 全局|FiDAL DS/AE|200|.00996|.01328|−.00331 [−.01554,.00996]|.02063|
|CF-Conf 关系内|Dynamic 六组合|185|.64191|.63513|+.00678 [−.00352,.01660]|.11343|
|ZsRE-Conf 全局|Dynamic 六组合|200|.29013|.28866|+.00147 [−.01499,.01770]|.38130|
|CF-Conf 关系内|ROS 四完整组合|185|.64209|.61629|+.02580 [.01296,.03673]|.11850|
|ZsRE-Conf 全局|ROS 五完整组合|200|.22200|.20994|+.01206 [−.00317,.02706]|.28401|

最值得强调的独立证据是 **FiDAL 在同一 DS/AE 组合的 Scan M=+.03689，在 CF-Conf M=+.03821**。两个数值非常接近。它直接回应了 A、B 的 FiDAL 质疑，同时揭示原稿以宏平均主导叙述的危险。该组合确实展示了有意义的请求匹配，而总体均值很小。

CF-Conf 的 DS/AE FiDAL 使用 L1、L27、L29、L3、L4，频数为 106、69、10、1、1，全部 935 个物理端点齐全。ZsRE-Conf 的 DS/AE FiDAL 使用 L27、L29、L1，频数为 83、66、51，600 个端点齐全。WilKE DS/AE 的必要端点为 2400，全部齐全。

**历史筛选暴露须主动披露。** 早期日志显示 CF-Conf 有 10 个主体曾出现在基模型筛选中，未用于历史编辑或方法选择。排除这 10 个主体后，DeepSeek/AE FiDAL 剩 177 请求，仍然完整，Observed=.27356，Shuffle=.23306，M=+.04050 [.00970,.07092]，U=.14796。这条额外敏感性比单纯强调独立性更有说服力。

这些面板的选择依据是完整支持。面板内部的置换期望没有缺失偏差，但完整面板集合不是随机抽取的模型和定位器样本。不得把三个面板合成原 18 面板的无偏复现。

### 3.6 Dynamic 的完整补充结果

|数据集/范围|Observed|Shuffle|M [95% CI]|U|
|---|---:|---:|---|---:|
|CF-Sealed，共同 143 关系内|.63618|.63343|+.00274 [−.00940,.01315]|.10358|
|WikiCF，全合格请求|.18175|.15482|+.02693 [.01249,.04108]|.24123|
|WikiRecent，全合格请求|.33618|.32254|+.01364 [−.01235,.03905]|.32102|
|ZsRE 开发集|.26730|.27399|−.00669 [−.02885,.01542]|.35023|
|CF-Conf 共同 185，ROME|.67790|.66722|+.01068 [−.00295,.02267]|.10010|
|CF-Conf 共同 185，AE|.60592|.60304|+.00288 [−.01030,.01672]|.12675|
|ZsRE-Conf，ROME|.28759|.27682|+.01077 [−.01372,.03486]|.40482|
|ZsRE-Conf，AE|.29267|.30050|−.00783 [−.03023,.01518]|.35778|

ZsRE-Conf 六组合还存在明显内部抵消。

|组合|Observed|Shuffle|M [95% CI]|U|
|---|---:|---:|---|---:|
|DS/R|.21309|.23843|−.02534 [−.05941,.00870]|.33716|
|DS/AE|.15740|.21221|−.05481 [−.09239,−.01672]|.42997|
|LL/R|.33671|.33937|−.00266 [−.04248,.03669]|.43700|
|LL/AE|.49363|.47497|+.01867 [−.02174,.05924]|.33473|
|QW/R|.31295|.25264|+.06031 [.01935,.10045]|.44029|
|QW/AE|.22698|.21433|+.01265 [−.02250,.04880]|.30865|

这再次支持把原结论改成小的带符号均值伴随明显异质性。WikiCF 的正匹配结果也应保留在分析记录，不能仅列接近零的数据集。四个开发集曾参与早期方法比较，不能与两项确认集同称全新独立验证。

ROS 的其他完整组合宏平均如下。CF-Sealed 共同 143、五组合关系内为 .66038/.63628/+.02410 [.00990,.03417]/.10190。WikiCF 五组合为 .14468/.13219/+.01249 [−.00303,.02918]/.16162。WikiRecent 五组合为 .30924/.30810/+.00114 [−.02122,.02258]/.22821。ZsRE 开发集五组合为 .24726/.23451/+.01275 [−.00796,.03210]/.21905。这四项均排除 DS/AE。建议只在补充材料或内部底稿保留。

### 3.7 十组 Dynamic 不能冒充主参考集结果

对每个额外 bank 重新构造支持，CF-Conf 全局十组缺口依次为 6332、5522、7584、6884、6391、6652、6587、5982、7571、7288。共同 185 关系内为 833、606、980、960、725、642、737、745、837、753。

ZsRE-Conf 全局为 2090、1753、1412、2296、1578、2706、1608、1525、1554、1609。没有任何一组额外 bank 覆盖全部六组合。LL/AE 十组全部完整，其平均 Observed=.49793，Shuffle=.46963，M=+.02830 [−.00511,.06169]，U=.34018。其余完整单组为 LL/R bank 03、05，QW/R bank 07，QW/AE bank 10。

ZsRE 开发集 LL/AE 同样十组全部完整，M=−.03627 [−.07778,.00438]，U=.30138。不要通过只选部分完整 bank 获得额外的平均效果。

### 3.8 为什么不能用不完整矩阵制造无偏抽样

Eq. 5 的均匀排列要求每个请求都有正概率接收每一种实际被选中的层。如果任一必要端点不存在，将随机排列限制在能读出的结果集合，会改变这些边缘概率。即使找到若干可行完美匹配，也不能由此证明它们服从目标均匀分布。历史缓存中未发现为 CT/WilKE/FiDAL 预先独立抽取且整体保存完整的随机置换计划。

一个可用的零 GPU 补充办法是报告严格的缺失结果界限。设缺失格子的总目标概率质量为 q，已观测的加权 Shuffle 部分为 s，则 M 位于 [Observed−s−q, Observed−s]，仅用 H∈[0,1]，不做插补。

|六组合全局 M 的识别区间|CT|WilKE|FiDAL|ROS|
|---|---|---|---|---|
|CF-Conf|[−.05354,.06637]|[−.07330,.07512]|[−.10521,.03214]|[+.02111,.04301]|
|ZsRE-Conf|[−.09211,.04320]|[−.09667,.04921]|[−.07330,.00974]|[+.01342,.01393]|

这些是有限样本缺失结果界限，不是置信区间。它们证明原三定位器的完整确认集效应仍不能确定，ROS 在两项确认集上的全组合匹配符号则对任何合法补值均为正。ROS 结果可作为诊断具有区分能力的正对照，但应清晰标为事后分析。

### 3.9 U 稳定性

Scan-100 对联合请求进行 2,000 次重采样并每次重新求解全部 18 个指派问题。全局 U=.182849，普通请求 bootstrap 的 2.5%–97.5% 分位数为 [.15755,.19642]，关系分层重采样为 [.15962,.19437]。对应 M/U 百分比分位数分别为 [−4.14%,7.18%] 和 [−3.73%,7.04%]。

独立面板的 U 重采样分位数为 CF FiDAL [.11053,.17258]，ZsRE FiDAL [.00764,.03687]，ZsRE WilKE [.15901,.24679]，ZsRE Dynamic [.35026,.39110]。CF 185 关系内 Dynamic 的分位数 [.08226,.11028] 低于点估计 .11343，提示小分层重复抽样会压缩指派多样性。建议报告为重采样敏感性，避免宣称这些都是无偏的总体上界 CI。

## 四、其余核心零 GPU 实验

### 4.1 Table 12 新增 ShAE 六目标

在同一 ZsRE-Conf 200 请求、十组额外参考集、六组合等权上，固定各策略原有选择。每次同时重采样 10 个参考集索引和 200 个请求索引，跨策略与组合共享。seed 202761，10,000 次，未校正双向 95% CI。

|目标|ShAE−Spec|ShAE−Dynamic|ShAE−Fixed|
|---|---|---|---|
|H|+.06836 [.05210,.08482]|+.04217 [.01951,.06467]|+.11345 [.08795,.13918]|
|AM4|+.02822 [.02242,.03409]|+.02360 [.01152,.03518]|+.05221 [.03907,.06500]|
|NZ|+.06992 [.05192,.08783]|+.04008 [.01517,.06517]|+.11583 [.08683,.14484]|
|Gen|+.03200 [.01300,.05025]|+.01900 [−.01975,.05725]|+.04533 [.00375,.08517]|
|Loc|+.07787 [.05400,.10067]|+.05513 [.00975,.09696]|+.14017 [.09438,.18488]|
|H3|+.03167 [.01254,.04989]|+.01909 [−.02028,.05770]|+.05222 [.01049,.09225]|
|Eff，补充|+.00200 [−.00708,.01183]|+.01950 [−.01850,.05725]|+.02117 [−.01808,.05842]|

绝对水平如下。

|策略|H|AM4|NZ|Gen|Loc|H3|Eff|Zero%|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Spec|.26817|.71660|.30842|.57583|.40646|.56963|.89167|69.16|
|Dynamic|.29436|.72122|.33825|.58883|.42921|.58220|.87417|66.18|
|ShAE|.33653|.74482|.37833|.60783|.48433|.60129|.89367|62.17|
|Fixed|.22308|.69261|.26250|.56250|.34417|.54907|.87250|73.75|

**给 B Q8 的结论。** ShAE 相对这三个策略的六项目标点估计全部为正。相对 Spec 和 Fixed，六个区间均在零以上。相对 Dynamic，Gen 和 H3 的区间覆盖零，H、AM4、NZ 和 Loc 的区间在零以上。其优势包含泛化改善，前缀保持尤其有助于区分它与 Dynamic。不能表述为 ShAE 对所有目标、所有比较对象均具有显著优势。Random 的 Loc=.54167，仍高于 ShAE=.48433。

建议 Table 12 原表保留 (a)/(b)，新增同一个 `table*` 内的 (c)，不另编号。

```latex
\midrule
\multicolumn{7}{@{}l}{\textbf{(c) ZsRE-Conf, ten sets.
Shared AE minus each alternative [two-way 95\% CI]}} \\
\textbf{Objective} & \multicolumn{2}{c}{\textbf{ShAE $-$ Spec}}
& \multicolumn{2}{c}{\textbf{ShAE $-$ Dynamic}}
& \multicolumn{2}{c}{\textbf{ShAE $-$ Fixed}} \\
$H$ & \multicolumn{2}{c}{$+.068\,[+.052,+.085]$}
& \multicolumn{2}{c}{$+.042\,[+.020,+.065]$}
& \multicolumn{2}{c}{$+.113\,[+.088,+.139]$} \\
\texttt{AM4} & \multicolumn{2}{c}{$+.028\,[+.022,+.034]$}
& \multicolumn{2}{c}{$+.024\,[+.012,+.035]$}
& \multicolumn{2}{c}{$+.052\,[+.039,+.065]$} \\
\texttt{NZ} & \multicolumn{2}{c}{$+.070\,[+.052,+.088]$}
& \multicolumn{2}{c}{$+.040\,[+.015,+.065]$}
& \multicolumn{2}{c}{$+.116\,[+.087,+.145]$} \\
\texttt{Gen} & \multicolumn{2}{c}{$+.032\,[+.013,+.050]$}
& \multicolumn{2}{c}{$+.019\,[-.020,+.057]$}
& \multicolumn{2}{c}{$+.045\,[+.004,+.085]$} \\
\texttt{Loc} & \multicolumn{2}{c}{$+.078\,[+.054,+.101]$}
& \multicolumn{2}{c}{$+.055\,[+.010,+.097]$}
& \multicolumn{2}{c}{$+.140\,[+.094,+.185]$} \\
\texttt{H3} & \multicolumn{2}{c}{$+.032\,[+.013,+.050]$}
& \multicolumn{2}{c}{$+.019\,[-.020,+.058]$}
& \multicolumn{2}{c}{$+.052\,[+.010,+.092]$} \\
```

### 4.2 ZsRE 结构错位的进一步核查

这是本轮最重要的构念有效性发现。

- 400/400 个 locality prompts 都包含编辑主体，分类全部为 Relation_Specificity。
- 三个实际 tokenizer 均仅有 **2/400，即 0.5%** 的提示与原请求共享截至主体末 token 的整个前缀。两项分别是 `zsre_confirm_716` 和 `zsre_confirm_88`。
- **64/400 个提示的目标与编辑前原答案别名重合，涉及 32/200 请求。** 例如某些原始父亲问题和 locality 父亲模板询问同一事实。因此全文不能再笼统称全部提示为 other relations。
- 三模型的初始正确数为 14/400、27/400、16/400，精确比例 3.50%、6.75%、4.00%。
- 排除上述 32 个答案重叠请求后，剩余 168 个请求的 L1 和 L23 端点仍全部存在。H 为 .22126→.49724，Gen 为 .63095→.78571，Loc 为 .26786→.56548。主要失败现象保留。

这意味着同主体与异主体的结构错位真实存在，但完全相同的主体键不能作为总体失败的解释。答案重叠也不等于关系完全相同，建议称为 lexical answer overlap。

两个层的配对失败变化可压缩成一行清晰结果。66 次救回中，39 次原先仅 Loc 失败，14 次仅 Gen 失败，8 次 Gen+Loc，3 次 Eff+Gen，2 次三项共同失败。13 次反向损失中，6 次仅 Loc，2 次仅 Gen，1 次仅 Eff，3 次 Eff+Gen，1 次 Gen+Loc。两层均 Eff=Gen=1 的 111 个请求中，双方均 Loc=0 有 24 个，L1 单独失败 39 个，L23 单独失败 6 个，其余 42 个在两层均为正分。

仅有每次编辑的合计 Loc 和保留数量时，Loc=.5 无法唯一反推出被保留的是哪一个提示。不能从这些聚合结果编造原先正确与原先错误提示各自的编辑后保持率。

### 4.3 B Q3/Q4 的 LORO 阈值敏感性

训练集对剩余请求等权，测试集先在每个关系内取均值，再对十关系等权，最后对三个模型等权。每个阈值都重新选择两编辑器的训练最佳层。2,000 次关系分层重采样，seed 202706。

|候选范围|DS 损失|LL 损失|QW 损失|R→AE 平均损失 [95% CI]|
|---|---:|---:|---:|---|
|Full|.11208|.33879|.01249|.15445 [.02925,.24019]|
|L2+|.11208|.25085|.01249|.12514 [.00613,.17707]|
|L3+|.06254|.24087|.01249|.10530 [−.00828,.12292]|
|L4+|.02649|.09973|.01249|.04624 [−.04088,.06968]|
|L5+|−.00604|.02583|.01249|.01076 [−.05126,.05206]|
|L6+|.08870|.02583|.01249|.04234 [−.03179,.07327]|

**趋势并非单调。** Full 到 L5+ 持续下降，L6+ 因 DeepSeek 回升。不能将 L4 描述为自然断点或最优阈值。合理结论是，限制早层候选通常减轻转移风险，具体边界依赖模型和重新选层。

三个模型 Full 的 AE 损失 CI 分别为 DS [−.0215,.2841]、LL [.0319,.5681]、QW [−.0582,.0548]。只有 Llama 的区间明确高于零。

按 P103、P159、P17、P176、P178、P27、P30、P36、P37、P937 排列，Full 十折所选层如下。

|模型|ROME|AE|
|---|---|---|
|DS|3,2,2,4,2,2,2,3,2,2|5,5,5,5,5,5,5,5,7,5|
|LL|3,0,3,3,3,3,3,3,0,0|16,16,16,16,16,16,16,16,16,16|
|QW|7,7,7,6,7,6,7,5,7,7|6,6,6,6,6,6,6,5,6,6|

训练第一与第二名差值范围为 DS/R .00246–.03014，DS/AE .00003–.01820，LL/R .00338–.01470，LL/AE .00124–.03883，QW/R .00244–.01314，QW/AE .00066–.01199。很多折的最佳层差距很小，支持保留重选层 bootstrap。

### 4.4 B Q5 的 Projected 路径

原 Table 11(b) 确实是固定裸键方向。Projected 对照固定 AE 投影方向，令两通道同时乘以 c0_R/c0_A 后与原生 AE 投影响应比较。已有 `rome__swapped_unit` 数组与此重建结果在报告精度上完全一致。

每格依次为 ΔTransfer 秩、Δ低 Spillover 秩、早层票数变化。

|数据集|模型|Bare|Projected|
|---|---|---|---|
|CF|DS|−.626,+.161,162→7|−.642,+.219,146→2|
|CF|LL|−.829,+.020,191→0|−.779,+.112,162→0|
|CF|QW|−.500,+.125,40→23|−.447,+.164,43→16|
|ZsRE|DS|−.605,+.129,159→0|−.640,+.221,142→0|
|ZsRE|LL|−.667,+.024,154→0|−.634,+.135,111→0|
|ZsRE|QW|−.515,+.165,38→7|−.466,+.193,36→6|

六组结果全部同向，Transfer 秩下降幅度均大于低 Spillover 秩改善，早层票数全部下降。Projected 的静态获胜层范围与 Bare 不完全一致，因此正文不能把 Bare 的 40/40 直接迁移到 Projected。

### 4.5 A N2 的额外零 GPU 深度控制

我进一步实测了固定主参考集的 AE 层均值尺度，应用到十组额外参考集各自的裸键、Context Transfer 与 Spillover。这个控制不使用当前额外参考集的 AE 尺度，四个确认集候选设置均零缺口。

|数据集|候选|当前组 MeanSc|主集尺度迁移|当前减迁移 95% CI|
|---|---|---:|---:|---|
|CF|C0|.64438|.64112|+.00326 [−.00160,.01119]|
|CF|C2|.64325|.64112|+.00214 [−.00388,.00938]|
|ZsRE|C0|.30007|.30185|−.00177 [−.01291,.00989]|
|ZsRE|C2|.30111|.30330|−.00219 [−.01279,.00771]|

主参考集固定，区间只反映额外参考集和测试请求的不确定性。另用循环相邻 bank 的尺度进行敏感性检查，CF C0/C2 得 .64385/.64202，ZsRE 得 .29191/.29191。

跨模型留一的归一化单调尺度在 Scan C0/C2 得 .56135/.56379，当前模型 MeanSc 为 .57232/.57120。固定 sqrt((l+1)/L) 得 .35329/.34608。其他模型拟合并迁移二次 log 尺度得 .39854/.55123。说明平滑规律中仍有模型差异，尤其全候选域。

在确认集上，跨模型单调控制缺 CF C0/C2 各 214 个端点、ZsRE C0/C2 365/557 个；固定 sqrt 控制缺 782/617、179/365 个；跨模型二次控制缺 883/282、737/371 个。不得报告其不完整均值。建议将四个完整固定主集尺度结果收进 Table 14 图注，它们比继续增加拟合式更能回应 A 的问题。

## 五、逐章修改方案

### 5.1 Abstract 建议整段替换

```latex
Can a knowledge editor reuse a layer across requests,
and can another editor reuse that layer?
We study \textsc{ROME} and single-layer \aedit through
19,600 edits on 100 \textsc{CounterFact} requests across
three 7--8B models.
For three dynamic localizers, we separate the benefit of
favoring particular layers from that of matching layers
to requests.
On a composite editing score in $[0,1]$, matching gains
average $+0.003$ over frequency-preserving shuffles,
with opposite signs for the two editors.
An outcome-informed assignment achieves a much larger
in-sample gain at the same frequencies.
Reusing layers selected from \textsc{ROME} outcomes costs
\aedit 0.154 on held-out relations, with substantial
variation across models.
We introduce \textbf{\oprank} to probe layer preferences
before fitting a target answer.
Smooth depth trends capture much of the useful response
scale among interior layers.
Offline voting approaches supervised calibration on
held-out \textsc{CounterFact}, yet stable votes can favor
poor layers on \textsc{ZsRE}, where policy rankings depend
on how editing quality is measured.
```

摘要不加三条独立面板的具体数字，避免把覆盖有限的事后结果升级为摘要主证据。

### 5.2 Introduction

保留 Ferrari 示例、Figure 1 和两类复用问题。将最后一段改为研究结果导向，提前定义 OpRank 的角色。

```latex
We use \oprank to investigate what makes a layer attractive
to an editor before observing the edit outcome.
Its scores track differences between layers more closely
than differences between requests at a given layer.
On held-out \textsc{CounterFact}, offline selection approaches
supervised calibration, and averaging proxy scores improves
on voting. On \textsc{ZsRE}, even stable votes can favor a
layer that generalizes poorly and changes many existing
output prefixes. These results motivate evaluating request
matching, cross-editor transfer, and proxy alignment separately.
```

Related Work 与 Problem Formulation 保持现有结构。Eq. 2–3 的 observed Oracle 应继续限定为样本内。Eq. 4 已有零分约定，保留即可。

### 5.3 §4.2 Finding 2

建议将标题改成直白可复述的一句话。

```latex
\paragraph{Finding 2: Matching gains vary across editors.}
```

保留 Figure 2 前导和 Eq. 5。替换公式后的核心解释。

```latex
Across 18 panels, the observed score is 0.475 versus
0.472 after shuffling, a signed gain of $+0.003$
(95\% CI $[-0.008,0.013]$).
Matching averages $-0.013$ for \textsc{ROME} and
$+0.018$ for \aedit. The mean absolute panel effect is
0.020, and the editor gap weakens without \textsc{FiDAL}.

Keeping every layer count unchanged still permits much
better assignments. An assignment optimized using observed
edit outcomes gains 0.183 over the shuffle
(App.~Table~\ref{tab:app_f2}). This in-sample bound
quantifies outcome heterogeneity. How much of it can be
predicted before editing remains open.
```

独立验证最好放在 §6.2 的开头或独立小段，使读者先了解确认集定义。若 §4.2 页面空间允许，可在尾部增加一句 `We revisit matching on held-out requests in Section~\ref{subsec:eval_effective}.`

Finding 3 的后半段建议替换为下面内容。

```latex
Restricting both editors to layers 4 and above before
re-selection reduces the loss to 0.046, a paired reduction
of $0.108\,[0.027,0.212]$.
Other early-layer cutoffs also reduce the point estimate,
although the trend reverses at layer~6
(App.~Table~\ref{tab:app_depth}).
The reverse transfer costs 0.017, and the interval for the
difference between directions includes zero.
Sharing \aedit's layer remains competitive with separate
selection (0.575 vs.\ 0.583).
```

删掉正文中成串的 Eff/Gen/Loc 转移数字，保留一句 `The two transfer directions affect different components of editing quality.` 并引向 Table 5。

### 5.4 §5 与 Figure 3

方法公式不动。投票动机补一句，明确它是预先冻结的聚合规则，而且没有已验证的稳健性保证。

```latex
Plurality voting gives each prompt one vote and favors
frequent first-place finishes. We retain this originally
specified rule and compare it with maximizing the mean
proxy score in Section~\ref{subsec:eval_effective}.
```

Figure 3 建议仅做小改。`scripts/make_phase46_figures.py` 的图例第 262 行将 `Editor vector` 改为 `Input factor`。把 Dynamic 分支中的 `Per request vs. all 20 prompts` 简化成 `20 reference prompts`，`Optimize value vector` 改为 `Fit output vector`。优先利用腾出的空间增大中部和右下文字，维持现有图宽、图高及编号。

### 5.5 Table 2

保留六列，通过额外列间距区分十组和主集。删除 `same`，将参考集无关方法直接重复填入两组。建议使用以下列声明，避免竖线。

```latex
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcc@{\hspace{12pt}}cc@{}}
```

三种策略改为以下行。

```latex
\opstatic (Share ROME) & One ROME layer for both
 & .541 & .160 & .562 & .288 \\
\opstatic (Share AE) & One AE layer for both
 & .624 & \textbf{.337} & .618 & \textbf{.357} \\
\opstatic (Per-editor) & One layer per editor
 & .668 & .268 & \textbf{.676} & .319 \\
```

独立方法示例。

```latex
\fixed & Preset L5/L6 & .640 & .223 & .640 & .223 \\
\textsc{Scan-best} & Labeled CF scan & .668 & .261 & .668 & .261 \\
```

图注建议如下。

```latex
\caption{Held-out $H$ averaged equally over six model--editor
pairs. The ten additional reference sets share the same test
requests. Reference-independent scores are repeated for ease
of comparison. AE denotes single-layer \aedit.
\textbf{Bold} marks column maxima among the displayed policies.
App.~Table~\ref{tab:app_cells} reports main-set results by pair,
and App.~Table~\ref{tab:app_ten_set_zsre} summarizes variation
across the ten additional sets.}
```

若加入 Max-mean proxy 独立一行，十组 CF 的最高值必须由 Simplified .675 改为 .677。更推荐暂不增加这行，在正文说明，保留 Table 2 当前高度。

### 5.6 §6.1 与 §6.2 重构

建议 §6.2 改名为 `When Do Layer Preferences Transfer?`，使用以下四段主线。现有 Table 3 浮动体保留。把 r-ROME、净零分恢复比例、单组 ROS 检验、252 个重叠组合和逐模型删除细节全部移至相应附表。

**第一段，独立匹配验证。**

```latex
\paragraph{Held-out matching remains heterogeneous.}
Complete reassignment was available for three of the 36
original-localizer panels across the two held-out datasets.
For DeepSeek/\aedit, \textsc{FiDAL}'s matching gain was
$+0.037$ on the scan and $+0.038\,[0.009,0.067]$ on
\textsc{CF-Conf}. On \textsc{ZsRE-Conf}, both available
panels had gains close to zero.
Dynamic \oprank admits all six panels on \textsc{ZsRE-Conf},
with mean matching $+0.001\,[-0.015,0.018]$
(App.~Table~\ref{tab:app_f2}).
```

**第二段，CF 中代理的应用价值和限制。**

```latex
\paragraph{Offline selection approaches supervised calibration.}
On \textsc{CF-Conf}, per-editor \opstatic averages 0.668
across ten reference sets, close to \textsc{Scan-best} and
$0.028\,[0.014,0.044]$ above \fixed
(Table~\ref{tab:main_results}).
The gain shrinks to 0.010 without Llama-3.1.
Maximizing the mean proxy score instead of counting votes
reaches 0.677, a paired gain of $0.009\,[0.002,0.017]$
(App.~Table~\ref{tab:app_ten_set_zsre}).
```

**第三段，ZsRE 稳定误选与结构错位。**

```latex
\paragraph{Stable votes can favor a poor layer.}
On \textsc{ZsRE-Conf}, per-editor voting trails Dynamic
\oprank across the ten additional sets (0.268 vs.\ 0.294),
while sharing \aedit's layer reaches 0.337.
For Llama-3.1/\textsc{ROME}, nine sets select layer~1,
although the main set selects layer~23
(Table~\ref{tab:zsre_case}).

Spillover probes other subjects, whereas \textsc{ZsRE}
locality rewards preserving two existing output prefixes
for prompts about the edited subject. Only 3.5--6.8\% of
these prompts are answered correctly before editing, and
Context Transfer rewards responses to that same subject
under changed contexts.
Moving from layer~1 to layer~23 improves both prefix
retention ($.268$ to $.548$) and generalization
($.640$ to $.775$), implicating both components in the
observed score difference.
```

**第四段，评价目标改变策略排序。**

```latex
\paragraph{The evaluation objective changes the comparison.}
The per-editor gap to Dynamic \oprank narrows from
$-0.026$ under $H$ to $-0.005$ under arithmetic averaging
and $-0.013$ when locality is omitted.
Sharing \aedit's layer still improves over per-editor
selection without locality ($+0.032\,[0.013,0.050]$),
while its advantage over Dynamic \oprank becomes uncertain
($+0.019\,[-0.020,0.058]$).
These comparisons measure sensitivity to the scoring rule
on the same edits (App.~Table~\ref{tab:app_six_obj}).
```

推荐保留一条简洁的配对机制句，若第 7 页有空间插入第三段。

```latex
Of the 66 zero scores rescued at layer~23, 39 had failed
only on locality and 14 only on generalization
(App.~Table~\ref{tab:app_submetrics}).
```

不保留原末句 `Thus, the observed failure specifically reflects preservation of existing output prefixes`。该句把一个多因素结果过度缩窄。

### 5.7 §6.3 重构

建议标题改为 `What Drives Layer Preference?`。三段足够。

```latex
\paragraph{The proxy primarily tracks differences between layers.}
We compare all layers $\mathcal{C}_0=\{0,\ldots,L-1\}$,
exclude early layers in $\mathcal{C}_1=\{4,\ldots,L-1\}$,
and also exclude the final layer in
$\mathcal{C}_2=\{4,\ldots,L-2\}$.
On the scan, layer-mean proxy scores correlate strongly
with editing quality ($\rho=0.799$), while the residual
correlation within layers is 0.051.
Among interior layers, removing quadratic depth trends
reduces the layer-mean correlation from 0.788 to 0.182
(App.~Table~\ref{tab:app_layer_val}).
```

```latex
\paragraph{Response scale changes the selected layers.}
Holding the final editor fixed to \aedit, we cross input
direction with response scale (Table~\ref{tab:mech_summary}).
With a bare-key direction, replacing unit response with
the layer mean improves $H$ by 0.260 on \textsc{CF-Conf}
and 0.215 on \textsc{ZsRE-Conf}.
The change lowers early-layer transfer ranks under both
bare and projected directions. At any fixed scale, the
average advantage of projection remains uncertain
(App.~Table~\ref{tab:app_unified_scale}).
```

```latex
\paragraph{Much of the scale information is reusable.}
On interior layers, a quadratic fit to log mean response
scores 0.640 on \textsc{CF-Conf} and 0.322 on
\textsc{ZsRE-Conf}, compared with 0.643 and 0.301 using
the measured means. Reusing the main reference set's
scale also gives similar scores across the ten additional
sets (App.~Table~\ref{tab:app_depth_scale}).
These controls characterize how the probe chooses a layer.
They leave the final weight update unchanged and cannot
isolate the processes that make the edit succeed.
```

末段补一句探针有效性的限定，有空间再保留。

```latex
Replacing Context Transfer with the bare response still
lowers interior-layer scores, while the benefit of
Spillover depends on the candidate range.
```

这套改写把尺度、候选边界、深度先验和输入方向分层。当前正文的分段尺度、四层块打乱、去 Llama、末层六次获胜，以及 Simplified 的组合重叠数均可从主文移除，数据仍留在 Tables 11–14。

### 5.8 §6.4 成本

```latex
With precomputed all-layer factors (10.0--25.3\,GiB per
model--editor pair), \opstatic selects a layer once in
3.84\,s on an A100-80GB GPU, or 16.64\,s including preload.
Streaming from CPU takes 19.25\,s with peak GPU tensor
memory below 19\,GiB. With shared factors, the selection
cost falls below Dynamic \oprank after about 21 requests
in resident mode and 2 in streaming mode.
\fixed has zero localization cost. These comparisons exclude
factor construction and editing (App.~Figure~\ref{fig:efficiency}).
```

### 5.9 Conclusion 建议整段替换

```latex
Layer selection involves two distinct decisions: which
layers to favor and which requests should receive them.
On our complete scan, the three localizers show small
average matching gains with substantial variation across
editors. A held-out \textsc{FiDAL} panel confirms that a
particular editor can benefit from matching.
Transferring a layer across editors can also be costly,
especially when their preferred depths diverge.

\oprank reveals that much of the useful response scale
can be summarized by a smooth depth trend. Yet stable
layer preferences can generalize poorly when the probes
and evaluation objective reward different behavior.
We recommend reporting frequency-preserving controls,
cross-editor transfer, and sensitivity to reference prompts
and evaluation objectives. Predicting which requests can
benefit from reassignment remains an open problem.
```

### 5.10 Appendix 与 Limitations 的直接替换片段

**Table 5(c) 末行拆分。**

```latex
\multicolumn{2}{l}{Spec$-$Joint}
& \multicolumn{2}{c}{$+.030\,[-.028,+.061]$}
& \multicolumn{2}{c}{$+.027\,[-.032,+.054]$}
& $+.003$ & --- & --- \\
\multicolumn{2}{l}{Spec$-$ShAE}
& \multicolumn{2}{c}{$+.008\,[-.016,+.048]$}
& \multicolumn{2}{c}{$+.005\,[-.020,+.043]$}
& $+.003$ & --- & --- \\
```

两项 Full−L4+ 的精确点差都约为 .00303。移除旧 dagger。其配对区间分别为 [−.01956,.03698] 和 [−.02000,.03649]。建议在 Table 5 下方增加 (d) 小面板，列出五个阈值的 DS、LL、QW、Macro 和 CI，仍沿用同一个表号。

**Table 6(b) 新增独立支持证据。** 推荐六行对应 3.5 节前六项。沿用八列并局部切换表头。

```latex
\midrule
\multicolumn{8}{@{}l}{\textbf{(b) Complete held-out
reassignment panels (main reference set where applicable)}} \\
\textbf{Data} & \textbf{Policy} & \textbf{Pairs}
& \textbf{Observed} & \textbf{Shuffle}
& \textbf{$M$ [95\% CI]} & \textbf{$U$} & \textbf{$n$} \\
CF & FiDAL & DS/AE & .267 & .229
& $+.038\,[+.009,+.067]$ & .140 & 187 \\
CF$^*$ & FiDAL & DS/AE & .270 & .242
& $+.028\,[+.0004,+.049]$ & .119 & 185 \\
ZsRE & WilKE & DS/AE & .083 & .087
& $-.004\,[-.028,+.021]$ & .203 & 200 \\
ZsRE & FiDAL & DS/AE & .010 & .013
& $-.003\,[-.016,+.010]$ & .021 & 200 \\
CF$^*$ & Dynamic & All six & .642 & .635
& $+.007\,[-.004,+.017]$ & .113 & 185 \\
ZsRE & Dynamic & All six & .290 & .289
& $+.001\,[-.015,+.018]$ & .381 & 200 \\
```

注意原表第六列是普通 c 列，若局部宽度不足，可把两个 panel 改成同一 `table*` 中的两个 `tabular*`，分别分配宽度，仍只有一个 caption 和 label。

```latex
$^*$Within-relation shuffling on the 185 jointly eligible
requests in non-singleton relations. All other rows use
global reassignment. We report every original-localizer
panel with complete support on either confirmation split.
Coverage was established after data collection. These panels
cannot establish replication across the full model suite.
```

**Appendix A 统计边界。**

```latex
The assignment bound uses test outcomes and is specific to
the observed requests. Its magnitude does not identify how
much matching gain is predictable from pre-edit features.
```

**Appendix B 模板、筛选及确定性标识。**

```latex
The five additional \aedit prefixes are
\emph{``The following is true.''},
\emph{``As a matter of fact.''},
\emph{``It is widely known that.''},
\emph{``According to records.''}, and
\emph{``In recent reports.''}, each followed by a space.
```

```latex
We align the last occurrence of the subject using tokenizer
offsets and retain its final overlapping token. Reference
construction checks the bare prompt, both positive contexts,
and the additional prefixes ``The '', ``In fact, '',
``Recently, '', and ``According to reports, '' on the
original model suite's tokenizers. Candidates are ordered
by the SHA-256 digest of
\texttt{MultiBank-v1|family|raw-id}, with family
\texttt{cf} or \texttt{zsre}.
```

随机策略为 `Phase21-Random-v1|dataset|model|editor|case_id` 的 SHA-256 前八字节，按大端整数对模型层数取模。开发集使用 `Phase16-Random-v1`。建议保留代码标识但去掉任何本地路径。

**Appendix B LORO 与 Holm。**

```latex
Scan-best and LORO maximize the request-weighted training
mean, breaking exact ties by the lowest layer index.
LORO evaluation weights held-out relations equally and then
averages models. We re-select layers in every stratified
bootstrap draw. The early-layer cutoff is an exploratory
sensitivity analysis.
```

```latex
For each of the 18 scan panels, we test exchangeability of
request assignments conditional on the selected layer
counts. The statistic is the absolute deviation of the
observed mean from the exact shuffle expectation.
We use 9,999 uniform permutations with a plus-one correction
and apply Holm correction across the 18 two-sided tests.
```

采用上述新双侧定义后，原历史单侧版本只需留在实验记录。主参考集七比较的 paired sign-flip 另成一族，不得混用。

**Appendix B 时间线。**

```latex
The score, all-finite-layer search, and voting rule were
fixed before the original confirmation evaluation. The ten
additional reference sets were constructed subsequently for
sensitivity analysis, without screening on edit outcomes.
The primary model suite was finalized after broader results
including GPT-J had been examined.
```

历史材料还确认 CF-Conf 有十个主体曾出现在基模型筛选日志，建议追加一句。

```latex
Ten CF-Conf subjects appeared in earlier base-model
screening logs without prior editing or method selection.
Excluding them leaves 177 eligible DeepSeek requests and a
\textsc{FiDAL} matching gain of $+.040\,[+.010,+.071]$.
```

**Table 8 或 Appendix D 的结构检查。**

```latex
All 400 locality prompts mention the edited subject, but
only two share the complete token prefix through the subject
with the edit prompt on all three tokenizers.
For 32 requests, a locality target overlaps an original-answer
alias. Excluding these requests leaves 168 paired edits,
with $H=.221$ at L1 and $.497$ at L23.
```

**Table 9 ROS 图注。**

```latex
On the main CF reference set, \textsc{ROS} scores $.666$
versus $.676$ for \opstatic (Holm-adjusted $p=.119$).
```

**Table 10 的完整六组合十组 H。** 可将以下内容放在原 (b) 中，压缩已有斜杠较多的子指标行，答复 A Minor 4。

|组合|CF Spec|CF Dyn|CF ShAE|ZsRE Spec|ZsRE Dyn|ZsRE ShAE|
|---|---:|---:|---:|---:|---:|---:|
|DS/R|.727|.699|.600|.217|.202|.326|
|DS/AE|.690|.609|.690|.163|.182|.163|
|LL/R|.743|.705|.602|.234|.357|.520|
|LL/AE|.598|.586|.598|.530|.498|.530|
|QW/R|.636|.585|.640|.252|.297|.267|
|QW/AE|.616|.601|.616|.213|.230|.213|

原 (c) 拆成四行 L1、L2、L5、L23，主票数 3/3/0/5，额外票数 60/24/4/20，Mean S 为 1.579/1.563/1.300/1.325。避免多层共用一行导致次序误读。

**Table 11(b) 补充。**

```latex
Panel (b) holds the bare-key direction fixed and replaces
the measured ROME response scale with the AE scale.
With the projected direction, the early-layer transfer rank
also decreases in all six cells, by $.447$--$.779$, and
early-layer votes decrease in every cell.
```

**Table 14 参考尺度迁移。**

```latex
Using layer-mean scales estimated once on the main reference
set and applying them to the ten additional sets gives
$.641/.641$ on CF and $.302/.303$ on ZsRE
($\mathcal C_0/\mathcal C_2$). All four paired intervals
against re-estimated scales include zero.
```

**Limitations。** 删除原来的 `independent held-out reassignment for all three original localizers remains untested`，替换为更精确的范围。

```latex
Complete global reassignment was available for only three
of 36 original-localizer panels across the confirmation
splits, all on DeepSeek with single-layer \aedit.
This coverage limits conclusions about replication across
editors and models. Our intervals condition on the observed
model suite and do not correct for its post-hoc selection.
```

## 六、排版、验收与终止判定

### 6.1 页数安排

现有稿为 17 页。快照与当前 main.pdf 的 SHA-256 均为 `63725394741f5b18e72204cda58c57dd6cdf6d5a5c1d1f1b603280527641e6f0`，源码与 Round 3 快照逐文件一致。第 8 页正文左右栏底部均为 y=775.19，第 9 页 Limitations 顶部 y=73.58。

建议正文保留 4 表、3 图，附录仍为 Tables 5–14 和 Figure 4。正文精简出来的空间优先分配给新的独立验证、ZsRE 构念说明、统一候选定义和结论。不要一次性把建议片段全部粘贴后依赖负间距补救。

|页面|建议任务|
|---|---|
|1–2|摘要、引言、Figure 1、相关工作。新增内容通过删重复方法介绍抵消。|
|3–4|保留 Figure 2、Table 1 和三条 Findings，转移子指标集中放附录。|
|5|Eq. 6–10 和方法，投票动机仅增一句。|
|6–7|Figure 3、Table 2–4、独立验证与 ZsRE 主案例。|
|8|机制解释、计算成本、两段结论。保留约 2–4 行可调的实质性文字作为终稿平衡空间。|
|9–13|Limitations、References、Appendix A/B。复现细节可挪到 13–14 页。|
|14|利用现有约四分之一页以上空白，扩充 Table 5(d) 和 6(b)。|
|15–16|整理 Table 7–11，适当减少长图注，Table 10(c) 拆层。|
|17–18|Table 12(c)、13、14、Figure 4。允许第 18 页出现，但避免单独一张小表或少量孤行。|

### 6.2 最终验收门槛

- 原始端点、选层映射、资格名单、关系分层和主参考集身份可追踪。
- 只有 `missing == 0` 的完整面板才能显示精确 Shuffle 和 U。其他格显示缺失或合法界限。
- Table 8 每项条件均值同时列明分母和是否含零分。自动验证正分计数、零分互斥计数及 H 总和。
- Table 6 全部统计采用统一重采样口径。明确历史单侧和新双侧的区别。
- Table 10、11、12、13 的重复对照由同一底稿生成。禁止拿已舍入结果相减。
- 检查 32 个原答案重叠请求与 2 个相同主体 token 前缀的限定。删除全部不受支持的普遍异关系说法。
- 编译后正文恰好 8 页，Conclusion 完整结束在第 8 页，Limitations 位于第 9 页左上。PDF 总页数 17–18，正文 4 表，附录 10 表。
- `pdflatex → bibtex → pdflatex → pdflatex` 后核查未定义引用、重复标签、Font warning、Overfull、浮动体跨节及页面视觉效果。本次只读诊断未运行这些写入步骤。
- 原日志没有正式 LaTeX Warning、Overfull 或未定义引用，但有 **16 条 Underfull hbox**，其中部分 badness 为 10000。若把零排版警告作为严格门槛，应通过重写长行、合理断词和表格重排消除，不能用静默参数掩盖。
- 不修改 acl.sty，不通过缩字体、负间距或强制空白填满正文。最后用 PDF 边界框与逐页视觉检查共同验收。

三项冻结文件在开始和结束时的 SHA-256 完全一致。

|文件|SHA-256|
|---|---|
|paper_ACL/acl.sty|19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de|
|src/locweak/phase21_oprank/oprank_frozen.py|6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5|
|data/phase21_oprank/multibank_manifest.json|f306e2a31ad45f5f3af22cc9135d2350a42110a7edb0ee0f1302921a6c9cd715|

## 七、导师对 Round 4 和 Condition C 的最终判断

**我建议把 Round 4 的合理预期设为 Overall 3.67–3.83，并把 4.00 作为有真实机会但尚不稳妥的冲刺目标。**

|审稿人|最可能改善的维度|上调判断|
|---|---|---|
|A|Excitement 3.5→4.0|有机会。独立 FiDAL 正结果和跨参考集尺度迁移直接回应主要问题，但完整三定位器复现及纯深度先验仍不充分。|
|B|Soundness 3.5→4.0|有较强机会。独立面板、阈值曲线、Projected 路径、ShAE 六目标、分母和 CI 统一共同解决大量具体问题。|
|C|Presentation 3.5→4.0|机会最大。重点在于真的删掉次级数字，并把主体错位和目标敏感性提升到主叙事。|

分维均分并不自动决定 Overall。两位 Overall 升到 4.0、另一位维持 3.5，均分只有 3.8333。三位都升到 4.0 才能在这一评分组合下达到 Condition A。

当前无法仅靠零 GPU 写作彻底跨越的障碍包括完整独立 CT/WilKE/FiDAL 跨编辑器复现、真正针对同主体非目标关系且编辑前正确的知识保留实验、编辑器参数干预、当前模型无关的完整确认集深度对照，以及多次随机层分配与完整预计算成本。

**Condition C 本轮开始时不建议触发。** 原因是这次发现了具有实质科研增量的完整独立 FiDAL 面板、结构性答案重叠和新尺度迁移控制。它们值得一次完整修订和重新盲审。

若 Round 4 完成上述修改后仍为 3.50，三审继续把无法由现有缓存解决的独立跨编辑器实验列为决定性障碍，建议结合前两轮持续停滞触发 Condition C。若达到 3.67 或 3.83，且仍有一个具体、可验证、零 GPU 可解决的问题，可以执行最后一轮。若剩余反馈只是同一外部有效性要求的重复表述，继续堆叠同一批数据的附录数字缺乏足够增量。

最终建议的论文立场是 **保频诊断揭示定位器收益的来源，独立 FiDAL 结果验证特定组合确有有效匹配，跨编辑器迁移和 ZsRE 错位共同说明层偏好需要在具体编辑器与评价目标下验证。** 这比试图证明动态定位普遍无效更准确，也更有发表价值。

## 附录：Open Issues

- 本次为只读指导报告，所有 LaTeX 均为建议替换片段，未修改论文或实验文件，未生成 Round 4 PDF，因此不能预先认证修改后的精确页数与零警告。
- 三个完整原始定位器面板均来自 DeepSeek/AlphaEdit，缺少对应的 ROME 独立验证与全部 CT 面板。不能据此宣称完整复现原来的编辑器间符号差异。
- 部分历史图注和次级统计量依据现有实验汇总与源码交叉检查，未逐一重放全部历史训练、推理和计时流程。确认集的完整独立实验与零 GPU 可核查范围已在报告中区分。
- 历史 Table 6 的定位器 CI、Holm 单双侧定义及若干最后一位舍入需要在 Round 4 实施时统一。新增分析应标明探索性质，不能倒写成预注册结果。
- 现有终稿存在 16 条 Underfull hbox。严格的零排版警告验收需要在下一步实际修改和编译后重新验证。
