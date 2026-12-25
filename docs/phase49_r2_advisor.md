# Phase 49 Round 2 · Step 1 资深导师诊断报告

## 一、总裁决与冲刺路线

### 1.1 我的独立判断

当前论文距离明确 Accept 的主要障碍已经从写作转向科学解释。三位审稿人都认可全层反事实矩阵、保持频率的置换和跨编辑器迁移实验。继续增加模型、方法变体或综合排名，边际收益很低。

**Round 2 应确立一句贯穿全文的科学主张。**

> Layer reuse depends on which information is shared. A selector can benefit from a common layer preference, an editor can invalidate that preference, and a stable proxy can still select a poor layer.

建议保持现有标题，尤其保留副标题 Diagnosing Layer Reuse in Rank-One Knowledge Editing。全文围绕三个递进问题展开。

1. 同一编辑器内，动态选层究竟利用了多少请求特异性信息？
2. 更换编辑器后，哪些层偏好仍可迁移？
3. 无答案标签的响应探针能恢复多少有用信息，在哪些条件下会稳定失败？

OpRank 承担第三个问题的实验工具和实际离线选层器两个角色。将其数学来源、可操作性与诊断价值保留下来，取消对完整公式不可替代性的暗示。

### 1.2 三份盲审意见总裁决

P0 必须解决，P1 应解决，P2 有空间再做，P3 本轮拒绝开展。

| 来源 | 审稿诉求 | 合理性 | 等级 | 裁决与理由 |
|---|---|---|---|---|
| A W1/E1/Q1，B M4/N3，C W1/N1/Q1 | 简单深度先验与响应尺度直接竞争 | 极高 | P0 | **采纳**。已有缓存足够完成多种监督和无标签对照，直接决定论文创新边界。 |
| A W5/Q7 | 独立扫描校准静态层 | 极高 | P0 | **采纳**。六组合两个确认集全部覆盖，已经复算。 |
| A W2/E2/Q2，B M1/N2/Q1 | 投影能量、对齐、范数分解 | 极高 | P0 | **部分采纳**。立即纠正因果归因，建议补一次无编辑前向采集。现有缓存不足以分离三个因子。 |
| B M1/Q2 | T 与 −B 排名如何共同改变 | 极高 | P0 | **采纳**。零 GPU，可直接展示早层损失与抵消。 |
| A Q3/E2 | Projected × Unit、Projected × MeanSc | 极高 | P0 | **采纳**。C0 全部已有，C2 仅缺 80 个端点。 |
| B N2，A W5 | T-only、B-only、Bare-T+B | 极高 | P0 | **采纳**。C2 完整，C0 仅 B-only 缺 137 个端点。 |
| B N2 | 打乱正负探针对应关系 | 中 | P2 | **部分采纳**。现有聚合 T/B 无法恢复任意逐探针置换。已有三个直接消融更清晰，暂不增加实验。 |
| A W4，B M2/N1，C W2 | 匹配效应异质性与关系外推 | 极高 | P0 | **采纳**。报告平均绝对值、编辑器分层和删组范围，保留 Oracle 空间。 |
| B M3/N1/Q4，A Q5 | LORO 重选与模型依赖性 | 极高 | P0 | **采纳**。完成删除一个关系后完整重选，以及删除模型的影响分析。 |
| A W3，B M3，C W3/N2 | 十组参考集分模型、Llama 贡献 | 极高 | P0 | **采纳**。已确认 83.68% 净下降来自一个组合，同时发现去掉 Llama 后共享 AE 仍有优势。 |
| C W4/N2，A O5 | H、零分、Gen、Loc 的解释 | 极高 | P0 | **采纳**。利用已有 Table 7/11，前移关键结果。 |
| A Q4，B Q7，C Q3 | 测试前识别不可靠代理 | 高 | P1 | **部分采纳**。明确尚无可靠判别规则，分析失败案例，不依据该案例设计事后阈值。 |
| A Minor 2，B Minor 3/N4，C Minor 9 | Random 重复均匀抽样 | 高 | P1 | **部分采纳**。完整重复不可零 GPU 实现，核对抽样定义与 bootstrap 边界，降低结论强度。 |
| A E3 | CT/WilKE/FiDAL 独立样本置换 | 高 | P2 | **拒绝本轮补跑**。仅 CF-Conf 关系内三者并集已缺 3,551 个端点，超出精修预算。 |
| B N4 | 匹配效应实际意义阈值 | 中高 | P1 | **部分采纳**。报告区间与效应量，不事后定义等效阈值。 |
| B Minor 1 | 末层零分机制 | 极高 | P0 | **立即纠正**。600 次末层扫描中 582 次权重更新非零。 |
| A Minor 3/Q6，B Q5/Q6，C Q4 | 数据筛选、模型选择、开发时间线 | 极高 | P0 | **采纳**。按历史清单披露，明确事后模型组合选择。 |
| A Minor 4，B Minor 5/Q3 | 相关性、重采样定义 | 高 | P1 | **采纳**。已有代码能够精准回答。 |
| B Minor 2 | locality 分母、归一化与解码 | 高 | P1 | **采纳**。补充匹配规则、样本资格、截断与空集合处理。 |
| B Minor 4，C Q5 | ROS 和强基线可见性 | 高 | P1 | **采纳主参考集 ROS**，拒绝重跑十组。公开其 .666 与校正后 p=.119。 |
| A Minor 5，B Minor 6，C Q6/O4 | 冷启动成本与摊销 | 中高 | P1 | **部分采纳**。给出成本公式和已知缓存条件，无法从文件时间戳推断构建耗时。 |
| A Minor 1/6，B Minor 7，C Minor 1–3 | 摘要减负、概念直觉、证据前移 | 高 | P0 | **采纳**。替换叙事，不新增主文大型表格。 |
| C Minor 4–8 | 图表密度、底纹、审计式用语 | 高 | P1 | **采纳**。保留成功视觉结构，局部修整。 |
| A O1/O3，B O3/O5，C O5 | 多层、新模型、改变 λ 或投影阈值 | 范围外 | P3 | **拒绝**。改变研究问题及冻结边界。 |
| A O2/O4，B O1/O2，C O1/O2 | 新 bank、增加负例、自然探针 | 可作后续研究 | P3 | **拒绝**。现有十组能够回答参考样本敏感性，无法回答增加负例数的因果效果。 |
| B O4，C O3 | 请求属性预测、代表性文本案例 | 中 | P2 | **暂缓**。100 条扫描易产生探索性过拟合，Ferrari 与 Llama 失败案例已经足够。 |

**本轮只批准四个分析包。** 深度对照、方向尺度与探针路径、关系模型稳定性、定义与事实纠偏。第五项仅在需要保留投影能量解释时启用，即低成本的无编辑前向重放。

---

## 二、缓存实地核查与精准补充分析

### 2.1 资产地图与可复用入口

以下路径均相对于当前仓库。历史 Round 2/5/6 对应 `phase48_experiments`，需要与本次 Phase 49 Round 2 区分。

| 内容 | 确切路径与入口 | 核查结果 |
|---|---|---|
| 100 请求扫描清单 | `data/phase37_empirical_expansion/emp100_manifest.json` | 10 关系、100 个共同请求，原始 50 与扩展 50 的 ID 完整。 |
| 原有扫描与定位器 | `results/phase7_empirical/{scans,locators}/` | Llama/Qwen 历史请求，需要与后续替换记录合并。 |
| 共同有效原始 50 | `results/phase36_deepseek_paper/emp50/` | 含 DeepSeek 和替换请求。 |
| 新增 50 | `results/phase37_empirical_expansion/emp100/` | `scan_*jsonl` 与 `loc_*jsonl`。 |
| 统一扫描读取 | `src/locweak/phase37_empirical_expansion/analyze_emp100.py` 的 `read_subset_panel` | 已重建六个 `[100,L,7]` 面板，19,600 条结果，含 H、子指标、KL、param_update_norm。 |
| 900 条定位分数 | `src/locweak/phase48_experiments/run_round4_analyses.py` 的 `_load_all_900_locator_scores` | 原始 CT、WilKE、FiDAL-down@1 选择均可重建。 |
| 确认集及参考集 | `data/phase21_oprank/prepared/{cf_confirm,zsre_confirm}.json`、`data/phase21_oprank/multibank_manifest.json` | 主参考集20条、额外10×20条，确认请求与扫描主体互斥。 |
| DeepSeek 资格 | `data/phase35_deepseek/prepared/deepseek_eval_manifest.json`、`data/phase35_deepseek/screening/*.jsonl` | 可逐ID解释全部排除。 |
| 主体实验端点 | `results/phase16_formal/endpoints/`、`results/phase21_oprank/endpoints/`、`results/phase28_fixed/endpoints/`、`results/phase35_deepseek/endpoints/`、`results/phase36_deepseek_paper/missing_endpoints/` | 必须通过历史读取器处理协议和重复键。 |
| 后续补齐端点 | `results/phase46_experiments/missing_edits/*.jsonl`、`results/phase48_experiments/missing_edits/*.jsonl` | 已并入核验，不能遗漏带 `_L{layer}` 的分片。 |
| 统一端点入口 | `src/locweak/phase36_deepseek_paper/analyze_evaluation.py::complete()`、`src/locweak/phase48_experiments/analyze_phase48_round2.py::load_all_endpoints()` | 前者 120,900 条，合并后 126,217 条，覆盖多个数据集和编辑器。 |
| 参考集原始探针 | `results/phase48_experiments/exp1_raw_{model}.npz` | 每模型242个数组，含主集和十组 T、B、c0、Unit、交叉及 bare-key 控制。 |
| 扫描探针 | `results/phase48_experiments/exp2_emp100_signals_{model}.npz` | 每模型8个数组，含两编辑器的 T/B/S/c0，ID 已和 manifest 对齐。 |
| 跨模型尺度与消融 | `results/phase48_experiments/phase48_round5_summary.json` | 已有 donor LOMO 曲线、深度控制、部分消融，需要区分缺失端点与完整结果。 |
| 最终统计 | `results/phase48_experiments/phase48_round6_summary.json` | 包含六目标、九格消融、十组策略、相关性及缺失审计。 |
| 编辑器因子 | `results/phase7_empirical/cov_cache/{llama3.1,qwen3-8B}/`、`data/phase34_pilot/cov_cache/deepseek-llm-7b-base/` | 三模型分别存在32、36、30组 `layer_*.pt` 和 `null_u_layer_*.pt`。 |

模型文件名使用 `deepseek-llm-7b-base`、`llama3.1`、`qwen3-8B`，数据键使用 `cf_confirm`、`zsre_confirm`，额外参考集使用 `bank_01` 至 `bank_10`。

特别提醒，当前的 `run_round6_analyses.py` 有写 missing plan 和 summary 的操作。后续实现应复用读取及纯计算函数，另设 Phase 49 输出目录，避免直接运行历史主程序覆盖资产。本次核验只在内存完成。

### 2.2 分析包 A：直接回答深度先验能解释多少

#### A1. 六组合最重要的新对照，全部零 GPU

固定六组合顺序为 DeepSeek-R、DeepSeek-AE、Llama-R、Llama-AE、Qwen-R、Qwen-AE。下表均为实际复算结果，Δ 表示十组 Full 减相应基线，95% CI 使用10,000次共享参考集与请求的双向重采样，种子202761。监督校准层视为已固定，区间没有包含重新抽取开发集的误差。

| 策略 | 选择层或规则 | 是否需要编辑结果标签 | CF H | ZsRE H | CF Δ [95% CI] | ZsRE Δ [95% CI] |
|---|---|---|---:|---:|---|---|
| Fixed | 5/6/5/6/5/6 | 否 | .6401 | .2231 | +.028 [.014,.043] | +.045 [.023,.067] |
| Relative preset | 将 L5/6 按32层模型相对深度映射，5/6/5/6/6/7 | 否 | .6410 | .2228 | +.027 [.013,.042] | +.045 [.025,.066] |
| Unit + early exclusion | R 用全域 Unit，AE 用 L4+ Unit，同一批探针投票 | 否 | .6511 | .1774 | +.017 [.004,.031] | +.091 [.073,.108] |
| Donor depth | 其他两个模型 CF 扫描质量曲线，按相对层深线性插值后平均并取最大值，4/5/4/5/3/6 | 需要其他模型标签 | .6325 | .2051 | +.036 [.022,.051] | +.063 [.041,.086] |
| Scan-best | 每模型每编辑器取100条 CF 扫描平均 H 最大层，2/5/3/16/7/6 | 是 | **.6677** | **.2609** | **+.0007 [−.0118,.0131]** | **+.0072 [−.0122,.0274]** |
| Scan-best L4+ | 同上，排除前四层，4/5/4/16/7/6 | 是 | .6571 | .2740 | +.011 [−.002,.024] | −.006 [−.027,.015] |
| Dev shortlist | 在各自开发集上，从统一 L5、L6、Scan-best 三个候选中校准 | 是 | .6735 | .2794 | −.005 [−.017,.007] | −.011 [−.032,.009] |
| Simplified | R Unit，AE MeanSc | 无编辑标签，AE 仍需投影因子 | .6750 | .2641 | −.007 [−.016,.003] | +.004 [−.008,.018] |
| Full | 冻结策略 | 无编辑标签，需原生编辑器因子 | .6683 | .2682 | — | — |

Dev shortlist 在 CF-150 上选择 2/5/3/16/6/6，在 ZsRE-100 上选择 6/6/3/16/6/5。两者与对应确认集的归一化主体交集均为零。它使用有标签的受限开发候选集，不能称为独立 ZsRE 全层最优。ZsRE 开发集全层矩阵还缺6,045个端点，本轮不补。

**正式论文建议只新增三行。** 主表放 Unit + early exclusion 与 Scan-best，附录放 Relative preset。Dev shortlist 作为有标签敏感性保留一行或一句。Donor depth 和 Scan-best L4+ 可留在实验记录，不必全部塞进论文。

上述新策略是在既有结果可见之后提出的分析，统一标为 post-hoc sensitivity。历史 Fixed 是预设基线，新增 Relative 是追问深度混杂的敏感性对照，两者不能混淆。

#### A2. 六组合逐项差异

下表给出两个最重要控制的分项配对差异。每行按各模型实际有效请求计算，保持 DeepSeek 的187条。

| 组合 | Scan层 | CF Full−Scan | ZsRE Full−Scan | CF Full−Unit/L4+ | ZsRE Full−Unit/L4+ |
|---|---:|---|---|---|---|
| DS/R | 2 | −.013 [−.035,.003] | +.020 [−.002,.054] | −.009 [−.025,.003] | +.020 [−.002,.054] |
| DS/AE | 5 | +.005 [−.024,.034] | +.005 [−.064,.075] | +.018 [−.016,.056] | +.075 [.011,.139] |
| LL/R | 3 | +.045 [.017,.075] | −.021 [−.073,.030] | +.015 [−.004,.040] | +.001 [−.031,.031] |
| LL/AE | 16 | −.030 [−.072,.013] | +.061 [.008,.115] | +.109 [.056,.168] | +.448 [.390,.507] |
| QW/R | 7 | +.013 [−.022,.046] | −.025 [−.073,.022] | −.017 [−.041,.0004] | −.002 [−.020,.014] |
| QW/AE | 6 | −.015 [−.042,.004] | +.004 [−.028,.036] | −.013 [−.037,.006] | +.003 [−.024,.031] |

新增区间均为未多重校正的诊断区间。不要将其中个别显著单元写成新的确认性发现。

**导师裁决。** 这组结果比继续证明 Full 领先更有科研价值。已有100请求监督层校准时，在 CF 上平均质量基本持平。无标签简单早层排除仍未恢复所有收益，尤其是 Llama-AE。因而可以合理主张 OpRank 在无需试编辑标签时恢复了有竞争力的层偏好。现有证据不足以主张它普遍优于有标签的深度校准。

#### A3. 把早层回避与剩余尺度信息精确分开

最干净的比较固定最终 AE、bare 方向、上下文探针、投票规则和候选掩码，比较 MeanSc 与精确 Unit。它比将数值上接近1的 Key-R 直接称为 Unit 更严格。

| AE 对照 | CF | ZsRE |
|---|---:|---:|
| Unit，C0 | .3841 | .0846 |
| Unit，C1 | .5965 | .1272 |
| MeanSc，C0 | .6444 | .3001 |
| MeanSc，C1 | .6440 左右 | .3029 左右 |
| MeanSc−Unit，C0 | +.2603 [.229,.292] | +.2154 [.187,.245] |
| MeanSc−Unit，C1 | +.0475 [.023,.074] | +.1756 [.147,.205] |
| 两个尺度收益的差 | +.2128 [.185,.240] | +.0398 [.022,.059] |
| C1 删除 Llama 后 | +.0066 [−.012,.026] | +.0451 [.014,.077] |

C1 下分模型的 MeanSc−Unit 分别为 CF 的 +.0139、+.1293、−.0006，以及 ZsRE 的 +.0878、+.4367、+.0024。

这给出本轮最有价值的进一步发现。CF 剩余尺度收益高度集中于 Llama，ZsRE 在去掉 Llama 后仍可观察到一些收益。Qwen 的有效层本来就集中在相近区域，精确尺度几乎不改变结果。

旧表 Key-AE−Key-R 的 `.253→.041` 可以保留。约84%是候选域限制后消失的差值比例，包含重新排名及重新投票的交互，不能写成84%的编辑器物理因果效应由早层解释。

#### A4. 已有 LOMO 曲线与二次平滑，是否值得补 GPU？

`run_round5_analyses.py::_donor_lomo_curve` 的实际实现是将其他两个模型各自的平均 AE c0 归一化，在相对深度插值、平均后做单调回归。它无需目标模型投影因子，但使用了其他模型的投影尺度。应称为 transferred response profile，避免称为纯 depth-only。

扫描集已有完整十组结果。LOMO .5613、Full .5679、MeanSc .5723、Unit .3557。LOMO−Full 为 −.0065，原有请求区间 [−.0241,.0118]。

确认集已复核缺口如下。

| 方法 | CF 缺失 | ZsRE 缺失 | 裁决 |
|---|---|---|---|
| Donor LOMO，C0 | LL L7 55、L8 79、QW L8 80，共214 | QW L30 179、L32 186，共365 | 579条，已有更干净的零GPU策略，P2暂缓。 |
| 本次核验的二次平滑，C0 | DS L13/17/22，共407 | DS L16与QW L12，共357 | 764条，不批准。 |

二次平滑的核查口径是对各 bank 每层正 c0 均值取对数，拟合归一化深度的二次式后指数还原，再乘 Unit 的 T/B。它仍使用目标模型投影信息。缺失数量只适用于此明确定义。

**无论后续结果正负的写法。** 若平滑曲线追平 Full，结论为粗粒度深度结构足以恢复大量收益。若 Full 领先，仅能说明相对于该具体平滑族存在剩余预测信息。不得由此宣称排除了所有深度函数。

预计现有 CPU 缓存完成 A 包需数十秒至数分钟，主要消耗是历史面板合并和重采样。

### 2.3 分析包 B：方向×尺度与双探针作用路径

#### B1. 真实可用字段与完整交叉构造

`exp1_raw_{model}.npz` 每个 bank 中实际存在以下键。

- `{dataset}__{bank}__unit_key_ts`，形状 `[20,L,2]`。
- `{dataset}__{bank}__alphaedit__own`、`__rome__own`。
- 两编辑器的 `__c0`、`__plain_key_unit`、`__swapped_raw`、`__swapped_unit`。

`own` 的最后两维为 T、B。额外十组所有相关 c0 均为正，能够直接在 float64 中计算。

设 F 为 AE 原生两通道数组，U 为 Unit 两通道数组，a 为相应 c0，m 为每个 bank 内的逐层正均值。新增控制为

```latex
\begin{align}
(T,B)_{\mathrm{Proj,Unit}} &= (T,B)_{\mathrm{Full}}/c_0,\\
(T,B)_{\mathrm{Proj,Mean}} &= (T,B)_{\mathrm{Full}}\,\bar c_\ell/c_0.
\end{align}
```

实现时将比例扩展到最后一维，保留历史五种控制的共同有效掩码。先检查新增数组的有限性，再在每个候选域内重排；不能复用全域计算好的秩直接切片。每个提示的最高 S 取最低物理层，20票众数并列按平均有限 S、最低层处理。

我已检查十组额外参考集60次 AE Full 的胜层和60次 ROME Full 的胜层，均与历史策略一致。

#### B2. 实际复算的完整方向×尺度主表

最终编辑器均为 AE，C0，十组参考集。

| 方向 | 尺度 | CF | ZsRE | 所需GPU |
|---|---|---:|---:|---|
| Bare | Unit | .3841 | .0846 | 0 |
| Projected | Unit | .3904 | .0845 | 0 |
| Bare | MeanSc | .6444 | .3001 | 0 |
| Projected | MeanSc | .6437 | .3060 | 0 |
| Bare | AE native | .6372 | .2994 | 0 |
| Projected | AE native，Full | .6346 | .3020 | 0 |

Projected−Bare 在 Unit 尺度下分别为 +.0063 [−.0195,.0309] 和 −.0001 [−.0066,.0068]；MeanSc 下为 −.0007 [−.0119,.0121] 和 +.0059 [−.0146,.0269]；原生 AE 尺度下为 −.0026 [−.0146,.0104] 和 +.0027 [−.0195,.0239]。

建议增加明确的交互量

```latex
I=(H_{P,A}-H_{P,U})-(H_{K,A}-H_{K,U}).
```

其中 P、K 为 projected/bare，A、U 为原生 AE/Unit。CF 的 I=−.0089 [−.0394,.0229]，ZsRE 为 +.0028 [−.0213,.0259]。以 MeanSc 替代 A 后分别为 −.0071 [−.0378,.0260] 和 +.0060 [−.0148,.0277]。

**重要判断。** 两种方向上都存在大幅尺度效应，没有清晰的方向×尺度交互证据。禁止写成投影方向绝对无用或统计等效。它仍是实际 AE 更新和原生尺度生成的一部分。

#### B3. T 与 −B 究竟如何造成早层回避

固定 bare 方向，正尺度 a 满足 T'=aT 与 B'=aB。原始响应同时收缩会降低 T，也可能改善 −B 的偏好秩。不存在普遍数学保证使 T 自动压倒 −B。需要直接报告冻结评分器上的秩变化。

下表使用 Key-R→Key-AE、C0 内归一化秩，在每个 bank 的20个提示与10组之间等权汇总。括号为 ΔR(T)、ΔR(−B)，正值均表示更受偏好。

| 数据与模型 | L0–3 秩变化 | L4+ 秩变化 | 早层单提示胜票 /200 |
|---|---|---|---|
| CF DeepSeek | (−.626,+.161) | (+.096,−.025) | 162→7 |
| CF Llama | (−.829,+.020) | (+.118,−.003) | 191→0 |
| CF Qwen | (−.500,+.125) | (+.063,−.016) | 40→23 |
| ZsRE DeepSeek | (−.605,+.129) | (+.093,−.020) | 159→0 |
| ZsRE Llama | (−.667,+.024) | (+.095,−.003) | 154→0 |
| ZsRE Qwen | (−.515,+.165) | (+.064,−.021) | 38→7 |

Qwen 即使出现早层平均秩下降，最终众数仍大多集中在5–7层。这个反例说明平均秩变化、单提示投票和最终离线胜层属于三个不同层次。

这里的 L4+ 是同一个 C0 排名中的后段统计，与先限制候选集合再计算 C1 的策略实验不同。全部层秩和恒定，后段均值对早段变化存在机械补偿，不能将两者当作独立证据。

建议主文只呈现 Llama/CF 的代表性数值与原有40/40最终胜层转移，完整六行放入 Table 10 一个小面板。

#### B4. T-only、B-only 与 Bare-T+B

| 数据与候选域 | Full | T-only | B-only，即仅−B | Bare-T+B |
|---|---:|---:|---:|---:|
| CF C0 | .635 | .641 | .344 | .450 |
| CF C2 | .636 | .634 | .590 | .476 |
| ZsRE C0 | .302 | .215 | [.052,.075] 缺失界 | .275 |
| ZsRE C2 | .307 | .295 | .128 | .271 |

Bare-T+B 将原生 T 替换为 c0，保留原生 B。它与单独投票最大 c0 的 `.107/.129` 是两个不同实验，应优先使用前者回答上下文探针增量。

C2 上 Full−T-only 为 CF +.0015 [−.0171,.0246]、ZsRE +.0123 [−.0175,.0405]。Full−B-only 为 +.0461 [.0221,.0717] 和 +.1791 [.1490,.2102]。Full−Bare-T+B 为 +.1600 [.1178,.1958] 和 +.0362 [.0176,.0557]。

**一个值得前移的新发现。** ZsRE C0 下 Full−T-only 为 +.0867 [.0339,.1368]。Llama/AE 的 T-only 在十组中6次选 L31，4次选 L30，两个层的 H 分别约 .004 和 .410。仅排除末层后，三模型平均差距降至 +.0118 [−.0184,.0404]。

恰当结论是 Context Transfer 在内部候选域存在较清楚的增量，Spillover 的平均增量受到候选范围影响，某些环境中可帮助避开极端层。不要把它升级为额外负例探针必然捕获真实 locality 的机制。

#### B5. 端点补齐的最小清单

| 任务 | 实际缺口 | 预计 A100 时间 | 决策 |
|---|---:|---|---|
| C0 完整2×3方向尺度 | 0 | CPU分钟级 | 必做 |
| C1/C2 Projected×Unit | 0 | CPU秒至分钟 | 必做 |
| C1/C2 Projected×MeanSc | CF Qwen AE L8，80个独立请求 | 约6–10分钟加加载 | 可批准，同80条同时覆盖两个域 |
| C0 B-only | ZsRE DeepSeek AE L0，137个独立请求 | 约6–10分钟加加载 | 可批准 |
| C0/C2 T-only、Bare-T+B | 0 | CPU分钟级 | 必做 |
| C2 B-only | 0 | CPU分钟级 | 必做 |
| 新几何因子采集 | 缺逐提示向量或几何标量 | 三模型并行约5–15分钟，另计装载 | 建议批准，无需编辑 |

两个端点缺口并集为 **217**。本次没有实际补跑，所以 CF C2 Projected×MeanSc 的完整均值尚未知，范围 [.6392,.6525]；ZsRE C0 B-only 为 [.0517,.0745]。两者是把缺失 H 分别置0和1得到的识别界，绝非置信区间。

后续只使用 GPU 0–3。建议 GPU0 执行 DeepSeek L0、GPU1 执行 Qwen L8，剩余资源用于前向几何采集。复用 `src/locweak/phase48_experiments/run_exp1_missing_edits.py` 的单端点评价和每层两个已缓存样本一致性检查，另存新阶段输出。严禁依赖 `scripts/run_phase21_pipeline.py` 的历史默认卡号。

若完全禁止 GPU，C0 全交叉和 C2 三项探针已经构成最低充分方案，无需为了版面完整强行补齐。

### 2.4 投影能量归因：必须给出的数学裁决

令 b 为探针前向的 bare key，p=P k̄。对于 p 非零，严格恒等式为

```latex
\begin{equation}
 c_0=
 \underbrace{\frac{\|p\|^2}{\lambda+\|p\|^2}}_{\text{projected energy}}
 \underbrace{\frac{b^\top p}{\|b\|\|p\|}}_{\text{alignment}}
 \underbrace{\frac{\|b\|}{\|p\|}}_{\text{norm ratio}}.
\end{equation}
```

第三项必须是范数比。若使用投影空间内的夹角，则第二、三项改为 cos(Pb,p) 和 ‖Pb‖/‖p‖，两套分解都成立，必须选择一套一致报告。普通 cos(b,k̄) 不能直接代替其中的对齐因子。

`_extract_duals_at_layer` 的实际分母为 λ+k̄ᵀp。正交投影下等于 λ+‖p‖²。复算时还需报告两者的数值偏差和重建 c0 的误差，以区分浮点实现与解析恒等式。

**缓存结论非常明确。** 现有 exp1/exp2 保存聚合 T、B、c0，未保存逐提示的 b、k̄、p、‖p‖、‖b‖ 或拟合后的 v。模型级 null basis 的存在无法单独恢复请求级投影能量。现阶段无法断言低投影能量主导。

已有扫描 AE c0 的 L0–3 和 L4 至倒数第二层均值分别是 DS .413/.904、LL .210/.738、QW .610/.964。能确认响应收缩现象，尚不能确认其内部来源。

**低成本几何采集方案。** 复用 `run_exp1_restricted_replay.py` 的原生 key 抽取、`run_exp2_layer_validation.py` 的100请求顺序，以及 `phase21_oprank/run_m1_m2_locators.py::_extract_duals_at_layer`。只增加独立采集脚本，逐层返回以下标量。

`case_id, model, layer, b_norm, p_norm, b_dot_p, kavg_dot_p, alignment, energy, norm_ratio, c0_reconstructed, c0_original`。

优先复用扫描100条，因为具备真实逐层 H 和更新范数。资源充足再对已有两数据集十组提示重放，无需新 bank，也无须拟合答案。历史元数据记录原扫描探针运行约93/146/117秒，完整参考提示重放约200/285/275秒，适合作为吞吐量参考。

正 c0 上使用配对分解

```latex
\Delta\log c_0=\Delta\log E+\Delta\log A+\Delta\log N.
```

先逐请求在两个预定区间内平均 log 项，再计算早层减内部层、逐模型报告。不要以三项均值乘积近似平均 c0。若存在非正项，单独报告频数与原始分布，不通过任意 epsilon 将其强行变成正值。能量与范数比共享 ‖p‖，该分解是描述性恒等式，不能解释为三个相互独立的因果贡献。

- 能量项稳定主导且跨模型一致时，写 `Lower projected energy accounts for much of the observed attenuation in the score.`
- 对齐或范数比主导时，写 `The attenuation tracks changes in projected alignment and key norms.`
- 多项抵消时，写 `The balance between projected energy, alignment, and key norms varies across models.`
- 不做采集时，完全删除 `where projected key energy is small relative to lambda`，只写观测到的 c0 和排名。

扫描 JSONL 中 `param_update_norm` 是 `WeightGuard.measure()` 对实际更新前后参数差的 L2/Frobenius 范数。在 AE 上，早层与内部层均值分别为 DS 1.708/6.711、LL .203/1.652、QW 2.289/6.858。可以作为补充行为证据。它不等于 ‖v‖，也不等于 ‖v‖|g|。BF16 落权后实际差值亦不保证精确秩一。不要据此反推缺失 v。

---

## 三、分析包 C：稳健性与结论边界

### 3.1 扫描集逐关系删除与逐模型删除

重算规则如下。每次删除关系 g 后，保留9个关系；再对其中每个目标关系，以其余8个关系按请求等权重新选层，对9个目标关系等权汇总。Shuffle 同步删除该关系，重新计算 p_l 与各层均值。模型删除后用剩余两个模型等权平均。

| 统计量 | 原结果 | 删除任一关系的范围 | 去DS | 去LL | 去QW |
|---|---:|---:|---:|---:|---:|
| Global matching | +.00276 | +.00024 至 +.00682 | +.00040 | +.00473 | +.00316 |
| Within-relation matching | +.00444 | +.00217 至 +.00664 | +.00222 | +.00558 | +.00552 |
| ROME matching | −.01279 | −.01602 至 −.00933 | −.01205 | −.01132 | −.01500 |
| AE matching | +.01831 | +.01556 至 +.02297 | +.01284 | +.02077 | +.02132 |
| R→AE loss | .15445 | .07066 至 .25422 | .17564 | .06229 | .22543 |
| AE→R loss | .01665 | .00080 至 .07053 | .01703 | −.00561 | .03852 |
| 两方向差 | .13781 | .05105 至 .19902 | .15861 | .06789 | .18692 |
| R→AE L4+ loss | .04624 | .00359 至 .05495 | .05611 | .01949 | .06311 |
| 排除早层的改善 | .10822 | .05980 至 .22728 | .11953 | .04280 | .16232 |

其中删除 P36 后 R→AE 损失最小，删除 P937 后最大。该波动本身值得披露。删组范围是影响分析，不是置信区间，不提供新关系总体的独立显著性检验。

原始10折的选层频数可以非常紧凑地呈现。

| 模型 | ROME 原生胜层 | AE 原生胜层 |
|---|---|---|
| DeepSeek | L2×7，L3×2，L4×1 | L5×9，L7×1 |
| Llama-3.1 | L3×7，L0×3 | L16×10 |
| Qwen3 | L7×7，L6×2，L5×1 | L6×9，L5×1 |

十个目标关系按 P103、P159、P17、P176、P178、P27、P30、P36、P37、P937 排列时，三模型平均 R→AE 损失依次为 .095、.265、.160、.218、.288、.043、.046、.257、.097、.075。精确选层列表可放运行结果，论文用频数足够。

**可写结论。** 小的有符号匹配均值在删组下持续存在；相反的编辑器方向也持续存在。但去 FiDAL 后差距区间跨零，新50条的 AE 匹配效应接近零。Llama 放大迁移代价，却没有完全制造这个现象。

**不能写的结论。** 动态定位普遍无效、两方向存在已确证总体不对称、分编辑器选层总是必要。原始两方向直接差 CI [−.002,.205]、Spec−ShAE [.−016,.048] 和 Spec−Joint [−.028,.061] 都应约束解释。

### 3.2 十组参考集分模型分解

下表数值已从逐请求端点复算。每个模型内部对R与AE等权，Zero 为逐编辑 H=0 的比例，先计算所有银行与请求的零分指示再平均。

| 数据/模型 | Fixed H/Gen/Loc/Zero% | Dynamic | Spec | ShAE |
|---|---|---|---|---|
| CF DS | .676/.638/.861/23.0 | .654/.607/.862/25.1 | .708/.626/.930/20.2 | .645/.639/.792/24.6 |
| CF LL | .605/.563/.865/30.0 | .645/.611/.868/26.2 | .671/.595/.921/24.1 | .600/.578/.835/30.3 |
| CF QW | .639/.533/.948/27.0 | .593/.524/.902/32.0 | .626/.528/.940/28.5 | .628/.531/.942/28.2 |
| ZsRE DS | .219/.618/.320/74.2 | .192/.519/.407/77.6 | .190/.493/.427/77.9 | .245/.509/.511/72.7 |
| ZsRE LL | .215/.525/.375/74.5 | .428/.691/.504/51.7 | .382/.678/.459/57.0 | .525/.745/.609/42.0 |
| ZsRE QW | .234/.545/.338/72.5 | .263/.557/.376/69.3 | .232/.557/.333/72.7 | .240/.570/.333/71.9 |

CF 上 Spec−Fixed 的各模型平均差为 +.0325、+.0656、−.0135。ZsRE 上为 −.0293、+.1666、−.0020。

**83% 的精确核验。** ZsRE 主参考集 Spec=.318586，十组 Spec=.268170，下降 .050416；LL/R 从 .48663 降至 .23351，对六组合净下降贡献 .25312/6=.04219，占 **83.68%**。这是带符号净变化的贡献率，其他组合存在抵消，不应称为83.68%的全部代理错误。

进一步删除整个 Llama 后，十组的关键差异为

| 对比，Spec−基线 | CF | ZsRE |
|---|---|---|
| Fixed | +.0095 [−.0064,.0255] | −.0157 [−.0422,.0102] |
| Dynamic | +.0439 [.0243,.0647] | −.0165 [−.0414,.0076] |
| ShAE | +.0305 [.0171,.0439] | −.0309 [−.0509,−.0103] |

主参考集删除 Llama 后相对 Fixed 为 CF +.02093，ZsRE −.00039，和当前 Limitations 一致。

这组结果应该在主文明确说出两层含义。第一，超过 Fixed 的优势依赖 Llama。第二，CF 与 ZsRE 对共享 AE 层的相反相对偏好在剩余两模型中仍然存在。后者是极有潜力提升 Excitement 的发现。

### 3.3 Random 的真实可行性与统计边界

核查所有历史端点后，CF-Conf 的全层矩阵还缺 **17,050** 个端点，ZsRE-Conf 缺 **9,126** 个。ZsRE 每增加一次完整独立均匀分配，预期需补约274个已有缓存外的请求层组合。1,000次独立抽样几乎会覆盖全部缺口。

因此明确拒绝假装可以从当前非均匀缓存中均匀抽1,000次。只在已缓存层抽样会改变 Random 的目标分布，且缓存本身由定位器与此前实验选择产生。

我复现了当前十组 ZsRE Spec−Random 的精确点估计 −.02652079，原10,000次双向区间 [−.053531,−.000849]。同一固定 Random 配置下增加到100,000次，约为 [−.05299,−.00029]。以202761至202770十个 bootstrap 种子各做10,000次，部分上界变为微正，最高约+.00026。

这衡量的是区间估计的 Monte Carlo 敏感性，并没有生成新的 Random 策略。建议主文写 `below the sampled random baseline`，删除任何稳定显著低于均匀随机期望的暗示。Table 11 保留原始区间，并说明其条件。

扫描集可以直接计算去掉末层的精确均匀期望，结果为 .45143，原值 .43742。静态预设层仍较高。放附录一句即可，无需新增表格。

### 3.4 本轮资源与停止条件

| 工作包 | CPU | GPU | 建议 |
|---|---|---|---|
| A 深度先验与校准 | 约1–5分钟 | 0 | 已核验，正式固化复算 |
| B 主交叉、排名、C2探针 | 约1–5分钟 | 0 | 已核验，正式固化复算 |
| C 删关系、删模型、十组分解 | 约1–5分钟 | 0 | 已核验 |
| 定义、表格、统计协议核对 | 人工精修 | 0 | 必须执行 |
| 逐层几何因子 | 少量汇总 | 约5–15分钟并行前向，另计装载 | 唯一优先新增的模型运行 |
| 217个缺失端点 | 少量汇总 | 约10–20分钟并行含常规装载，依机器而定 | 可选，补齐后停止 |
| LOMO、二次平滑全确认集、独立定位器置换、新Random矩阵 | — | 数百至上万端点 | 拒绝 |

以上耗时是基于历史记录的工程估算。达到完整C0交叉、C2探针、删组分析和明确机制边界后，即使不补GPU也应进入写作阶段。

---

## 四、科研叙事与逐章精修

### 4.1 叙事结构

本地 ACL 参考稿 AdaEdit、DECODE、FiDAL 的可借鉴之处是问题出现足够早、研究观察与工具设计之间过渡简洁，以及结果只承担最重要的论证任务。工程类参考稿的经验研究组织方式适合本文的三个问题，但不宜恢复审计式的实验流水账。

推荐保留当前章节顺序，改两处标题。

```latex
\section{Probing Layer Preferences with \oprank}
\section{When Does Layer Reuse Work?}
```

§4 是主要诊断发现，§5 是用于检验层偏好的响应探针，§6 是独立请求上的复用、控制与失效。若标题改动引起额外断行，优先保留现有 Evaluation 标题。

### 4.2 Abstract，当前第1页002–028行

目标从27行收至约24–25行。删掉主参考集全部收益细节、失败子指标和完整术语堆叠。优先交代十组结果，降低单一主参考集偶然性的影响。

```latex
Can a knowledge editor reuse a layer across requests,
and can a different editor reuse that layer?
We evaluate \textsc{ROME} and single-layer \aedit at every
layer of three language models, yielding 19,600 edits on
100 \textsc{CounterFact} requests.
Shuffling the layers chosen by three dynamic localizers
across requests reduces their mean score by only 0.003,
with opposite effects across editors.
Transferring layers selected for \textsc{ROME} to \aedit
costs 0.154 on held-out relations.
We introduce \oprank to probe which features of a rank-one
update help identify reusable layers before fitting a target.
Across ten reference sets, offline selection scores 0.668
on held-out \textsc{CounterFact}, close to a static layer
calibrated with edit outcomes.
On \textsc{ZsRE}, it trails dynamic selection
(0.268 vs.\ 0.294) and a sampled random baseline (0.295).
These results distinguish a selector's layer preferences
from its ability to match requests and predict edit quality.
```

若排版仍拥挤，删除最后一句中的 `and predict edit quality`，不要删 ZsRE 的动态反转。摘要可在首轮编译后用 `from 20 unlabeled prompts` 补足预算。

### 4.3 Introduction，第1–2页030–095行

**030–049行保留。** Ferrari 是有效的轻量实例，两个 reuse 定义清楚。

**050–061行替换末三句，约删5加5。**

```latex
Shuffling the selected layers across requests changes the
mean score from 0.475 to 0.472.
This small average combines gains for \aedit and losses
for \textsc{ROME}.
An oracle that chooses a layer per request still outperforms
the best shared layer by 0.164.
```

避免目前 `a useful layer preference can often be shared` 从一个小的汇总差异直接跃迁到无监督可部署性。

**062–070行保留事实，精简过渡。**

```latex
Which properties of an update can identify a useful layer
before we try an edit?
```

**071–082行替换，约删12加11。**

```latex
We use \textbf{\oprank} to probe this question.
A rank-one update has an input direction that determines
which keys activate it and a scale that controls the
response on the original prompt.
Both are available before fitting the answer.
We probe responses to the same subject in new contexts and
to other subjects.
\textbf{\opstatic} uses 20 unlabeled prompts to select a
layer for subsequent edits.
```

**083–095行替换，约删13加12。**

```latex
On held-out \textsc{CounterFact}, offline selection performs
similarly to a static layer calibrated on our scan.
A bare-key direction with a coarse layer-specific response
scale recovers much of this performance.
On \textsc{ZsRE}, repeated votes can favor a layer that
preserves few unrelated outputs.
We therefore evaluate localization along three dimensions:
request matching, transfer across editors, and agreement
between the selection score and editing quality.
```

### 4.4 Related Work 与 Formulation，第2–3页096–164行

保留 Hase、Yan 两处区分。特别要保留控制层身份与保持整个选层频率分布的差异。将 §3.2 最后三句压缩约2行。

```latex
On the observed requests, the oracle gap measures the
headroom for request-specific selection.
We ask how much of it existing localizers realize.
```

不引入新定理。式5的凸组合界已经具有足够清楚的分析价值。

### 4.5 Empirical，第3–5页165–294行

**182–196行，约净加2行。** 首次出现 H 时明确使用偏好与 Random 定义。

```latex
The harmonic mean treats failure on any criterion as a
failed edit.
We average it over requests.
```

```latex
\textsc{Random} averages all layers in the scan.
Held-out evaluations use one uniform draw per request
and model--editor pair.
```

将 Fixed、WilKE 的当前配置交代保留，删除结尾泛化式 `Appendix details baseline configurations and sensitivity checks`，使用括号式引用抵消新增长度。

**207–219行保留 Finding 1。** 191/600 与 Oracle gap 是有价值的事实。

**238–256行，约删19加18。**

```latex
Request matching contributes 0.003 on average
(95\% CI $[-.008,.013]$).
Across 18 model--editor--localizer combinations,
the mean absolute effect is 0.020.
The signed means are $-.013$ for \textsc{ROME} and
$+.018$ for \aedit.
The gap weakens without \textsc{FiDAL}, and the \aedit
gain falls from .035 to .003 across the two cohorts.
Omitting any one relation leaves the pooled effect
between .0002 and .0068 (App.~Table~\ref{tab:app_f2}).

Equation~\eqref{eq:swap_bound} guarantees that some shared
layer matches or exceeds the shuffled score on these
requests.
Finding it on new requests requires a separate test.
```

保留式5前的定义和原始 .475/.472、.035 信息，通过图2或同段首句呈现。

**263–282行，约删20加20。**

```latex
We select a layer on nine relations and evaluate it on
the tenth, rotating across relations.
Using \textsc{ROME}'s layer costs \aedit 0.154 on average
(95\% CI $[.029,.240]$), including a drop from .558 to
.219 on Llama-3.1.
The loss remains .062 without Llama-3.1 and ranges from
.071 to .254 when we omit one relation and repeat selection.
Excluding layers 0--3 lowers it to .046
(paired reduction $.108\,[.027,.212]$).
The reverse transfer costs .017.
The interval for the difference between directions includes
zero ($.138\,[-.002,.205]$).
Sharing \aedit's layer remains competitive with separate
selection (.575 vs.\ .583).
```

将细分 Eff/Gen/Loc 的完整转移数字留在 Table 4，正文可保留一句 `The largest losses involve efficacy and generalization.`

**283–294行，约删12加7。**

```latex
\paragraph{What can we measure before editing?}
The scan reveals failures on paraphrases and unrelated
facts even when an edit installs the requested answer.
We therefore probe whether an update remains active for
the same subject across contexts and how strongly it
responds to other subjects.
```

### 4.6 Method，第5–6页295–375行

公式6–10全部保留，不改变任何数学定义、正负探针、排名权重或 tie-break。

**298–305行压缩2行。**

```latex
\oprank probes a proposed update before the answer is
fitted (Figure~\ref{fig:oprank_framework}).
For source prompt $x$ and probe $q$, let
$\mathbf{k}_\ell(q)$ denote the input to the MLP output
projection at the subject's last token.
```

**310–316行，替换尺度边界。**

```latex
The local change has norm
$\|\mathbf v_\ell\|_2 |g_\ell(q\mid x)|$.
Rescaling the two factors inversely preserves the update
while changing $g_\ell$.
We retain each editor's native normalization and use its
response as a feature for ranking layers.
```

**324–331行，补齐 key 来源，约净加2行。**

```latex
The bare key comes from the original prompt.
\textsc{ROME} forms $\mathbf u_\ell$ from a
covariance-adjusted three-template mean, while \aedit
projects a weighted mean $\bar{\mathbf k}_\ell^{\mathrm A}$
over the bare prompt and five prefixes.
```

原来的 P、λ 定义保留，详细权重留附录。补一句 `The bare response equals one for the key used in ROME's normalization.` 这是为真实代码中的两次前向差异留出准确空间。

§5.2 保留 Ferrari 前缀直觉和公式9。§5.3 保留 plurality 与最大期望 H 的区别，这是走向 ZsRE 失败的关键伏笔。

### 4.7 Evaluation setup，第6页378–401行

压缩重复介绍模型和附录列表约3行，补充筛选和时间线约3行。

```latex
We evaluate new subjects using the three models in
Section~\ref{sec:empirical}.
The scoring rule was frozen before the confirmatory
evaluation.
We subsequently selected the present model suite after
examining results that included GPT-J (App.~\ref{app:exp}).
```

```latex
DeepSeek answered the original fact correctly on 187 of
200 otherwise eligible \textsc{CF-Conf} requests.
On \textsc{ZsRE}, locality rewards preserving the base
output prefix, including incorrect answers.
```

### 4.8 §6.2，第6–7页403–477行

**403–424行，删原22行，写约17行。**

```latex
\paragraph{Offline selection reduces zero-score edits.}
On the main \textsc{CF-Conf} reference set, \opstatic scores
.676 compared with .640 for \fixed.
Among 1,174 paired edits, 84 cross from zero to a positive
score and 46 move in the opposite direction.
These transitions account for 77.5\% of the pooled gain.
Across ten additional sets, the gain over \fixed averages
$.028\,[.014,.043]$.
Locality improves by .039, while the change in
generalization is $.006\,[-.006,.019]$.
The strongest response baseline, \textsc{ROS}, scores .666
on the main set ($p_{\mathrm H}=.119$ vs.\ \opstatic).
```

**425–438行，把问题改为复用策略，约省4行。**

```latex
\paragraph{Which layer should the editors share?}
Across the ten \textsc{CF-Conf} sets, selecting a layer per
editor scores .668, ahead of sharing \aedit's layer (.624)
or \textsc{ROME}'s (.541).
Applying the same voting rule to \textsc{CT} scores .582.
```

**439–458行，保留反转并增加模型分解。**

```latex
\paragraph{The preferred policy changes on \textsc{ZsRE}.}
On the main set, \opstatic leads Dynamic \oprank
(.319 vs.\ .290).
Across the ten additional sets, it trails Dynamic \oprank
(.268 vs.\ .294) and the sampled random baseline (.295).
Sharing \aedit's layer performs best (.337).
Without Llama-3.1, the advantage of separate selection
over \fixed changes from +.045 to $-.016$.
Sharing \aedit's layer still leads separate selection by
$.031\,[.010,.051]$.
```

**459–477行，保留现有 L1/L23 小表，压缩正文。**

```latex
\paragraph{Stable votes can favor a poor layer.}
Llama-3.1 with \textsc{ROME} accounts for 84\% of the
net decline from the main set to the ten-set mean.
The main set selects L23, while nine additional sets
select L1.
```

小表之后使用

```latex
L1 ranks higher on both proxy components yet preserves
fewer output prefixes.
Pooling existing votes from any five additional sets
selects L1 in all 252 overlapping combinations.
Changing the objective also changes the comparison with
\textsc{Random}: the gap moves from $-.027$ under $H$ to
$+.018$ under the arithmetic mean and $+.065$ without
locality (App.~Table~\ref{tab:app_six_obj}).
```

这里不再把 H 的领先解释为所有维度改善。77.5% 已核验是 pooled 数值，六组合等权的对应比例约77.45%，正文明确使用 pooled。

### 4.9 §6.3，第7–8页478–536行，核心重写

标题改为 `What Does the Response Score Capture?`。本节应按共享偏好、深度基线、方向与尺度、探针边界依次推进。

**第一段，约8行。**

```latex
\paragraph{Layer preference and request matching.}
On 185 \textsc{CF-Conf} requests eligible for within-relation
shuffling, Dynamic \oprank scores .642 before reassignment
and .635 in expectation.
Offline voting scores .679 on the same requests.
On the scan, layer means correlate strongly with editing
quality ($\rho=.799$), while within-layer deviations show
weaker associations ($\rho=.051$).
```

**第二段，新增约11–13行，承担三位审稿人的共同P0。**

```latex
\paragraph{How far does depth alone go?}
We select the highest-scoring layer on the 100-request
scan for each model and editor, then apply it unchanged
to both held-out datasets.
This supervised baseline scores .668 on \textsc{CF-Conf}
and .261 on \textsc{ZsRE-Conf}.
The corresponding ten-set scores for \opstatic are .668
and .268, with both paired intervals covering zero.
Using bare keys with unit response and excluding layers
0--3 for \aedit yields .651 and .177.
```

**第三段，约14行。**

```latex
\paragraph{Layer-specific scale changes the preferred depth.}
We fix the final editor to \aedit and cross two input
directions with three response scales
(Table~\ref{tab:mech_summary}).
For bare keys, replacing unit response with the layer mean
raises $H$ by .260 on \textsc{CF-Conf} and .215 on
\textsc{ZsRE-Conf}.
After excluding layers 0--3, the gains are .048 and .176.
Without Llama-3.1, these residual gains fall to .007 and
.045.
At a given scale, changing the direction yields no clear
average advantage.
```

**第四段，约10行。**

```latex
\paragraph{How does scale affect ranking?}
A smaller positive scale lowers both transfer and
spillover for the bare-key controls.
On Llama-3.1 and \textsc{CounterFact}, switching from the
\textsc{ROME} to the \aedit scale lowers the mean transfer
rank of layers 0--3 by .829 and improves their low-spillover
rank by only .020.
The transfer penalty dominates, and early-layer votes fall
from 191 of 200 to zero.
```

**第五段，约12行。**

```latex
\paragraph{Which probes matter?}
On interior layers, replacing Context Transfer with the
bare response lowers \aedit from .636 to .476 on
\textsc{CounterFact} and from .307 to .271 on \textsc{ZsRE}.
Removing Spillover gives .634 and .295.
Its contribution depends on the candidate set.
With all layers available, transfer alone selects the
final Llama-3.1 layer in six of ten \textsc{ZsRE} sets.
```

六组合简化控制必须在主文保留，放入 Table 2 或最后一句。

```latex
Across both editors, the simplified score reaches .675
and .264, compared with .668 and .268 for the full score.
Both two-way intervals include zero.
```

若空间不足，将 .799/.051 的扫描相关信息收为一行，将去二次趋势 `.788→.182` 放 Table 6 图注，不删除直接策略对照或双探针边界。

### 4.10 §6.4、Conclusion、Limitations

**效率段约删11加7。**

```latex
With precomputed factors, \opstatic selects a layer once
per model--editor pair in 3.84\,s on an A100, or 16.64\,s
including preload.
Streaming takes 19.25\,s with peak GPU tensor memory below
19\,GiB.
These times exclude factor construction and editing.
```

**Conclusion 约删19加15。**

```latex
Our full-layer scans separate the layers a localizer
prefers from the requests it assigns them to.
Three localizers gain little from matching on average,
although the effects vary by editor.
Layers favored by \textsc{ROME} can be costly for
single-layer \aedit.

Using \oprank as a probe, we find that coarse response
scales recover much of the observed selection benefit.
On \textsc{CounterFact}, offline voting approaches the
quality of supervised layer calibration.
On \textsc{ZsRE}, consistent votes can select a poor layer.
We recommend reporting frequency-preserving shuffles,
cross-editor transfer, and reference-set sensitivity
alongside editing quality.
```

**Limitations 保留四段，增加以下两句。**

```latex
Selection controls identify information used by the proxy.
They do not isolate the effects of value fitting or
subsequent computation on edit success.
```

```latex
Our intervals condition on the observed models and
relations. The additional reference sets reuse the same
test requests, and we lack a validated rule for choosing
a reuse policy on a new distribution.
```

Ethics 无需扩写。不要再加入大段未来工作或实验辩护。

---

## 五、图表、附录与精确8页预算

### 5.1 实际版面判断

逐页检查快照后，正文第8页右栏确实结束在第567行，第9页从 Limitations 开始。第4页图2与表1、第6页图3、第7页表2是正常排版中最容易因前文缩减而改变浮动位置的区域。第13页右侧及第17页图4周围有明显空白。当前附录包含 Table 4–11 共8张编号表，有两张表的额度，但没有必要用满。

### 5.2 建议行数账本

以下按快照的视觉行估算，删除和增加是编辑目标，不是已编译后的承诺。

| 区域 | 删除行 | 增加行 | 净变化 |
|---|---:|---:|---:|
| Abstract | 27 | 24 | −3 |
| Intro 关键三段 | 30 | 28 | −2 |
| Related/Formulation | 5 | 3 | −2 |
| §4.1 指标与Random | 5 | 7 | +2 |
| §4.2 Finding 2 | 19 | 18 | −1 |
| §4.2 Finding 3 | 20 | 20 | 0 |
| §4 过渡到 §5 | 12 | 7 | −5 |
| §5 来源与尺度界定 | 20 | 21 | +1 |
| §6.1 | 13 | 13 | 0 |
| §6.2 CF、策略比较 | 36 | 27 | −9 |
| §6.2 ZsRE 与指标 | 37 | 35 | −2 |
| §6.3 | 57 | 64 | +7 |
| §6.4 | 11 | 7 | −4 |
| Conclusion | 19 | 15 | −4 |
| Table 2 与 Table 3 增行、表注调整 | 0 | 约13 | +13 |
| 初始安全余量 | | | **约9行** |

复排时使用余量前移三处内容，优先顺序为删Llama的尺度效应、相对深度基线、未观察新分布的决策边界。若仍有空间，再恢复原段中有价值的子指标数字。

**精确8.00页的验收方式。** 冻结样式、字号、正常段距与图表字号；在可写阶段编译后检查正文最后一页行底位置，保证第8页两栏自然填满、Limitations 自然进入第9页。超出时先删重复文字，空余时恢复有信息量的短句。不得通过负间距、缩字体、强制分页或空白填充制造8页。本次只读工作不能保证尚未编译的替换稿已经达到8.00页。

### 5.3 Figure 1–3

**Figure 1。** 保留三模型并列、曲线、SE、L0–3色带和预设标记。当前 L29/0、L31/0 面板边界较近。建议增加面板间自然留白约2–3mm，删除一个内部次要刻度，例如使用每面板5个横轴标签，保留0和实际末层。图宽保持 textwidth，纵坐标共享。不要改成复杂多层热图。

**Figure 2。** 左图保留 r1、r2、r3 和 L2/L5 标签，删去重复的两侧 hat-l 数学符号。右图将六个数值移到一个独立对齐的数值列，CI 保留在中心坐标区；平均行保留略粗字重。图注不解释全部统计程序，将 bootstrap 次数留附录。

**Figure 3。** 保留 Ferrari 例子、离线 L1 与动态 L4 的差异、最终拟合 Honda 的时序。删除底部重复向量图例或用一条短句替换；中面板保留两分支，不重复书写三次 offline/per request。右面板保持公式1与目标拟合。建议释放出的空间用于提高原小注释可读性，不增加图高。

### 5.4 主表2与表3

Table 2 取消绿色与紫色整行底纹，统一按未舍入数值加粗列最大值。ROS 放在动态定位器比较组，后两列明确破折号。新增校准行应避免给读者造成相同信息预算的错觉。

推荐行序如下。

| Method | Selection rule | Main CF | Main ZsRE | 10 CF | 10 ZsRE |
|---|---|---:|---:|---:|---:|
| Random | One draw per request | .492 | .295 | .492 | .295 |
| Fixed | Preset | .640 | .223 | .640 | .223 |
| Scan-best | Labeled CF scan | .668 | .261 | .668 | .261 |
| LGA / CT / FiDAL / WilKE | 保留原行 | 原值 | 原值 | — | — |
| ROS | Response margin | .666 | .225 | — | — |
| Static-CT | Offline CT votes | .630 | .171 | .582 | .195 |
| Dynamic OpRank | Per request | .641 | .290 | .631 | .294 |
| Unit | Exclude L0–3 for AE | — | — | .651 | .177 |
| Simplified | Bare key, coarse scale | .665 | .257 | **.675** | .264 |
| OpRank-Static | Share ROME | .562 | .288 | .541 | .160 |
| OpRank-Static | Share AE | .618 | **.357** | .624 | **.337** |
| OpRank-Static | Per editor | **.676** | .319 | .668 | .268 |

如果主表宽高压力过大，首先将 Unit 行移至 Table 3 后正文，保留 Scan-best、ROS、Simplified。若主表加入 Simplified，就必须将十组 CF 的最高值加粗改给 .675，不能继续强调 Full .668。主表不建议加入全部开发校准和 donor 策略。

建议 Table 2 精简图注为

```latex
\caption{Held-out $H$ averaged equally across six
model--editor pairs. Columns report the main reference set
or the mean over ten additional sets on the same test
requests. Scan-best uses labeled \textsc{CounterFact}
outcomes. Dashes indicate unevaluated settings.
Bold marks column maxima.}
```

**Table 3 改为完整2×3交叉，使用六行即可。**

```latex
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llcc@{}}
\toprule
Direction & Scale & CF & ZsRE \\
\midrule
Bare & Unit & .384 & .085 \\
Projected & Unit & .390 & .085 \\
Bare & Layer mean & .644 & .300 \\
Projected & Layer mean & .644 & .306 \\
Bare & Native & .637 & .299 \\
Projected & Native & .635 & .302 \\
\bottomrule
\end{tabular*}
```

```latex
\caption{Crossing direction and bare-prompt response scale
for layer selection. The final editor is always \aedit.
Scores average three models and ten reference sets on a
common candidate mask.}
```

本表使用四舍五入后三位时 Bare/Projected MeanSc 都显示 .644，正确做法是完整保留配对差异在附录，主表不争夺单元格赢家。

### 5.5 附录重排，建议9张表、17–18页

| 现有表 | 调整 |
|---|---|
| Table 4 | 删除重复宏均值字段，增加删关系范围与去Llama结果，保留两方向直接差、Spec−ShAE、Spec−Joint。 |
| Table 5 | 保留整体、两编辑器、三定位器、去FiDAL和C1结果，加入影响范围，删去长审计标题。 |
| Table 6 | 保留核心相关性和二次深度结果，计算定义移到相邻正文。 |
| Table 7 | 保留任务子指标与零分转移，压缩 pooled contingency 的流水账。 |
| Table 8 | 保留六组合主参考集，ROS 与历史GPT-J结果；开发集只放必要行。 |
| Table 9 | 保留十组策略与L1/L23案例，删除与主文重复的长解释，将分模型 H 和去Llama对比整合成紧凑子面板。 |
| Table 10 | 用方向×尺度、T-only/B-only/Bare-T+B、排名替换冗长的每层投票计数。保留原三候选域关键差值及Simplified区间。 |
| Table 11 | 保留目标敏感性，注明Random为固定实现条件下的重采样。 |
| 新 Table 12 | 唯一建议增加的表，六组合的Scan-best、Unit/L4+、Full、配对差异与标签预算，另可放简短dev shortlist敏感性。 |

第13页右下角用于方法定义和影响分析解释。第17页 Fig.4 与新增 Table 12 同页布局，避免独占一页。若 Table 10 太挤，允许拆成两张，使附录共10表，总页数仍须控制在18页以内。

全文删除如下审计式措辞的反复出现。

- `zero mask discrepancies; zero missing endpoints`
- `failure audit`
- `exact same reference sets`
- `unified 9-cell scale ablation`
- `we retain the frozen Full policy without post-hoc replacement`

统计协议集中写一次

```latex
We use the same eligible requests and candidate masks
within each paired comparison. All reported point estimates
use complete outcomes unless explicitly identified as bounds.
```

---

## 六、必须核对的技术定义与事实细节

### 6.1 末层 Eff=Gen=0 的精确解释

目前 appendix 第981–985行应立即改写。扫描100个原始提示没有一个文本以 marked subject 结束。`editors/rome_editor.py` 在目标优化中干预 subject 的 MLP 输出，`empirical/alphaedit_editor.py` 在对应 block 输出干预。最后一个 block 后不存在后续跨位置注意力，因此非预测位置的 subject 激活没有通往后续预测位置的目标损失路径。

但实际共享权重更新会作用于其他位置，KL 项仍在 subject 位置计算。核验 `param_update_norm` 后得到末层 ROME 三模型均100/100非零，AE 分别90/100、95/100、97/100非零。600次共582次非零。不能断言零梯度导致零更新，也不能将观察推广到所有末层事实编辑。ZsRE Llama/AE 末层仍有 Eff=.005。

建议直接写

```latex
At the final block, both editors obtain zero efficacy and
generalization on the scan.
The subject-position intervention used during value fitting
has no subsequent attention block through which to affect
later prediction positions.
The shared weight update can still affect other positions,
and 582 of 600 final-block edits have nonzero parameter
changes.
```

如要进一步声称 KL 数值误差、特定梯度项造成了这些非零更新，需要专门梯度记录，本轮不作此推断。

### 6.2 CF-Conf 的187与185

DeepSeek 排除13条的唯一记录原因均为 `base_knows_old_false`。ID 为6825、11002、5748、6364、10153、20278、9676、6863、12222、6059、10512、13159、1853。它们在编辑之前不满足基础模型正确回答旧事实的条件。

`phase36_deepseek_paper/run_missing_endpoints.py::strata` 从三模型共同有效187条开始，删除单例关系 P108 的 `cf_confirm_2809` 与 P495 的 `cf_confirm_13936`，剩14个关系、185条。其余 held-out 指标仍为187/200/200。

复算普通关系内置换得到 Dynamic .64191、期望 .63513、Static .67890。排除自身的 donor 期望为 .63487，论文应明确使用允许自身的普通置换，保持与式5一致。

```latex
DeepSeek failed the pre-edit original-answer check on 13
of 200 \textsc{CF-Conf} requests.
For within-relation shuffling, we use the 187 requests
eligible for all models and remove two singleton relations,
leaving 185 requests across 14 relations.
```

### 6.3 扫描关系、主体定位和参考集资格

`empirical/splits.py::_allocate` 的最初50条由编辑前共同有效池通过整数可行性分配，要求每个入选关系5个主体，共10个关系，约束主体与提示跨划分隔离。Phase36 为 DeepSeek 替换两条不符合基础资格的原请求，关系不变；Phase37 扩展50条，P937补充3条，P103和P178各补6条，其余各5条。最终7个关系各10条，P937为8，P103和P178各11。

`model_utils.py::subject_tokens` 查找 subject 在 prompt 中最后一次原文出现，选取 offset 区间与其重叠的全部 token，使用最后一个 token 作为定位点。要求非空 subject、确实存在、至少一个 token 重叠。扫描基础筛选使用编辑器模板与 KL prompt，确认集还涉及探针上下文。`phase21_oprank/run_multibank_stability.py::_can_tokenize_all` 对原生成前缀及 The、In fact、Recently、According to reports 等模板检查。应区分各阶段实际检查集合，不要笼统宣称每个阶段完全相同。

十组追加参考集每类200个独立主体，已核实主集、追加集、确认集和100条扫描的归一化主体交集为零。参考提示取样没有按编辑成功筛选。跨分布比较仍不能视为同一批提示。

### 6.4 子指标实现

`eval/factual_eval.py::matches_target` 使用 casefold、空白归一化、字符串首部匹配。当目标末字符是字母或数字时需要后续字符不是 word character。它不进行全文模糊匹配，也不是简单完全相等。多个可接受 alias 中任一命中即可。

CF locality 的分母是编辑前正确的邻近提示数。扫描三模型分别保留477、504、356个邻近判断；确认集为974、1097、825个。每条合格请求至少一个，最多10个。先按请求计算比例，再形成 H。空集合返回未定义并在资格阶段排除，不能把它当成完美保持。

ZsRE 原输出前缀是根据第一个 locality target 的词数截取基础模型生成的非空前缀，以同样的前缀匹配检查编辑后输出。它可能奖励继续保留错误回答。每条确认请求有两项 locality、一个 paraphrase，离散性会显著影响 H。

ZsRE 预编辑正确的 locality 提示数量只有 DS 14/400、LL 27/400、QW 16/400。三模型分别有188、175、184条请求的两个 locality 全部初始错误。历史端点主要保存总命中数，不能普遍恢复每项正确提示的独立保持结果。在这种样本量下不建议新增 correct-only 主指标。可在附录披露资格稀疏程度。

贪婪解码截断至12个新 token。既有端点不足以估算延长解码后的变化，应说明这一限制，不声称截断没有影响。

### 6.5 Table 6 相关性定义

通过 `analyze_phase48_round2.py::_safe_spearman`、`run_round5_analyses.py::compute_analysis_2b_depth_boot`、`run_round6_analyses.py::compute_table7_unified_and_nonconst` 核对。

1. Layer-Mean 对每个模型编辑器先逐层平均100请求的原始信号与结果，再对层计算 Spearman，最后等权平均六组合。
2. Per-Req. 对每个请求沿层计算 Spearman，排除非有限或常量向量后在组合内平均，再平均六组合。
3. Residual 对每层分别从原始 x、y 减去该层跨请求均值，再对每个请求的残差向量沿层计算 Spearman，最后按相同层级平均。它并非简单的全体残差展平相关。
4. Quad. Depth 对原始层均值分别回归 `[1,z,z²]`，z 为候选层索引标准化值，再计算两组残差的 Spearman。步骤是先残差化，再取秩。
5. 相关性中的 ties 使用平均秩。冻结策略的 `rank_norm` 使用稳定升序排序和等间距秩，两个场景处理不同。有效点不足3个或向量常量时相关性未定义。
6. C2 必须从未经排名的 T、B 重新按候选域计算 S。Layer-Mean 与 Quad 用10,000次共享请求重采样，Residual 用2,000次，并在每次重采样中重算层均值。
7. 原始 per-request 常量比例较高，保留同一非恒定请求子集上的残差对照。当前 .051 与限制后 .081 提示估计依赖定义。

可直接使用附录短段

```latex
We compute correlations within each model--editor pair
and average pairs equally. Layer-Mean correlates request
means across layers. Per-Req. averages within-request
correlations across layers. Residual first subtracts each
layer's request mean from both variables. Quad. Depth
regresses each layer-mean vector on standardized depth
and its square before computing Spearman correlation.
We use average ranks for ties and omit undefined correlations.
```

### 6.6 Bootstrap、置换和显著性

`phase37_empirical_expansion/analyze_emp100.py::pooled_bootstrap_decomposition` 的18个面板共享同一请求抽样索引。用 donor 矩阵 D_ij=H(i,l_j) 计算 wᵀDw，等价于在每次重采样中重新计算选层频率和层均值。

`phase35_deepseek/statistics.py::paired_inference` 按原始 `(dataset,case_id)` 共享 sign，在模型缺失时列内按有效计数归一化，完整矩阵先聚合各组合。主检验保持原始七比较 Holm family。

LORO 在观测关系内重采样请求并重新选层，不能表达对全新关系或模型总体的无条件置信度。十组参考集重采样独立抽取 bank 与原始请求ID，跨策略共享，保持模型资格掩码。新增分析报告效应与区间，不将探索性多项比较包装成预注册确认检验。

### 6.7 ROME 归一化和裸键近似

论文公式中 ROME 使用归一化构造时的 bare key，解析自响应为1。消融实验的 bare key 来自独立 probe forward。实测十组 ROME probe c0 在不同单元中约 .928–1.048。因此 Unit 与 Key-R 偶尔不同完全可以解释，应该保留两者定义。

```latex
The analytic \textsc{ROME} response is one on its
normalization key. Our controls use a separately captured
probe key, so its measured response can differ slightly
from one. Unit fixes the self-response to one exactly.
```

MeanSc 仍然需要 AE 原生 c0。简化方向不能直接解释为无需投影矩阵、降低全部预计算成本或可以删除实际编辑器投影。

### 6.8 模型选择和开发时间线

`results/phase21_oprank/FREEZE_MANIFEST.json` 的初始模型为 GPT-J、Llama-3.1、Qwen3。原生评分来自此前冻结阶段。主参考集沿用 CF-Sealed 与 ZsRE 开发阶段的 bank20。Phase21 确认集各200条，历史审计记录两者 prior edit count 都为0，CF 有10条曾参与历史基础筛查，ZsRE 为0。

Phase34 已看到不同家族的探索证据，Phase35 加入 DeepSeek 正式评价，Phase36 明确形成当前三个主模型组合。不能写成三模型纳入标准在所有结果可见之前已确立。可以说明当前三者共享7–8B规模和 `down_proj` 形式，但不要事后将该共同属性包装为原始预注册筛选规则。

GPT-J 的历史比较使用同一冻结评分与原始参考集框架，但具有 `fc_out`、GELU、不同模型专属编辑设置，且未参与当前100请求共同扫描。保留原有四模型汇总和历史负结果。

```latex
The original evaluation included GPT-J, Llama-3.1, and
Qwen3. We added DeepSeek and subsequently focused the
main analysis on three 7--8B models with MLP down
projections. This choice followed inspection of the broader
results. We retain the historical GPT-J outcomes below.
```

原始参考集、十个追加集分别是开发期已有资源与后续参考敏感性资源。不要将十组描述为十份独立确认测试集，也不要将新增分析描述为预注册。

### 6.9 效率与冷启动

离线选择时间的解释必须以已有因子为条件。当前主文的3.84秒、含预载16.64秒、流式19.25秒可以保留。

若与在线定位比较，设预计算增量成本为 C，静态一次选择为 s，在线每次定位成本为 t，则在相同最终编辑成本的近似下，盈亏平衡为 `(C+s)/t`。若双方共同承担已有因子，C 可以抵消。

按现有均值、忽略共同构建成本，resident Static 相对 resident Dynamic 的选择成本交点约21次；streaming Static 相对 streaming Dynamic 约2次。这是粗略的选择开销比值，不是从零构建的端到端实测。

Fixed 无在线定位成本，因此不能仅凭定位时间主张对 Fixed 存在可摊销的速度优势。没有找到足以重建统一冷启动成本的完整计时记录。现有 `.pt` 文件时间戳不能充当构建基准。

### 6.10 最终验收建议

提交新一轮盲审前应逐项确认以下条件。

- 冻结方法、参数、参考集和数据划分的哈希保持不变。
- 摘要与引言把诊断发现放在完整方法之前。
- 明文提供相对深度、简单早层排除和有标签扫描校准的直接竞争结果。
- 完成C0六格方向尺度对照，并报告交互区间。
- 早层收缩解释包含实际排名变化，缺少新几何数据时不归因于低投影能量。
- Spillover 不再被描述为普遍必要，交代末层敏感性。
- 关系和模型删除范围与 bootstrap CI 严格区分。
- ZsRE 83.68% 净下降、删除 Llama 后的差异、指标反转均有可见位置。
- ROS 进入主表或主文同级比较，Random 明确单次确定性抽样。
- 修正末层零更新解释及187/185样本定义。
- 正文实际编译达到8.00页，附录不超过10张表，总页数不超过18页。

**最终导师建议。** 最有潜力让A提高评分的证据，是尺度对简单早层排除仍有可量化增量，同时承认已有监督校准能够追平。最有潜力让B提高评分的证据，是完整交叉、实际排名路径、删除关系后的完整重选和末层解释纠偏。最有潜力让C提高评分的证据，是将这些材料组织为三个对所有定位研究都适用的评价问题，并把稳定投错与简化成功共同写成研究发现。三者能够在同一篇8页论文中形成一致的学术贡献，不需要追加大规模实验。

## 附录：Open Issues

- 当前交付为只读诊断与内存复算报告，没有修改论文或创建报告文件。正式新稿的8.00页和总页数需要在后续可写阶段重新编译验收。
- 末层权重更新非零已经核实，但具体优化梯度来源、拟合后的输出向量范数和逐提示投影几何没有完整缓存。未执行新的模型前向或编辑。
- 完整C0方向尺度对照和C2探针消融已可零GPU完成。扩展控制中仍有217个可选缺失端点，报告没有将其缺失界冒充实测结果。
- 新增深度策略和统计对照属于结果可见后的探索性分析。建议在后续实验记录中统一冻结定义，并如实披露其信息预算和选择时间。
- ZsRE 的 Random 比较只验证了既有固定分配下的重采样敏感性，不能替代真正独立的均匀重复抽样。
- 当前分析支持提高录用竞争力，但无法保证三位新盲审的实际评分达到4.0。
