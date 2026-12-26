# Phase 50 Round 1 Step 1 — Senior PhD Advisor GPU Plan

已完成 Phase 50 Round 1 CPU 只读战略分析。核心建议是把论文升级为具有完整留出反事实验证和真实更新干预的实证研究，OpRank 保持冻结并承担诊断角色。实测 Exp 1 核心净缺口为 17,676 条，十组 CF 零分转移贡献为 74.0%。历史完整编辑评估耗时显著高于原预算，建议为三项实验预留约 5–6 小时四卡窗口。以下五部分给出执行方案，尚未运行 GPU、修改论文或生成新实验结果。

# 1. 冲刺 ACL ≥4.0 的核心战略与三审障碍拆解

**导师判断：Round 1 必须改变证据等级。** Phase 49 已经证明继续补充限定词、统计脚注和负结果披露，难以单独突破 3.5。最值得投入的是把三个科学问题连成一条证据链。

1. 动态定位器究竟学会了请求匹配，还是主要偏好某些层？用完整确认集回答。
2. 换编辑器为什么可能让原来有效的层失效？用真实权重更新干预回答。
3. 编辑前的代理信号什么时候可以支持层复用？用简单深度对照、参考集反转和正确性感知诊断确定边界。

建议保留现有标题和频率保持分解，将 OpRank 定位为研究这些问题的冻结探针。即使完整探针没有独立优势，前两项研究仍然足以支撑论文。

## 1.1 三审逐项回应

| 审稿障碍 | 必须采取的行动 | 预期证据等级 |
|---|---|---|
| A #1 / E1 | Exp 1 补齐全部原始定位器 36 面板，报告宏平均、绝对效应、编辑器差、关系内匹配、固定频率上界 | 核心 GPU 实验 |
| A #2 / E2 | Exp 2 固定输入与拟合条件，实际交换求解算子，记录拟合和传播过程 | 核心 GPU 实验 |
| A #3 / E3 | 补齐 C0 Quad，增加无目标编辑器因子的深度对照，交代监督预算 | GPU + CPU |
| A E4 | Exp 3a 比较编辑前后正确性，覆盖 L1、L23，建议顺带 L5 | 高价值 GPU 补充 |
| B #1 / N1 | 完整重排，保留配对推断、候选域限制和多重检验 | 与 Exp 1 共用 |
| B #2 / N2 | 清楚区分原八项协议、当前七项重新分析、20 请求监督校准、Scan-best | 预算透明度与附录披露 |
| B #3 / N3 | C0 Quad、纯深度控制、真实更新干预，严格区分选择机制和编辑机制 | Exp 1 + Exp 2 |
| B N4 / M1 | 重算十组零转移与 F−M 双维区间 | 前者已在 CPU 完成，后者等待 Exp 1 |
| C #1 / N1 | 完整留出验证进正文，删除缺失面板主叙事 | Exp 1 + 版面重构 |
| C #2 / N2 | 展示最简单可竞争策略及监督预算的实际差别 | CPU + 附录 |
| C #3 / N3 | 解码正确性核查，重写第 6–8 页，突出行为稳定性和事实正确性的区别 | Exp 3 + Presentation |

审稿编号需要校正。Reviewer B 的监督基线问题是 W2/N2，M2 实际是表格列语义不稳定，两项都必须解决。

## 1.2 本轮预先固定的科学判断规则

- 若 CF、ZsRE 的平均 M 都很小，同时存在明显正负面板，主结论写成平均匹配有限且高度异质。
- 若某些定位器在两个数据集持续出现编辑器方向差异，把该交互升为主要发现。特别关注 FiDAL，同时保留 Qwen3 的反例。
- 若确认集出现明显正向匹配，不再维护普遍接近零的旧叙事，改写为匹配收益具有分布与编辑器依赖性。
- 若真实干预出现显著交互，不强行宣布单一原因主导。
- 预先规定实际意义参照，例如 ΔH=0.01、0.02 两档敏感性阈值。这是 Phase 50 新增解释规则，不能追溯包装成原协议的等效性界值。

**独立性边界。** 这两个确认集具有独立请求，但已经被观察过。补齐反事实可以消除选择性缺失，不能消除历史模型选择和假设选择的事后性。全文应称为完整留出复验及探索性机制研究，不宣称全新预注册验证。

## 2. GPU 0–3 精确实验包

### 2.1 Exp 1 — 完整确认集重排、C0 Quad 与十组 ZsRE Dynamic

**优先级最高，17,676 条新端点。**

实际核算以 `(dataset, model, editor, str(case_id), int(layer))` 为唯一键。原始定位器使用 `CT`、`WilKE`、`FiDAL-down@1`。对每个符合条件的模型编辑器组合，构造全部有效请求与实际选中层支持集的笛卡尔积，再扣除历史缓存。已验证两套数据中三种定位器在两个编辑器间的选层逐条一致，但最终编辑结果必须分别计算。

#### 精确并集

记 O 为原始三定位器缺口，Q 为 C0 Quad 缺口，D 为十组 Dynamic 缺口。

| 集合 | CF-Conf | ZsRE-Conf |
|---|---:|---:|
| O | 8,831 | 7,641 |
| Q | 407 | 357 |
| D | 10,121 | 4,578 |
| O∩Q | 133 | 165 |
| O∩D | 4,687 | 3,648 |
| Q∩D | 407 | 357 |
| O∩Q∩D | 133 | 165 |
| Q 在 O 之后净增 | 274 | 192 |
| D 在 O∪Q 之后净增 | 5,160 | 738 |
| O∪Q∪D | 14,265 | 8,571 |

Round 1 主包取 CF 的 O∪Q 和 ZsRE 的 O∪Q∪D。

**16,472 + 466 + 738 = 17,676。** CF 9,105 条，ZsRE 8,571 条。两套十组 Dynamic 全补则为 22,836 条。CF Dynamic 单独相对 O 净增 5,434 条，计入 Quad 后还需 5,160 条。

| 模型 | 编辑器 | CF 主包 | ZsRE 主包 | 合计 |
|---|---|---:|---:|---:|
| DeepSeek | ROME | 1,356 | 1,539 | 2,895 |
| DeepSeek | AlphaEdit | 915 | 516 | 1,431 |
| Llama-3.1 | ROME | 1,593 | 1,567 | 3,160 |
| Llama-3.1 | AlphaEdit | 1,117 | 805 | 1,922 |
| Qwen3 | ROME | 2,063 | 1,606 | 3,669 |
| Qwen3 | AlphaEdit | 2,061 | 2,538 | 4,599 |

Quad 原始缺口具体集中于 CF DeepSeek/AE 的 L13、L17、L22，分别 133、169、105 条，以及 ZsRE DeepSeek/AE L16 的 192 条和 Qwen3/AE L12 的 165 条。全部 Quad 都属于相应十组 Dynamic 缺口。

验收目标为原始定位器 CF 18/18、ZsRE 18/18，十组 ZsRE Dynamic 60/60，全部 C0 Quad 选层有完整 H。CF 十组 Dynamic 主包完成后仍是 0/60，必须保留对应限制，不能写成两套 Dynamic 均已完整复验。

**额外发现。** 主包完成后，整个 ZsRE 请求×所有层矩阵只差 555 条，分别为 DeepSeek/ROME L28 178 条、Qwen3/ROME L22 189 条、Qwen3/AE L31 188 条。补完即可得到全部 39,200 个 ZsRE 端点，直接计算精确均匀随机期望和静态、动态 Oracle。按历史记录这三组约 20.76 GPU 分钟，可按请求细分到四卡。若允许一项超出主包的追加投资，我首选这 555 条，优先于 CF Dynamic 的 5,160 条。该追加项与 17,676 主包分账。

#### 应复用的实现

- 请求顺序和有效掩码使用 `scripts/run_phase49_r5_analyses.py::load_eval_ids()`。DeepSeek CF 是 187 条，其他模型数据集均为 200 条。
- 历史选层使用 `phase36_deepseek_paper.analyze_evaluation.complete()` 返回的 choices。
- 缓存经 `phase48_experiments.analyze_phase48_round2.load_all_endpoints()` 读取，简称 r2。其内部依次合并 Phase 36、46、48，现有总键数 126,217。
- Quad 使用 `scripts/run_phase49_r3_analyses.py::_fit_quad_log()`，配合 `r2.cand_mask(..., 'C0_full')`、`r2.static_pick_from_ts()`。从 `results/phase48_experiments/exp1_raw_{model}.npz` 读取原始信号，严格保持 Unit、Key-R、Key-AE、MeanSc、Full 五路共同有效掩码。按层对有效正 c0 取均值，在归一化深度上拟合 log 均值二次曲线，再作用于 unit_key_ts，重新执行冻结投票。
- 十组 Dynamic 直接读取 `OpRank/bank_01` 至 `OpRank/bank_10`，禁止重新定位或重采样 bank。
- GPU 执行骨架采用 `phase48_experiments/run_exp1_missing_edits.py`。DeepSeek 使用 `p35c.load_model`、`p35c.make_editors`、`p35c.valid_rows`、`_eval_deepseek_one`。Llama/Qwen 使用 `load_model_bf16`、`phase16_eval.run_cal._make_editor`、`phase28_fixed.run_missing_endpoints.prepare_request/evaluate_one`。
- 按层准备 `PreparedMMLUPanel.prepare_layer()`，保留 `editor.edit(..., allow_zero=True, device_snapshot=True)`、`evaluate_post_edit_unified()`、`panel.evaluate_kr()`、`compute_empirical_h()`。BF16、贪心生成 12 tokens、旧局部性掩码与目标别名匹配全部保持不变。MMLU 基准正确数必须为 204/349/376。
- ZsRE 确认集评价行必须转换为 `dataset='zsre'`，并传入原有 `base_loc_outputs`。遗漏此转换将直接改变 Loc 和 H。

#### 缓存隔离与读回设计

建议新增独立执行和分析入口，以下均为拟建路径，本轮没有创建文件。

```text
results/phase50_gpu/r1/
  manifest.json
  exp1/missing_plan.json
  exp1/missing_edits/{ds}_{model}_{editor}_L{layer}_s{shard}.jsonl
  parity/
  exp2/interventions/
  exp3/generations/
  exp3/probe_diagnostics/
  analysis/
```

任务计划沿用 `tasks` 数组，每条包含 `dataset, model, editor, layer, case_ids`。五元键排序后，每键用 `json.dumps(list(key), separators=(',',':'))` 写成一行并带末尾换行，UTF-8 串联 SHA-256 应为 `68e416d3bc3af0b59a9b71a19fae4643c88dc5d4132cf3560428411570b369ac`。

每个端点保留已有 evaluator 原样返回的 JSON 对象。共同字段包括 `dataset, model, editor, case_id, layer, eff, gen, loc, n_gen, n_loc_base_correct, n_loc_retained, kr, h_score, n_mmlu_base_correct, n_mmlu_retained, weight_restored` 及 `fidal_rsa, fidal_rsa_n, fidal_fa, fidal_fa_n, fidal_saa, fidal_lga, fidal_ra`。DeepSeek 保留 `delta_l2`，Llama/Qwen 保留 `param_update_norm, edit_time_s, eval_time_s`。使用 `phase28_fixed.run_missing_endpoints.checkpoint()` 的原子 JSONL 写入方式，每个文件只有一个 writer，禁止非有限 JSON 数值。

**重要实现限制。** 目前 r2 函数硬编码读取 `results/phase48_experiments/missing_edits/*.jsonl`，不会自动发现新目录。仅采用相同 JSON schema 无法实现自动读回。建议后续给该函数增加默认空的 `extra_dirs` 可选参数，默认调用保持原行为，Phase 50 显式传入新目录。若要求连历史分析源码都不改，则新增 wrapper，先调用原 `r2.load_all_endpoints()`，再严格合并 Phase 50 JSONL。严禁直接替换 `r2.MISSING_DIR` 导致历史 Phase 48 端点消失，也不能在旧目录放软链；禁止直接运行旧 runner 的固定输出入口。

新键与历史键须完全不相交，同轮重复键报错，恢复任务前验证计划哈希、冻结哈希、模型 checkpoint 与超参数来源。Exp 2/3 的干预和重复编辑记录永远不得进入标准端点 loader。

#### 正式执行前的十条零误差门禁

以下端点已在历史缓存中逐条查到，表内 case_id 省略对应 `cf_confirm_` 或 `zsre_confirm_` 前缀。

| 数据 | 模型 | 编辑器 | ID | 层 | 缓存 H |
|---|---|---|---:|---:|---:|
| CF | DS | R | 10019 | 5 | 0.997530864198 |
| ZsRE | DS | R | 1056 | 5 | 0.797619047619 |
| CF | DS | AE | 10019 | 6 | 0.796000000000 |
| CF | LL | R | 10019 | 5 | 0.998561151079 |
| ZsRE | LL | R | 100 | 5 | 0 |
| CF | LL | AE | 10133 | 6 | 0.799078871618 |
| ZsRE | LL | AE | 100 | 6 | 0.799078871618 |
| ZsRE | QW | R | 1018 | 5 | 0.800000000000 |
| CF | QW | AE | 10133 | 6 | 0 |
| ZsRE | QW | AE | 1118 | 6 | 0.800000000000 |

1. 从历史 loader 读取未舍入真值，独立执行 parity 模式，禁止产生正式端点。
2. 通过正式执行器重跑上述十条，逐条检查有限性、`abs(H_new-H_cached)<1e-6`、四分量一致、MMLU 分子分母一致、局部性计数一致、`weight_restored is True`。
3. 任何一个失败，四卡全部停止正式任务，检查 checkpoint、attention backend、BF16、批次形状、ZsRE 映射和缓存来源。禁止放宽到历史脚本的 1e-4。
4. 十条全部通过后才解锁全量，并在进入新的模型、编辑器、层组合时沿用 Phase 48 的同层缓存抽检。H=0 的端点尤其要检查各分量，避免零值掩盖漂移。
5. 最终必须有 17,676 个互异新增键、历史键零覆盖、原始面板零缺口、十组 ZsRE 60/60，重算所有新增 H，并校验旧表已完整的三个面板完全复现。

#### 四卡精确分片及时间

将 111 个 `(dataset,model,editor,layer)` 任务按历史同组 `median(edit_time_s+eval_time_s) × 缺口数` 降序排列，相同权重按四元组字典序。GPU 0/1 负责 DeepSeek 和 Llama，GPU 2/3 负责 Qwen，依次分给组内累计预计时间最短的卡，同值取低卡号。每卡内部按模型、层连续运行，复用 W0 和 MMLU 层缓存。

| 物理 GPU | DS | LL | QW | 总条数 | 预计分钟 |
|---|---:|---:|---:|---:|---:|
| 0 | 2,664 | 1,955 | 0 | 4,619 | 221.94 |
| 1 | 1,662 | 3,127 | 0 | 4,789 | 223.86 |
| 2 | 0 | 0 | 4,141 | 4,141 | 230.53 |
| 3 | 0 | 0 | 4,127 | 4,127 | 230.64 |

未来每个 worker 只暴露一张获准物理卡，设置 `CUDA_VISIBLE_DEVICES` 为对应的 0、1、2、3，进程内部统一使用 `cuda:0`，禁止自动设备映射和 GPU 4–7。使用 `phase46_experiments.run_exp_b_locate.acquire_gpu()` 校验可用显存，失败退出，不跨卡寻找空闲设备。

**原时间预算应重新评估。** 实测历史确认集有 49,718 条同时保留编辑和评价时间的记录，111 个待补分组全部有同组样本。按历史分层中位数模拟，核心包约 231 分钟，分层第 25/75 百分位情景分别约 216/250 分钟。这是历史吞吐情景，不是置信区间，也不含模型装载、准备和额外抽检。若沿用原 65–85 分钟预算，必须先用真实四卡小批吞吐证明确实达到该速度。不得通过跳过 KR 或更改解码协议实现提速。

#### Exp 1 统计分析

每个面板构造 `A[i,j]=H(i,pick[j])`，计算 `D=mean(diag(A))`、`Q=mean(A)`、`M=D−Q`。调用 `run_phase49_r3_analyses._freq_constrained_opt()` 的最大权分配逻辑计算 U，同时报告绝对最优得分 Q+U。报告 18 面板平均 M、平均 |M|、每编辑器、每定位器及 AE−R 配对差。

按快照 App. B 的 held-out 口径使用排序 case_id、seed 4904、10,000 次共享请求重采样，每次重算频率和层均值。CF 不可把 187 与 200 行直接堆叠，须共用 200-ID 抽样流并在各自有效掩码内重新归一化。原始单面板条件置换用 9,999 次、seed 42、双侧 plus-one，两个数据集各自 Holm-18，另给 Holm-36 敏感性。编辑器差的区间和单面板置换检验分开解释。

CF 关系内重排的非单例样本数为 DS 185、LL/QW 198，另给共同 185 请求敏感性。ZsRE 的 `relation_id` 实际全部是 `zsre`，不能制造关系分层证据。排除末层时，应明确是条件于非末层选择请求的分析，只有具备完整候选分数时才可称为重新选层。

十组 ZsRE 计算 `F=Q−V`、`M=D−Q`、`F−M=2Q−V−D`。使用 prepared 顺序、seed 202761、10,000 次 bank×请求双维配对抽样，每次重新计算 Q，不能把已计算 Q 当常数。若 F−M 下界为正，再主张频率贡献在抽样不确定性下超过匹配贡献。同步报告去掉 Llama/ROME 的结果。

### 2.2 Exp 2 — 真实更新算子与目标拟合的受控干预

**建议 1,800 条真实编辑。** DS、LL 各 720 条，QW 对照 360 条。所有条件必须使用同一组 30 个 scan 请求、L1/L6/L16，按十种关系各取三条。确定性规则为 `combined_100` 按 relation_id 分组，组内按 `sha256(('phase50|'+id).encode()).hexdigest()` 排序取前三。已核对样本均有完整扫描结果。

现有扫描给出了值得检验的预测。100 请求上 AE 的 L1/L6/L16 探针 c0 中位数，DS 为 .477/.788/.881，LL 为 .172/.644/.741，QW 为 .559/.969/.953。选定 30 条上，L1 的 R/AE 平均 H 分别为 DS .659/.389、LL .689/.087、QW .352/.167。Qwen3 适合检验机制的模型异质性，但不能当作早层绝对无差异的阴性对照。

#### 核心四格

固定 ROME 的三模板、相同 subject-last、相同三模板平均键 k、同一 W0、相同目标、相同拟合注入位置与优化程序。拟合位置先统一为 down_proj 输出。两个拟合配置仅切换学习率、clamp 和权重衰减的组合。

- R 参数组为 .5 / 4 / .001。
- A 参数组为 .1 / .75 / .5。
- 两者共用 KL .0625、25 次上限及 .05 停止阈值，记录实际更新次数。
- 协方差方向为 `u=normalize((C+.01I)^−1 k)`，`dR=u/(kbareᵀu)`。
- 投影方向为 `p=U(Uᵀk)`，`dP=p/(10+kᵀp)`，U 来自现有 null-space basis。

| 条件 | 目标拟合参数 | 输入方向 |
|---|---|---|
| RR | R | dR |
| RP | R | dP |
| AR | A | dR |
| AP | A | dP |

三个模型各跑这四格，共 1,080 条。每个请求层的同一拟合向量只求一次，在恢复 W0 后分别施加两个算子，消除重复拟合噪声。

DS、LL 各增加四个桥接条件，共 720 条。

1. AP 改为 block-output 注入，保留相同模板、键和优化参数，拟合损失归一化与步数控制一致，估计注入位置效应。
2. AP 改成 `P=I, λ=10`，比较去除零空间约束的效应。
3. AP 保留 P 改为 `λ=1`，估计减弱岭收缩的效果，作为预先固定的诊断干预。
4. 原生单层 AlphaEdit，恢复原模板、分组平均、block-output 拟合及实现细节，连接控制配置与历史扫描。RR 对应原生 ROME，并先做重现核查。

这个设计识别优化参数组合的效应，不能把组内差异继续归因到某个单独超参数。若审稿要求进一步拆分，可在 Round 2 仅增加有明确解释价值的单因素干预。

#### 实现要点

扫描任务应遵循 `phase37_empirical_expansion/run_emp100_scan.py`，使用 `config.load_emp100()`、`phase36_deepseek_paper.emp50_prepare.request()`、`config.make_editors()`、`config.panel_for()`、`empirical.runner._endpoint(..., probe_steps=None, verify_parity=False)` 及现有 `reference_cache`。不要误用确认集的 ZsRE evaluator。

ROME 读取 `editors/rome_editor.py::ROMEEditor.w0_cache/rank_one/rewrite_key/apply_rank_one`。原 `rank_one` 返回的是单位方向和已除 denominator 的 value，恢复统一数学定义的 v 时必须乘回 denominator。AlphaEdit 读取 `empirical/alphaedit_editor.py::SingleLayerAlphaEditEditor.compute_delta`、`_basis`、`apply_projected_update`。特别注意原生 AE 最后一次迭代只读 loss，而 ROME 可以执行第 25 次 Adam 更新。原生条件保持这一差异，共同拟合条件则统一程序。

新增隔离的实验 editor 适配器，复用 `BaseEditor.edit` 和 WeightGuard，所有激活、拟合和投影诊断写旁路 JSONL。原生配置必须保留各自的 BF16 写回顺序，共同控制格则用完全相同的权重写回实现。

记录 `fit_loss_initial/final`、最终 NLL、Adam 更新次数、clamp 命中率、初始激活范数、投影能量、c0、`||v||`、`||d||`、`||ΔW||F`、`||v||×|c0|`、实际 BF16 权重差作用于裸键的扰动范数、目标 logit/NLL 变化、Eff/Gen/Loc/KR/H。解析扰动和实际写回扰动分别计算，禁止用单独 c0 代替真实作用强度。

#### 可证伪判断

- 算子效应定义为 `[(H_RR−H_RP)+(H_AR−H_AP)]/2`。
- 拟合参数效应定义为 `[(H_RR−H_AR)+(H_RP−H_AP)]/2`。
- 交互为 `H_RR−H_RP−H_AR+H_AP`，同时对 Eff 和 Gen 计算。
- 主比较预先指定 L1 与 L6/L16 均值的差中差，按请求配对、关系分层 bootstrap，报告逐模型值。不能把四格、三个层或三种模型视为独立请求。
- 若算子效应稳定更大、减弱 λ 恢复局部扰动及 Eff，支持投影收缩解释。若更换拟合参数即可恢复，而同一 v 换算子影响小，则支持拟合约束解释。若局部扰动恢复但真实 H 未恢复，转向后续传播或目标冲突解释。若交互强或区间宽，明确报告尚无法确定主导因素。

#### 并发与耗时

样本按上述固定顺序编号 0–29。GPU0 跑 DS 前 25 条，600 编辑；GPU1 跑 LL 前 18 条，432 编辑；GPU2 跑 LL 后 12 条与 DS 后 5 条，408 编辑；GPU3 跑 QW 全部 30 条，360 编辑。每个请求的全部比较条件归同一 worker。

历史 Phase 37 各层原生扫描的耗时很不均匀。LL L1 的 R/AE 中位数约为 13.59/16.00 秒，远高于 L16 的 2.80/3.53 秒。按两种原生程序平均成本粗估四卡关键路径约 55 分钟，拟合向量复用可能缩短。建议预留 45–70 分钟，不承诺 5–10 分钟。

### 2.3 Exp 3 — ZsRE 正确性与探针错配

**建议两项都做。** 3a 是直接回应审稿的必要证据，3b 是无需新增标准编辑端点的高回报机制诊断。

#### 3a. 保存真实生成与正确性转移

LL/ROME L1、L23 各 200 条，共 400 次重复编辑。建议再跑 Fixed L5 的 200 条，总计 600 条。已核实主参考集 Share AE 在此组合就是 L23，不需重复编辑。

原始筛查文件为 `data/phase16_formal/screening/screen_llama3.1.json`，与 `data/phase21_oprank/prepared/zsre_confirm.json` 的 200 条 `base_correct_loc_indices` 和 `base_loc_outputs` 逐条吻合。400 个局部性问题中原始正确 27 个，错误 373 个。

沿用 `evaluate_post_edit_unified()` 的完整 prompts 顺序，在其原有 `generate_text` 调用处增加只记录输出、不改变批次的旁路。保存完整原始生成、编辑后生成、locality 索引、别名匹配结果、原前缀保留标志。原始输出需要重新生成并核对缓存前缀和原始正确索引；新输出必须复现缓存 Eff/Gen/Loc/KR/H。正确性使用 `phase16_eval.datasets.matches_any_alias`，前缀保留仍用原 `FactualEvaluator.matches_target`。

每层输出一个 base→post 的 2×2 表，正确行合计 27，错误行合计 373，总数 400。另给 L1→L23 的配对正确性矩阵，并在错误→错误内部区分输出相同和输出变化。对 200 个请求聚类配对重采样，避免将同一请求的两个提示当成独立样本。自动别名匹配只能说明协议判定正确性，不能自动识别所有语义等价表述。

四卡对排序 ID 按 `index % 4` 分配，每卡 50 个请求，两个层共 100 次编辑，含 L5 则为 150 次。历史缓存同层中位数 L1 5.003 秒、L23 1.794 秒、L5 4.130 秒，纯端点约 5.66 分钟或 9.11 分钟，另计加载和 W0 解码。

#### 3b. 同主体异关系 Spillover 诊断

已验证主参考集 20 条及额外 200 条 ZsRE bank 提示，均能通过原始 ID 回查 `data/phase16_formal/raw/zsre_test.json`，每条均有两个包含原主体的 Relation_Specificity 提示。

使用冻结 bank 中的参考主体构造额外诊断负例，绝不使用 200 个测试请求的局部性提示、目标、答案或 H 选择层。这是额外输入信息条件，明确标为诊断，不能继续称为冻结方法的原始输入预算。

复用 `phase48_experiments.run_exp1_restricted_replay.replay_bank_llama_or_qwen` 中的 key 提取路径、`phase16_eval.run_cal.capture_keys_all_layers`、`_extract_duals_at_layer`、冻结 `compute_transfer_spillover_single_layer` 和 `select_oprank_static_from_bank`。

固定 T、dual、候选层、分数聚合及 tie-break，仅对 B 设置三个条件：原始 19 个异主体负例、预固定抽取的 2 个异主体负例、2 个同主体异关系负例。第二个条件控制负例数量变化。先复现主集 L23 和十组 9×L1、1×L2，再计算新选择。预先保存选层，再离线读取真实 H。

GPU0 负责主集与 bank01–02，GPU1 负责 bank03–05，GPU2 负责 bank06–08，GPU3 负责 bank09–10。历史 LL 的 Phase 48 全部 22 组前向回放耗时 285.22 秒，四卡拆分后此项预计为分钟级，实际须计模型和因子加载。Exp 1 完成后，LL/ROME ZsRE 全部 32 层均完整，额外标准编辑数严格为 0。

报告离开 L1 的比例、选层深度、H、Gen、Loc、正确性及双维区间。若同主体条件相对两个异主体对照均改善，支持探针目标错配对选层的贡献；若仍选 L1 或 H 不升，则否定这一简单修复。不能据此断言目标错配完全解释了 ZsRE 反转。

**总预算。** 核心包 17,676 + 1,800 + 400 = 19,876 次真实编辑，含 L5 为 20,076 次，另计十条门禁与抽检。按历史记录约 231 + 55 + 6–9 分钟，另加前向诊断和装载，建议预约 5–6 小时四卡窗口。涉及 GPU 的数值均为未来执行估算。

## 3. 不做的实验与冻结边界

### 3.1 监督校准争议的处理

用户要求保留 `Fixed` 作为全文预设参照，应严格执行。禁止恢复 Strong-Fixed 的命名主对比，也不要改一个名字将其重新塞入 Table 2。原始八项比较仅在 App. B 如实交代。

实际核查发现，`results/phase16_formal/cal/static_picks.json` 只有 GPT-J、Llama、Qwen，缺少 DeepSeek。原始监督比较使用 CF 的 Phase 7 CAL20 和 ZsRE 的独立同域 CAL20，均以逐层平均 H 最大化选择，平局取较低层。`Scan-best` 则使用 100 条 CF 扫描请求，因此两者不能视为相同预算或相同训练分布。

已通过 CPU 找到一个有价值的透明度检查。仅在历史监督缓存完整的 Llama/Qwen 四对上，主参考集结果如下。

| 策略 | CF | ZsRE |
|---|---:|---:|
| Fixed | .6223 | .2249 |
| 原始 20 请求监督校准 | .6551 | .4591 |
| 100 请求 CF Scan-best | .6452 | .3026 |
| Dynamic | .6242 | .3426 |
| Static | .6572 | .3743 |
| Share AE | .6046 | .3743 |

原始监督校准减 Static 在四对上分别为 −.0021 [−.0153,+.0111] 和 +.0848 [+.0538,+.1153]，使用排序请求、seed 4904、10,000 次配对重采样。建议仅作为 App. B 的简短历史可比性注记或 rebuttal 备查，不恢复主比较。四对结果不能代替完整六对。

进一步可在 CPU 上把 100 请求按 seed 202761 固定划分五组各 20 条，每组训练选层、其余 80 条评价。复算得到五组平均 H=.5898，Fixed=.5803，五组结果范围 .5508–.6224。它说明小预算校准存在波动，属于扫描内部敏感性，不等价于原始独立同域监督校准。

若未来确需完整六对原始 CAL20，DeepSeek 理论试编辑预算为每数据集 20×30×2=1,200 条，两个数据集合计 2,400 条，另有 W0 合格性和所选测试端点待核实。Round 1 不将此列入正式主包，并如实承认 B/C N2 只得到部分回应。

### 3.2 其他不做项

- 不重训 OpRank，不调权重，不修改冻结 tie-break，不把同主体负例替换写入正式原算法。
- 不新增模型、架构、连续编辑、批量 AlphaEdit、多层更新、复杂监督预测器或新数据集。
- 不重跑 CT、WilKE、FiDAL 定位，直接复用已冻结选层。扫描与确认集的 WilKE 试更新实际存在 20 步/.5 和 25 步/.001 的差别，必须在 App. B 明写。现有 `emp100.read_subset_panel()` 返回 `WilKE25`，CPU 复算三定位器总体 M 从 +.002761 变为 +.001575，方向判断稳定，但 300 个模型×请求中有 102 个 WilKE 选择发生变化，不能称完全同配置复验。
- 不为了补齐所有表格盲目新增 CF Dynamic 的 5,160 条。优先保留科学问题明确且成本更低的 ZsRE 全层 555 条。
- 不需要重新生成 Random 多个抽样版本。如果 ZsRE 全层补齐，直接报告精确均匀期望作为新增敏感性；原主对比的确定性 Random 保持不变。
- 不以新增统计检验替代核心实证缺口，不把事后 Holm 校正包装成事前研究设计。

### 3.3 深度对照的克制选择

当前 Table 13 的 Relative Preset 已是无需目标编辑器响应的简单参照，层为 DS 5/6、LL 5/6、QW 6/7，六对 H=.641/.223。应将其明确提升为深度先验控制。

更严格的同一探针控制可以复用 `phase48_experiments.run_round3_analyses.compute_exp_a2_scale_profiles()` 的 `sqrt((l+1)/L)`，作用于同一 bare-unit 方向。CPU 已核算，此项在核心包之后仅剩 CF Qwen3/AE L20 193 条、L28 150 条，共 343 条；ZsRE 无净缺口。历史估计约 21.5 GPU 分钟。若增加该 343 条，建议作为 B N3 的优先可选项，与 Relative Preset 区分纯层号选择和保留裸键探针但不使用编辑器响应两种问题。

## 4. 第 6–8 页去审计化改造与残留瑕疵清零

### 4.1 先处理工作区版本错位

这是下一阶段最先要解决的工程风险。`paper_ACL/main.pdf` 与 Round 5 快照 SHA-256 均为 `649e7d2f1b379d9677558f5f32670dcde2108b938e32b6526cf3f5d540480d67`。快照目录 `paper_ACL/snapshots/phase49_round5_tex/` 的 main.tex 与全部 11 个 section 文件逐字节匹配 `ace05ec`。

但当前工作区部分 TeX 是不同内容。当前 appendix.tex 有 15 个 table 环境，Round 5 快照有 10 个。当前 evaluation.tex 引用了当前 appendix.tex 没有定义的 `tab:app_six_obj`、`tab:app_ten_set_zsre` 和 `tab:app_depth_scale`。`scripts/run_phase49_r2_analyses.py` 和 `run_phase49_r4_analyses.py` 当前均为 0 字节。

后续应在独立 Phase 50 工作副本中以 R5 快照或 `git show ace05ec:...` 为起点，保留并核对现有工作区差异。禁止直接 reset、覆盖工作区或根据当前旧源码重编后声称复现 R5。不要触碰 `paper_ACL 12.25/`。

### 4.2 Reviewer B M1 四舍五入之外的真实错误

实际文件中问题位于 `paper_ACL/sections/evaluation.tex` 第 61 行，对应 PDF 第 420–424 行；第 67–68 行是 ZsRE 反转段落。

本次在 CPU 完成了六对等权、十组 bank、每模型独立有效掩码的重算。令 Δ=H_Static−H_Fixed，每个转移分量为 Δ 乘对应事件指示变量，先按各自有效请求平均，再按 bank 和六对平均。

| Fixed→Static | 十组重复评价计数 | pooled 分数和 | 六对等权贡献 | 双维 95% CI |
|---|---:|---:|---:|---|
| 0→正 | 732 | +611.6210 | +.052011 | [.038964,.065980] |
| 正→0 | 450 | −367.3069 | −.031137 | [−.040917,−.022115] |
| 正→正 | 8,150 | +85.7204 | +.007333 | [.003465,.011238] |
| 0→0 | 2,408 | 0 | 0 | 0 |
| 合计 | 11,740 | +330.0345 | +.028208 | [.013904,.043741] |

**净零转移贡献 +.020874 [.006860,.036159]，占观察总增益 74.0017%。** 正分共同子集内的条件宏平均差为 +.008760 [.003313,.014156]，与无条件加和贡献 +.007333 不同。十组 NZ 提升为 +.024108，亦不能代替 H 贡献。

零转移贡献减共同正分贡献的 95% 区间为 [−.001193,+.029060]，因此不宜声称统计上已证明零转移贡献超过一半。可以准确描述观察比例。

建议正文直接替换为：

> Across ten additional reference sets, offline voting improves CF-Conf H over Fixed by 0.028 [0.014, 0.044]. Net transitions out of zero account for 0.021 of this observed gain (74%).

主参考集原有 84/46/814/230、1,174 个配对、77.5% pooled 分解保留在 Table 8 的独立行，并标明 pooled 与 macro 的区别。不得将 77.5% 挂接十组结果。

### 4.3 Table 6 的正确重构

将混合行全部拆开，每行一个统计对象，Global M 和 Within-Relation M 永远保持相同列义。以下扫描值来自快照。

| Stratum | Panels | Preference | Global M [95% CI] | Within M [95% CI] | U |
|---|---:|---:|---|---|---:|
| Overall | 18 | +.035 | +.003 [−.008,+.013] | +.004 [−.003,+.011] | .183 |
| ROME | 9 | +.069 | −.013 [−.024,−.002] | −.003 [−.011,+.005] | .180 |
| AlphaEdit | 9 | +.001 | +.018 [+.004,+.032] | +.012 [+.001,+.022] | .186 |
| CT + WilKE | 12 | +.091 | +.001 [−.009,+.012] | +.002 [−.007,+.010] | 另算或移除 |
| Dynamic OpRank | 6 | +.126 | +.010 | +.006 | .185 |

CT、WilKE、FiDAL 可各占一行，或转移至独立面板。删除通过脚注切换列义的 dagger、double dagger。原 Table 6(c) 的 185 请求关系内结果与 187 请求全局结果必须分开。新表按扫描、完整留出全局、CF 关系内三层组织，附录报告全体 36 个 M 的紧凑矩阵。

### 4.4 正文版面重构

**第 1–4 页保留教学优势。** 保留 Figure 1 的跨编辑器曲线、Figure 2 的三请求置换示例和 Table 1 的原始扫描。合并 Introduction 第 65–69 行重复问题。首次出现 panel 时直接定义为一个模型、编辑器和定位器组合。Global matching 可改成 Request matching，图中加 `Observed − shuffled` 的短解释。

**第 5 页将方法写成假设检验。** 提前说明原生响应不具有任意重参数化不变性，提出方向、尺度、深度三个可以相互竞争的解释。明确 plurality voting 和 Max-Mean 的不同目标。Figure 3 直接标注 Ferrari 例子的 `.908/.750`，削减重复术语。

**第 6 页只回答完整留出验证与真实干预。** 将当前缺失支持、部分识别、共同支持的防御性段落全部撤出正文。给一个主结果图或紧凑矩阵，对比 Scan、CF-Conf、ZsRE-Conf 的总体 M、R/AE 差异和 FiDAL。配合 Exp 2 的 L1 与中层对照，展示算子效应及拟合效应。即便平均 M 不再接近零，也能自然改变论文结论。详细协议时间线仅在 App. B 保留，正文保留一句事后套件调整披露。

**第 7 页让 Table 2 成为视觉中心。** 当前 15 行缩为六行，按数据集分组，主集和十组并列，不用破折号表示重复值。

| Policy | CF Main | CF Ten | ZsRE Main | ZsRE Ten |
|---|---:|---:|---:|---:|
| Fixed | .640 | .640 | .223 | .223 |
| Scan-best | .668 | .668 | .261 | .261 |
| Dynamic OpRank | .641 | .631 | .290 | .294 |
| OpRank-Static | .676 | .668 | .319 | .268 |
| Simplified | .665 | .675 | .257 | .264 |
| Share AE | .618 | .624 | .357 | .337 |

Fixed 使用浅灰底，Static 使用现有浅青色，Dynamic 与 Static 相邻。高亮数据集内最关键的策略反转，不给每个数字加粗。Random、LGA、CT、WilKE、FiDAL、ROS、Static-CT、Share ROME 和 Max-Mean 转入已有附录表。正文仍应点明 Max-Mean 在 CF 达到 .677，避免选择性隐藏简单对照。

Table 3 的上层列标题分为 Reference prompts 和 Test edits，区分两个 200。将 Exp 3a 的正确性结果放在邻近文字中，完整转移表放入附录。叙述顺序为 CF 的效果、ZsRE 的反转、Llama 实例、正确性和行为稳定性的区别。

**第 8 页只回答探针到底使用了什么信息。** Table 4 保持 direction × scale 的简洁形式，附近定义 Unit、Layer mean、Native、C0/C1/C2。把 C0 Quad、内部层去趋势及无目标编辑器因子控制合并为一个主要结论。删除逐个数据集重复的例外条件，将效率压缩为两句，保留因子预计算成本边界。结论给出面向实践者的三项建议：先做保频对照、换编辑器时验证迁移、换评价目标时验证代理。

建议正文只给每个科学问题一个核心数值对比及一个必要区间，其他直接进入表格。不要将新实验数字继续追加到已有高密度段落。

### 4.5 附录严格维持十表

| 表 | 新职责 |
|---|---|
| 5 | LORO 双向迁移及截止层敏感性 |
| 6 | 扫描与完整留出保频分解、异质性 |
| 7 | 层均值、固定层、交互和深度残差相关 |
| 8 | CF 两套零转移及 ZsRE 正确性矩阵 |
| 9 | 被主 Table 2 移出的策略、逐对和 r-ROME |
| 10 | 十组策略及 Dynamic 精确分解 |
| 11 | 方向、尺度与探针消融 |
| 12 | 六目标敏感性 |
| 13 | 简单深度、监督 Scan-best 与简化基线 |
| 14 | C0/C1/C2 Quad 及真实更新干预摘要 |

原表 10(c) 重复主 Table 3 的数据可以缩减，表 14 的 Block 置换详细结果可以转为一句说明，表 5 截止层密集斜杠改成标准行。利用 PDF 第 16 页已有空白重新分配表格。表注只解释单位、样本与符号，将长统计说明集中放到 App. B。

其他须同步修复项包括：Table 7 跨编辑器相关应明确为 `Spearman(z(mean S_R)−z(mean S_A), mean H_R−mean H_A)`，深度回归在原始层均值上进行，再计算残差 Spearman；Bare-T+B 是用 c0 替换 T，保留原 B；末层 Eff/Gen 为零应描述为当前实现及样本的观察；Table 11 的方向不显著不能写成方向无效；原模型套件和当前套件各自的 Holm 家族不得混合。

### 4.6 冻结与编译验收

已实测并匹配历史记录的 SHA-256：

```text
paper_ACL/acl.sty
19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de
src/locweak/phase21_oprank/oprank_frozen.py
6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5
data/phase21_oprank/multibank_manifest.json
f306e2a31ad45f5f3af22cc9135d2350a42110a7edb0ee0f1302921a6c9cd715
```

每轮开始、GPU 结束和 PDF 封存前均重新计算。历史 results 目录只读，新增目录单独存储 manifest、分片、日志和结果。`paper_ACL 12.25/` 全程排除于编辑、构建和同步路径。

后续独立构建目录执行 pdflatex、bibtex、两次 pdflatex，检查 main.log 和 main.blg。验收必须同时满足正文最后实质文字位于第 8 页、Limitations 首次出现在第 9 页、全稿≤18 页、附录≤10 表、0 Warnings、0 Overfull、无未定义引用、无浮动表越界。逐页检查双栏阅读顺序，重点检查 6–8 和 15–18 页。不得通过修改 acl.sty、压缩页边距、负间距堆叠或继续缩小表格字号达标。本轮未实际重编，所以不能提前承诺新稿已经满足 8.00 页硬约束。

## 5. Phase 50 五轮节奏与终止建议

| 轮次 | 核心任务 | 完成标准 |
|---|---|---|
| Round 1 | 完整 Exp 1、真实 Exp 2、Exp 3、零分归因和版面重构 | 36/36、ZsRE 60/60、干预可复核、正文八页 |
| Round 2 | 根据三审结果处理唯一仍然阻碍接收的机制或预算问题 | 新实验须有明确可证伪问题，避免全面扩张 |
| Round 3 | 复验关键交互、检查候选域和单模型驱动，统一统计口径 | 主文数字均能追溯到独立分析输出 |
| Round 4 | 面向通用 NLP 读者完成最后叙事与图表减负 | 保留主要反例、负结果和历史披露 |
| Round 5 | 最终冻结、交叉核验、匿名性检查和最优版本选择 | 不引入新方法，完成全部交付检查 |

### 每轮执行顺序

1. 导师先明确需要回答的唯一主要问题，冻结实验计划、分析口径和报告规则。
2. 执行阶段先做历史一致性门禁，再跑新实验，最后写论文。结果与预期不符时同步更新摘要、Introduction、正文、Conclusion 和 Limitations。
3. 三位全新独立盲审只看匿名交付 PDF，沿用 A/B/C 角色、原评分尺度，不提供期望改分幅度。
4. 记录 Soundness、Excitement、Presentation、Overall 和最重要的三个问题，按 Overall 均值判定。

**终止条件沿用 Phase 49。** Avg Overall ≥4.0 时停止；最多五轮；连续两轮边际收益明显不足时可触发 Condition C。不要用分维均值替代 Overall。

### Round 1 最终优先级

P0 为 17,676 条完整反事实、十条零误差门禁、74.0% 归因修复及正文结构重写。

P1 为 1,800 条实际算子干预、400–600 条正确性解码及同主体诊断。

P2 为按时间裕度选择的 343 条因素无关深度控制和 555 条 ZsRE 全层补齐。二者均在主包外单独记账，若全部采用，标准新增端点为 18,574 条。

P3 为 CF Dynamic 的额外 5,160 条、完整 DeepSeek 同域监督校准及其他范围扩张，Round 1 暂不启动。

**最后的导师判断。** 最高价值的叙事是让读者从论文获得一套可靠的定位器评价方法，并认识到编辑器更换和评价目标变化如何影响层复用。只有完整留出验证、真实干预和更清晰的负结果解释共同成立，才有合理机会把三审从 3.5 推向 4.0。任何分数提升都不能在真实实验和新一轮独立盲审之前保证。
