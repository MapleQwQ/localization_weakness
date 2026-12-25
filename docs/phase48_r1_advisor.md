# Phase 48 Round 1 资深博士生导师综合建议 (`phase48-r1-advisor`)

## 总体摘要

建议 Round 2 只增加两项机制验证，优先检验排除极早层后的尺度收益，其次验证逐层响应与真实编辑行为的关系。只读 CPU 复核已经发现，在 100 条 CounterFact 扫描请求上，固定方向的 AlphaEdit 尺度优势由 +0.192 降至 L4+ 下的 +0.020，后者区间跨零。这个结果值得成为论文的新科学发现，同时也要求收窄完整向量与精细排序的贡献表述。以下十项给出完整修改方案、缓存依据及英文替换稿。

## 核查范围说明

全部核查均为只读，未修改文件、未运行 GPU 实验、未重新编译论文。PDF 与当前 main.pdf 哈希一致，正文止于第 8 页第 576 行。冻结方法及参考集清单哈希与记录一致。实测确认扫描结果完整，但没有覆盖全部 100 条扫描请求的冻结版 OpRank 逐层响应缓存。两个确认集的主编辑器端点合计 46,178/77,620，不能直接计算任意候选层策略的完整结果。文中以下新增数值均为本次内存复核所得探索性结果，尚未形成正式可复现实验产物。

---

一、对三位审稿人的独立评价

Reviewer A——科学问题抓得最准，实验要求略宽。

最值得采纳的是 A 对局部代数和最终行为之间缺口的判断。式 (6)–(8) 精确描述给定位置的局部变化，但没有保证跨层的 T 能预测 Gen，也没有保证较小的 B 必然保护 Loc。当前 Table 3 的删除实验确实只能说明变化会影响选层。A 对投票与式 (2) 期望最优目标之间差异的判断也成立。20 条提示的众数投票是一种部署策略，不能写成期望 H 的一致估计量。

A 对完整输入方向的质疑成立，但不应由此推断逆协方差或零空间投影无用。固定方向对照仍然从原编辑器提取 c₀，因此仍依赖编辑器计算。现有证据支持完整方向的额外收益有限，不能推出编辑器结构并不重要。

A 要求编辑器匹配 WilKE 有合理动机，但将其列为接收前必要实验过重。λ、投影阈值、协方差强度和置信度回退策略更属于下一篇研究。

Reviewer B——对当前接收障碍的判断最准确。

B 正确区分了 Table 4 的有标签 LORO 与 Table 3 的无标签选层，准确指出 40/40 的早层现象具有双重含义，既支持尺度影响决策，也暴露了简单深度约束这一替代解释。其静态裸提示 Transfer 建议比动态裸响应对照更有识别力。

B 对模型选择时序的担忧必须认真处理。仓库确实记录了四模型比较和最终选择过程，不能将三模型组合包装成观察结果前确定的技术筛选。B 没有据此指控泄漏，这一判断克制且准确。

B 的事后单项组合约 .679 只能作为启发。它利用了已观察结果选择不同编辑器的规则，不能升级成正式竞争方法。

Reviewer C——最准确识别了论文叙事尚未闭合的地方。

C 提议利用 Finding 2 解释 ZsRE 是本轮最值得采纳的写作建议。其对 Context Transfer、平均键与裸键、表格理解成本的意见也都成立。

需要修正的一处隐含推理是，正文 +.001 的匹配收益属于主参考集，十组 Dynamic 对 Static 的 +.026 属于额外参考集。两者不能直接相减。C 对失败分布的追问有价值，但当前两个数据家族不足以建立普遍的编辑前可靠性判据。

总体上，三人没有发现会推翻 F1–F3 的硬性错误。三份审稿均采用相同模型配置和 PDF-only 协议，意见一致说明论文存在清晰的阅读瓶颈，但不宜把三票当作独立统计证据。

二、跨审稿人共识与核心科学问题

① A/B/C 共同强调，排除 L0–3 后，响应尺度是否仍提供有效的层间区分能力。这是首要问题。C 进一步要求排除末层，A/B/C 都提到层均尺度或相近的简化解释。

② A/C 列为必要、B 列为可选，T↔Gen、−B↔Loc、S↔H 是否存在逐层关联，去除层均值后是否仍有请求特异信息。这是连接 Empirical Study、Method 和 Evaluation 的关键证据。

③ A/B/C 共同认为，完整方向、尺度、上下文探针的证据强度不同。应优先保留尺度干预和固定键方向比较，同时降低对完整方向及探针不可替代性的表述。

④ A/B/C 共同要求说明 GPT-J 的筛选与省略比较的身份。B 对此最敏感。B/C 还共同要求核查 ZsRE 主参考集分词。该项已经通过 CPU 核查解决。

⑤ A/B/C 均关注 ZsRE 的可靠性，C 明确提出使用 F2 分解，B 指出 ROME 与 AlphaEdit 的方向差异。这里已有大量未被充分利用的结果，无需增加第三项实验。

⑥ A/B/C 均涉及跨编辑器借层风险与分别定位必要性的区别。现有 Spec−Joint 为 +.030 [−.028,+.061]，Spec−ShAE 为 +.008 [−.016,+.048]，足以要求修改结论，但无需再做 Joint 实验。

⑦ A/B/C 都认可效率价值，同时关注预计算成本。现稿 §6.4 已写明 resident factors，C 的意见更多是强调可见性。没有必要为了该问题重新启动完整效率基准。

最重要的共识是，审稿人愿意接受一个更简单的机制解释，只要作者能够定量说明它。这为 Round 2 提供了比继续追求方法领先更稳妥的方向。

三、真正影响 3.5→4.0 的优先级

P0｜本轮必须解决

1. 受限候选集的同协议机制对照，回答尺度优势究竟有多少来自避开失效区域。
2. 逐层行为验证，至少提供聚合关联、逐请求关联和去层均值关联。
3. GPT-J、ROS、WikiRec 的透明度修正。成本低，直接影响 Soundness。
4. 将摘要、§6.3、结论中的机制主张调整到证据实际支持的范围。即使新实验结果不理想也必须完成。

P1｜显著提高论文完整性

5. 用层偏好与请求匹配解释 ZsRE，分开两个编辑器和两类参考集。
6. 统一解释平均键响应、裸键响应 c₀、固定方向和重缩放交换。
7. 强调方向性迁移风险，并区分分别选层相对联合选层的证据。
8. 同协议裸提示 Transfer 和层均尺度作为实验一内部的附录控制，前提是同一次前向重放即可得到结果。

P2｜低成本改善阅读体验

9. 摘要降密度、Related Work 按信号类型组织、Table 3 增加变化维度、统一 Context Transfer、缩短图注。
10. 补充平局比例、ZsRE tokenizer 检查、一次性因子成本的适用条件。已有记录即可，不扩张实验。

P3｜本轮拒绝或延后

编辑器匹配 WilKE 的全面确认集评测、修改正则化和投影超参数、参考集大小曲线、学习聚合策略、置信度回退、新模型、新数据、多层和连续编辑。

执行顺序应当是先完成 P0 的缓存规划和主张校准，再写 P1，最后用 P2 消化篇幅。不能先把语言润色到极致，再发现核心论证需要重写。

四、补充实验的七问决策与缓存盘点

4.1 已核实的缓存资产

以下路径均相对于仓库根目录。

【完整扫描矩阵】
- data/phase37_empirical_expansion/emp100_manifest.json，字段 combined_100、combined_100_ids、original_50_ids、new_50_ids、metadata.relation_id、subject、prompt。
- results/phase7_empirical/scans/{model}_{editor}_empirical_shard*.jsonl，当前面板实际复用 6,528 条。
- results/phase36_deepseek_paper/emp50/scan_*.jsonl，实际复用 3,272 条。
- results/phase37_empirical_expansion/emp100/scan_*.jsonl，新增半集 9,800 条。
- 关键字段为 model、editor、case_id、layer、eff、gen、loc、kr、h_score、param_update_norm、weight_restored。三部分合计 19,600 条，DeepSeek、Llama、Qwen 每编辑器分别为 3,000、3,200、3,600 条。
- 合并逻辑应复用 src/locweak/phase37_empirical_expansion/analyze_emp100.py 的 read_subset_panel。Phase 36 master 的 empirical 仅覆盖初始 50 条，不可直接当成最终扫描。

【主参考集完整响应】
- results/phase28_fixed/static_ablation_picks_{llama3.1,qwen3-8B}.json，路径 datasets.{cf_sealed,zsre}.{editor}.{control}。
- results/phase35_deepseek/locators/oprank_ros_{cf_sealed,zsre}.json，路径 original.mechanism.{editor}.{control}。
- 相关 control 是 OpRank-Static、Static-SwappedRaw、Static-SwappedUnit、Static-PlainKeyUnit。关键字段 transfer_spillover 为 [20,L,2]，还有 scores、available、bank_picks、bank_mean_scores、selected_layer。
- 这些文件足以在 CPU 上重新计算主参考集的 Full、Key-AE、Key-R、Rescaled swap 及单项排名。已实际复现原始投票与选层。

【十组参考集】
- data/phase21_oprank/multibank_manifest.json，字段 cf_banks、zsre_banks，bank_01 至 bank_10。
- results/phase36_deepseek_paper/eval_replay/multibank_transfer_only_{model}.json，字段 banks.{family}.{bank}.{editor}.{OpRank-Static,Static-TransferOnly}.scores 和 available。两组分数之差可以恢复 −B 的归一化秩，再在受限候选集重排。我已验证恢复后所有原始 Full 投票一致。因此十组 Full 的受限选层可以零 GPU 完成。
- results/phase46_experiments/exp_b_locate_{model}.json，字段 datasets.{split}.banks.{bank}.alphaedit.{full,key_ae_scale,key_rome_scale,rescaled_swap}，保存 selected_layer、bank_picks、bank_pick_counts、selected_mean_score 等。availability 保存有效槽位数量和一致性。
- results/phase45_stability/zsre_table3_stability_{model}.json 同样是压缩后的策略记录。
- 关键限制是 Phase 46 的 run_exp_b_locate.py 在内存中持有完整响应，但 _compact_policy 没有保留十组 Key-AE/Key-R 逐层矩阵。无法仅从获胜层和票数反推受限排序。Phase 46 三模型原始前向重放 elapsed_s 分别约 160、237、246 秒，可作为低成本重放的历史参考，不能视为未来总耗时保证。

【确认集真实编辑端点】
- results/phase21_oprank/endpoints/ep_*confirm*.jsonl、multibank/endpoints/*confirm*.jsonl、controls/endpoints/ep_*confirm*.jsonl。
- results/phase28_fixed/endpoints/*confirm*.jsonl。
- results/phase35_deepseek/endpoints/ep_s*of8.jsonl。
- results/phase36_deepseek_paper/missing_endpoints/*primary*.jsonl。
- results/phase46_experiments/missing_edits/zsre_confirm_llama3.1_alphaedit.jsonl，历史补点 51 条。
- 按 dataset、model、editor、case_id、layer 去重，读取 h_score、eff、gen、loc、kr。可参照 phase28_fixed/common.py 的 load_merged_primary_endpoints 及 phase46_experiments/analyze_exp_b_alphaedit_scale.py 的 load_combined_cache。
- 本次实查，CF-Conf 的 ROME 与 AE 分别缓存 7,483/19,210 和 10,142/19,210 个端点，ZsRE-Conf 分别为 13,720/19,600 和 14,833/19,600。覆盖不足以默认所有受限策略免费。

【逐层信号与因子】
- results/phase36_deepseek_paper/eval_replay/deepseek_controls_ties_parity.json 中 datasets.{split}.{case_id}.{editor} 有 T、B、S、valid_mask、layer，但属于六个评价划分，不覆盖 EMP100。
- results/phase21_oprank/locators/oprank_{split}_{model}.jsonl 中 editors.{editor}.oprank_scores 仅有 S 和 picks，不能还原独立 T、B。
- results/phase8_method/iter{2,3}/oprank_*_empirical.jsonl 只有 Llama/Qwen 与当前面板重合的 48 条旧请求，第二个前缀是 historical records，负例也是旧版 sibling 设计。不能冒充冻结方法缓存。
- results/phase7_empirical/cov_cache/{llama3.1,qwen3-8B}/ 和 data/phase34_pilot/cov_cache/deepseek-llm-7b-base/ 的 layer_{l}.pt、null_u_layer_{l}.pt 已逐层确认存在。它们是编辑器因子，不是 EMP100 请求键。

4.2 实验一，受限候选集下的尺度与方向机制，P0，推荐

七问裁决
1. 科学问题——尺度能否区分剩余有效层，还是主要帮助避开极早层？
2. 核心主张——编辑器更新规则为无标签选层提供何种独立信息。
3. 现有证据——Table 4 有标签，Table 3/13b 未限制候选层，尚不充分。
4. 接收影响——三人共同的第一障碍，不补损失最大。
5. 缓存——主参考集选层和扫描集评价完全免费。确认集仅部分免费，十组固定方向和新 c₀ 控制需要前向重放，缺失端点需稀疏补编辑。
6. 是否改变判断——会。结果可能将主要贡献从精细排序改为识别失效深度区域。
7. 篇幅价值——正文约 80–110 英文词，完整结果一张附录表，值得。

实验设计
- 固定三个零起始物理层集合 C₀={0,…,L−1}、C₁={4,…,L−1}、C₂={4,…,L−2}。C₀ 为原协议，C₁ 为主要探索性对照，C₂ 为去末层敏感性。禁止把 C₁/C₂ 回写为新方法。
- 核心比较限定最终编辑器为 AlphaEdit。Full、Key-AE、Key-R 三者同一提示、相同有效候选交集、相同两条前缀、相同 19 个负例、相同式 (10) 和投票。Fixed 保留 L6，ROME 补充 Full、Key-R、Rescaled swap 和 L5。
- 先限制原始 T、B，再分别重新 rank_norm。不能只删除原 S 的低层，更不能在原投票结果中找第二名。保留 float64、stable mergesort、逐提示最低物理层号和众数平局先均分后层号的原规则。Qwen3 主 CF 集三个 AE 对照共同有效槽位实际为 716/720。
- 分开报告主集与十组，展示选择层、H、Eff、Gen、Loc，以及同层次数。十组先在每个请求内平均，再按共享请求 ID 配对 bootstrap 10,000 次，模型等权。报告参考集 SD 或范围，说明 CI 条件于这十组。新对照独立标记探索性，原 Holm 家族完全保留。
- 核心量定义为 Δscale(C)=H(Key-AE,C)−H(Key-R,C)，Δdirection(C)=H(Full,C)−H(Key-AE,C)。同时报告 Δscale(C₀)−Δscale(C₁) 的配对区间，避免仅比较两个显著性标记。

本次 CPU 预核查的关键发现

使用主 CF 参考集，在三个模型的 100 条扫描请求上按 AE 等权计算，结果依次为 Full / Key-AE / Key-R / Fixed / 精确均匀层期望。
- 全层 .5640 / .5716 / .3794 / .5674 / .3895。
- L4+ .5680 / .5716 / .5514 / .5674 / .4083。
- L4..L−2 .5680 / .5716 / .5514 / .5674 / .4233。

全层尺度差 +.1922 [.1521,.2344]，受限后 +.0202 [−.0068,.0480]，配对缩减 +.1720 [.1349,.2114]。采用 10,000 次共享请求重采样，seed 42。该结果已经表明早层规避解释了扫描集主参考集上的大部分差异。不能直接外推至确认集或未来参考集。

确认集也已有有用结论。按 DeepSeek/Llama/Qwen 顺序，主集 C₁ 和 C₂ 的 AE 三组获胜层相同。
- CF-Conf，Full 7/24/6，Key-AE 8/6/5，Key-R 4/4/5。
- ZsRE-Conf，Full 22/23/7，Key-AE 22/22/7，Key-R 4/22/6。
- CF-Conf 的 Key-R 缺 DeepSeek L4 的 51 条、Llama L4 的 99 条。ZsRE-Conf 缺 DeepSeek L4 的 107 条。两套受限核心比较合计仅缺 257 个唯一 AE 端点。若补 ROME 主比较，再缺 Llama CF L4 的 27 条。十组固定方向及新增控制的额外缺口必须重放后重新去重，不能预先承诺只需 257 条。
- Llama/ZsRE 主集的两种固定方向尺度均改选 L22，原来的大差异在这一格直接归零。
- 即使不补端点，由 H∈[0,1] 可得主参考集受限尺度差的保守范围，CF 为 [−.1114,+.1445]，ZsRE 为 [−.1115,+.0668]。这是缺失数据识别界，不是置信区间。

同一次前向重放可附带三个简化控制，优先顺序如下。
① Bare-T，保留原 d 与 B，仅把两前缀 T 换成同次探针前向的 c₀，继续完整排名与投票。主看 AE。ROME 理论裸键响应恒为 1，稳定排序会给常数制造人为次序，不将其作为有意义的主机制证据。
② Mean-scale，固定裸键方向，用同一参考集内每层有效 c₀ 均值替换逐提示 c₀。保留每条提示自己的键几何与负例。不得使用测试请求估算均值。
③ Bare-only，静态投票仅最大化 c₀，明确它同时移除了两个探针目标，仅作附录控制。

注意 Key-R 使用实测 ROME c₀≈1，不完全等于另建的精确单位尺度控制。已有 transfer_spillover 不能唯一恢复绝对 c₀。后续如获准前向重放，应一次性保存各控制原始 T、B、c₀、mask、case_id、layer 和投票，避免再次丢失用于科学分析的中间量。

若 Round 2 后续仍严格零 GPU，就采用上述扫描集受限结果为主要追加证据，确认集只报告已完整覆盖的选层和有界结论。不能用缓存完备层的交集冒充完整 L4+，也不能只对有结果的请求求平均。

4.3 实验二，逐层响应与真实编辑行为，P0，推荐

七问裁决
1. 科学问题——局部响应是否与最终 Gen、Loc、H 同向变化，关联属于深度偏好还是请求特异性？
2. 核心主张——从秩一局部响应构造跨层评分的经验依据。
3. 现有证据——选择后消融无法回答对应行为是否相关。
4. 接收影响——A/C 明确要求，B 认可其科学价值。
5. 缓存——19,600 个真实编辑端点完全可复用，冻结响应尚缺。需要三模型各对 100 条扫描请求进行无目标前向提取，两个编辑器共用模型前向结果，无需重跑任何真实编辑。
6. 是否改变判断——会。聚合强而残差弱将直接解释 Static 的意义。T/B 各自关联弱也要求重新定位评分。
7. 篇幅价值——正文 70–90 英文词，一张附录表，值得优先于更多基线。

实验设计
- 从 combined_100 读取 id、subject、prompt。使用 data/phase16_formal/prepared/cf_sealed.json 的原始 bank，按冻结规则计算两个非裸前缀与 20 个负例。禁止用扫描请求的真实 paraphrases、locality 或 H 构造探针。
- 复用 phase36_deepseek_paper/run_eval_forward_replay.py 的 capture、duals、vectors 思路，以及 phase21_oprank/run_m1_m2_locators.py 的 _extract_duals_at_layer。前向和键提取与最终编辑分离，保存 [100,L] 的 T、B、S、valid_mask，每一格以 model/editor/case_id/layer 对齐扫描结果。
- 每个模型编辑器组合分别计算三对信号 (T,Gen)、(−B,Loc)、(S,H)。第一层分析按层对请求求均值，再在层间做 Spearman。第二层分析每个请求跨层做 Spearman，再报告可定义请求的平均、正相关比例与样本数。第三层分析在每个组合内分别对 X、Y 去除各层请求均值，再算逐请求跨层秩相关。可在附录增加请求和层双向去均值的 pooled rank residual 相关作为核查。
- 常数结果向量的 Spearman 未定义，必须排除并报告 n，不能记作零。我已核查全层扫描中 Qwen/AE 的 Gen、Loc、H 分别有 24、25、27 条请求为常数，DeepSeek/AE 为 14、19、15 条。这使样本数披露尤其重要。
- 以共享请求 ID 为单位做 10,000 次 bootstrap，每次重新估计层均值，不能把 19,600 格视作独立样本。主表只展示三对相关的概要，六格及 C₁/C₂ 敏感性放附录。冻结选择时沿用原始并列规则，统计 Spearman 使用平均并列秩。
- 若聚合和残差均正，可支持有限的细粒度关联。若只有聚合为正，强调层偏好。若 T 或 −B 缺乏稳定关联，把它们定义为局部响应指标，删除其能可靠预测对应行为的措辞。若 S 也弱，论文应进一步以实证诊断为主贡献。

4.4 候选三，编辑器匹配 WilKE，P3，拒绝作为本轮正式新增实验

这里必须纠正一个容易误判的技术事实。扫描集上的该变体并不必然需要 GPU。扫描 JSONL 已有 param_update_norm，results/phase36_deepseek_paper/emp50/w0_down_proj_norms_{model}.json 有 norms。原 analyze_emp100.py 已用 ROME 的更新范数除以 W₀ 范数重建 WilKE25。相同原则可构造 AE 相对更新范数的全层最小值策略。

但这属于新的 editor-matched relative-update selector，使用 25 步 AE 更新，改变试更新规则与搜索范围。它无法代替原版 WilKE，也不能仅凭当前确认集稀疏缓存复现完整搜索。确认集 AE 两划分仍缺 13,835 个全层端点。即使仅用扫描集 CPU 重建，仍是第三项科学比较，优先级低于前两项。本轮不开展。若未来确需研究，应该采用试更新编辑器×候选范围的析因设计。

五、通过科研叙事和边界校准解决的问题

5.1 重排论文贡献

建议保留标题 Where to Edit Depends on How You Edit。将贡献顺序明确为三个层次。

第一，提出保持层频率的置换诊断，区分选择哪些层和把层分配给哪些请求。这是独立、可复用的研究贡献。
第二，揭示编辑器之间的层复用具有条件性，特别是极早层对 AE 的风险。
第三，从编辑器更新规则提取无目标响应，给出实际可部署的共享层策略，并检验哪些信息在发挥作用。

投票本身不需要被包装为另一项算法创新。Table 6 的均分对照已说明这一点。Voting 是 F2 启发的实用聚合方法，估计代理分数获胜频率，并不直接求解式 (2)。

5.2 完整方向与尺度

对 AlphaEdit 明确区分平均键响应 a/(λ+a) 与裸键尺度 c₀=(k_bare)ᵀP k̄ᴬ/(λ+a)，其中 a=‖P k̄ᴬ‖²。后者包含对齐、投影能量与正则化分母的共同影响。当前干预改变的是定位评分所用系数，最终执行的编辑器不变。

最稳妥的结论是，条件于所测试的探针和投票规则，响应尺度足以复现相当一部分选层现象。十组 AE Key-AE 比 Full 在 CF 高 .002，在 ZsRE 低 .003。这支持近似表现，不构成统计等价。ROME 的 ZsRE Full 对重缩放交换方向仅 +.0008，也不支持稳定完整方向优势。

5.3 用 Finding 2 闭合 ZsRE

主参考集有完整置换矩阵。利用同一请求集合，Dynamic−Static=(Shuffled−Static)+(Dynamic−Shuffled)。本次精确重算为 .29013−.31859=(.28866−.31859)+(.29013−.28866)，即 −.02846=−.02993+.00147。主集上逐请求匹配收益很小，动态策略的层分布反而较差。

十组额外参考集的直接证据来自 phase36_master_report.json 的 evaluation.full_valid.app_zsre_pairs 和 app_zsre_decomp.matched_10。
- ROME 的 Static/Dynamic 为 .2343/.2854，AE 为 .3020/.3033。三模型宏平均的动态优势几乎全部来自 ROME。
- Llama/ROME 的主集 L23 得 .4866，十组静态均值 .2335，十组动态 .3572。该组合贡献静态总下降的 83.7%，以及动态十组优势的 78.7%。
- 已有 transitions.L0-2/early_to_later 显示，从静态 L0–2 转往动态更深层的样本贡献 +.01864，占十组净差的 71.2%。这属于实际策略变化分解，不能直接叫作式 (5) 的匹配分解。
- 两方法十组 H>0 比例为 30.84% 和 33.83%，条件于非零的平均 H 均约 .870。差异主要体现为完全失败率发生变化。

更重要的是，本次核对发现十组完整置换仍缺 5,170 个唯一供体端点，所以不能直接声称十组匹配仍只有 +.001。我利用已有选择频率和 H∈[0,1] 对缺失供体加权求界，得到十组平均 Shuffled∈[.28490,.29553]。相对 Static 的层分布贡献介于 +.01673 和 +.02736，匹配贡献介于 −.00116 和 +.00946。两项合计为 +.02619。

这意味着在已观察十组上，即使对缺失端点采取最保守假设，层分布变化也解释了至少约 64% 的净优势。建议正文写分编辑器结果和一句层分布解释，附录给出上述有界推导。该界没有抽样置信含义，不应写成显著性结果。无需为此补跑五千余次编辑。

5.4 模型筛选与省略结果

建议改变 Phase 47 指南中完全删除 GPT-J 历史的决定。保留简洁披露，避免研发过程叙事。

- docs/phase35_deepseek_evaluation.md 和 docs/phase36_deepseek_reconstruction.md 证明，CF-Conf 与 ZsRE-Conf 的更广泛评价已经可见，之后才确定最终三模型。最终三者具有相近规模、SwiGLU、mlp.down_proj 与统一 L5/L6 配置。GPT-J 使用 GELU、并行残差、fc_out 和部分不同编辑器设置。这是报告范围的合理解释，但不能追认为事前排除标准。
- results/phase28_fixed/fixed_revision_report.json 的 evaluation.per_cell 和 results/phase35_deepseek/phase35_report.json 的 comparison.full_valid.plans.C 提供可直接引用的历史结果。
- 附录以 Fixed / Static / Dynamic / Random 顺序列示。GPT-J 的 CF-Conf 为 .700/.713/.730/.551，ZsRE-Conf 为 .268/.235/.280/.376。四模型主集 CF 为 .655/.686/.664/.507，ZsRE 为 .234/.298/.288/.315。四模型十组 CF 为 .655/.680/.654/.507，ZsRE 为 .234/.262/.288/.315。
- 历史 50 条 GPT-J 扫描中两编辑器层均排序 ρ=.883，AE 借层未出现同等损失。F1 的 Fixed 仍具有竞争力，三种动态方法的平均匹配约 −.009。仅作为历史异质性说明，不能将这 50 条与现行 100 条拼接成四模型配对实验。
- ROS 是内部早期动态比较方法 ROS-Unit-AllL，使用上下文变异归一化和较保守的响应边际。phase36_master_report.json 的 evaluation.full_valid.original.{split}.means.ROS.H 显示 CF-Conf .666、ZsRE-Conf .225。Static 对 ROS 的 CF-Conf Holm p=.119，不能声称显著胜过所有比较方法。
- WikiRec 即 WikiDataRecent，是开发划分，不能称为基线。Fixed .367、Static .346、Dynamic .336，Static−Fixed=−.0209，Holm p=.386。KE Avg. 是 WikiCF、WikiRec、ZsRE 的等权汇总，分别为 .240/.269/.262。附录恢复这些简短结果即可。
- 保留原统计族，七比较方法包含 ROS，七汇总包含 WikiRec 与 KE Avg.，匹配置换四汇总族保持不变。

这些披露能够降低选择性报告疑虑，并保留 CounterFact 主结论。事后模型选择的限制无法通过补表完全消除，必须明确推断条件。

六、通过英文和表格设计解决的问题

参考校准以 reference_paper/ACL 下的 AdaEdit、DECODE、FiDAL 为主，并结合写作指南。AdaEdit 的优点是观察紧接方法动机，DECODE 的优点是从具体失效现象进入机制，FiDAL 的优点是快速说明定位信号。本稿应借鉴这种组织方式，避免在结果段反复复述表内数值。

Abstract：目前九句承担了过多任务。建议缩至约 135–150 词，只保留 19,600、20 条参考提示、CF 的 .640→.676 和一项最重要的机制结论。ZsRE 用一句说明方向反转。移除摘要中的 .475/.472、.558/.219、动态 .641 和显著性细节。

术语：§5.2 将 Transfer 首次定义为 Context Transfer，后续数学符号仍为 T。Finding 3 使用 cross-editor layer reuse 或 transfer across editors。Figure 3 原图若不改，可在图注首次定义 Transfer 的具体含义。

Table 3：建议使用 Variant | Change | CF R | CF AE | Zs R | Zs AE 六列。短标签为 Full、Swap、Rescaled、Key-R、Key-own、−T、−B。Change 列分别填 None、Direction + scale、Direction、Key + R scale、Key direction、Criterion、Criterion。Key-R 和 Key-own 的尺度比较通过相邻放置以及表注说明。删除三个跨列分组行，保留原字号。明确 Swap 相比 Full 改方向与尺度，Key-R 与 Key-AE 相比只改尺度。

Table 13：保留原十组结果，新增紧凑的受限对照面板。建议列为 Split、Candidates、Full、Key-AE、Key-R、Δscale [CI]、Same。逐模型层号和 Eff/Gen 放附录详情，不把所有组合堆进正文。

Table 2：保持结构。将 Held-out (10 Sets) 明确为 Additional sets，并在表注说明 Random 和 Fixed 重复使用同一估计。避免把 .294/.295 描述为有意义的差距。

平局：直接核对主编辑器原始动态分数发现 CF-Conf 161/1,174、ZsRE-Conf 159/1,200 存在浮点严格最高分并列。可在附录给一句。master 的 ties.primary.ties=796/5,054 使用另一种整数秩并列口径，不能混为相同统计量。Llama/ROME 主 ZsRE 获胜 5 票、次高 3 票，无众数平局，因此不能把 L23 归因于最终平票规则。

效率：保持现稿已有的 resident、preload、streaming 三种口径。3.84 秒只适用于因子已驻留 GPU，16.64 秒含预加载，19.25 秒为流式。已查到因子构建元数据和磁盘大小，未发现完整可比的一次性构建计时。无需编造估算或重跑。

七、明确拒绝或暂不处理的 P3 项

1. 全面 editor-matched WilKE。接受其揭示的比较不对称，拒绝将新变体加入本轮主评测。理由是其同时改变定位算法、候选范围和计算预算，无法直接识别本文最重要的尺度机制。
2. λ、零空间阈值、协方差正则干预。它们改变实际编辑器及其真实最优层，需要重建结果矩阵，违背冻结范围。
3. 参考集大小、前缀数量、截尾均分、低票数回退等策略搜索。现有主集和十组已经足以证明稳定性边界。事后根据 ZsRE 设计回退规则会引入新的开发自由度。
4. 增加模型规模、不同架构、多层 AlphaEdit、批量及连续编辑。现有 GPT-J 与 r-ROME 历史结果已经足以说明外推限制。
5. 新增多次 Random GPU 对照。扫描集可以报告精确均匀期望，确认集如无完整端点就保留原确定性抽样，并避免解释千分位差异。
6. 将数据分布失败推成编辑前自动检测问题。当前只能证明某些参考集诱导较差层偏好，不能从两个数据家族推导适用性分类器。
7. 大量新增定性案例、计时、统计表。Ferrari 例子和 Figure 1–3 已足够清晰。额外案例只有在已有完整输出且能替代重复文字时才有价值。

我尤其反对把前两项推荐实验再附加若干独立研究问题，最后以一个大实验包的名义规避两项预算。新增控制必须共享实验一的同一批前向和同一核心对比。

八、逐章节逐段修改清单与八页预算

当前 PDF 18 页，正文恰好占满 8 页。以下行号对应 paper_ACL/sections/ 当前源码。预算为写作目标，尚未经重新编译验证。

abstract.tex:1–9。整体替换为下项英文稿。删去三个次要小数对和尺度归因的强断言。预计节省 45–65 词。

intro.tex:1–12。保留 Ferrari。第二段提前指出跨请求和跨编辑器两种复用。第三段保留 Figure 1 和 Llama 的典型反例，不再重复全部模型表现。21–26 行保留置换直觉，删去 L6 对比的第二次说明。28–36 行将部署收益与尺度边界分开，总结段压至三句。预计净省 40–60 词。

related.tex:1–14。第一段压缩编辑器分类，保留必要引文。第二段按 recall、sensitivity、trial update 组织，加入一句说明这些信号与最终编辑器更新的区别。预计净增 5–15 词。

formulation.tex:16–26。保留式 (2)–(3)，将两个 oracle 的样本内性质写入同一句。将末句收缩为共享层选择目标，不重复 20 条提示及预计算配置。预计节省 10 词。

empirical.tex:10–30。保持统一指标与基线设置，补半层 WilKE 限制，将重复定义移到附录。58–65 行保留 191/600 和 .620/.784。67–85 行保留置换公式，把 editor matching 直接写成 −.013 与 +.018，去掉一句重复铺垫。87–94 行保留迁移案例、受限降幅和 Joint 不确定性，删除成串的反向分指标。96–99 行缩为两句方法过渡。预计净省 45–65 词。

method.tex:8–37。保留全部公式与规范依赖说明。34–37 行提前定义 c₀ 和平均键响应的区别，删除两次重复的 ROME 单位响应。39–54 行统一 Context Transfer，强调局部有符号响应。56–63 行保留冻结排名。65–71 行删去再次详述 19/20 负例和图中 13 票的文字，增加一句投票估计量解释。整体净增控制在 15 词以内。

evaluation.tex:30–37。插入一句事后模型组合说明，基线实现细节移附录。39–46 行 CF 保留主差值、零分率和十组稳健性，删去逐格胜负及重复 p 值。48–51 行 ZsRE 改成主集、十组、ROME 主导的层偏好失效三部分。53–56 行开发集与 r-ROME 合为两句。此处预计净省 30–45 词。

evaluation.tex:58–116。核心重写。建议 §6.3 按以下顺序组织。
- Do layer scores track editing outcomes? 新增约 75–90 词，报告实验二核心结果。
- Does response scale distinguish viable layers? 约 100–120 词，集中报告实验一的原始与受限对比。
- How much does the input direction add? 约 65–85 词，结合方向交换与十组稳定性。
- Context Transfer and Spillover，保留一组有解释力的反例，约 45 词。
删除原 91–95 行对 Swap 的逐项复述，删除 101–108 行重复的四组均分和动态裸响应数字串，压缩 110–116 行的次要消融。原详细数据留在 Tables 12–13。主文将新增证据嵌入旧段落，不另起大节。

evaluation.tex:118–123。缩为两句，保留 3.84 秒、预计算条件和流式显存。其余时间由 Table 11 展示。预计省 25–35 词。

conclusion.tex:1–5。整段替换。保留 F2、F3、方法价值与跨分布边界。去掉四个基线及各主表结果的重复罗列。预计省 25–40 词。

limitations.tex:1–13。若实验二完成，删除 testing how well Transfer and Spillover predict outcomes at individual layers remain open。改为关联不能识别因果贡献，且编辑器因子构建及参考集变化影响部署。保留 ZsRE 原答案前缀指标的局限。

ethics.tex:1–5。建议原样保留，无需新增泛化伦理声明。

appendix.tex:4–27。补足 c₀ 与平均键关系、静态裸提示控制、平局比例和受限集合实现。32–68 行补 GPT-J 时序、四模型历史汇总、ROS 和 WikiRec、主体分词复核。166–175 行后增加逐层关联统计定义和完整表。381–414 行后增加受限机制面板。416–431 行用 ZsRE 层分布分解替代重复的十组胜负清单与动态裸响应长段。

版面原则：先从摘要、引言、F3、§6.2、效率、结论累计释放约 220–300 词，再使用其中约 160–200 词呈现两个新结果，其余留给双栏浮动体移动。Table 3 增列必须同步删除分组行或缩短标签。正文不增加第四张表。未来编译后以 Conclusion 仍在第 8 页且无越界为验收条件，任何超页都继续缩减重复结果文字，不动 acl.sty、字号或间距。

九、可直接替换的英文版本

以下采用与 AdaEdit、DECODE 相近的直接叙述。未完成实验的句子明确标注使用条件，避免把计划写成既成结果。

【Abstract，当前证据即可使用】
A layer that supports successful knowledge editing with one editor can yield poor results with another editor.
We examine when editing layers can be reused across requests and editors through 19,600 edits on three language models.
We evaluate editing success, generalization to paraphrases, and the preservation of unrelated knowledge after each edit.
Three dynamic localizers gain little on average from matching selected layers to individual requests once layer frequencies are preserved.
Reusing very early layers selected for ROME can substantially reduce editing quality for single-layer AlphaEdit.
We introduce OpRank, which ranks layers using the input vector of a rank-one update before fitting the target answer.
OpRank-Static uses 20 unlabeled prompts to select one layer that subsequent editing requests can reuse.
On held-out CounterFact, it improves the mean editing score from 0.640 to 0.676 and retains its advantage across additional reference sets.
On ZsRE, changing the reference prompts reverses the relative performance of static and dynamic selection.

【Introduction，研究问题】
A useful editing layer may depend on both the request and the rule used to update the model.
We therefore examine whether a layer can be reused across requests and whether this choice transfers across editors.

【Related Work，信号差异】
A layer that supports factual recall may respond differently to the weight updates constructed by two editors.
We study how the editor's update rule informs layer selection before the new answer is fitted.

【Finding 2，替换异质性段落】
Across the three selectors, matching layers to requests adds 0.003 to the mean score after accounting for layer frequencies.
The average matching effect is negative for ROME and positive for AlphaEdit, with considerable variation across individual settings.

【Finding 3，边界】
The largest losses occur when AlphaEdit reuses very early layers selected from the observed editing outcomes of ROME.
Sharing the layer selected for AlphaEdit yields similar average performance to selecting a separate layer for each editor.

第二句如用于结果段，紧接现有 +.008 及区间，避免读者将 similar 解读成等价性检验。

【Method，区分平均键与裸键】
AlphaEdit's response to its averaged key depends on the projected key energy and the regularization coefficient.
We denote the response to the bare prompt by c₀, which also depends on alignment with the projected average key.
The two responses differ because the editor averages subject representations across several contexts before constructing its input vector.

【Context Transfer】
Context Transfer measures how strongly the update responds to the same subject under two changes to its preceding context.
Spillover measures the average magnitude of this response on prompts containing other subjects from the reference set.

【Static 投票】
Each reference prompt votes for its highest-scoring layer, and subsequent requests reuse the layer receiving the most votes.
This procedure estimates how often a layer ranks first under the proxy score across the reference prompts.

【Evaluation，模型范围】
We focus on three models with comparable MLP projections and report additional results for GPT-J in Appendix B.
We finalized this model suite after examining the broader evaluation, including results on both held-out datasets.
The scoring and voting rules were already fixed when we began evaluating DeepSeek on the editing benchmarks.

【Evaluation，ZsRE】
Across ten additional reference sets, dynamic selection improves the mean ZsRE score from 0.268 to 0.294.
Most of this difference comes from ROME, where static selection frequently favors poorly performing layers near the input.
For AlphaEdit, static and dynamic selection achieve nearly identical mean scores across the same ten reference sets.

【可选的精确分解边界句】
Even under conservative bounds on missing outcomes, changes in layer frequencies explain most of the observed advantage of dynamic selection.

该句须配套附录的缺失端点加权证明和十组条件说明。

【机制解释，当前十组证据】
With the direction fixed along the prompt key, AlphaEdit's response scale often recovers the performance of the full input vector.
Across reference sets, the additional benefit of retaining the full vector direction varies by editor and dataset.

【扫描集受限结果，正式复算后可用】
On the exhaustive CounterFact scan, excluding the first four layers reduces the fixed-direction scale advantage from 0.192 to 0.020.
The remaining difference has a confidence interval that includes zero, suggesting that early-layer avoidance accounts for much of the gain.

【若逐层验证仅获得聚合相关】
The scores track average differences between layers more closely than differences among requests at the same layer.
This pattern helps explain why sharing a layer can work well despite substantial variation in the best layer across requests.

【若逐层验证表现混合】
The association between local responses and editing outcomes varies across models, editors, and the behavioral measures we examine.
The combined ranking provides a practical selection rule whose usefulness depends on the available candidate layers.

【Conclusion，基于当前可靠结论】
Our study separates the benefits of favoring effective layers from those of matching layers to individual editing requests.
The three tested localizers gain little on average from request matching, although the effect varies across editors.
Reusing layers across editors can be costly when their update rules favor different regions of the network.
OpRank uses these update rules to select an editing layer from unlabeled prompts before fitting the target answer.
Static selection improves editing quality on CounterFact, while its performance on ZsRE depends strongly on the reference prompts.

【Appendix，省略结果透明度】
Our comparison family includes ROS, an earlier scoring variant that normalizes response margins by variation across contexts.
On held-out CounterFact, ROS scores 0.666 and OpRank-Static scores 0.676, with no significant difference after Holm correction.
We also retain WikiDataRecent and the combined KnowEdit average in the original family of seven evaluation summaries.

以上英文可以直接对应章节替换，LaTeX 排版时恢复已有宏、公式编号及交叉引用即可。

十、录用预判与最终裁决

作为不参与评分的导师，我认为这篇论文已经具备 ACL 主会竞争力，但现阶段最强的是实证设计和诊断贡献。完整响应向量的必要性、精细排序能力和跨分布可靠性仍不足以支撑更强的方法论叙事。

本次 CPU 预核查进一步支持这一判断。扫描集上尺度优势在排除前四层后明显缩小。若两套确认集也出现相近现象，作者应把它作为主要发现。它说明一个看似复杂的编辑器信号可能主要识别不可用的深度区域，这对层定位研究本身具有解释价值。

按三位审稿人的明确偏好判断，可以预期三种情形。

情形一，仅做叙事与透明度修正。B 可能上调，A/C 的主要机制问题仍在。更合理的预期是 3.50–3.67。

情形二，完成受限对照和透明度修正，但逐层验证仍缺。B/C 的疑虑明显减少，A 仍有充分理由维持 3.5。更合理的预期是约 3.67–3.83。

情形三，两项验证完成，且结合真实结果重构贡献。即使精细尺度优势有限，只要能清楚解释深度偏好、响应关联和 ZsRE 失败，三人均达到 4.0 是可信目标。若逐层关联也极弱，则仍可能停在约 3.83。上述区间是按评审关注点作出的条件判断，不是校准后的录用概率。

需要正视三个风险。第一，模型组合是观察结果后选定的，透明披露只能改善可解释性。第二，新分析属于审稿驱动的探索性验证，不能包装成独立预注册确认。第三，若受限后 Full、Key-AE 和 Fixed 几乎一致，还坚持宣称复杂更新方向能够精确识别可编辑层，会同时损害 Soundness 与 Excitement。

最后建议把 Round 2 的成功标准设为读者能够明确回答三个问题。动态选择器究竟从哪里获得收益，编辑器差异何时造成借层风险，OpRank 的哪些信息真正改变了选择。把这三件事回答清楚，比继续增加方法、模型或对照更可能促成 3.5 到 4.0 的提升。

