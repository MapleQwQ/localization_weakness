# Round 2 Senior NLP Advisor Critique & Final Audit (phase47-round2-advisor)

- **Advisor Session**: `01a2acad-1f24-7df3-bb25-f995b241ce25`
- **Model / Effort**: `gpt-6.3-astra` · `high` (`permission_mode: read_only`)
- **Evaluated PDF**: `paper_ACL/snapshots/round2_main.pdf` (18 pages; 8-page main body)

---

## 总体建议

建议按 **Condition A 停止自动迭代，完成少量审后勘误后交给人工作者，不启动 Round 3**。核心科学结论、主要数值、公式与冻结实现均成立，没有发现足以推翻论文贡献的错误，但发现统计口径、显存口径及模型选择披露等需要修正的问题。Round 2 已具备 ACL Main 的竞争力，我的独立判断为 Weak Accept 至 Accept，尚未达到 Strong Accept。此次严格只读，未修改任何文件，未运行 Python、GPU 实验或新的盲审，4.0 分仅属于原始 Round 2 PDF。

---

## 一、科学与数值审计

### 【核心通过】
- 全层扫描为 100×(30+32+36)×2＝19,600。逐条检查 H 计算，错误 0 条，权重恢复标记异常 0 条。Fixed 的 Eff=.987、191/600 条 Gen=0 准确。未过滤的严重局部损伤为 4,241/17,217，24.6%。Phase 37 中的 4,239 对应 KL 过滤后的 17,207 条，原稿无需改动。
- 表 1、5 及图 1–2 的核心结果正确。保频置换为 .475221→.472460，净匹配 +.002761，95% CI [−.007306, +.012859]。ROME −.012789，AE +.018312，平均绝对效应 .019605。Oracle .620/.784 及两项显著胜 Fixed 的结果准确。
- 表 4、6 全部主要数值与层号一致。AE 借层损失 .154453→.046238，配对降幅 .108215，CI [.027, .212]。ROME .017→.011。Spec−Joint 为 +.030 [−.028, .061]，Spec−ShAE 为 +.008 [−.016, .048]。跨半校准差 +.026 [−.008, .055]，不能宣称显著胜过监督校准。
- 表 2、7–10 核对通过，包括表 10 全部 240 个 H 值。CF-Conf 主集 Static .676491、Fixed .640141、Dynamic .641195，十组均值 .668349、范围 [.650961, .681571]。ZsRE 主集 .318586，十组 .268170，下降 .050416，其中 Llama/ROME 贡献 .042186。附录 D 的 CF 逐组合 W/T/L 均一致。独立 r-ROME 表 8 也成立，不能直接拿 Phase 36 中混合 r-ROME 与 AE 的 `app_rrome` 宏平均作比较。
- 表 3、12、13 与机制结果通过。核对两种编辑器的选层、分指标、控制项、显著性及十组分布。ROME 同层 25/30，整体 W/T/L 为 1/6/3，差 +.000763，p=.728。AE 同层 8/30 及 5/30，两项整体均 10/0/0，差 +.253139 和 +.213398，Holm p=.0002。动态 `bare_ae` 的 .126/.605 及 .163/.293 准确。
- 式 (1)–(10)、附录 A 的缩放恒等式、置换上界、单层归一化、两条前缀、19/20 个负例、稳定排序、单有效层取 .5 及投票平局规则与冻结代码一致。图 3 的 Ferrari 案例确为 L4，前三分 1.94/1.87/1.81，静态 L1 获 13 票。图 4 的 3.84、16.64、19.25、0.19、12.75、2.68、6.82、20.49 秒均正确。
- 正文结论止于第 8 页，Limitations 延续至第 9 页。未发现未解析引用、明显越界、作者身份或本地路径泄露。冻结方法及关键数据清单哈希一致。

### 【审计边界】
指定三份依据不足以独立覆盖全部数字。Phase 36 实证部分是早期 50 条，Round 2 诊断中的 `bare_ae` 与 `multibank_keys` 为空，因此补查了 Phase 37/38/45/46 及历史记录。表 5 部分分模型组内 CI、附录 C 个别历史重采样 p 值及表 8 独立检验 p 值缺少完整对应的机器汇总，只能交叉核对留存报告，未重新抽样。未联网逐篇检验参考文献外部链接，不能宣称所有数字和外部引文均已独立复现。

---

## 二、必须修正的审后勘误（P0，均无需实验）

1. `appendix.tex:64–68`，PDF 第 12–13 页。Holm 用于 p 值，现句容易让人以为 95% 百分位 CI 也经过多重校正。建议明确写 “CIs are unadjusted. We apply Holm correction to the specified families of p-values.” 更重要的是，evaluation matching 实际 `family_size=4`，包含 CF-150、KE Avg.、CF-Conf、ZsRE-Conf，源码 `phase28_fixed/analyze_fixed_revision.py:71,782` 可证。现稿写 three 不符。七方法家族还包含未展示的 ROS，七汇总家族包含未展示的 WikiRec 及 KE Avg.。应简短说明沿用原始检验家族，保留现有 p 值。
2. `appendix.tex:336–343`，表 11。时间是 selection-only，但部分 Peak GiB 来自 E2E 字段。建议统一采用 `loc_peak_vram_gib`。按 DeepSeek/Llama/Qwen 顺序，Dynamic resident 应为 31.1/26.2、46.6/43.5、41.9/30.3，CT 为 16.2/19.8/19.4，FiDAL 为 16.3/20.7/19.6，WilKE 为 17.1/20.6/20.5。其余行可保留。正文 26–47 GiB 及流式 <19 GiB 的概括仍成立。图 4 注明离线为单次总耗时、在线为每请求中位数。
3. `evaluation.tex` 表 2 图注。十组列未标星，但匹配十组报告显示 Static 对 Fixed 两列及 Dynamic 对 Fixed 的 ZsRE 列均 `p_H=.0007`。最小修复是将星号定义限定为 “Stars denote Holm-significant gains over Fixed in main-set columns only.” 无需新增星号。
4. `appendix.tex:17`。将 “all 60 additional reference sets” 改为 “all 60 model–split–reference-set combinations (20 distinct sets)”。实际为 3 模型 × 2 数据集 × 10 组，避免虚增独立参考集数量。
5. `appendix.tex:51`，模型选择披露应升级为必改。Phase 35 §6.3 已经比较过包含留出结果的三种模型组合，Phase 36 才采用 DeepSeek 替换 GPT-J。CF-Conf 主集 Static 相对 Fixed 的三种增益为 +.0277、+.0363、+.0306，Dynamic 与 Static 比较的 Holm p 分别为 .1323、.0007、.0070。建议如实补句 “The final three-model suite was selected after examining results from a broader evaluation that included GPT-J. The scoring and voting rules had already been frozen. Reported tests are conditional on the selected suite.” 不能补写未经记录证实的事前选择标准。此项影响推断范围，但没有推翻 CF 的正向结果。
6. 轻微文字问题。§4.2 的 “This motivates studying …, and asks whether …” 改为 “This motivates shared-layer selection and raises the question of whether layers transfer across editors.” 表 5 Qwen 的 −.000 实际为 −.000316，可印为 −.0003，表 13b Qwen 的 +.000 实际为 +.000051，可保留或统一写 ≈0。§6.2 的 27.0% 对应 Dynamic，Fixed 为 26.7%，建议明确比较对象。附录 D 的 .050 和正文 +.035 等差值来自未舍入值，均无需改成展示数字直接相减的结果。

---

## 三、Round 2 盲审意见逐项裁决

- **Major 4.1【人工润色】**：成立，表 2 与 §6.2 已经正面披露反转。摘要可改为 “On ZsRE, static selection trails dynamic selection and Random across all ten additional reference sets.” 不应把主集 .319 当作新参考集上的期望。
- **Major 4.2【人工润色＋拒绝扩项】**：最有价值的科学保留意见。建议 §6.3 补 “Much of this gain coincides with avoiding very early layers on DeepSeek and Llama-3.1.” 保留 Full 与 Key-AE 几乎持平的发现。表 4 的 L4+ 是有标签 LORO，不能替代表 13b 的受限候选控制，也不能据此量化尺度收益中有多少来自避开早层。该缺口留作未来工作。
- **Major 4.3【人工润色】**：建议摘要或结论补 “Matching effects differ by editor (−.013 for ROME and +.018 for AlphaEdit).” 保留 on average 及 Oracle 差距，把结论限定于所测三种定位器。
- **Major 4.4【拒绝扩项】**：短名单监督校准确有实践价值，但超出当前预算。表 6 已提供可解释的监督参照，保留 CI 跨零的说明即可。
- **Major 4.5【人工润色＋拒绝扩项】**：利用表 9 原有端点核验，ZsRE 主集 Static 共 1,200 次编辑，768 次 H=0。其中 Gen=0 有 484 次、Loc=0 有 419 次、Eff=0 有 127 次、KR=0 有 0 次，计数有重叠。仅 Loc 失败 273 次，仅 Gen 失败 247 次。可在表 9 图注补一句，并保留去 Loc 后 .549→.586 的敏感性结果。无需更换指标或增加新聚合实验。
- **Minor 1【人工润色】**：§5.1 已有缩放歧义说明，可将 editor response 直接称作 “a local signed coefficient under the editor’s normalization”。
- **Minor 2【必改】**：按 P0 第 5 项披露选模时点及推断条件。
- **Minor 3【拒绝扩项】**：缺少可靠的从零构建全层因子计时。保留构建成本排除声明，12.80 秒仅为预加载。显存口径按 P0 第 2 项修正。
- **Minor 4【必改】**：主 ZsRE 参考集由字段检查、主体去重和确定性抽样得到，额外集显式调用 `_can_tokenize_all`。建议补 “Only the additional sets underwent an explicit cross-tokenizer subject-tokenization check.” 不要声称两者抽样流程完全相同。
- **Minor 5【人工润色】**：表 4、5、13 确实偏密，尤其第 18 页表 13 四周仍有大量留白。优先放大或拆分 13a/b，其次精简表 4 图注，保持 `acl.sty` 冻结。
- **Minor 6【未来工作】**：连续、批量、多层编辑已在 Limitations 说明，无需扩写。

---

## 四、Round 1 → Round 2 与停止决策

Round 2 的关键提升是将跨请求复用和跨编辑器复用统一到同一科学问题，突出式 (5) 的诊断价值，将 L0–L3 受限 LORO 及重选区间纳入正文，把十组结果前移到表 2，并在 §6.3 明确区分固定方向尺度、完整向量和动态裸响应。图 1 撤掉过宽的中层偏好解释，图 4 移到附录，为机制讨论腾出空间。这些变化合理解释了 Excitement 3.5→4.0 及 Overall 3.5→4.0，Soundness 保持 4.0。

代价是表 2 更宽、表 4 和 13 信息更密，部分解释需要跨页查找。Presentation 4.5→4.0 与此一致，但两次独立评分不能证明单一因果关系。与本地 FiDAL、AdaEdit 及 DECODE 参照论文相比，当前稿件最有竞争力的是受控实证设计与可复用诊断，算法新颖性和跨数据集稳定性仍是主要争议。

- **方案 A【推荐】**：冻结 Round 2 快照，完成上述微小事实修订，单独记录 post-review edits 并人工检查最终 PDF。
- **方案 B【不推荐】**：文本重写和第三次盲审无法弥补受限尺度对照、跨基准可靠性及从零构建成本的证据缺口。Phase 45–46 已有过度防御使稿件退回 Findings 评价的先例，继续自动改写的回退风险高于预期收益。若作者决定实质性改变贡献定位或重新解释选模推断，才有理由重新评审。

---

## 五、最终人工接管清单（按优先级，共 7 项）

1. 披露模型组合确定时间及推断边界。
2. 修正 Holm 家族、CI 口径及表 2 星号范围。
3. 统一表 11 显存统计和图 4 时间单位。
4. 修正 60 个组合的计数，明确 ZsRE 主集与额外集的抽样区别。
5. 摘要补编辑器异质性或 ZsRE 十组反转，§6.3 保留早层替代解释。
6. 视版面加入表 9 零分构成，改善表 13 字号及表 5 负零显示。
7. 保留原始快照和 4.0 盲审记录，另存勘误清单，人工检查正文页数、匿名性、交叉引用与最后一版图表。

**最终判断**：具备 ACL Main 正式投稿条件，核心实证贡献有说服力，最现实风险来自模型选择透明度、ZsRE 失稳和完整方向的增量价值。建议完成必改项后直接人工接管，不追逐下一次自动评分。
