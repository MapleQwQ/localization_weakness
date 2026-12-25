# Phase 49 Round 1 Step 1 — Senior PhD Advisor 深度精读报告

## 一、九篇参考论文的共同写作规律

### 1.1 实际阅读范围与值得借鉴之处

以下页码均按照各自 PDF 的文件页序。

| 论文 | 实际重点抽读页 | 最值得借鉴的写法 |
|---|---|---|
| Less Is More / CleanTest，3715778.pdf | 1–2、7、9、13–16、18–20、24 | 先建立噪声分类，再让分类决定过滤器设计，最后评价过滤器是否解决相应问题。p.9 是本稿 Empirical→Method 过渡的最佳参照。 |
| OSS Vulnerability Disclosure | 1–2、5、13、17、19、22–25、27 | 将实际行为与开发者偏好分别测量，p.19 再揭示二者错位。与本文 proxy 和真实编辑质量之间的错位高度对应。 |
| CREME | 1–3、5–10、13 | 从原始及扰动提示的行为差异过渡到层定位，再讨论层分布对效率的启示。p.8 的 finding 标题直接给出结论。 |
| Vulnerable Python Dependencies | 1–2、4、6、9、12、17、20–22、27–29、32 | 先解释研究对象，再研究漏洞和维护行为。p.12 用简短 Summary 结束一个研究问题后自然开启下一个。 |
| BOUND | 1–3、6–10、13 | 先把问题重述为 package-validity boundary，再引出定位与编辑两阶段。p.7 将高风险样本上的收益与未经筛选提示上的表现分开。 |
| RACE-bench | 1–2、4–9、11–13 | 最终任务成功率无法解释失败位置，因此引入中间推理评估。p.7 将意图理解与执行困难的反差提炼为独立发现。 |
| AdaEdit，ACL 2025 | 1–2、4–8、14、17–18、23 | p.4–5 先诊断表征问题，p.6 明确方法源自前节观察，p.7–8 围绕有效性、保持能力和解释组织评价。附录 p.14 提供检索结构。 |
| DECODE，ACL 2026 | 1–7、12–13、16、22 | p.1 用同一事实在联合输入与拆分输入下的不同表现建立矛盾，p.4–5 从神经元响应差异引出方法，p.6 以跨模态同步解释主结果。 |
| FiDAL，Xu 等 | 1–9、11–12 | p.3–4 先说明定位决策，再解释 Fisher 分数，p.8–9 区分定位方法和最终编辑器，附录 p.12 承载推导与补充定位对照。 |

六篇软件工程稿件并非都采用独立长附录。多篇在 Discussion、Threats to Validity 和 Related Work 后直接结束正文。这本身就是重要启示。附录篇幅应由复现与证据需要决定。

### 1.2 十一个写作维度

| 维度 | 参考论文中实际观察到的写法 | 本稿执行规则 |
|---|---|---|
| 1. Abstract | DECODE 用一个可观察的故障开篇，CleanTest 的分类、工具、效益构成完整因果顺序，RACE-bench 用结果揭示此前不可见的困难。 | 先问层能否复用，再交代扫描、shuffle、跨编辑器风险、OpRank、CF 收益和 ZsRE 边界。摘要避免未解释的 H、Key-AE、MeanSc、显著性星号。 |
| 2. Introduction | BOUND p.2 先定义问题的实际含义，CREME p.2 说明方法为何需要比较两类提示，DECODE p.1–2 复用同一例子。 | 保留 Ferrari，增加一个具体决策困境。对下一次请求需要重新定位吗？若改用另一编辑器，原层还能用吗？随后按这两个问题的顺序给证据。 |
| 3. Related Work | FiDAL p.2–3 从 locate-then-edit 到定位缺陷逐步收窄。OSS p.23–24 以研究对象归类，最后定位自己的空白。 | Related 保留在 Intro 后。按定位所用信息和所估计对象分类，明确 Hase、FiDAL、WilKE、LGA、Yan 的区别。避免按论文逐篇写摘要。 |
| 4. Problem Formulation | CREME p.3 的公式只服务于原始提示、扰动提示与编辑目标。FiDAL p.3 先给任务，再给定位。 | 保留 r、W、v、d、H 和 static/dynamic 两个目标。方法特有的投影、尺度与参考集到 §5 再出现。 |
| 5. Empirical Study | CREME p.7–8 的研究问题下有具名发现，RACE-bench p.7 直接说清能力差距发生在哪里，依赖论文 p.12 先收束再推进。 | Finding 1 建立机会，Finding 2 解释已有选择器为何未用好机会，Finding 3 指出复用范围。每个 finding 末句必须产生下一个问题。 |
| 6. Method | CleanTest p.9 从已知噪声类型导出过滤器，AdaEdit p.6 将前节观察对应到两个设计阶段，FiDAL p.4 在公式前解释为何该量值得看。 | 先说明希望知道一次更新会在哪些输入上被激活，再推导 g。先解释为何要改变前缀、为何对其他主体取绝对值，再给 T、B、S。 |
| 7. Evaluation | BOUND p.7 用未经筛选样本检验泛化，p.9 用同编辑目标下的不同定位器解释组件。DECODE p.6 从跨模态同步解释表格。 | §6 每段回答一个可推翻的问题。先给判断，再给必要对照，最后解释实际意义。其他数字在表内。 |
| 8. 段落衔接 | OSS p.19 把此前两组研究结果放入同一问题；CleanTest p.9 将分类直接转成设计动机。 | 用上一段尚未回答的问题开启下一段。例如，shuffle 保留了层分布，接着问这种分布是否还能跨编辑器复用。 |
| 9. 句长与密度 | CREME、BOUND、RACE-bench 较好的结果段均先给容易读懂的判断，再给例证。若干论文也存在冗长表达，无须照搬。 | 英文以约 15–25 词的解释句为主。一个句子承担一个比较。比较对象、样本或指标发生变化就换句。一个正文段落一般只展示一组核心数值对照。此为编辑建议，非模板规定。 |
| 10. 图表 | DECODE Fig.1 展示问题，AdaEdit Fig.3–4 提供解释，CREME 的层分布分析又支持其开销讨论。 | Fig.1 展示层偏好分歧，Fig.2 展示分解，Fig.3 展示如何选层。Table 2 回答使用哪种策略，Table 3 解释尺度为何有用。 |
| 11. 附录与局限 | AdaEdit p.14 将复现、数据与分析分开，FiDAL p.12 承担推导。多篇软件工程论文把威胁集中在独立章节。 | 只保留能复现算法、检查主结论、理解反例的数据。删除历史尝试、重复区间和未完成的探索实验。局限明确适用范围及尚未解决的决策问题。 |

导师判断：本稿最应学习 CleanTest 的问题到方法过渡、RACE-bench 的诊断价值、DECODE 的具体失败案例，以及 OSS 论文把两种测量结果放在一起解释的能力。不要把任何一篇的篇章长度或细节密度直接搬到 ACL 八页正文。

## 二、上一轮三位审稿人意见独立裁决

P0 表示会改变科研主张、主要结论或审稿判断。P1 表示明显影响理解与可信度。P2 表示值得做的局部完善。P3 表示可选或超出本轮范围。

| 审稿意见 | 来源 | 是否合理 | 影响程度 (P0–P3) | 是否采纳 | 具体解决方式（或拒绝理由） |
|---|---|---|---|---|---|
| 诊断贡献强于完整方向方法的增量 | A、B、C | 是 | P0 | 采纳 | 重构摘要、Intro、§6.3 和 Conclusion，将检验选层究竟需要多少编辑器信息列为科学问题。 |
| +.003 掩盖不同编辑器的相反匹配结果 | A、B、C | 是 | P0 | 采纳 | Finding 2 首段同时解释 −.013 和 +.018。Fig.2 展示区间，正文说明 AlphaEdit 的结果对选择器和样本敏感。 |
| 正文列出两编辑器所有区间、绝对效应及分组统计 | A、B、C | 部分 | P1 | 部分采纳 | 保留符号和关键强度，区间放 Fig.2；分组和两个样本批次放精简附表。 |
| 设定实用等价阈值并做等价检验 | A | 问题合理 | P2 | 拒绝本轮新增 | 没有预先注册的阈值。事后设阈值可能使结果解释更加任意。限制为具体观察到的平均差。 |
| 显式解释 FiDAL 对编辑器差异的影响 | B、C | 是 | P1 | 采纳 | 一句说明去掉 FiDAL 后差距缩小。保留剩余区间于附录。 |
| 完整 GPT-J 四模型表与逐模型删除分析 | A、C | 部分 | P1 | 部分采纳 | 保留事后确定三模型及已有历史 GPT-J 负结果。主文点明去掉 Llama 后 ZsRE 优势消失。拒绝新建多张敏感性表。 |
| 说明模型与关系推断仅针对观察到的样本 | A、B、C | 是 | P0 | 采纳 | 用 configured editors、observed relations 和 conditional on this suite 等准确术语。 |
| 跨关系重新抽样或新增关系 | A | 有科研价值 | P3 | 拒绝 | 当前 LORO 已能支持观察到的十种关系上的结果。明确推断边界即可。 |
| 把 re-selection CI 置于固定 OOF 的 p 值之前 | A | 是 | P0 | 采纳 | 正文只保留重新选层的不确定性。删去过强的固定 OOF 显著性强调。 |
| 补充双向重抽样细节 | A | 是 | P1 | 采纳 | Appendix B 用四句给出抽样单位、重数、共享索引、资格掩码和宏平均。无需增加伪代码算法框。 |
| 单独做原始集加十组的十一组敏感性 | A | 收益很小 | P3 | 拒绝 | 主集与追加集设计角色不同。混合会削弱 ZsRE 原始集异常的可见性。 |
| 增加独立 100-prompt bank 并重算全部 Spillover | A、B | 可供后续研究 | P3 | 拒绝 | 现有 252 个组合是固定票的再聚合。准确说明该事实，取消超出证据的推广。 |
| 主表必须展示共享 AlphaEdit 和共享 ROME | C，B 同样关注 | 是 | P0 | 采纳 | Table 2 同时增加两行，使用主集和十组已经完成的结果。主集 ZsRE 最优也必须改为共享 AlphaEdit。 |
| 评价 5、10、20 个标签选择部署策略 | B、C | 研究问题合理 | P2 | 拒绝 | 这会形成新的校准策略研究。删除正文中未经检验的小样本校准承诺，保留为未来工作。 |
| 用扫描最佳层直接作为 held-out baseline | A、C | 有潜在价值 | P2 | 本轮不采纳 | 这是需要大量试编辑的监督方案。仅保留已有 cross-half 比较及其成本，不声称优于所有监督校准方案。 |
| 补齐 LOMO-Depth 的 579 个缺失端点 | A、B | 对保留该实验而言合理 | P1 | 删除实验 | 删除 Table 16c 和正文对应句。完整的 MeanSc、Key-AE、Key-R 对照已足以回答本稿的问题。不得继续声称不需要目标模型因子。 |
| 增加预定义深度带、新的深度基线 | B | 部分 | P3 | 拒绝 | 现有完整的尺度对照、候选层限制、深度残差已确定重要边界。更多启发式搜索会转移论文问题。 |
| 对实际编辑器干预，改变 λ 或统一值向量优化 | B | 科研上合理 | P2 | 拒绝本轮 | 这是识别编辑失败物理原因的研究。将本文机制主张限定于选层分数所利用的信息。 |
| 增加投影能量、v 范数及实际扰动分布 | B | 部分 | P2 | 拒绝新增 | 无需为证明局部响应恒等式引入另一套结果。明确 g 不能单独预测最终输出。 |
| 解释 ROME 协方差与 AlphaEdit 投影形式 | B | 是 | P1 | 采纳 | Appendix A 给出简短公式及投影空间内的正则化解。 |
| unit bare key 术语不准确 | B、C | 是 | P1 | 已基本修复 | 全文统一 unit-response bare key。公式 k/‖k‖² 的自响应为 1，其欧氏范数通常不为 1。 |
| 报告非正 c0 在每个模型深度上的分布 | B | 非必要 | P3 | 拒绝 | 保留控制组的有效性条件和共同候选集合。无需另建分布图。 |
| 说明稳定排序和打破并列的规则 | B、C | 是 | P2 | 采纳 | 正文保留投票规则，附录保留稳定排序、最终并列处理及扫描结果。删除正文并列率。 |
| 新增十组 static tie sensitivity | B | 收益低 | P3 | 拒绝 | 对冻结方法没有新增必要性。已有主要失败案例的主集胜者没有票数并列。 |
| 解释 H 的零分敏感性、KR 和不同基准 locality | A、B、C | 是 | P0 | 采纳 | §4 解释为何使用逐编辑 harmonic mean。§6 在解释 CF 和 ZsRE 时交代 locality 的实际含义。 |
| 主文同时展示全部六项目标及区间 | A | 部分 | P2 | 拒绝表格扩张 | 主文保留改变结论的指标结果，六目标缩成一个附录小表。 |
| CF 失败计数与宏平均分开 | A | 是 | P1 | 采纳 | 正文只用 84 与 46 的配对变化。附录给完整 2×2 计数，并分别注明 pooled 和 macro。 |
| 新增所有改写提示数、邻域数、失败交集分析 | B | 部分 | P3 | 不新增 | 说明现有筛选和测量协议。保留已有的关键失败原因即可。 |
| ZsRE 改用正确性条件或语义 locality | B、C | 问题合理 | P2 | 拒绝本轮新增 | 原协议测量输出前缀保持。利用现有 AM4 和 H3 说明评价依赖性，避免延伸成语义知识保存主张。 |
| WilKE 试编辑与最终编辑器不匹配 | A、B、C | 是 | P1 | 采纳范围解释 | 在 §4 明示 WilKE 使用 ROME trial updates 并限制前半层。拒绝实现 AlphaEdit-WilKE 新算法。 |
| FiDAL down@1、LGA 过滤器可能改变排序 | B、C | 是 | P1 | 采纳 | 保留 all@1 与去掉过滤器的结果于附录，正文说明比较以指定协议为条件。 |
| 补充各 localizer 搜索域匹配的随机基线 | A | 有限 | P3 | 拒绝 | 现研究问题估计完整策略相对全层随机的偏好，包含候选范围效应。明确定义即可。 |
| Random 应使用多次抽样 | A | 部分 | P2 | 不新增 | 标清扫描使用期望、评价使用固定抽样。ZsRE 仅报告观察到的排序，不把微小差异推广为普遍优势。 |
| ROS 缺少定义且结果接近 Static | A、B、C | 是 | P1 | 采纳 | 移往附录但保留 .666/.225、公式及 CF 校正后 p=.119。明确仅原参考集有结果。 |
| 补跑 ROS 十组 | C | 收益低 | P3 | 拒绝 | 该历史动态变体未参与十组实验。论文只比较获得完整结果的策略，不声称超过所有动态变体。 |
| Full 与 Simplified 的选择层不同且总体接近 | B、C | 是 | P1 | 采纳 | 保留已有同层次数和双向区间，禁止写成数学等价。无需追加 regret 分布。 |
| 效率未计入因子构建及摊销 | A、B、C | 是 | P1 | 部分采纳 | 正文明确构建未计入，区分 resident、preload、streaming。不虚构端到端优势和 break-even 点。 |
| 加入响应尺度与实际效能新图 | B | 可选 | P3 | 拒绝新增图 | 在现有 Fig.1 和精简 Table 3 之间建立 40/40 对照，信息更直接且节约正文空间。 |
| Fig.1 高亮不明显、深度分段竞争 | C | 是 | P1 | 采纳 | 移除 Early/Middle/Late 次要分段，加强 L0–3 边界，三面板标对应秩相关。 |
| Fig.2 改为点区间图 | C | 是 | P1 | 采纳 | 左示意保留，右面板改双列或错位点区间，明确每个编辑器的平均单位。 |
| Fig.3 过密 | C | 是 | P2 | 微调 | 保留实例和两条路径，删底部重复图例，增加 Top 3 标签。 |
| Table 1 组头应区分需要的信息 | C | 是 | P2 | 采纳 | 采用 Reference、Per-request、Labeled static、Oracle 分组。 |
| Table 2 星号和区间重复、分母不清 | A、C | 是 | P1 | 采纳 | 移除星号，测试家族进附录。主表左右各列写 Main reference 和 10 additional references，表注明资格人数。 |
| Table 3 混合总体、过多缩写 | A、B、C | 是 | P0 | 采纳 | 正文改成只有单层 AlphaEdit 的四行方向与尺度对照。六组合 Full 与 Simplified 用正文一句解释。 |
| 第 468 行小表过小且票数含混 | C | 是 | P1 | 采纳 | 正文改成两至三句强对比，完整票数与分项进入正式编号附表。 |
| Intro 结尾列举三项贡献 | C | 合理 | P2 | 部分采纳 | 采用三个连贯句子，避免再添加一套与 Findings 重复的贡献清单。 |
| Abstract 术语过密、扩写 Hase 对比、强化结尾 | C | 是 | P1 | 采纳 | 见第四部分对应替换。 |
| CI −.007/−.008 与 .043/.044、.067/.068 不一致 | A、B、C | 历史意见准确 | P1 | 当前已修复 | 当前 PDF 第 240 行已经是 −.008。当前表中的重复主差值区间也已统一为 .043 和 .067。冻结已有准确版本。 |
| .006 严格不等号、design objectives、AM4/NZ/H3 定义 | A、C | 历史意见合理 | P2 | 当前已修复 | 当前第 247–252、292 行已有定义与准确措辞。无需重复返工。 |
| .160 与 .086 混淆、ROME 对比对象不一致 | B、C | 历史意见合理 | P0 | 当前已修复 | 当前第 450–451、464–466 行已区分。重写后继续保护分母和比较对象。 |

### 裁决总结

**通过写作解决**：贡献定位、编辑器异质性、分母、统计条件、局部响应的解释、开放的部署问题、基线配置、Hase 对比和跨目标边界。

**通过删减解决**：LOMO-Depth、重复的方向与尺度表、过长的审计叙述、重复的显著性说明、正文中的并列率、具体缓存缺口与工程记录。

**本轮明确拒绝**：新编辑器干预、额外模型、监督校准策略、独立大参考集实验、补齐已决定删除的探索变体、全面新随机基线和大规模语义保持实验。它们可以支持后续独立研究，但没有必要成为当前论文的录用前置条件。

## 三、全文科研故事与定位升级诊断

### 3.1 为什么证据更多，Excitement 仍然是 3.5

三份报告反映出高度一致的判断。A 的 Soundness 是 3.5，B、C 是 4.0。三人的 Excitement 全是 3.5，Presentation 为 3.5、4.0、3.5，平均 3.67。当前制约因素主要是论文没有把已经获得的结果组织成同一个科学答案。

第一，读者在 §4 看到值得传播的研究问题，进入 §5 后会自然预期完整编辑方向具有独特价值。到 §6.3 又发现简化方法取得相近结果。若没有提前说明研究还要回答何种信息足以选层，读者容易将这一发现理解为作者对自己方法的削弱。

第二，Finding 2 的平均匹配收益 +.003 是一个好标题，却不足以概括现象。ROME 为负，AlphaEdit 为正，后者在第二批请求上明显减弱。这种异质性恰好与论文标题的 editor dependence 一致。现稿把它夹在一串敏感性统计里，损失了科研价值。

第三，最重要的跨编辑器行为规律在第 20 页。读者在第 4 页看到 L0–3 的风险，直到附录才有机会发现，单纯改变选层时的响应尺度就会让 DeepSeek 和 Llama 在所有追加参考集上改变是否进入该区域的决定。

第四，Table 2 的视觉结论与完整实验结论不一致。加入两种共享策略之后，ZsRE 主集和追加集最高分分别是 .357 和 .337，均来自共享 AlphaEdit 选层。原主表的 .319 只能称为优于预设层，不能继续称为所有策略之首。

第五，§6.2–6.3 在大约两栏的空间里切换了多个统计总体。六组合宏平均、单编辑器三模型平均、单模型案例、原参考集、十组参考集和不同候选域轮流出现。每个数字单独看都可以成立，连起来却要求读者自行重建实验设计。

### 3.2 建议冻结的全文统一主线

**核心命题**：在所研究的单层知识编辑中，选择哪些层值得复用，往往比为每个请求重新寻找一层更重要。合适的复用范围受到编辑器、模型和评价分布共同制约。

可直接用于内部统一写作的英文主线如下。

> A layer that works well across requests may fail when the editing procedure changes. We study how to identify reusable layers, what information an editor contributes to that decision, and when a stable choice still leads to poor edits.

全文按以下六个问题推进。

| 读者的问题 | 科学证据 | 下一步推理 |
|---|---|---|
| 每个请求都重新定位是否值得？ | Finding 1，固定层 .580，静态 oracle .620，动态 oracle .784。 | 动态选择有潜力，为何已有选择器没有充分利用？ |
| 动态选择器的收益来自哪里？ | Finding 2，观察值 .475，打乱后 .472，编辑器匹配效应方向相反。 | 可以尝试估计可复用的层偏好，但需要研究复用边界。 |
| 同一层能否换编辑器继续用？ | Finding 3，ROME→AE 损失 .154，移除 L0–3 后为 .046。 | 希望提前识别与编辑程序相适应的层。 |
| 能否不拟合答案就获得这种信号？ | §5，局部响应、跨语境探测、其他主体探测、离线聚合。 | 直接比较固定、动态、各自选层和共享层。 |
| 真正起作用的是完整方向还是响应尺度？ | §6.3，固定方向、改变尺度、40/40 行为对照、统一候选域与简化方法。 | 解释为什么某些模型的早层风险能被识别，以及为什么完整方向未显示明确额外收益。 |
| 稳定的层偏好是否等于良好的最终编辑？ | ZsRE，L1 的代理分数更高，实际 H 明显更低。 | 使用场景必须由最终任务目标验证，投票一致性不足以判断可靠性。 |

### 3.3 必须提升到正文的 40/40 发现

通过 Round 2 summary 中 heldout → ten_sets → C0_full → per_model 的实际 layers 数组，逐个核对如下。

| 数据集 | 模型 | Bare key + ROME scale | Bare key + AE scale | 对照解释 |
|---|---|---|---|---|
| CF-Conf | DeepSeek | L2×8，L1×2 | L7×9，L5×1 | 10 次均改变是否进入前四层。 |
| CF-Conf | Llama-3.1 | L0×6，L1×4 | L22×6，L6×4 | 10 次均避开容易失败的层。 |
| ZsRE-Conf | DeepSeek | L2×10 | L25×4，L24/L22/L7 各×2 | 同样完全分离。 |
| ZsRE-Conf | Llama-3.1 | L1×6，L0×4 | L20/L22/L23 各×3，L21×1 | 同样完全分离。 |
| CF-Conf | Qwen3 | L5×5，L6×5 | L6×5，L5×4，L7×1 | 两种尺度都落在 L5–7。 |
| ZsRE-Conf | Qwen3 | L6×8，L5/L7 各×1 | L6×5，L7×4，L5×1 | 两种尺度都落在 L5–7。 |

这里的 40 是 2 个模型 × 2 个数据集 × 10 组追加参考集。Qwen3 的分母为 20。ROME scale 实际在前两个模型上均落入 L0–2，因此写成 L0–3 完全成立，并与 Finding 3 的分析边界一致。

**必须精确控制三层推断。**

第一，最终编辑器始终是 single-layer AlphaEdit。两组分数使用相同的 bare-key direction、probes、ranking 和 voting，改变的是响应尺度。

第二，改变尺度显著改变了选层行为。这是对选层机制的直接控制证据。

第三，这项结果不能确定 AlphaEdit 早层编辑失败的物理原因。值向量拟合、投影、优化位置及正则化仍共同决定真实行为。

最重要的正文句子如下。

> The scale control recovers the model-dependent pattern in Finding 3. Across both held-out datasets, the ROME scale selects one of the first four layers in all 40 model–reference-set combinations on DeepSeek and Llama-3.1. The AlphaEdit scale avoids those layers in all 40. On Qwen3, both scales select layers 5–7 throughout.

随后必须给出限制这一解释的证据。CF 上排除早层后差距从 .253 缩至 .041，ZsRE 仍有 .176。早层回避解释了 CF 上的大部分尺度收益，但不足以解释所有数据集。

### 3.4 如何保护 Method 创新性

建议将 OpRank 定义为一套可分析的、无需目标答案的层排序方法。它有三个独立价值。

1. 对 rank-one update 做局部响应分解，从编辑器可观测的信息构造评分。
2. 使用相同分数实现动态选择和离线复用，使两种选择粒度能够直接比较。
3. 将方向和尺度分开操纵，使论文能够回答选层真正需要哪些信息。

Full 保持为冻结的主方法，Simplified 保持为解释性对照。不得事后用 .675 的 Simplified 替换 .668 的 Full，也不应声称两个方法统计等价。当前证据允许说完整投影方向没有显示清晰的额外收益，且粗粒度响应尺度能够恢复大量层选择信息。

这套定位能够增加科研价值的可见性，但无法保证 ACL 主会评分达到某个指定分数。

## 四、逐章、逐段、逐句修改指导

定位规则：P 表示当前 PDF 文件页码，L 表示 PDF 行号。源码行号独立给出。浮动图表本身没有 ACL 行号时，以图表编号、邻近正文行号和源码范围共同定位。以下替换段落保留当前 main.tex 中已有宏和引用键。

### 4.1 Title & Abstract

#### 4.1.1 Title — P2，保留

**位置**：P1 页首，无行号；main.tex:38。

**原文**：Where to Edit Depends on How You Edit: Diagnosing Layer Reuse in Rank-One Knowledge Editing

**问题与影响**：标题本身成熟。若为了强调方法而改成 OpRank 开头，会削弱最有传播性的科学问题。当前标题前半句有吸引力，后半句已限定 rank-one editing。

**科研逻辑**：继续以层复用诊断为题。正文通过 Qwen3 和 ZsRE 说明特定条件下仍可共享层。

**直接保留**：

```latex
\title{Where to Edit Depends on How You Edit:\\Diagnosing Layer Reuse in Rank-One Knowledge Editing}
```

#### 4.1.2 Abstract 逐句审查 — P0

**位置**：P1 L002–024；abstract.tex:1–8。

| 原句 | 问题、影响与处理 |
|---|---|
| Can knowledge editors reuse the same layer across requests and editing procedures? | 问题准确。保留句式，明确两个复用维度。 |
| We study 100 CounterFact requests through 19,600 layer-wise edits on three 7–8B language models. | 信息必要。现句未告诉读者这 19,600 条是重复扫描。改成 every layer 和两个实际编辑程序。 |
| A frequency-preserving shuffle shows that three dynamic localizers gain little on average from matching layers to individual requests. | 准确但缺少最有辨识度的证据。用 .475→.472，并用一句交代不同编辑器的方向。 |
| Yet early layers selected for ROME can perform poorly under single-layer AlphaEdit. | 应将这一句和前句作为两种复用问题的答案。去掉含混的 Yet。 |
| Motivated by these findings, we introduce OpRank, which scores layers before fitting the target answer. | 只说明时间点，没有解释何种响应。增加对同主体和其他主体的直觉。 |
| Its static variant, OpRank-Static, selects one reusable layer from 20 unlabeled reference prompts and raises the six-pair held-out CounterFact composite score H from 0.640 to 0.676, largely by avoiding zero-score edits. | 单句承载方法、成本、统计总体、指标、效果和解释。拆句，删除首次出现的 H 符号。 |
| Normalized bare-key and coarse layer-scale variants perform comparably across ten additional reference sets. | 非本领域读者尚不知道 bare key 和 coarse scale。改成直接比较响应尺度与方向。 |
| On ZsRE, however, repeated voting can consistently favor a poor layer, showing that unlabeled vote stability does not guarantee editing quality on a new distribution. | 重要结尾。压缩成一个清晰的失败现象和一项推论。 |

**建议整体替换 abstract.tex**：

```latex
Can a knowledge editor reuse one layer across requests, and can another editor reuse that layer?
We apply \textsc{ROME} and single-layer \aedit at every layer of three 7--8B language models, yielding 19,600 edits on 100 \textsc{CounterFact} requests.
Shuffling the layers chosen by three dynamic localizers across requests changes their average editing score from 0.475 to 0.472, with opposite effects for the two editors.
Across editors, reuse can be costly: early layers favored by \textsc{ROME} often yield poor \aedit updates.
We introduce \textbf{\oprank}, which estimates how strongly a proposed update responds to the edited subject across contexts and to other subjects before fitting the target answer.
Its offline variant, \textbf{\opstatic}, selects a shared layer from 20 unlabeled prompts.
On held-out \textsc{CounterFact}, it raises the average score across six model--editor pairs from 0.640 to 0.676, mainly by avoiding edits that fail on at least one evaluation criterion.
Controlled comparisons show that layer-dependent response scales capture much of the benefit of editor-specific scoring.
On \textsc{ZsRE}, repeated votes can consistently select a poor layer, revealing a gap between agreement on a layer and the quality of the resulting edits.
```

若编译后摘要占用过多行，可将第五句压缩为以下版本，不删除尺度和 ZsRE 两项发现。

```latex
We introduce \textbf{\oprank}, which probes how an update responds across contexts and subjects before fitting the target answer.
```

### 4.2 Introduction

#### 4.2.1 第一段，保留 Ferrari 并建立具体决策 — P1

**位置**：P1 L026–034；intro.tex:1–4。

**原文**：Suppose we edit a model to name “Honda” as the manufacturer of Ferrari 333 SP. The model should then answer “Honda” when asked who made this car, while preserving its answers about other cars. For a single-layer editor, choosing which layer to modify is central to meeting both goals.

**问题**：最后一句是一般性重要性陈述。读者还没有遇到全文真正要解决的选择困境。

**影响**：失去用同一个实例自然连接两个研究问题的机会。

**科研逻辑**：从一次编辑进入重复使用同一个模型的场景。

**替换第一段**：

```latex
Knowledge editing updates specific facts in a language model without retraining the entire model \citep{meng2022locating,yao2023editing}.
Suppose we ask a model to name \emph{``Honda''} as the manufacturer of the Ferrari 333 SP.
The edited model should give this answer across paraphrases while preserving its answers about other cars.
For an editor that updates a single layer, each new request raises a practical question: should we locate a layer again or reuse one that worked before?
```

#### 4.2.2 第二段，区分 recall 与 edit response — P1

**位置**：P1 L035–043；intro.tex:6–8。

**原文**：A layer may help retrieve a fact, however, while responding poorly to a particular weight update. We therefore ask two questions: can one editing layer be reused across requests, and does a layer chosen for one editor transfer to another?

**问题**：不同请求为何可能共用一层尚未解释，跨编辑器问题出现得略突然。

**影响**：两问像并排的实验设计，缺少共同动机。

**科研逻辑**：一个动态选择器可能反复偏好几个普遍有效的层，而不同编辑器可能对这些层作出不同更新。

**替换第二段**：

```latex
Existing localizers use factual recall, parameter sensitivity, or trial updates to select editing layers \citep{meng2022locating,hu2024wilke,xu2026fidal,datta2026golden}.
A localizer may perform well simply because it often selects layers that work for many requests.
Whether those layers remain useful also depends on how the editor changes the model's weights.
We therefore study two forms of layer reuse: \emph{across requests for a fixed editor} and \emph{across editors for the same model}.
```

#### 4.2.3 第三、四段，按全文研究问题重排 — P0

**位置**：P1 L044–068；intro.tex:10–12、21–24。Figure 1 环境保留。

**原文**：To test both forms of reuse, we apply covariance-adjusted ROME and single-layer AlphaEdit at every layer of three 7–8B models (19,600 edits). ... In a separate comparison, preset layers outperform all four existing localization methods on average.

**问题**：先回答跨编辑器问题，再回到 fixed editor 的 shuffle，再补一个 preset 比较。顺序与 §4 相反。In a separate comparison 有实验记录口吻。

**影响**：读者难以建立为什么要从已有 localizers 过渡到一个离线方法的因果链。

**科研逻辑**：完整扫描→区分匹配与层偏好→跨编辑器边界→提出无需试编辑的共享层问题。

**替换两段**：

```latex
To study both questions, we perform 19,600 edits by applying covariance-adjusted \textsc{ROME} \citep{meng2022locating} and single-layer \aedit \citep{fang2025alphaedit} at every layer of three 7--8B models.
This scan lets us evaluate what would have happened had a localizer assigned the same layers to different requests.
Our frequency-preserving shuffle changes the average score of three dynamic localizers from 0.475 to 0.472.
The effect varies by editor, but the small pooled difference suggests that a useful layer preference can often be shared across requests.

Changing the editor exposes a different risk.
On DeepSeek and Llama-3.1, early layers favored by \textsc{ROME} often yield poor \aedit edits (Figure~\ref{fig:empirical_curves}).
On Llama-3.1, using layers chosen from \textsc{ROME} outcomes lowers \aedit's score on held-out relations from 0.558 to 0.219.
On Qwen3, the two editors rank layers similarly.
Can we identify a reusable layer for a given editor before trying the edit?
```

#### 4.2.4 第五段，将方法设计与研究问题连接 — P1

**位置**：P1 L069–081；intro.tex:26–30。

**原文**：A rank-one update pairs an output vector that sets the direction of the MLP change with an input vector that controls how strongly each input activates that change.

**问题**：该句技术上准确，也是成熟内容。可以令其更快服务于后面的方向与尺度问题。

**影响**：如果只介绍完整方向，读者需要到第 8 页才知道尺度也是研究对象。

**科研逻辑**：把已知输入因子转化为无需目标答案的探测器，并预告可拆解性。

**替换第五段**：

```latex
We propose \textbf{\oprank}, a layer-ranking method derived from the editor's rank-one update.
For the editors we study, the input factor of this update is available before the target answer is fitted.
We use it to probe whether the update remains active when the subject appears in a different context and how strongly it affects other subjects.
\textbf{\opstatic} aggregates these scores across 20 unlabeled reference prompts and selects one layer for subsequent edits.
The same scoring rule also lets us examine how much layer selection depends on the direction and scale of the input factor.
```

#### 4.2.5 末段，明确科研产出 — P0

**位置**：P1 L082 至 P2 L095；intro.tex:32–35。

**原文**：On ZsRE, however, changing the reference prompts reverses the ordering of static and dynamic selection, and controls show that normalized bare keys with coarse layer scales perform comparably to full projected vectors across additional reference sets.

**问题**：一个句子把数据集反例与机制发现用 and 串联，容易被误读为简化方法的结论只涉及 ZsRE。

**影响**：引言最后一段包含整篇文章最有价值的新发现，却没有让读者记住其意义。

**科研逻辑**：先给成功，再说明所需信息，最后解释为什么低成本选择仍存在边界。

**替换末段**：

```latex
On held-out \textsc{CounterFact}, \opstatic improves over preset layers and per-request \oprank on the original reference set and all ten additional sets.
Our controls reveal a simple pattern: the editor's response scale helps avoid layers where \aedit performs poorly, while a bare-key direction often suffices once that scale is retained.
On \textsc{ZsRE}, however, repeated votes can favor a layer that produces poor edits.
Together, these results distinguish three questions for localization: which layers a selector favors, whether those choices transfer across editors, and how well its preferences predict editing quality.
```

### 4.3 Related Work

#### 4.3.1 Knowledge Editing — P2，小幅收窄

**位置**：P2 L097–113；related.tex:1–4。

**原文**：Existing methods store edits in external memory, adapters, or prompts ... or modify weights directly via hypernetworks, neuron patching, or localized updates.

**问题**：分类本身合理，首句引用较密。第二句容易使读者把多层方法也理解为本文的 rank-one 设置。

**影响**：对本文实验边界产生无谓疑问。

**科研逻辑**：保留方法谱系，明确本研究对比的是两种配置好的单层过程。

**替换**：

```latex
\paragraph{Knowledge editing.}
Knowledge editors can store updates in external memory, adapters, or prompts \citep{mitchell2022memory,hartvigsen2023aging,zheng2023can,wang2024wise}, or modify model weights directly \citep{de2021editing,mitchell2022fast,huang2023transformer,yao2025cake}.
A line of work treats MLP projections as key--value memories \citep{geva2021transformer,geva2022transformer} and edits them through localized weight updates \citep{meng2022locating,meng2023mass,li2024pmet,gupta2024rebuilding,gupta2024unified,fang2025alphaedit}.
We compare two single-layer editing procedures, \textsc{ROME} and a single-request configuration of \aedit, to study how the update rule relates to layer choice.
```

#### 4.3.2 Localization — P0，明确新的估计对象

**位置**：P2 L114–133；related.tex:6–10。

**原文**：Hase et al. (2023) question whether causal tracing predicts editing success once a layer is chosen; we decompose dynamic selection gains directly into layer preference and request matching across full layer scans.

**问题**：once a layer is chosen 是一个不够精确的区分。读者更关心两项工作测量的统计量究竟有何不同。

**影响**：这可能令全文最可复用的 shuffle 贡献被误认为 Hase 工作的简单复现。

**科研逻辑**：前人的问题是 localization signal 与编辑成功的关系。本文固定一个实际 selector 的边缘选层频率，直接测量改变请求与层配对的后果。

**替换**：

```latex
\paragraph{Localization for knowledge editing.}
Causal tracing and related approaches identify components involved in factual recall \citep{meng2022locating,dai2022knowledge,mishra2024salem,liu2026cake}.
Other methods use Fisher information (\textsc{FiDAL}, \citealp{xu2026fidal}), gradients from labeled edits (\textsc{LGA}, \citealp{datta2026golden}), or trial updates (\textsc{WilKE}, \citealp{hu2024wilke}).
\citet{hase2023does} investigate how well causal localization predicts editing success after accounting for layer identity.
We ask how much a selector gains from assigning its chosen layers to particular requests.
Our shuffle holds the frequency of each selected layer fixed and measures the effect of changing the assignment.
We also test whether layers selected for one editor remain effective under another.
\citet{yan2025keys} study key similarity at a fixed layer and train a key adapter.
We instead compare responses across layers using the editor's existing input factor.
```

保留 Related Work 当前章节位置。无需添加独立 Prior limitations 段或文献比较表。关于 Hase 的表述建议 Step 2 对照原论文或已有准确引文复核；本轮提供的九篇指定论文中没有 Hase 原文。

### 4.4 Problem Formulation

#### 4.4.1 §3.1 任务与秩一更新 — P2，成熟内容

**位置**：P2 L136–150、P3 L151–152；formulation.tex:3–14。

**原文**：The output changes along the output vector v. The inner product of the input vector d and the subject key entering W gives the signed coefficient of this change.

**问题**：最后两句与 §5.1 基本重复。signed coefficient 的物理意义放在公式 (6) 附近更好。

**影响**：读者在尚未看到 probe 的时候先接受一次后文还要重复的数学解释。

**科研逻辑**：§3 只定义更新，§5 展开其局部响应。

**替换公式 (1) 后两句**：

```latex
Here, $\mathbf{v}_\ell \in \mathbb{R}^{d_{\mathrm{out}}}$ specifies the output direction, and $\mathbf{d}_\ell \in \mathbb{R}^{d_{\mathrm{ff}}}$ determines how strongly an input activates the update.
```

保留请求定义、单次编辑、同一 base parameters、层从 0 开始以及公式 (1)。

#### 4.4.2 §3.2 选择目标 — P1

**位置**：P3 L153–165；formulation.tex:16–25。

**原文**：In Section 4, the Static and Dynamic Oracles provide in-sample upper bounds computed from observed editing outcomes. Our goal is to select a shared layer without target answers or trial edits.

**问题**：直接宣布目标为共享层，让 §4 看起来像为既定静态方案寻找理由。

**影响**：削弱实证研究优先的可信度。

**科研逻辑**：先区分目标、oracle 和实际策略。由扫描回答动态选择究竟获得多少收益，然后再导出离线方案。

**替换末段**：

```latex
The Static and Dynamic Oracles estimate these two optima on the observed requests using editing outcomes.
Their difference measures the potential gain from choosing a layer for each request.
We next examine how much of this potential existing localizers realize and whether their preferred layers transfer across editors.
```

保留公式 (2) 与 (3)。不增加额外符号或优化目标。

### 4.5 Empirical Study

#### 4.5.1 §4.1 Experimental Setup — P1

**位置**：P3 L169–206；empirical.tex:3–22。

**原文**：We restore the original weights after each edit, yielding 19,600 edits. ... With M={Eff, Gen, Loc, KR}, we compute their harmonic mean for each edit before averaging.

**问题**：实验设置完整，但没有突出完整矩阵为何不可替代。评价指标讲了计算方式，缺少选择该指标的理由。ZsRE 的特殊 locality 过早打断 CF 扫描设置。

**影响**：读者可能把 19,600 理解为独立样本，也可能把 H 误解为四项平均指标的 harmonic mean。

**科研逻辑**：强调观察了同一请求在各层上的全部结果。指标用于对至少一个维度完全失败的编辑给予零分。

**替换 models 段落末尾**：

```latex
We restore the original weights after every edit.
The resulting 19,600 outcomes cover every request--layer combination for both editors, allowing us to evaluate alternative layer assignments on exactly the same requests.
```

**替换指标解释，保留公式 (4)**：

```latex
\paragraph{Evaluation metrics.}
We measure whether an edit installs the requested answer (\texttt{Eff}), generalizes to paraphrases (\texttt{Gen}), preserves correct answers to unrelated prompts (\texttt{Loc}), and retains performance on initially correct \textsc{MMLU-500} questions (\texttt{KR}) \citep{hendrycks2021measuring}.
We want an edit to satisfy all four criteria.
For each edit, we compute their harmonic mean, assigning zero if any component is zero, and then average over edits.
Let $\mathcal{M}=\{\texttt{Eff},\texttt{Gen},\texttt{Loc},\texttt{KR}\}$.
```

ZsRE 的特殊定义移入 §6.1。

**替换选择器段落**：

```latex
\paragraph{Layer selectors.}
\fixed uses layer~5 for \textsc{ROME} and layer~6 for \aedit across models.
\textsc{Random} gives the uniform expectation over all layers in this scan.
Causal Tracing (\textsc{CT}, \citealp{meng2022locating}), \textsc{WilKE} \citep{hu2024wilke}, and \textsc{FiDAL} \citep{xu2026fidal} select a layer for each request.
\textsc{LGA} \citep{datta2026golden} uses 20 labeled edits to select a shared layer.
\textsc{WilKE} searches the first half of the model using \textsc{ROME} trial updates for both editors.
We apply \textsc{FiDAL} to the edited projection (\texttt{down@1}).
Appendix~\ref{app:exp} details the baseline configurations and their sensitivity.
```

#### 4.5.2 Finding 1 — P1

**位置**：P3 L208–221；empirical.tex:57–61。

**原文**：In Table 1, preset layers achieve the highest average score (0.580) and beat all four localization baselines in four of the six model–editor pairs; only CT and LGA significantly exceed Fixed, both on Llama-3.1/ROME.

**问题**：开头报表、显著性、配对例外连续出现。随后插入两个 efficacy oracle 等于 1.000，削弱了更有价值的 oracle 差距。

**影响**：读者容易记住基线输赢，忽略动态选择存在尚未实现的潜力。

**科研逻辑**：Fixed 很强，简单 efficacy 还不够，Dynamic Oracle 更高，因此要测量当前方法到底有没有学会匹配。

**完整替换**：

```latex
\paragraph{Finding 1: Preset layers remain competitive.}
The preset layers achieve the highest average score among the tested selectors and lead in four of the six model--editor pairs (Table~\ref{tab:emp_main}).
Their strong performance on the original prompt leaves an important gap: although efficacy reaches 0.987, 191 of the 600 preset edits fail on every paraphrase.

Choosing a layer separately for each request could help.
The Dynamic Oracle scores 0.784, compared with 0.620 for the best shared layer.
How much of this opportunity do existing dynamic localizers capture?
```

两个 efficacy oracle 的结果以及只有两项校正后比较为正的结论保留在 Appendix C 一句即可。

#### 4.5.3 Finding 2，定义与公式 — P0，保护核心数学贡献

**位置**：P3 L222–237；empirical.tex:63–74。

**原文**：A dynamic selector can perform well either by favoring layers that work across requests or by assigning different layers to different requests.

**问题**：assigning different layers 未说明分配必须与具体请求相匹配。仅仅不同不保证有效。

**影响**：可能模糊随机多样性与真正 request matching 的区别。

**科研逻辑**：保持所选层的使用频率，改变由哪个请求获得该层。保留公式 (5) 的精确期望。

**替换公式前引导**：

```latex
\paragraph{Finding 2: Request matching has a small average effect that varies by editor.}
A dynamic localizer can benefit from favoring generally useful layers or from assigning those layers to the requests that benefit most.
To distinguish these effects, we shuffle the selected layers across the 100 requests within each model, editor, and localizer (Figure~\ref{fig:swap_decomp}a).
This preserves the frequency $p_\ell$ of each layer while breaking the original request--layer assignment.
Let $\bar{H}_\ell$ denote the mean score at layer $\ell$.
Under a uniform permutation $\pi$, the expected score is
```

保留公式 (5)。当前公式使用的 n 与选层序列应明示，可在公式前补一句短定义。

```latex
Write $\hat{\ell}_j$ for the layer selected for request $j$ among $n$ requests.
```

**公式后替换**：

```latex
We call the difference between the observed and shuffled scores \emph{request matching}.
The difference between the shuffled score and \textsc{Random} measures \emph{layer preference}.
```

#### 4.5.4 Finding 2，平均结论与异质性 — P0

**位置**：P3 L238–241、P4 L242–252；empirical.tex:76–78。

**原文**：The three selectors gain 0.035 on average from layer preference, while request matching adds only 0.003 ... with opposing signs across editors ... Across five alternative objectives ...

**问题**：相反符号被处理为附带限定，五种目标占据结论位置。

**影响**：读者容易误以为两个编辑器都从 request matching 获益很少，忽视具体设置中的正匹配收益。

**科研逻辑**：先解释结果分解，再直接解释抵消和脆弱性。图中保留区间。正文不建立等价结论。

**完整替换**：

```latex
Across the three localizers, the observed score is 0.475 and the expected shuffled score is 0.472 (Figure~\ref{fig:swap_decomp}b).
Layer preference contributes 0.035 over uniform selection, while the original request assignments add 0.003 on average.

This average combines opposite effects.
Matching lowers the score by 0.013 for \textsc{ROME} and raises it by 0.018 for \aedit.
The difference narrows when we exclude \textsc{FiDAL}, and the \aedit gain falls from 0.035 in the initial 50 requests to 0.003 in the next 50.
Thus, the evidence for useful matching depends on the editor, selector, and request sample (Appendix~\ref{app:emp}).
```

若正文必须保留一项区间，第一段末尾可改为 `while request matching contributes 0.003 on average (95\% CI $[-0.008,0.013]$).` 两个编辑器各自的区间分别为 [−.024,−.002] 和 [+.004,+.032]，建议由新版 Figure 2 直接承载。

#### 4.5.5 Finding 2 → Finding 3 — P1，保持现有优秀过渡

**位置**：P4 L253–260；empirical.tex:80–81。

**原文**：Equation (5) also connects dynamic selection to static reuse: on the observed requests, the best shared layer scores at least as highly as the expected shuffled assignment ... If a single layer can be reused across requests, a natural next question is whether it can also be reused across editors.

**问题**：该逻辑成熟，首句偏长。应保留 on the observed requests 这一边界。

**影响**：删掉该句会破坏 shuffle 与静态方法之间最重要的数学连接。

**科研逻辑**：凸组合只在观察样本上给出静态 oracle 上界，并未证明任何实际离线投票策略必然优于动态方法。

**替换**：

```latex
Equation~\eqref{eq:swap_bound} expresses the shuffled score as a weighted average of layer means.
On the observed requests, at least one shared layer therefore performs as well as this average.
This motivates a second question: can a layer that works across requests also be reused when the editor changes?
```

#### 4.5.6 Finding 3 — P0

**位置**：P4 L261–287；empirical.tex:83–90。

**原文**：Selecting separate layers per editor yields a higher mean than joint selection (0.583 vs. 0.553) and slightly exceeds sharing AlphaEdit's layer (0.575; +0.008), though both re-selection intervals include zero. Under objective-specific LORO ...

**问题**：主发现是早层迁移风险，后半段却同时比较联合策略、共享策略、六个目标和十种关系。这使真实结果难以被记住。

**影响**：尤其容易让读者误认为论文已经证明 editor-specific 必然优于共享层，或已证明两个方向的损失差异显著。

**科研逻辑**：先展示模型差异，再解释 LORO 如何检验迁移，最后通过排除前四层确定风险主要位置。用一句话承认共享 AE 仍是竞争策略。

**完整替换**：

```latex
\paragraph{Finding 3: Transferring early layers across editors can be costly.}
On DeepSeek and Llama-3.1, \textsc{ROME} performs well near the input, where \aedit often fails to install the new answer (Figure~\ref{fig:empirical_curves}).
On Qwen3, the editors have similar layer rankings ($\rho=0.862$).

We test transfer by selecting a layer on nine relations and evaluating it on the remaining relation, rotating through all ten.
Using \textsc{ROME}'s preferred layer reduces \aedit's mean score by 0.154 compared with selecting a layer from its own outcomes.
On Llama-3.1, the score falls from 0.558 to 0.219.
The reverse transfer costs 0.017 on average.

Much of the loss is concentrated in the first four layers.
Excluding them before selection reduces the \textsc{ROME}-to-\aedit loss from 0.154 to 0.046.
The paired reduction is 0.108 (95\% CI $[0.027,0.212]$).
Sharing \aedit's preferred layer remains competitive with separate selection (Appendix~\ref{app:emp}).
```

注意全文使用 directional transfer risk 或 the cost of transferring ROME-selected layers。当前 asymmetry 的重新选层区间为 [−.002,+.205]，不宜写成 statistically significant transfer asymmetry。

#### 4.5.7 Empirical → Method，完成设计动机闭环 — P0

**位置**：P5 L288–297；empirical.tex:92–94。

**原文**：In our scan, paraphrase failures (Finding 1) and unrelated-fact damage (24.6% of edits rewriting the prompt preserve at most half of unrelated facts; App. C) point to two pre-edit design objectives ...

**问题**：现句包含一个重要但较长的括号。只回扣了 Finding 1，Finding 2 的离线复用和 Finding 3 的编辑器信息尚未进入设计动机。

**影响**：这是连接两篇潜在论文的关键位置。若写得不完整，前半篇诊断与后半篇方法会显得各自独立。

**科研逻辑**：三个 finding 分别对应探测目标、聚合粒度和编辑器依赖。先说希望选层，再说用什么信号选。

**完整替换**：

```latex
\paragraph{Implications for layer selection.}
Our findings motivate a shared layer choice that accounts for how the editor updates the model.
What should a useful layer preserve?
Many edits fail on paraphrases, and even among edits that install the requested answer, 24.6\% preserve at most half of the tested unrelated facts.
We therefore look for layers where the update remains active across contexts for the edited subject and responds weakly to other subjects.
The input factor of a rank-one update lets us probe both behaviors before fitting the target answer.
```

24.6% 已按实际扫描重新核验，等于 4,241/17,217。保留当前正确口径。

### 4.6 Method

#### 4.6.1 §5.1 先给需要的量，再给恒等式 — P1

**位置**：P5 L298–309；method.tex:8–23。

**原文**：Figure 3 illustrates OpRank. For source prompt x and probe q, let k denote ... Applying a rank-one update ...

**问题**：开头直接进入定义。读者还需要自己想清楚无需目标答案的关键是什么。

**影响**：容易把方法误读成又一个 key similarity 分数。

**科研逻辑**：虽然无法预先知道最终编辑输出，却能够计算一个更新对不同输入的相对激活程度。

**替换公式 (6) 前文字**：

```latex
We begin with a question that can be answered before fitting the target: how strongly would the same update affect different inputs?
Let $x$ be the source prompt and $q$ a probe.
Write $\mathbf{k}_\ell(q)$ for the key entering the MLP output projection at the last token of the subject in $q$.
For the rank-one update in Eq.~\eqref{eq:rank1_update}, the local output change is
```

保留公式 (6)、(7) 和 Figure 3。

#### 4.6.2 局部系数与尺度歧义 — P0，保留但压缩

**位置**：P5 L310–318；method.tex:24–25。

**原文**：Because scaling v by c≠0 and d by c⁻¹ leaves vdᵀ unchanged while rescaling g, comparing responses across layers requires a normalization convention ...

**问题**：这是必要的数学边界。目前一个长句承担了更新不变性、响应变化、跨层可比性、附录和后文引用。

**影响**：若删去该限制，会让读者合理质疑任意分解下 g 的物理意义。若保持原密度，关键洞见又容易被略过。

**科研逻辑**：区分精确局部恒等式和最终编辑质量的代理。

**替换**：

```latex
For a fixed update, $g_\ell$ determines the signed contribution along $\mathbf{v}_\ell$.
The final prediction also depends on the fitted output vector and subsequent layers.
Moreover, multiplying $\mathbf{v}_\ell$ by $c\ne0$ and dividing $\mathbf{d}_\ell$ by $c$ preserves the update while changing $g_\ell$.
We therefore retain each editor's normalization when comparing responses across layers.
```

#### 4.6.3 编辑器特有的方向与尺度 — P0

**位置**：P5 L319–339；method.tex:27–36。

**原文**：ROME normalizes the update to give unit response on the original prompt, whereas AlphaEdit projects the averaged key ... ROME fixes the original-prompt response at one, whereas AlphaEdit permits its magnitude to vary across layers.

**问题**：公式前后重复同一信息。最有价值的可检验问题藏在最后一句。

**影响**：尺度在方法部分没有成为读者期待后文验证的核心变量。

**科研逻辑**：公式 (8) 前说明为何可预计算，后定义 c0，并提出方向和尺度可以独立构造对照。

**公式前替换**：

```latex
For \textsc{ROME}, \rrome, and single-layer \aedit, the input factor depends on subject keys and precomputed editor factors.
It can therefore be computed without $y^*$.
For our two primary editors, it takes the following forms:
```

保留公式 (8)。

**公式后替换**：

```latex
Here, $\mathbf{u}_\ell$ is the normalized covariance-adjusted key, $P_\ell$ is the null-space projector, and $\lambda$ controls regularization (Appendix~\ref{app:method}).
Define the response on the original prompt as
$c_0(x,\ell)=\mathbf{d}_\ell(x)^\top\mathbf{k}_\ell^{\mathrm{bare}}$.
\textsc{ROME} fixes this response at one, while \aedit allows it to vary across layers.
This distinction lets us test whether layer selection benefits from the editor's input direction, its response scale, or both.
```

**附录补充推导**：P11 L810–834，appendix.tex:4–10。原文直接给出 AE averaged response 的范围。建议增加以下短段，替代重复的局部恒等式说明。

```latex
For \textsc{ROME}, let $C_\ell$ be the uncentered key second moment and define
$\mathbf{w}_\ell=(C_\ell+\rho I)^{-1}\bar{\mathbf{k}}_\ell^{\mathrm R}$.
Then $\mathbf{u}_\ell=\mathbf{w}_\ell/\|\mathbf{w}_\ell\|_2$.
For single-request \aedit with zero cumulative cache, write $\mathbf{p}=P_\ell\bar{\mathbf{k}}_\ell^{\mathrm A}$.
The projected regularized system $(\lambda I+\mathbf{p}\mathbf{p}^\top)\mathbf{d}=\mathbf{p}$ has solution $\mathbf{d}=\mathbf{p}/(\lambda+\|\mathbf{p}\|_2^2)$, yielding Eq.~\eqref{eq:duals} for an orthogonal projector.
```

这段与现有实现中 `u = null_u @ (null_u.T @ k)`、`direction = u / (l2 + k.dot(u))` 一致。不得将此特定单请求实现泛化为所有 AlphaEdit 配置。

#### 4.6.4 §5.2 Context Transfer 与 Spillover — P1

**位置**：P5 L340–362；method.tex:40–52。

**原文**：For “Ferrari 333 SP is produced by”, changing words after the subject leaves its key unchanged when the token prefix is fixed.

**问题**：这是全稿最好的方法直觉之一，必须保留。当前两种探测器的设计原因分布在公式前后，还有重复的括号说明。

**影响**：删掉 prefix 直觉会使两个通用前缀看起来像任意的工程超参数。

**科研逻辑**：因果语言模型的主体位置只能看到此前上下文。符号方向对目标主体重要；对其他主体，正负偏移都有可能造成损害。

**公式 (9) 前替换**：

```latex
\paragraph{Context Transfer.}
In a causal model, changing the words after \emph{``Ferrari 333 SP''} leaves the key at the subject unchanged if the preceding tokens stay the same.
We instead prepend \emph{``In an encyclopedia entry,''} and \emph{``According to published records,''} to form two context-shifted probes $\mathcal{Q}^+(x)$.
A positive response indicates that the update acts in the same direction under these context shifts.

\paragraph{Spillover.}
We also probe other subjects using an in-domain set $\mathcal{U}$ of 20 unlabeled prompts.
We use $\mathcal{Q}^-(x)=\mathcal{U}\setminus\{x\}$, leaving 19 probes when $x$ belongs to the reference set and 20 for a new request.
Since a change in either direction may affect unrelated facts, we measure spillover using absolute responses.
At each valid layer, we compute
```

公式后删除原本对符号的长括号说明，保留一句。

```latex
We favor layers with high Context Transfer and low Spillover.
```

#### 4.6.5 §5.2 Ranking — P1

**位置**：P5 L363–372；method.tex:54–60。

**原文**：For a fixed set of candidate layers, multiplying all input vectors by the same positive constant preserves both rankings, whereas a layer-dependent positive scale rescales both T and B and can change their rankings.

**问题**：结论正确且对尺度研究非常重要。可以更直接。

**影响**：只说 rank normalization 容易让读者误以为尺度信息已经完全消除。

**科研逻辑**：全局正比例缩放与逐层不同的正比例缩放必须区别开。

**公式 (10) 后替换**：

```latex
With the candidate layers fixed, a common positive rescaling leaves both rankings unchanged.
A scale that varies across layers can change both rankings and hence the selected layer.
```

#### 4.6.6 §5.3 Offline Selection — P0

**位置**：P5 L373–375、P6 L376–388；method.tex:64–68。

**原文**：Each prompt votes for its highest-scoring layer ... (top-score ties occur in 13.7% of CF-Conf and 13.3% of ZsRE-Conf dynamic instances, with scan-100 tie-breaking sensitivity under 0.003) ...

**问题**：首次阅读静态方法时被动态实例的并列率和扫描敏感性打断。三个总体在一个括号中切换。

**影响**：最简单、最实用的算法步骤显得复杂而脆弱。

**科研逻辑**：先交代如何投票，再交代如何复用，最后留下一个自然的可验证问题。稳定的 proxy 胜者是否也是高质量编辑层？

**完整替换**：

```latex
\textbf{\opstatic} selects one layer for a model, editor, and dataset family (Figure~\ref{fig:oprank_framework}).
Each of the 20 reference prompts votes for its highest-scoring layer under Eq.~\eqref{eq:oprank}.
The layer with the most votes is reused for subsequent edits without online localization.
We break ties in vote counts by the mean score and then by the lower layer index (Appendix~\ref{app:method}).

For comparison, \textbf{Dynamic \oprank} scores each incoming request against all 20 reference prompts.
Both policies use the same proxy.
Voting favors layers that frequently rank first, which can differ from the layer that maximizes expected editing quality in Eq.~\eqref{eq:opt_static}.
```

Appendix A 保留单个请求得分相同选最低层、component rank 的稳定排序、13.7%/13.3% 的总体以及 tie sensitivity 确实来自 scan-100。正文不再出现这些数字。

### 4.7 Evaluation — 本轮最重要的重构

#### 4.7.1 §6.1 Experimental Setup — P0

**位置**：P6 L389–407；evaluation.tex:32–38。

**原文**：We evaluate the three models and both primary editors ... plus standalone r-ROME; this three-model suite was finalized after examining a broader evaluation that also included GPT-J ... after OpRank's scoring and voting rules had been frozen.

**问题**：第一句同时引入附加编辑器、模型筛选历史与方法冻结顺序。真正需要理解的参考集和测试集关系直到段尾才出现。

**影响**：读者尚未理解实验问题就开始处理潜在审稿争议。

**科研逻辑**：先说明比较哪些决策，再说明测试样本、参考样本、聚合方式。保留模型选择透明性，但压缩为独立一句。ZsRE locality 在此首次详细说明。

**完整替换 §6.1**：

```latex
\subsection{Experimental Setup}
\label{subsec:eval_setup}

We evaluate whether a layer selected offline remains useful on new subjects and whether the choice transfers across editors.
We use the three models and two primary editors from Section~\ref{sec:empirical}.
The scoring and voting rules were frozen before we finalized this model suite from a broader evaluation that included GPT-J (Appendix~\ref{app:exp}).

\paragraph{Held-out requests.}
We draw 200 new subjects each for \textsc{CF-Conf} and \textsc{ZsRE-Conf} \citep{meng2022locating,levy2017zero,wang2024easyedit}.
We score all eligible requests for each model and average $H$ equally across the six model--editor pairs.
On \textsc{ZsRE}, locality measures whether the original output prefix is preserved, even when that output is incorrect.

\paragraph{Reference prompts.}
Each dataset has a main set of 20 unlabeled prompts with subjects disjoint from the test requests.
We repeat selection with ten additional, mutually disjoint sets of the same size while keeping the test requests fixed.
This isolates sensitivity to the reference prompts.
Appendices~\ref{app:exp} and~\ref{app:eval} report baseline settings, development results, and a separate evaluation of \rrome \citep{gupta2024rebuilding}.
```

主表中 Random 的实际抽样定义写入 caption 或方法输入列，避免在 §6.1 再占一整句。

#### 4.7.2 §6.2 第一段，CF 收益来自什么 — P0

**位置**：P6 L410–429、P7 L430–433；evaluation.tex:42–46。

**原文**：Most of the gain comes from avoiding zero-score edits: across 1,174 pooled instances, OpRank-Static rescues 84 zero-score edits while degrading 46 ... while shared non-zero edits (n=814) improve modestly by +0.0118 pooled (+0.0094 macro, p=.0039).

**问题**：单句同时含 pooled 次数、macro 比例、条件总体、两类差值及 p 值。下一句又紧接两编辑器四项指标变化。

**影响**：读者需要核算失败数，真正最值得记住的结果只是 84 次救回与 46 次新增失败。

**科研逻辑**：比较固定层、动态层和静态层。配对失败计数解释收益来源。追加参考集验证主结论。指标敏感性只保留改变科学解释的部分。

**替换文本**：

```latex
\paragraph{Layer reuse reduces failures on \textsc{CounterFact}.}
On \textsc{CF-Conf}, \opstatic raises the mean editing score from 0.640 with preset layers to 0.676, compared with 0.641 for Dynamic \oprank (Table~\ref{tab:main_results}).
Much of the improvement comes from avoiding complete failures on individual evaluation criteria.
Among 1,174 paired edits, 84 receive a positive score only with \opstatic, while 46 receive a positive score only with \fixed.
The gain is smaller when both policies already achieve a positive score.

This advantage persists across all ten additional reference sets.
\opstatic averages 0.668 and exceeds both \fixed and Dynamic \oprank on every set.
The clearest improvement is in preserving unrelated facts, while the change in paraphrase accuracy alone is less certain (Appendix~\ref{app:eval}).
```

注意最后一句指十组宏平均，Loc 的差为 +.039，Gen 的区间跨零。不要将两项均写为显著改善。

#### 4.7.3 §6.2 第二段，为什么不能任意共享 — P0

**位置**：P7 L434–454；evaluation.tex:48–51。

**原文**：Applying the identical 20-prompt voting rule to target-free Causal Tracing ... trails OpRank-Static on all ten additional reference sets on both ... Comparing cross-editor reuse across the same ten sets directly tests Finding 3 ...

**问题**：同段同时解答投票是否有用、是否跨编辑器共享、两种数据集、两个宏平均和一个单编辑器失败。

**影响**：Static-CT 变成主要科研问题，共享策略却像来自附录的追加检查。

**科研逻辑**：保留 Static-CT 作为机制对照的一句。主要比较依据是同一套分数和参考提示下，是否复用另一个编辑器选的层。

**替换文本**：

```latex
\paragraph{The choice of editor matters.}
Could any localizer obtain these gains by voting offline?
Applying the same voting rule to Causal Tracing yields lower scores than \opstatic on all ten additional sets of both datasets.

We next reuse the layer selected by one editor for both editors.
On \textsc{CF-Conf}, selecting layers separately scores 0.668, compared with 0.624 when sharing \aedit's choice and 0.541 when sharing \textsc{ROME}'s choice.
The editor-specific policy leads on every additional reference set.
This comparison extends Finding~3 to layers selected without trial edits.
```

#### 4.7.4 §6.2 第三段，ZsRE 反转与实际最优共享策略 — P0

**位置**：P7 L450–467；evaluation.tex:51–56。

**原文**：On ZsRE-Conf, OpRank-Static leads on the main set (0.319 vs. 0.223 Fixed ...). Across the ten additional sets, however, OpRank-Static drops to 0.268 and trails Dynamic OpRank ...

**问题**：一旦把已存在的共享策略放进 Table 2，leads on the main set 就不再正确。主集 ShAE=.357，高于 .319。十组 ShAE=.337，同样最高。

**影响**：这是需要改变正文实质陈述的地方，优先级高于所有润色。

**科研逻辑**：清晰区分两个观察。第一，Static 和 Dynamic 的相对表现对参考集敏感。第二，使用 AE 选层的共享策略在 ZsRE 的两组比较中都很强。

**替换文本**：

```latex
\paragraph{The preferred reuse policy changes on \textsc{ZsRE}.}
On the main reference set, \opstatic improves over \fixed and scores 0.319, compared with 0.290 for Dynamic \oprank.
Across the ten additional sets, the ordering reverses: \opstatic averages 0.268, below Dynamic \oprank at 0.294 and the uniform draw at 0.295.
The gap is concentrated in \textsc{ROME}, while static and dynamic selection yield similar scores for \aedit.

Sharing \aedit's chosen layer gives the highest score among the policies in Table~\ref{tab:main_results} on both the main and additional reference sets.
Across the additional sets, it raises \textsc{ROME}'s score from 0.234 to 0.371 and the combined score to 0.337.
Sharing \textsc{ROME}'s layer instead reduces \aedit's score to 0.086.
Thus, the cost of reuse depends on which editor supplies the layer.
```

这里 .371 来自 Round 6 `exp_r6_2b_ten_set_static_suite` 中 ZsRE、OpRank-ShAE 的 ROME mean=.3710362。它比原稿只报综合 .337 更有解释力。

#### 4.7.5 §6.2 第四段，稳定投票选择错误层 — P0

**位置**：P7 L468–479；evaluation.tex:58–73。

**原文**：Pooling 100 voters across five additional sets picks layer 1 in all 252 combinations, showing that proxy agreement measures consistency rather than edit quality ... Under AM4 and H3 ...

**问题**：正文小表把两种票数总体混在一个视图中。252 看起来像大量独立重复，实际只有十组中的重叠组合。正文案例之后又附加指标、开发集、ROS 和 r-ROME。

**影响**：削弱最有趣的失败发现，也容易导致伪独立重复的误解。

**科研逻辑**：先给具体模型、层、代理和真实行为，再给稳定性证据。解释 locality 定义怎样影响排序。

**完整替换，删除原无编号小表及其上下 vspace**：

```latex
\paragraph{Stable votes can favor a poor layer.}
Llama-3.1 with \textsc{ROME} illustrates why the reference prompts matter.
The main set selects layer~23, whereas nine of the ten additional sets select layer~1.
Across the additional prompts, layer~1 ranks higher on both proxy components.
Yet it preserves fewer unrelated output prefixes than layer~23 (0.268 vs.\ 0.548) and yields a much lower editing score (0.232 vs.\ 0.487).

Pooling the existing votes from any five of the ten sets also selects layer~1 in all 252 combinations.
These overlapping combinations reuse the original probe scores.
Increasing agreement within this prompt pool therefore reinforces a poor choice.

The evaluation objective also matters.
When we replace the harmonic mean with an arithmetic mean or omit locality, the gap between static and dynamic selection becomes less certain, and \opstatic scores above \textsc{Random} (Appendix~\ref{app:eval}).
```

建议把 252 个组合的解释缩为一句，若正文接近上限可直接使用以下版本替换第二段。

```latex
Even pooling the existing votes from any five additional sets always selects layer~1, reinforcing the same poor choice.
```

完整 252/252 和 19-negative 固定条件留附录。正文中的核心案例不许删除。

#### 4.7.6 §6.3 第一段，回扣 Finding 2 — P0

**位置**：P7 L480–485、P8 L486–494；evaluation.tex:105–108。

**原文**：Similarly, across the 19,600-edit scan, layer-mean ρ(S,H) reaches +0.799 (+0.788 on interior layers 4..L−2), whereas within-request residual correlation is only +0.051 (+0.083 on the non-constant request subset ...).

**问题**：同一段混合 held-out matching、scan 层相关、内部层、残差相关和非恒定子集。

**影响**：读者需要辨别不同总体的统计量。最直接的实验证据反而不突出。

**科研逻辑**：将 §4 的 shuffle 应用到自己的评分。用完全相同的 185 条资格请求比较 Dynamic、shuffle 和 Static。

**替换文本**：

```latex
\subsection{What Information Makes a Layer Reusable?}
\label{subsec:eval_mech}

\paragraph{\oprank primarily identifies useful layers across requests.}
We apply the shuffle from Finding~2 to Dynamic \oprank on the 185 \textsc{CF-Conf} requests eligible for within-relation reassignment.
Its score changes from 0.642 to 0.635 after shuffling.
On these same requests, \opstatic reaches 0.679.
The shared layer improves on the distribution of layers chosen dynamically, while matching individual requests contributes relatively little.
```

如版面允许，在该段最后加一句扫描验证。

```latex
The scan shows a similar pattern: the correlation between mean layer scores and editing quality is 0.799, but falls to 0.051 for request-level deviations from those means.
```

若版面紧，整句进附录，不能只留下 .799 而丢掉残差结果。

#### 4.7.7 §6.3 第二段，40/40 与尺度的核心发现 — P0，整篇最值得提升的内容

**位置**：P8 L495–513；evaluation.tex:110–113；证据来源为 P20 Table 14b、P24 Table 19a，以及对应 JSON 的实际层数组。

**原文**：Under a fixed five-way valid mask on single-layer AlphaEdit ... both Full−Key-AE and Key-AE−MeanSc two-way intervals span zero across all nine dataset×candidate cells, whereas adding AlphaEdit's layer scale ...

**问题**：以技术控制条件和控制组缩写开头，读者尚不知道观察到什么行为。

**影响**：最能够解释 Finding 3 的证据完全被平均差值遮蔽。现写法需要读者在 P4、P8、P20 和 P24 之间自行拼接结论。

**科研逻辑**：固定最终编辑器及 key direction，只改变尺度，观察选层是否回到 Figure 1 的风险区域。首先解释行为，其次报告平均质量变化，最后说明候选域限制。

**完整替换**：

```latex
\paragraph{Response scale helps identify layers to avoid.}
To isolate the role of scale, we keep the final editor fixed to single-layer \aedit.
For selection, we replace the input direction with the bare subject key and scale it to reproduce either editor's response on the original prompt (Table~\ref{tab:mech_summary}).

The resulting choices recover the pattern in Finding~3.
Across the two held-out datasets, the \textsc{ROME} scale selects layers~0--3 in all 40 model--reference-set combinations on DeepSeek and Llama-3.1.
The \aedit scale avoids these layers in all 40.
On Qwen3, both scales select layers~5--7 throughout.

On \textsc{CF-Conf}, changing only the scale raises \aedit's score from 0.384 to 0.637.
Excluding layers~0--3 before selection reduces this gain from 0.253 to 0.041.
On \textsc{ZsRE-Conf}, the gain remains 0.176 after exclusion, indicating that early-layer avoidance explains only part of the scale effect there.
```

这里 40/40 描述的是选层方向变化，禁止改为 40 次独立统计检验、40 次请求或 40 个模型。对于 Qwen3 可写成 `in all 20 combinations`，同样已核验。

#### 4.7.8 §6.3 第三段，完整方向是否必要 — P0

**位置**：P8 L495–528；evaluation.tex:111–115，尤其删除 113 行后半的 LOMO-Depth 和 114 行密集的残差统计。

**原文**：Across the ten additional sets ... matches Full OpRank-Static ... moreover, transferring a monotone depth-scale curve fitted solely on the other two models (LOMO-Depth) recovers ... After quadratic depth residualization ...

**问题**：完整方向、跨模型迁移、回归残差及两个代理的指标特异性在同段并列。matches 还容易被理解为等价性证明。

**影响**：文章似乎连续提出越来越便宜的版本，却没有解释 Full 方法作为主要研究对象的价值。

**科研逻辑**：在 AE 平台说明尺度与方向的区别。再报告两编辑器合并的简化方法。最后用一个深度结果限制解释。

**完整替换**：

```latex
\paragraph{A coarse response scale captures much of the benefit.}
Replacing each prompt's \aedit response scale with the reference-set mean at that layer yields similar average scores (Table~\ref{tab:mech_summary}).
Restoring the full projected direction provides no clear additional gain in these comparisons.

We also simplify both editors together, using a unit-response bare key for \textsc{ROME} and the mean layer scale for \aedit.
Across the ten additional sets, this variant scores 0.675 on \textsc{CF-Conf} and 0.264 on \textsc{ZsRE-Conf}, compared with 0.668 and 0.268 for full \opstatic.
Both paired intervals include zero when we resample reference sets and requests.

Layer depth accounts for much of the remaining association.
On interior layers, the correlation between mean \oprank scores and editing quality falls from 0.788 to 0.182 after removing quadratic depth trends.
These results suggest that coarse differences across layers carry much of the information used by the selector.
```

如果篇幅紧，最后一段压缩如下。

```latex
Consistent with this interpretation, removing quadratic depth trends reduces the interior-layer score correlation from 0.788 to 0.182 (Appendix~\ref{app:emp}).
```

**关键科学边界**：MeanSc 仍需要目标模型上的 AlphaEdit 尺度信息。不要将其写成 factor-free。仅最大化原始响应同样不足，Round 3 的 bare-only 得分为 CF .107、ZsRE .129。建议在新机制附表下保留以下一句，防止读者误以为可以直接按 c0 选层。

```latex
The scale is useful in combination with contextual probes: voting for the largest bare-prompt response alone yields only 0.107 on \textsc{CF-Conf} and 0.129 on \textsc{ZsRE-Conf} for \aedit.
```

这条对照很有价值，因为它给完整框架中的 contextual probing 留下真实、可解释的贡献。

#### 4.7.9 §6.4 Computational Efficiency — P1

**位置**：P8 L529–541；evaluation.tex:117–121。

**原文**：In practice, OpRank-Static (or its bare-key and depth-scale variant) is a low-cost way to avoid zero-score edits on CounterFact-like tasks, whereas unfamiliar distributions like ZsRE require a small labeled check.

**问题**：最后一句超出已经测量的效率结果。depth-scale variant 将被删去，small labeled check 的有效性和样本量均未经验证。

**影响**：既让实践建议看起来缺少证据，也引出不必要的下一轮实验要求。

**科研逻辑**：报告一次性定位开销和后续无需重新定位的实际特性。把部署校准留作开放问题。

**完整替换**：

```latex
\subsection{Computational Efficiency}
\label{subsec:eval_eff}

\opstatic incurs a one-time selection cost for each model--editor pair and reuses the selected layer on subsequent requests.
On an A100-80GB GPU, selection takes 3.84\,s on average with precomputed factors in GPU memory and 16.64\,s including their transfer to the GPU.
Streaming the factors from CPU memory takes 19.25\,s and keeps peak GPU tensor memory below 19\,GiB.
These timings exclude factor construction and the final edit (Appendix~\ref{app:eval}).
```

### 4.8 Conclusion、Limitations 与 Ethical Considerations

#### 4.8.1 Conclusion — P0

**位置**：P8 L542–565；conclusion.tex:1–7。

**原文**：Future work should separate layer preference, cross-editor risk, and proxy reliability.

**问题**：结尾把本文已经解决的部分问题重新表述为未来工作。前文又重复列举多个 baseline 和多个控制。

**影响**：论文最后一句没有向未来定位研究提供具体可执行的建议。

**科研逻辑**：提出一个读者可以复用的评价习惯，并把尺度发现与实际案例联系起来。

**完整替换**：

```latex
A layer can work well across many editing requests and still fail when the editing procedure changes.
Our full-layer scans show that the tested dynamic localizers gain little on average from matching layers to individual requests, with effects that vary by editor.
Transferring early layers favored by \textsc{ROME} to single-layer \aedit can be particularly costly.

\oprank uses the editor's input response to identify reusable layers before fitting the target answer.
On \textsc{CounterFact}, offline selection reduces editing failures, and coarse layer-dependent response scales capture much of the benefit.
On \textsc{ZsRE}, stable votes can reinforce a poor choice.
We recommend evaluating future localizers with frequency-preserving shuffles, cross-editor transfer tests, and reference-set sensitivity alongside editing quality.
```

#### 4.8.2 Limitations — P1

**位置**：P9 L566–596；limitations.tex:1–13。

**原文**：Our layer-validation correlations and restricted-candidate controls are observational or vary only the selection score rather than final weight normalization ...

**问题**：现稿列出边界，但缺少清晰的层次。最后一段又重复正文全部效率数字。

**影响**：容易被读成逐项回应审稿意见。最重要的模型条件、机制条件、参考集条件没有形成统一结构。

**科研逻辑**：用四段分别限制外推、因果解释、评价目标和部署价值。披露事后模型选择，保留 GPT-J 负结果。

**完整替换**：

```latex
\paragraph{Scope.}
We study independent, single-layer rank-one edits on English factual benchmarks.
Our layer scan covers 100 requests from ten \textsc{CounterFact} relations.
The results are conditional on these relations and the three primary 7--8B models, whose selection followed a broader evaluation including GPT-J-6B.
In that evaluation, \opstatic trails preset layers on GPT-J's \textsc{ZsRE-Conf} split (0.235 vs.\ 0.268).
Multilayer, batched, and sequential editing may lead to different layer preferences.

\paragraph{Interpreting editor responses.}
Our scale controls change the layer-selection score while keeping the final editor fixed.
They identify information useful for selection.
Explaining why a particular layer fails also requires studying value fitting, regularization, and the propagation of the update through subsequent layers.

\paragraph{Reference prompts and editing quality.}
The additional reference sets assess prompt sensitivity on the same held-out requests.
On \textsc{ZsRE}, much of the original advantage over presets comes from Llama-3.1.
The locality metric rewards preservation of the original output prefix, which may itself be incorrect.
Choosing a reliable reuse policy on an unfamiliar distribution remains an open problem.

\paragraph{Computational cost.}
Our selection timings assume precomputed editor factors.
Constructing these factors for all candidate layers can add substantial cost when they are unavailable.
```

如需更强的模型敏感性透明度，可将第三段第二句换成以下已核验版本。

```latex
Excluding Llama-3.1 leaves the main-set advantage of \opstatic over \fixed at 0.021 on \textsc{CF-Conf} and approximately zero on \textsc{ZsRE-Conf}.
```

#### 4.8.3 Ethical Considerations — P2，基本保留

**位置**：P9 L597–608；ethics.tex:1–5。

**原文**：CounterFact asks for deliberately counterfactual answers. A successful edit shows that the model adopted the requested answer, which may be false.

**问题**：没有实质性科研问题。这两句尤其值得保留。

**影响**：清楚区别编辑成功与事实正确性，避免对知识编辑技术的过度宣传。

**科研逻辑**：声明公开数据、单次恢复、反事实风险和应用验证即可。

**建议轻微压缩版**：

```latex
We use publicly available open-weight models and factual benchmarks and collect no new human-subject data.
We restore the original parameters after each edit.
\textsc{CounterFact} deliberately requests counterfactual answers, so successful editing can introduce false information.
Applications should evaluate the requested change and its effects on unrelated knowledge.
```

### 4.9 附录中两处必须同步整理的文字

**A. 统计协议，P1。位置**：P13 L1025–1085；appendix.tex:65–74。原文 `We compute unadjusted 95% percentile confidence intervals from 10,000 paired request-bootstrap draws ...` 后堆叠多个不同统计家族。问题在于细节很多，却没有完整解释双向重抽样。影响是读者无法判断十组参考集和跨模型请求的相关性如何处理。应删掉历史比较数字，保留统计单位与算法。

可直接替换的双向抽样段落如下，已核对 `run_round6_analyses.py:324–369`。

```latex
For comparisons across the ten additional reference sets, we independently resample ten set indices and the original number of request IDs with replacement in each of 10,000 draws.
The same sampled indices and their multiplicities are shared across the compared policies and model--editor pairs.
Within each pair, we average over the sampled sets and eligible requests, retaining the model-specific eligibility mask and renormalizing by the sampled eligible count.
We then average paired differences equally across pairs and report the 2.5th and 97.5th percentiles.
These intervals capture variation across the observed reference sets and requests, conditional on the evaluated models.
```

LORO 与多重比较另写两句。

```latex
For leave-one-relation-out transfer, we resample requests within each observed relation and repeat layer selection in every draw.
We use 2,000 draws for these intervals.
Main-set comparisons use paired sign-flip tests with Holm correction within the original comparison families.
Reference-set, scale, and alternative-objective analyses are reported as sensitivity analyses.
```

保留现有各 Holm family 的定义，特别是原始七个比较对象及 Dynamic-vs-Static 的独立 family。即使从主表移走 ROS，也不能改动已报告的校正家族。

**B. ROS，P1。位置**：P13 L1048–1058 及 P7 Table 2；appendix.tex:71，evaluation.tex:24。原文 `an earlier dynamic variant normalizing response margins by context variation` 没有提供足够定义。ROS 在 CF 主集 .666，与 Full .676 接近，不能通过删表让有竞争力的结果消失。建议单独保留以下短段，依据 `phase16_eval/ros_frozen.py` 中的实际实现。

```latex
\paragraph{ROS baseline.}
ROS is a dynamic response-margin selector evaluated on the main reference sets.
Let $a_\ell$ be the minimum signed response over the original and two prefixed prompts, $b_\ell$ the maximum absolute response over the 20 reference subjects, and $\sigma_\ell=\sqrt{\mathbf{d}_\ell^\top\Sigma_\ell\mathbf{d}_\ell}$ the response variation estimated from the reference contexts.
ROS maximizes $\min(a_\ell-0.5,0.5-b_\ell)/\sigma_\ell$ over valid layers with positive bare response and positive $\sigma_\ell$.
Its scores are 0.666 on \textsc{CF-Conf} and 0.225 on \textsc{ZsRE-Conf}.
The main-set difference from \opstatic on \textsc{CF-Conf} has Holm-adjusted $p=0.119$.
```

若需要完整定义 Σ，在其后补上 `We estimate $\Sigma_\ell$ from the 60 context keys centered within each reference subject, shrinking the covariance by 0.1 toward an isotropic matrix with the same trace.` 不需要新增 ROS 实验。

## 五、Figures、Tables 与 Appendix 逐项精简方案

### 5.1 正文四个视觉设计原则

1. 同一张表的主数据区只使用一种统计总体。当前 Table 3 最需要执行这一条。
2. 颜色强化读者理解，粗体只标同一列的真正最大值。推荐方法在某列失利时保留失利事实。
3. Caption 回答读表需要的问题，统计检验与实现细节进入对应正文或附录。
4. 当前非常小的字体是信息密度的信号。通过减少行列腾出版面，新增正文表格不使用 scriptsize 和极小 tabcolsep。

### 5.2 Figures 1–4 逐项处理

| 对象及位置 | 当前内容与问题 | 裁决和具体操作 |
|---|---|---|
| Figure 1，P2，intro.tex:14–19，正文 L044–056 引用 | 三模型双编辑器层曲线非常有效。Early/Middle/Late 分区与 L0–3 叠加，两种暖色易混淆。 | P1 保留并简化。移除三段深度标签和竖分区线，保留 L0–3 的浅色带，加可见的 L3/L4 区域边界。将三个面板分别标 ρ=.518、−.051、.862，代替仅 Qwen3 有文字注解。保持相同纵轴与实虚线。 |
| Figure 2，P4，empirical.tex:27–32，L227–242 引用 | 左侧三请求示意非常清楚。右侧小条形、零点与误差线标签竞争。 | P0 保留。左图基本不动。右图改成错位的点区间图，Average、ROME、AE 三行，每行两点。让 −.013 和 +.018 的方向一眼可见。 |
| Figure 3，P6，method.tex:1–6，L301、374–388 附近 | 实例、静态和动态路径、最后才拟合目标这三个设计都很强。底部图例重复，动态路径没有说明只展示前三层。 | P2 微调。保留 L1、L4、13 票和 Honda。删除重复图例、缩短框标题，标 Top 3 layers。不得将 Ferrari 的动态例子画成静态投票的输入。 |
| Figure 4，P16，appendix.tex:370–375 | 同时展示离线、在线两种时间和 min–max，可读性良好。与 Table 12 重复。 | P1 保留 Figure 4，删除原完整 Table 12 计时矩阵。用附录短段补充显存、计算边界和不同阶段的开销。 |

**推荐 Figure 1 caption**：

```latex
\caption{Mean editing quality across layers on 100 \textsc{CounterFact} requests per model. Solid and dashed curves show \textsc{ROME} and single-layer \aedit. Markers indicate preset layers, and shading shows $\pm1$ SE. The first four layers highlight a region where the editors diverge on DeepSeek and Llama-3.1. Each panel reports the Spearman correlation between the two layer rankings.}
```

**推荐 Figure 2 caption**：

```latex
\caption{Separating layer preference from request matching. (a) Shuffling preserves the frequency of each selected layer. (b) Layer preference compares the shuffled score with uniform selection. Matching compares the original score with the shuffled score. Each editor averages three models and three localizers. Bars show 95\% request-bootstrap intervals.}
```

**推荐 Figure 3 caption**：

```latex
\caption{Layer selection with \oprank on Llama-3.1 and \textsc{ROME}. (a) The input factor determines responses across contexts and subjects. (b) Offline voting selects layer~1, while per-request scoring selects layer~4 for the Ferrari example. (c) The editor fits the target answer only after selecting a layer.}
```

### 5.3 Table 1 — P4，保留完整数据，简化组头

**源码**：empirical.tex:34–55。

**原组头**：Selection Methods | Oracles。

**问题**：Random、Fixed、CT、WilKE、FiDAL、LGA 的信息预算不同。

**建议列序**：Model | Editor | Random | Fixed | CT | WilKE | FiDAL | LGA | Static | Dynamic。

一级组头分别采用 Reference、Per-request、Labeled、Oracles。保留六组原始行和 Average。所有原始数值不变，oracle 不参与 selection method 的粗体比较。

**替换 caption**：

```latex
\caption{Mean $H$ on the 100-request \textsc{CounterFact} scan. \textsc{Random} averages all layers uniformly. \fixed uses layer~5 for \textsc{ROME} and layer~6 for \aedit. The oracles select from observed outcomes. Bold marks the best non-oracle selector in each row.}
```

### 5.4 Table 2 — P7，P0，重做实际策略比较

**源码**：evaluation.tex:1–30。

**现状**：主集和十组区间并列，部分策略完全缺少追加结果。额外两个真正改变结论的共享策略却在第 24 页。

**新表建议**：只保留六列。Method、Selection inputs、主 CF、主 ZsRE、追加 CF、追加 ZsRE。最后两列为十组均值，去掉主表四处 min–max 以及星号。区间与各策略胜负统计进入一张附录表。

| Method | Selection inputs | Main CF | Main ZsRE | 10-set CF | 10-set ZsRE |
|---|---|---:|---:|---:|---:|
| Random | Uniform draw | .492 | .295 | .492 | .295 |
| Fixed | Preset layers | .640 | .223 | .640 | .223 |
| LGA | 20 labeled edits | .319 | .151 | — | — |
| CT | Corrupted prompts | .574 | .224 | — | — |
| FiDAL | Target and Fisher | .388 | .126 | — | — |
| WilKE | ROME trial edits | .581 | .222 | — | — |
| Static-CT | 20 reference prompts | .630 | .171 | .582 | .195 |
| Dynamic OpRank | Request + references | .641 | .290 | .631 | .294 |
| OpRank-Static, share ROME | ROME-selected layer | .562 | .288 | .541 | .160 |
| OpRank-Static, share AE | AE-selected layer | .618 | **.357** | .624 | **.337** |
| OpRank-Static, per editor | Editor-specific layer | **.676** | .319 | **.668** | .268 |

上述主集共享策略四个数字额外核对了 `phase36_master_report.json → evaluation.full_valid.app_ablations → Mean → OpRank-Static → SharedROME/SharedAE`，原始值分别为 .5624094、.2881713、.6180678、.3573369。十组数据来自 R6-2b 的完整端点。

为避免表格过宽，推荐使用以下 LaTeX 结构。

```latex
\begin{table*}[t]
\centering
\small
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}llcccc@{}}
\toprule
& & \multicolumn{2}{c}{Main reference set}
  & \multicolumn{2}{c}{10 additional sets} \\
\cmidrule(lr){3-4}\cmidrule(lr){5-6}
Method & Selection inputs & CF & ZsRE & CF & ZsRE \\
\midrule
\textsc{Random} & Uniform draw & .492 & .295 & .492 & .295 \\
\fixed & Preset layers & .640 & .223 & .640 & .223 \\
\midrule
\textsc{LGA} & 20 labeled edits & .319 & .151 & --- & --- \\
\textsc{CT} & Corrupted prompts & .574 & .224 & --- & --- \\
\textsc{FiDAL} & Target and Fisher & .388 & .126 & --- & --- \\
\textsc{WilKE} & ROME trial edits & .581 & .222 & --- & --- \\
\midrule
\textsc{Static-CT} & Offline CT votes & .630 & .171 & .582 & .195 \\
Dynamic \oprank & Request and references & .641 & .290 & .631 & .294 \\
\midrule
\opstatic & Share ROME's layer & .562 & .288 & .541 & .160 \\
\opstatic & Share AlphaEdit's layer & .618 & \textbf{.357} & .624 & \textbf{.337} \\
\rowcolor{staticrow}
\opstatic & Select per editor & \textbf{.676} & .319 & \textbf{.668} & .268 \\
\bottomrule
\end{tabular*}
\caption{Held-out editing quality $H$ averaged equally across six model--editor pairs. Columns use the same test requests and report results with the main reference set or the mean over ten additional sets. Each reference set contains 20 prompts. CF includes 187, 200, and 200 eligible requests on DeepSeek, Llama-3.1, and Qwen3, respectively. All models use 200 ZsRE requests. Dashes indicate unavailable additional-set results. Bold marks the highest reported score per column.}
\label{tab:main_results}
\end{table*}
```

第二列实际上同时承载决策和输入，最终建议把 `Selection inputs` 改成 `Selection rule`，并在方法段说明三个 OpRank-Static 行均使用参考集和已计算因子。正文第一次出现共享策略时说明仅共享被选层，最终编辑器仍分别运行。

ROS 移入附录有明确理由：它是另一个历史动态评分变体，缺少追加集；保留主集得分和显著性即可。若版面足够，保留 ROS 一行也合理，但不应牺牲共享策略的展示。

### 5.5 Table 3 — P8，P0，改成单一科学对照

**源码**：evaluation.tex:77–103。

**当前问题**：上半是六组合宏平均，下半是三模型 AE，另外还有 Scan、候选域名和 Full−Policy 等缩写。单栏 scriptsize 已经接近可读性下限。

**新版表只回答一个问题**：在最终编辑器保持 AlphaEdit 不变时，改变选层向量的方向和响应尺度会发生什么？

| Direction | Response scale | CF | ZsRE |
|---|---|---:|---:|
| Bare key | ROME | .384 | .086 |
| Bare key | AlphaEdit | .637 | .299 |
| Bare key | Layer mean | .644 | .300 |
| Projected key | AlphaEdit | .635 | .302 |

**具体 LaTeX**：

```latex
\begin{table}[t]
\centering
\footnotesize
\begin{tabular*}{\columnwidth}{@{\extracolsep{\fill}}llcc@{}}
\toprule
Direction & Scale & CF & ZsRE \\
\midrule
Bare key & ROME & .384 & .086 \\
Bare key & AlphaEdit & .637 & .299 \\
Bare key & Layer mean & .644 & .300 \\
\midrule
\rowcolor{staticrow}
Projected & AlphaEdit & .635 & .302 \\
\bottomrule
\end{tabular*}
\caption{Layer-selection controls with single-layer \aedit as the final editor. We vary the input direction and its response on the original prompt while keeping the probes, voting rule, and valid candidate layers fixed. Scores average three models and ten additional reference sets. The last row uses full \opstatic.}
\label{tab:mech_summary}
\end{table}
```

采用相同候选掩码的五项实验已经完成，显示四行并未改变比较条件。Exact Unit 行 (.384/.085) 与 ROME scale 行 (.384/.086) 几乎重复，附录保留精确差别。取消 Fixed 行，因为 AE 三模型的 Fixed 与原六组合 Fixed 不是同一个量。

不建议将 .644 加粗。这里的目的在于受控解释，整体最高的 MeanSc 与 Full 的差异不能被解读为经过确认的优化成果。

### 5.6 附录 Tables 4–19 逐项独立裁决

| 现表及精确位置 | 保留价值 | 裁决 | 具体保留或删除内容 |
|---|---|---|---|
| Table 4，P14，appendix.tex:79–115 | 高 | 保留并重排 | 新 Table 4。保留每模型每编辑器 Own、Cross、Loss，原始及 L4+ 平均损失和重选区间。保留 Spec−Joint 和 Spec−ShAE 区间。Early/Mid/Late 重复曲线信息移除。十个 relation ID 的完整数值串改成 10/10 和范围。 |
| Table 5，P15，117–150 | 高 | 简化 | 新 Table 5。保留总体、ROME、AE、CT+WilKE、CT、WilKE、FiDAL。核心列为 Preference、Global matching、Within-relation matching 和 CI。两个 50-request 批次只保留 ROME/AE 的核心对比。删除逐模型长行和重复随机均值。 |
| Table 6，P16，152–179 | 中低 | 删除独立表 | 保留一句 cross-half 监督校准结果 .573 与 Static .599，已有差异区间跨零。可保留共同投票比较一句。不得将该校准称为 held-out 对照。删除完整每模型双半选层表。 |
| Table 7，P17，192–233 | 高 | 大幅简化 | 新 Table 6。聚焦 S↔H 的层均值、请求残差及内部层去深度结果。保留 T 与 Gen、−B 与 Loc 及其深度调整后的差异。删除 Top1/3/Uniform、每模型所有相关系数长串和重复样本范围。 |
| Table 8，P18，238–266 | 高但重复 | 并入 Table 11 | 把主要 Static 所选层写在每模型的结果旁，如 .741 (L2)。保留 held-out 两套主要选择，开发集层序列不单独成表。 |
| Table 9，P18，267–289 | 中 | 压缩成段落或小面板 | 保留 standalone r-ROME 对 Fixed 的 CF 正结果和 ZsRE 负结果。删除开发集十余个不参与主线的对照数。 |
| Table 10，P18，291–313 | 高 | 简化 | 新 Table 7。保留 Random、Fixed、Static、Dynamic 的 Eff、Gen、Loc、KR、H、Zero%。增加配对零分 2×2 小面板。其他 selector 的详细分项移交可复现结果文件。 |
| Table 11，P19，315–368 | 高 | 重排 | 新 Table 8。保留两个 held-out split 的 12 条逐模型编辑器结果，吸收 Table 8 的层号。开发集仅给各策略宏平均小面板，保留 ROS 主集结果。 |
| Table 12，P19，377–403 | 中 | 删除完整表，合并 Figure 4 | 保留 GPU 型号、计时协议、是否预加载、edit only 时间和峰值显存。无需再次列出每个方法的三模型六种时间。 |
| Table 13，P20，405–443 | 部分高 | 拆分合并，删除原表 | 保留 Fixed 与 Full 在两个编辑器上的关键 trade-off。保留完整 C2 条件下 contextual ablation 的有限结果。删除原始 swap 的重复表格、缺 137 个端点的 C−last No-Transfer、重复主集 Holm 控制行。 |
| Table 14，P20，445–478 | 极高 | 提升核心，删除原表 | 将 14b 的 40/40 与 Qwen3 规律提升到正文。新机制附表保留六个模型×数据集的层号范围或计数。14a 的方向控制历史比较压缩为一句或删除。 |
| Table 15，P21，491–525 | 中 | 删除原表 | 15a 的完整尺度对照与 Table 19a 重叠。保留 BareOnly 和必要 contextual 对照。15b 的 isotonic、random permutation、平方根深度曲线作为探索删除。 |
| Table 16，P22，537–584 | a、b 高，c 低 | 拆分合并 | 16a 的 Full 与 Simplified 保留主集和十组均值、双向区间。16b 完整保留为失败案例面板。16c LOMO-Depth 整体删除。 |
| Table 17，P23，586–616 | 中高 | 与 Table 18 合并 | 保留不同目标下的 global matching 和 ROME→AE loss。删除不同目标下重复的 Random、observed、shuffled、双向全部中间值。 |
| Table 18，P23，618–646 | 高 | 与 Table 17 合并 | 保留 CF Static−Fixed、ZsRE Static−Dynamic 和 Static−Random 的关键双向区间。展示 AM4、H3 改变 ZsRE 排序的证据。 |
| Table 19，P24，648–693 | 极高 | 作为统一版本重建 | 19a 为尺度结果唯一权威底表。19b 的主均值已进入 Table 2，附录只留均值区间、共享策略与 Full 的差值和 W/T/L。删除重复 Fixed 与 Static-CT 明细。 |

### 5.7 建议重建后的附录目录

建议合并为四个附录章节、七至八张高价值附表和一张效率图。允许根据浮动体最终编译进行细调。

**Appendix A — Editor Responses and Layer Selection**

- ROME、r-ROME、single-layer AlphaEdit 的输入因子、尺度和有效性条件。
- 两个探测器、稳定排序、并列规则以及投票。
- 短的 permutation 上界和 within-relation 期望。
- 不再重复正文完整的局部公式推导。

**Appendix B — Experimental and Statistical Protocols**

- 模型、编辑参数、筛选规则、参考集构造和 baseline 配置。
- 保留 GPT-J 的事后选择说明和历史结果。
- 统一独立请求、模型资格掩码、重选、双向 bootstrap 和 Holm 家族。
- ROS 的实际定义。

**Appendix C — Additional Evidence for Layer Reuse**

- 新 Table 4，跨编辑器 LORO transfer。
- 新 Table 5，按编辑器和方法的 shuffle 及关系内对照。
- 新 Table 6，层分数与行为、深度残差。

**Appendix D — Held-out Evaluation and Controls**

- 新 Table 7，分项结果与零分变化。
- 新 Table 8，逐模型、逐编辑器及主要选择层。
- 新 Table 9，十组共享策略、置信区间与稳定投票失败案例。
- 新 Table 10，尺度、方向、候选限制与简化方法。
- 新 Table 11，改变结论的目标敏感性对照。
- Figure 4，效率与必要的内存说明。

**新 Table 9 的 ZsRE 个案面板建议**：

| Layer | Main votes /20 | Additional votes /200 | Mean proxy | Gen | Prefix Loc | H | Zero% |
|---|---:|---:|---:|---:|---:|---:|---:|
| L1 | 3 | 60 | 1.579 | .640 | .268 | .232 | 72.5 |
| L2 | 3 | 24 | 1.563 | .715 | .278 | .249 | 71.0 |
| L5 | 0 | 4 | 1.300 | .735 | .243 | .239 | 71.5 |
| L23 | 5 | 20 | 1.325 | .775 | .548 | .487 | 46.0 |

Mean proxy 明确来自追加 200 个 reference prompts。真实行为来自 200 个 held-out edits，两个 200 含义不同。L23 是主集的 plurality winner，5/20 没有达到严格多数。

**新 Table 10 的组织**：

- Panel A 使用现 Table 19a 的九组统一对照，保留 dataset、candidate set、Key-R、Key-AE、MeanSc、Full、scale contrast CI。其余两种方向差值统一放一句总结。
- Panel B 使用现 Table 14b 的六行选择行为，删去 SD、独立 p 值及 W/T/L 的重复展示。
- Panel C 保留现 Table 16a 的六组合 Full 和 Simplified。只要四行，即 CF/ZsRE 的主集和十组。主集与十组使用各自正确的不确定性定义。
- 表外短句保留 BareOnly 结果，说明不能只按原始响应从大到小排序。

**新 Table 7 的失败转移面板**：

| Fixed → Static | Static H=0 | Static H>0 | Total |
|---|---:|---:|---:|
| Fixed H=0 | 230 | 84 | 314 |
| Fixed H>0 | 46 | 814 | 860 |
| Total | 276 | 898 | 1,174 |

此处 pooled 为 314/1,174=26.75% 和 276/1,174=23.51%。正文或新附表的六组合宏平均分别为 26.7% 和 23.4%。这两套口径都正确，禁止交叉当作同一分母推导。

### 5.8 页数规划

当前正文为 P1–P8，Limitations、Ethics、References 从 P9 开始，Appendix 已从 P11 L809 开始，持续到 P24。不能将全部后十六页笼统称为附录。

| 部分 | 目标页数及处理 |
|---|---|
| Abstract + Introduction | 约 1.2–1.4 页，保留首图附近的自然过渡。 |
| Related + Formulation | 约 1.0–1.2 页，避免新增符号或文献表。 |
| Empirical Study | 约 2.0–2.2 页，含 Figure 1、2 和 Table 1 的实际浮动空间。 |
| Method | 约 1.3–1.5 页，含 Figure 3。 |
| Evaluation + Conclusion | 约 2.0–2.3 页，含新版 Table 2、3。 |
| 正文合计 | 以实际编译达到 7.8–8.0 页为目标，绝不超过第 8 页。 |
| Limitations、Ethics、References | 预计仍约 2.5–3 页。 |
| Appendix | 由当前约 13.5 页缩至约 6–8 页。 |
| 整份 PDF | 预计约 17–19 页，首选目标 18 页。 |

上述分项是排版预算，并非逐项区间上限可机械相加。Step 2 编译后如剩余超过半栏，优先增加 40/40 的行为解释、恢复编辑器差异的一个实例或放大表格。不要将已删实验塞回。若超出 8 页，依次压缩 Related 的背景引用、§6.3 重复相关系数、§6.2 的 252 组合细节和 Figure caption。

另须执行一次 LaTeX 引用清理，删除或重定向 `tab:app_t3_stability`、`tab:app_restricted_mech`、`tab:app_simplified_full`、`tab:app_control_layers` 等合并后不再存在的引用。正文新表不应残留过期的 Figure 4 或 Table 12 指向。

## 六、必要补充实验判断

**本轮不新增实验。GPU 实验为 0，新增缓存科研分析也为 0。**

本次进行的逐条读取、结果复核、计数和重新计算 H 属于对现有证据的只读核验。没有创建新的实验条件、评价策略或统计推断。

对于审稿人可能坚持的候选实验，我使用以下六个准入问题进行判断。

1. 它是否直接决定论文中心科学主张的真伪？
2. 已有冻结结果是否无法回答该问题？
3. 是否有完整、可比、无缺失的缓存端点？
4. 是否无需额外选择模型、阈值、评分规则或调参？
5. 结果无论正负，是否都会改变正文结论或方法描述？
6. 是否值得占据八页正文中的独立空间，并能替代已有冗余内容？

| 候选项目 | 独立裁决 |
|---|---|
| 补齐 LOMO-Depth | 不满足 1、3 和 6。删除实验，同时取消低成本因子无关深度迁移的主张。 |
| 用 100-request scan 选层后直接测 held-out | 相对于更广泛的监督校准问题有价值，但当前没有必要声称胜过这种有监督试编辑策略。完整端点需另行核实。 |
| 新增 5/10/20 标签部署校准 | 需要选择策略、阈值和外部验证，构成新的研究问题。 |
| 为 AlphaEdit 改 λ 或匹配优化器 | 能回答最终编辑失败原因，当前任务仅解释选择信号。需要更改实验条件。 |
| 独立的更大参考集 | 当前 252 个组合有清晰的条件解释，直接报告即可。新增实验不能仅用已有票数冒充。 |
| 额外 Hase、FiDAL、WilKE 变体 | 当前已有公开协议及必要敏感性。保持研究对象准确比增加临时变体更重要。 |
| 重新汇总 40/40 | 已有输出直接包含全部层号，作为现有表格结果的重新表达，无需新实验。 |
| 诚实呈现简化方法 | 已有所有必要数据。Full−Simplified 的十组双向区间在 CF 为 [−.016,+.003]，ZsRE 为 [−.008,+.018]。利用现有结果足够。 |

不要为了让研究贡献看起来更强而删掉响应尺度的重要性，也不要为遮盖 ZsRE 失败而把它降级成无关域外噪声。两个结果都是论文价值的重要来源。

## 七、Step 2 最重要的八项任务，按预期收益排序

| 排名 | 优先级 | 可执行任务 | 交付验收条件 |
|---:|---|---|---|
| 1 | P0 | 统一论文定位，重写 Abstract、Intro 末段和 Conclusion。 | 三处都能回答层偏好、跨编辑器风险和代理可靠性。没有宣称完整方向不可替代。 |
| 2 | P0 | 重写 Finding 2、Finding 3 和 Empirical→Method 过渡。 | 保留 .475/.472、−.013/+.018、.154→.046、.558→.219 四组高价值结果。明确异质性和推断范围。 |
| 3 | P0 | 重排 Table 2，并据此改写 §6.2。 | ShAE、ShR 两行同时出现。CF 最高值 .676/.668，ZsRE 最高值 .357/.337。正文没有旧的全策略领先说法。 |
| 4 | P0 | 重写 §6.3，重建单一总体 Table 3。 | 正文出现固定最终 AE 的 40/40 规律和 Qwen3 对照，含 CF 与 ZsRE 排除早层后的不同结果。方向、尺度及完整方法的解释一致。 |
| 5 | P0 | 将 ZsRE 稳定投票失败改成主动解释的案例。 | L1 与 L23 的代理和实际结果形成明确反差。投票人数与独立性准确，保留目标敏感性和共享 AE 的较好表现。 |
| 6 | P1 | 合并附录 Tables 13、14、15、16、19，删除未完成探索。 | LOMO-Depth 完整消失，缺 137 个端点的次要条件消失。统一尺度结果只剩一套权威底表，整篇目标约 18 页。 |
| 7 | P1 | 精简 §5.1、§5.3、§6.1、§6.4 和统计协议。 | 无正文并列率、无工程审计口吻。投影定义、打破并列、双向重抽样、模型事后选择和因子构建成本均有准确位置。 |
| 8 | P1 | 优化 Figures 1–3、检查交叉引用并执行正式编译与视觉验收。 | 正文第 8 页内结束；力争自然接近整页。无未定义引用、无溢出、无缩字号或负间距、无错误列最大值、无匿名性破坏。 |

建议 Antigravity 按 1–5 先完成一次连续正文改写，再处理 6–8。不要在改写正文前先做分页微调，否则删表和重排之后会重复劳动。

**Step 2 必须执行的最终阅读测试**：只读题目、摘要、Figure 1–3、Table 1–3 和 Conclusion，检查能否独立回答六个问题。为什么研究层复用？Shuffle 保留了什么？何种迁移最危险？OpRank 如何在答案拟合前工作？尺度到底提供什么信息？ZsRE 为什么说明投票一致性不足以判断编辑质量？这六个答案都能从正文清楚获得之后，再结束本轮。

## 八、成熟资产保护提醒与最终判断

### 8.1 绝对冻结

- `paper_ACL/acl.sty`。
- `src/locweak/phase21_oprank/oprank_frozen.py`。
- 现有 `multibank_manifest.json`。
- 现有主方法评分与投票规则、参考集划分、实验数据、评价目标及实际进行过的统计检验家族。

本次没有修改上述任何文件，也没有写入其他文件。

### 8.2 不要因为追求故事感而损坏的方法学资产

1. 完整的 100 请求 × 2 编辑器 × 98 层结果矩阵，以及逐条恢复原始权重的设计。
2. 逐编辑计算 H、再进行求平均的定义，任何一项为零则 H=0。
3. Frequency-preserving shuffle 的精确期望、layer preference 与 request matching 的区别，以及 static oracle 的样本内上界。
4. Dynamic Oracle 的 .784 与 Static Oracle 的 .620。它们明确表明未来的动态定位仍有研究空间。
5. Finding 3 的模型差异。Qwen3 是有解释价值的正面边界，不能因其不符合总体趋势而弱化或删除。
6. 公式 (6)–(10) 的数学连贯性、响应尺度歧义、前缀探测直觉、Spillover 的绝对值及离线投票的定义。
7. 主集与追加集分开报告、保持测试请求不变、六组合等权以及模型资格掩码。
8. 主方法 Full 与简化对照的身份。不得以额外参考集的结果事后选择新主方法。
9. 对应完整候选掩码的统一尺度对照。九个单元均已验证，mask discrepancy 为 0，缺失端点为 0。
10. ZsRE 的负结果、共享 AE 的较好表现、r-ROME 的负结果、模型选择历史及 H 对 locality 的依赖性。
11. Ferrari 案例、Figure 2 左侧交换示意、Figure 3 的静态和动态具体例子，以及当前匿名 ACL 版式。

### 8.3 禁止出现的八类升级性误写

| 不应使用的主张 | 对应准确表述 |
|---|---|
| Dynamic localization is unnecessary. | The tested selectors show a small pooled matching effect, with substantial variation across editors. |
| Editor-specific layers always outperform shared layers. | Transferring ROME-selected layers can harm AlphaEdit, while sharing AlphaEdit's choices can be competitive. |
| The projected direction explains why AlphaEdit fails early. | Response scale changes which layers the selector chooses under a fixed final editor. |
| The simplified method is statistically equivalent to Full. | The two-way intervals for their average differences include zero. |
| The simplified AlphaEdit selector requires no editor factors. | Its layer scales are estimated from AlphaEdit responses on the reference prompts. |
| The 252 combinations independently replicate the failure. | All overlapping five-set combinations of the existing votes select the same layer. |
| OpRank-Static wins on ZsRE. | The main-set result exceeds Fixed, while sharing AlphaEdit's layer gives the highest score in the reported policy comparison. |
| The method has negligible end-to-end cost. | Offline selection removes repeated localization after setup, with factor construction excluded from the timing. |

### 8.4 最终导师意见

我建议这一轮停止扩张实验。现稿最值得发表的发现已经具备完整证据链，尤其是可复用的 shuffle 诊断、跨编辑器早层迁移损失、响应尺度控制下的模型依赖选层行为和 ZsRE 的稳定错误选择。

建议所有参与 Step 2 的改写者共同记住下面这段英文。它代表论文应有的最终科研形象。

> Our experiments reveal a distinction between finding layers that work across requests and matching layers to individual edits. OpRank turns this distinction into an offline selection procedure. Its controls show how much an editor's response scale can tell us about which layers to avoid. The ZsRE results also reveal where this information falls short: a selector can agree on a layer and still produce poor edits.

最重要的工作是让读者在第 4 页产生一个值得寻找答案的问题，在第 5–6 页看到一个自然的方法，在第 7 页理解它的实际收益与边界，在第 8 页获得一个比方法名称更值得记住的科研发现。

**仍需在下一阶段验证的事项**：本轮严格只读，未生成修改后 PDF，因而不能承诺重构后恰好 8.00 页，也没有对新 LaTeX 片段执行编译。当前页面定位、结果数据及文字问题均已按现稿核对。最终排版和新增交叉引用需要由 Step 2 在不改变三个冻结文件的前提下实测。
