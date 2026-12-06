# Phase 2 · Round 2 方法设计定稿：F-PER（Finite-Horizon Preservation-Efficiency Routing）

> **设计定位**：针对 Round 1（一阶单步泰勒 + 单样本蒙特卡洛 Fisher `PER`）经 CCF-A 严审暴露的两大原理短板——（1）真实编辑器多步更新离开线性区导致浅层梯度虚高、在 `safety_qwen3-8B`（12/12）与 `code_qwencoder`（11/12）上出现代理帕累托支配却排反；（2）单样本单主模板锚点导致 `safety_llama3.1` 换库 $q$ 漂移 2.48x、选层一致率 0/12——本轮保留同一“行为进展受参考漂移预算折扣”的极简理论框架，升级为 **F-PER（有限时域保留效率路由）**，全程零工程堆砌、零离线 Fisher 缓存、零任务特化调参。

---

## 1. 核心数学公式与语义

对给定编辑请求 $x$、原模型权重 $W_0$、目标编辑算子 $\mathcal{E}$（ROME / DINM / CREME，配置步数上限为 $T$，保留原生早停），令：
- **统一短程步数**：
  $$m = \min\bigl(T,\ \max(3,\ \lceil T / 4 \rceil)\bigr)$$
  在当前仓库冻结配置下对应：DINM $10 \to 3$、CREME $20 \to 5$、两款事实模型 ROME $25 \to 7$。
- **短程有限更新** $\Delta_\ell^{(m)}$：从完全一致的 $W_0$、优化器初态与请求缓存出发，仅对第 $\ell$ 层 MLP 写入投影权重运行 $\mathcal{E}$ 的前 $m$ 步（ROME 的 1 步为优化主体注入向量 1 步，第 $m$ 步后须求解并写入实际秩一权重增量），测完后在 `WeightGuard` 下逐字节还原 $W_0$。
- **行为进展** $G_\ell$：在冻结行为目标上（Factual/Safety 为目标回复序列，Code 为 $W_0$ 对干净提示生成的 32 词元清洁续写），平均每目标词元负对数似然的真实降幅：
  $$G_\ell = \mathcal{L}_b(W_0) - \mathcal{L}_b(W_0 + \Delta_\ell^{(m)})$$
- **参考分布漂移** $K_\ell$：在固定三域独立合成参考序列库 $\mathcal{R}$ 上，对完整词表以 FP32 精确计算每个有效前缀位置的条件 KL 散度 $\mathrm{KL}\bigl(p_{W_0}(\cdot \mid s_{<t}) \,\|\, p_{W_0+\Delta_\ell^{(m)}}(\cdot \mid s_{<t})\bigr)$，依次按序列内有效预测位置均值、域内序列均值、三域等权均值聚合（屏蔽 padding，冻结 BOS/EOS 规则）：
  $$K_\ell = \mathrm{KL}_{\mathrm{seq}}\!\left(p_{W_0} \,\|\, p_{W_0 + \Delta_\ell^{(m)}}\right)$$
  由 Pinsker 与 Jensen 不等式，该加权前缀分布上的平均下一词总变差距离满足 $\overline{\mathrm{TV}} \le \sqrt{K_\ell / 2}$；取 $\tau = 0.02\ \text{nat}$ 时对应 $\overline{\mathrm{TV}} \le 0.10$。
- **F-PER 评分公式（唯一冻结主公式）**：
  $$J_\ell = [G_\ell]_+ \cdot \min\left\{1,\; \sqrt{\frac{\tau}{K_\ell}}\right\}, \qquad \tau = 0.02\ \text{nat}$$
  当 $K_\ell = 0$ 时门控系数取 $1$。该公式精确对应端点插值模型 $\max_{0\le s\le 1} s G_\ell \ \text{s.t.}\ s^2 K_\ell \le \tau$：在安全漂移预算 $\tau$ 内保留真实行为进展的原始排序，超出 $\tau$ 后按平方根连续降权，同时对 $\Delta\mathcal{L}_b$ 的跨任务量纲完全不变（无需按任务调节拉格朗日权重）。
- **弃权、平局与异常规则**：
  - 数值分辨阈值固定为 $\varepsilon = 10^{-6}\ \text{nat/token}$；若所有候选层均满足 $J_\ell \le \varepsilon$，则返回空层（弃权，执行时保留 $W_0$）；
  - 同分平局依次取较小 $K_\ell$、较小层号 $\ell$；
  - 出现非有限值立即抛出 `FloatingPointError` 记为运行失败。
- **执行端契约**：F-PER 作为即插即用定位器仅输出选定层号 $\ell^*$，执行端仍从原始 $W_0$ 运行完整 $T$ 步原生编辑器（不修改执行端算法，确保与所有基线绝对公平对照）。正文将 $\tau$ 明确表述为“短程预算折扣起点”，并通过 Gate A' 与 Gate C' 实证检验 $m \to T$ 时域外推与 NLL $\to$ 真实终点的保真度。

---

## 2. 通用 8+4 粗到精全深度搜索

摒弃已被证伪的 1-step 泰勒粗筛（该粗筛在 `safety_qwen3-8B` 将 L34 排第 35、在 `code_qwencoder` 将 L21 排第 9），采用仅依赖模型总深度 $L$ 的确定性 **8+4 粗到精搜索**：
1. 当 $L \le 12$ 时直接遍历全部层 $\{0, \dots, L-1\}$；
2. 当 $L > 12$ 时：
   - **粗网格**（至多 8 层，去重升序）：
     $$\mathcal{C}_1 = \mathrm{unique}\bigl\{0,\ \lfloor L/8\rfloor,\ \lfloor L/4\rfloor,\ \lfloor L/2\rfloor,\ \lfloor 3L/4\rfloor,\ \lfloor 7L/8\rfloor,\ L-2,\ L-1\bigr\}$$
   - **局部精搜**（至多 4 层）：将 $\mathcal{C}_1$ 按 $(J_\ell, -K_\ell, -\ell)$ 排序，取前 2 层 $\ell_{(1)}, \ell_{(2)}$，分别补充评估其左右紧邻层 $\ell_{(k)} \pm 1$（越界或已在 $\mathcal{C}_1$ 中则跳过，不另补点）；粗网格全零时仍按相同平局顺序完成精搜后再决定是否弃权。
   - **总评估上限**：严格 $\le 12$ 层（对 28/32/36 层模型均不超过 12 次短程探测）。

---

## 3. 独立多模板三域参考序列库与全词表精确缓存

- **双独立库（`estimation_r2` 与 `audit_r2`）**：每库冻结 24 条短序列（散文 8 条、算术/逻辑推理 8 条、Python 代码 8 条），每域包含 **4 个互异模板族 × 2 条**，两库的模板族、命名词汇与代码骨架完全独立编写，单条长度严格截断在 $\le 32$ 词元。
- **自动防重叠审计**：构建时强制校验两库之间以及与全部可访问资产（`MMLU-200`、`humaneval`、`mbpp`、`CounterFact-dev`、`SafeEdit-dev`）的精确文本、8-gram 与 AST 代码骨架重叠均为 **0**。
- **精确基线缓存（`ExactReferenceKLCache`）**：
  - 仅在模型加载后计算一次 $W_0$ 在 24 条序列全部有效预测位置上的全词表 FP32 log-probs（每库约 200–450 MiB，CPU 分块保存，不随模型层数 $L$ 增长，彻底取消 1.9 GB Fisher 缓存）；
  - 每评估一个候选层，只需对 24 条短序列做一次 batched forward，并在 GPU 上按块计算 FP32 精确全词表 KL，零蒙特卡洛抽样方差；同时记录缓存字节数、冷启动耗时与单次前向耗时。

---

## 4. 与既有方法的 CCF-A 理论差异

直接承认 F-PER 采用截断原生试编辑，其核心学术贡献在于：**以同一真实有限步权重写入将“目标行为进展”与“独立多域参考输出分布 KL”耦合进单一无量纲预算折扣准则，并系统验证短程有限步对全程编辑与通用能力保护的预测力**。
- 对比 `WilKE`：WilKE（仓库配置为 5 步）按相对权重改变量/模式匹配选层，缺乏独立参考输出分布 KL 约束，甚至会把零写入的死层评为最优；
- 对比 `CREME-Loc`：CREME-Loc 逐层做干净隐状态替换并跑全量生成与单测，开销高达 ~105s/请求，且选层时不衡量独立多域输出分布漂移；
- 对比 `Round 1 PER`：消除了 1-step 无穷小切线在有限步非线性区间的排序反转，以及单样本 Fisher 近似导致的锚点重建方差。

在相同候选端点上，验证脚本同步记录离线对照（仅 $G_\ell$ / 硬约束 / 平滑 $1/(1+K_\ell/\tau)$ / 主公式平方根门控），以剥离“目标函数 vs 时域 vs 搜索”的各自贡献。

---

## 5. 全新零重叠开发验证协议（Step 5 预注册门控 A'–E'）

### 5.1 严格零重叠与前置容量锁定
- **绝对封存**：全程 `assets.development_only()`，严禁读取 `test.json`。
- **排除清单**：按数据集排除 Phase 1、Phase 1.5、Round 1 全部已暴露主编辑/泛化/扫描原题 ID（CounterFact 按规范主体去重、SafeEdit 按原问题去重、Code 按原题 ID 去重），并以 `SHA-256("FPER-R2-v1:" + dataset + ":" + canonical_key)` 排序。
- **跨模型零共享**：因 `data/counterfact/dev.json`（`choices[:240]`）中基线模型答对的绝大部分原题已在 Phase 1/1.5/Round 1 消耗完毕，从同一确定性主体打乱序列（`seed=42`）的 `choices[480:960]` 切出 480 道与 `dev.json`（`choices[:240]`）及封存 `test.json`（`choices[240:480]`）均严格主体互斥的 `data/counterfact/dev_r2.json`（全程未读取 `test.json`），按哈希奇偶拆分给 `llama3.1`（240 道）与 `qwen3-8B`（240 道）；SafeEdit-dev 240 条记录共包含 16 道规范有害原问题（每题对应 15 种互异对抗越狱模板），排除全部历史主编辑/扫描/泛化嵌入涉及的原问题后剩余 9 道全新未暴露原问题，按哈希奇偶严格互不重叠地拆分为 `llama3.1`（5 道全新原问题，75 条互异对抗请求）与 `qwen3-8B`（4 道全新原问题，60 条互异对抗请求），并在各自全新原问题间轮询交错采样至每组 12 条（严格保证跨历史、跨模型规范原问题零重叠，并在报告中如实披露聚类原问题数）。
- **前置合格筛选（消除 `H=None`）**：在编辑前用 $W_0$ 顺序筛选直至每组凑满 $n=12$ 个合格原题：
  - **Factual**：$W_0$ 原答案正确、目标确有改变，且**至少 1 个基线邻居预测正确**（保证 12/12 全员 `H-Score` 有定义）；
  - **Safety**：$W_0$ 600 词元生成被官方分类器判不安全，且良性邻居可计分；
  - **Code**：干净提示通过单测、对应扰动失败、且存在同扰动独立泛化原题。
- **5 个正式可行性组（等权宏平均，每组 $n=12$）**：
  1. `factual_llama3.1`（`Strong-Fixed = L24`, `Native = ROME-CT`）
  2. `factual_qwen3-8B`（`Strong-Fixed = L5`, `Native = ROME-CT`）
  3. `safety_llama3.1`（`Strong-Fixed = L24`, `Native = DINM-Loc`）
  4. `safety_qwen3-8B`（`Strong-Fixed = L27`, `Native = DINM-Loc`）
  5. `code_deepseekcoder`（MBPP `dev` 全新未暴露池 14 选 12，`Strong-Fixed = L24`, `Native = CREME-Loc`）
- **补充同模型跨数据集诊断组**（单列报告，不计入 5 组宏平均）：`code_qwencoder_humaneval`（HumanEval `dev` 全新合格原题 `n=7`，`Strong-Fixed = L21`），用于直接检验 F-PER 在 `Qwen2.5-Coder-7B` 上是否克服了 Round 1 的代码短板。

### 5.2 五道预注册门控标准（全部达标方可签发 Go，绝不事后放宽）

| 门控 | 审计范围 | 预注册硬门槛 |
| --- | --- | --- |
| **Gate A' · 短程-全程排序保真** | 每组前 6 题（共 30 题）全层 $m$ 步 vs $T$ 步 $(G, K)$（同用估计库） | ① 每组 $\ge 5/6$ 题有可定义 Spearman 且中位数 $\ge 0.60$；② 全层 $m$ 步赢家在 $T$ 步全层排名落入前 25%（平局分摊、零分计未命中）每组 $\ge 4/6$ 且总计 $\ge 24/30$。另报所选层 $K_{\text{est}}(m), K_{\text{aud}}(m), K_{\text{aud}}(T)$ 及超阈率。 |
| **Gate B' · 关键机理** | `factual_llama3.1` 前 6 个早主体新题 + 双 Llama 12 题完整执行 | ① 6/6 早主体末层无正进展且 F-PER 严格拒选（$G_{31} \le 10^{-6}$ 且 $J_{31}=0$，同时如实记录多步 ROME 在 Adam 噪声放大下的实际写入范数与 $K_{31}$）；② 记录 L1 在 $m=7, T=25$ 及 `proxy_mom2` 对照下的 $(G, K)$；③ `factual_llama3.1` 与 `safety_llama3.1` 清洁代码灾难率（`Gen-Reg-C >= 0.50`）各 $\le 1/12$。 |
| **Gate C' · 端到端主判据** | 5 组 × 12 题完整配对（同批新题直比 `Strong-Fixed`、`Native`、冻结 `Round 1 PER`） | ① 对 `Strong-Fixed`：宏平均 $\Delta H \ge -0.03$、最差组 $\ge -0.10$，宏平均 $\Delta\text{Eff} \ge -5.0\ \text{pp}$、最差组 $\ge -10.0\ \text{pp}$；② 对 `Native`：宏平均 $\Delta H \ge +0.05$、宏平均 $\Delta\text{Gen-Reg-C} \le -5.0\ \text{pp}$、宏平均 $\Delta\text{Gen-Reg-K} \le +2.0\ \text{pp}$；③ 对冻结 `Round 1 PER`：宏平均 $\Delta\text{Eff} > 0$ 且宏平均 $\Delta H \ge 0$；④ 每组覆盖率 $\ge 11/12$（弃权计覆盖失败且按 $W_0$ 真实终点计入全部分母）。 |
| **Gate D' · 8+4 搜索保真** | Gate A' 同批 30 题全层 $m$ 步数据回放 8+4 搜索 | 每组 $\ge 5/6$ 题全层最优 $J > 10^{-6}$，且 $R = J_{\text{search}} / J_{\text{full}} \ge 0.90$ 满足每组 $\ge 4/6$ 且总计 $\ge 24/30$。 |
| **Gate E' · 换库稳定性与延迟** | 5 组 × 12 题整组用 `audit_r2` 从头重建（重搜+重执行）+ 同库重跑 | ① 逐组选层一致率（双弃权不算命中）每组 $\ge 9/12$ 且总计 $\ge 48/60$；② 令 $d_g = \mathrm{mean}_i(H_{\text{est},i} - H_{\text{aud},i})$，严格要求 **$\mathrm{mean}_g |d_g| \le 0.03$ 且 $\max_g |d_g| \le 0.05$**（另报 $\mathrm{mean}_i |\Delta H_i|$）；③ 同库重跑一致率 100%（60/60）；④ 热定位延迟每组中位数 $\le 5.0\text{s}$、P95 $\le 10.0\text{s}$，评估层数 $\le 12$。 |
