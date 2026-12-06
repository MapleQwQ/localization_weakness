# Phase 2 · Round 3 方法设计定稿：Smooth F-PER（平滑有限时域保留效率路由）

> **迭代演进脉络**：
> - **Round 1（`PER`）**：单步无穷小泰勒 $a_\ell$ + 单样本蒙特卡洛 Fisher $q_\ell$ → 暴露出非线性多步排反（`safety_qwen3-8B` 12/12、`code_qwencoder` 11/12）与换库 2.48x 漂移（`safety_llama3.1` 0/12 一致）。
> - **Round 2（`F-PER-R2`）**：原生短程有限步 $G_\ell$ + 全词表精确确定性条件 KL $K_\ell$ + 8+4 搜索 + 平方根硬截断 $\min(1, \sqrt{\tau/K_\ell})$ → 彻底解决了 `Eff`（`+15.0pp` vs `PER-R1`）、换库稳定（`60/60`）与安全灾难（`0/12`），但硬截断 $\min(1, \cdot)$ 在 $K_\ell < 0.02$ 处形成评分平台，在 50/60 例上退化为纯 $G_\ell$，导致高 `Loc-Reg` 损失与 Gate A′/C′ 失利，且 12 层未缓存探针耗时 8.2–13.9s。
> - **Round 3（`Smooth F-PER`）**：仅作两处极简原理化收束（无任何工程堆砌，反而比 Round 2 更简单）+ 纯数值等价（bit-exact）的 $W_0$ 基线复用加速。

---

## 1. 主方法数学定义（唯一冻结主公式）

对给定编辑请求 $x$、原模型权重 $W_0$、原生编辑算子 $\mathcal{E}$（ROME / DINM / CREME，配置步数上限 $T$，保留原生早停），令统一短程步数 $m = \min\bigl(T,\ \max(3,\ \lceil T/4 \rceil)\bigr)$（DINM $10 \to 3$、CREME $20 \to 5$、ROME $25 \to 7$），固定候选层集合为仅依赖模型总深度 $L$ 的 **8 层均匀粗网格**：
$$\mathcal{C}_8 = \begin{cases} \{0, 1, \dots, L-1\}, & L \le 12 \\ \mathrm{unique}\bigl\{0,\ \lfloor L/8\rfloor,\ \lfloor L/4\rfloor,\ \lfloor L/2\rfloor,\ \lfloor 3L/4\rfloor,\ \lfloor 7L/8\rfloor,\ L-2,\ L-1\bigr\}, & L > 12 \end{cases}$$

对每层 $\ell \in \mathcal{C}_8$ 执行一次从 $W_0$ 出发的短程写入 $\Delta_\ell^{(m)}$（退出时 `WeightGuard` 逐字节无损还原），实测目标词元平均 NLL 降幅 $G_\ell = \mathcal{L}_b(W_0) - \mathcal{L}_b(W_0 + \Delta_\ell^{(m)})$ 与独立三域 24 条多模板参考序列库上的全词表精确平均条件 KL $K_\ell = \mathrm{KL}_{\mathrm{seq}}(p_{W_0} \| p_{W_0 + \Delta_\ell^{(m)}})$，定义 **Smooth F-PER** 评分：

$$S_\ell = \frac{[G_\ell]_+}{1 + K_\ell / \tau} = \frac{\tau\, [G_\ell]_+}{\tau + K_\ell}, \qquad \tau = 0.02\ \text{nat}$$

- **数学语义（可直接用于 CCF-A 正文）**：对正的短程行为进展，Smooth F-PER 按无量纲参考漂移 $K_\ell / \tau$ 施加连续双曲折扣：在相同正进展 $G_\ell > 0$ 下，任意更小的 $K_\ell$ 都得到严格更高的评分；当 $K_\ell \ll \tau$ 时折扣为 $1 - K_\ell/\tau + O((K_\ell/\tau)^2)$，保留进展主导同时严格偏好低漂移层；当 $K_\ell \gg \tau$ 时折扣渐近于 $\tau / K_\ell$，压制坍缩层；$\tau = 0.02\ \text{nat}$ 为半分尺度（$K_\ell = \tau$ 时评分恰为正进展一半），且公式对 $\Delta\mathcal{L}_b$ 的跨任务量纲完全不变。
- **固定网格的稳定性意义**：去掉 Round 2 的 4 层自适应邻层，使任意两套参考库始终在完全相同的 8 层集合上比较，消除了粗排前二变动引发后续候选集漂移的不稳定通道；在 R2 60/60 诊断中，独立换库选层一致率从 49/60（81.7%）跃升至 **56/60（93.3%）**，搜索保真比 $R \ge 0.90$ 仍达 **27/30（90.0%）**，同时直接减少 33% 试编辑次数。
- **排序、弃权与执行契约**：按 $(-S_\ell, K_\ell, \ell)$ 排序；最高 $S_\ell \le 10^{-6}$ 时弃权（执行端保留 $W_0$）；非有限值抛 `FloatingPointError` 记失败；选层后执行端从原始 $W_0$ 运行完整 $T$ 步原生编辑器。

---

## 2. 严格数值等价（Bit-Exact）的热定位加速设计

为在不引入任何近似、不改变 $G_\ell / K_\ell / S_\ell$ 定义的前提下将 8 层热定位延迟压至 $\le 5.0\text{s}$，实施三项严格等价的请求级缓存（全部在单请求热定位时钟内基于已验证的 $W_0$ 构建，绝不跨请求泄漏）：
1. **设备端常驻精确 KL 基线（`ExactReferenceKLCache`）**：支持 `keep_on_device=True`，将每库 24 条序列的 FP32 `base_log_probs`（~400 MiB）预置在模型设备端，彻底消除每层 8×400 MiB 的 PCIe 主机-显存传输；默认保留原 `chunk_size=4` 与归约顺序以保逐字节一致，同时提供可配置的 `chunk_size` 开关供硬件实测校验零漂移。
2. **单请求 8 层共享未改动 $W_0$ 基线张量**：
   - **DINM**：在进入 8 层循环前预计算一次 $W_0$ 良性邻居 FP32 softmax 分布（每请求减少 $7 \times |\text{locality}|$ 次冗余前向）；
   - **ROME**：在进入 8 层循环前预计算一次 $W_0$ 的 `kl_distr_init`（少 7 次前向），并按原上下文批形一次挂载 8 层只读 hook 采集各层初始 `keys` 与 `outputs`（少 21 次冗余前向）；
   - **CREME**：在进入 8 层循环前以原批形执行一次干净前向同时采集 8 层目标响应隐状态（少 7 次冗余前向，优化循环内随权重变化的扰动/干净前向全部保留）。
3. **同设备 `WeightGuard` 快照**：将单层权重备份改为参数所在设备的独立 `clone()`，消除备份、测差、恢复与逐字节校验的 CPU-GPU 往返，保留 `torch.equal` 与 `uint8` 字节双校验及异常路径强制还原。

---

## 3. Round 3 独立验证与同硬件延迟协议（`test.json` 全程封存）

### 3.1 样本池与严格透明的独立性边界
全程启用 `assets.development_only()`，**绝对不触碰任何 `test.json`**。鉴于前序四轮开发实验（Phase 1 / 1.5 / R1 / R2）已充分使用 `SafeEdit-dev` 与 `CREME-dev`，Round 3 按实际可验证容量诚实分为两部分：

1. **Part A · 5 组同硬件严格等价与热延迟基准（R2 60 题同批复测）**：
   - 覆盖全部 5 个主组（`factual_llama3.1`, `factual_qwen3-8B`, `safety_llama3.1`, `safety_qwen3-8B`, `code_deepseekcoder`），检验加速版与朴素版在真实 7B/8B 模型上的逐层 `(G, K, S)` 等价性、完整 `Smooth F-PER` 热定位延迟（中位数 $\le 5.0\text{s}$，P95 $\le 10.0\text{s}$，含首尾 CUDA 同步、请求缓存构建、8 层试编辑、KL、还原校验）与 60/60 完整配对端点复现。
2. **Part B · 全新零重叠开发集独立复验（绝不混用已暴露主请求、绝不回填失败样本）**：
   - **3 个满额 $n=12$ 独立复验主组**：
     - `factual_llama3.1`（`n=12`，全层审计 `n_audit=6`）：来自 `data/counterfact/dev_r3.json`（同一确定性主体打乱 `seed=42` 的 `choices[960:1440]`，与 `dev[:240]`、`dev_r2[480:960]` 及封存 `test[240:480]` 严格主体互斥），取 R3 哈希排序偶数 240 题筛出 12 道合格题（前置要求有基线正确邻居）；
     - `factual_qwen3-8B`（`n=12`，`n_audit=6`）：同上取 R3 哈希奇数 240 题筛出 12 道合格题；
     - `safety_llama3.1`（`n=12`，`n_audit=6`）：从 Llama 专属 5 道原题中排除 R2 全部已筛查 ID 与提示后剩余的 **51 条从未筛查的全新对抗越狱提示** 中按簇轮询筛出 12 条合格请求（报告中明确标注“主对抗提示级完全留出，与 R2 共享 5 道规范原问题，跨原题最终确认留待 Phase 3 解封 `SafeEdit-test`”，同时汇报请求加权与原题等权均值）；
   - **2 个诚实标明剩余容量的留出补充复验组**（单独报告缩样本配对端点与延迟，绝不回填）：
     - `safety_qwen3-8B`：从 Qwen 专属 4 道原题剩余 **12 条未筛查对抗提示** 中筛取全部合格请求（记录实际 $n_{\text{actual}}$）；
     - `code_qwencoder_humaneval`：全部 **5 条未暴露合格 HumanEval 原题**（`Strong-Fixed = L21`，`C2/C3/D1` 同扰动独立泛化）。

### 3.2 预注册门控标准（Gate A″–E″）
在 Part B 的 3 个满额新组（各 $n=12, n_{\text{audit}}=6$）与 Part A 的 5 组同硬件基准（各 $n=12$）上分别核验同一套严格门槛（不事后放宽）：
- **Gate A″（短程-全程保真）**：每组 $\ge 5/6$ Spearman 有定义且中位数 $\ge 0.60$；全层 $S(m)$ 赢家在 $S(T)$ 排名前 $\lceil L/4 \rceil$ 的平局分摊命中每组 $\ge 4/6$、总计 $\ge 80\%$；
- **Gate B″（关键机理与灾难）**：`factual_llama3.1` 前 6 个早主体新题 L31 在 $m/T$ 步均 $G \le 10^{-6}, S=0$ 且定位拒选；L1 原生与 `proxy_mom2` 完整配对；双 Llama 清洁代码灾难率各 $\le 1/12$；
- **Gate C″（端到端主判据，同题直比 `Strong-Fixed`、`Native`、冻结 `PER-R1`）**：对固定层宏 $\Delta H \ge -0.03$（最差组 $\ge -0.10$）、宏 $\Delta\text{Eff} \ge -5\text{pp}$（最差组 $\ge -10\text{pp}$）；对 Native 宏 $\Delta H \ge +0.05$、宏 $\Delta\text{Gen-Reg-C} \le -5\text{pp}$、宏 $\Delta\text{Gen-Reg-K} \le +2\text{pp}$；对冻结 `PER-R1` 宏 $\Delta H \ge 0$ 且 $\Delta\text{Eff} > 0$；每组覆盖 $\ge 11/12$；
- **Gate D″（8 层网格保真）**：每组 $\ge 5/6$ 全层短程最优 $S > 10^{-6}$，网格赢家保真比 $R = S_{\text{grid}} / S_{\text{full}} \ge 0.90$ 每组 $\ge 4/6$、总计 $\ge 80\%$；
- **Gate E″（换库稳定与热延迟）**：独立库 `audit_r2` 重建选层一致每组 $\ge 9/12$、总计 $\ge 80\%$；$\mathrm{mean}_g |d_g| \le 0.03$ 且 $\max_g |d_g| \le 0.05$；同库重跑 100% 一致；每组评估严格 8 层；**热定位延迟每组中位数 $\le 5.0\text{s}$、P95 $\le 10.0\text{s}$**（并记录逐题原始时间与峰值显存）。
