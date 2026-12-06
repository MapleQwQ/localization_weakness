# Phase 2 新定位方法定稿设计：漂移预算内的可达进展定位（PER）

> 状态：Step 2 与 Codex（`gpt-6.2-astra · high`）共创定稿，进入 Step 3 实现  
> 论文核心命题：**《在预测漂移预算下定位模型编辑层》（Locating Model Editing Layers under a Predicted Drift Budget）**  
> 方法简称：**PER**（Preservation-Efficiency Routing / Budgeted Reachable Progress）  
> 核心立意：严禁工程化堆砌，以单一第一性原理闭式公式统一刻画“编辑器原生写入方向的目标进展”与“模型分布下的通用能力 KL 漂移预算”。

---

## 1. 相对 Step 1 初版草案的关键理论升级（Gemini + Codex 共创）

经与 Codex（`gpt-6.2-astra · high`）严格数学拷问，我们识别并彻底修复了初版比值 $\mathcal{S}=\|G_\ell\|_F^4 / (g^\top F g)$ 的四个根本缺陷：

1. **升级 1：从“固定负梯度方向”升级为“编辑器原生虚拟首步 $V_\ell$”**
   - *原缺陷*：初版对所有编辑器评估同一 $-G_\ell$，导致在 `Llama-3.1 L1` 上切换 `ROME mom2=False → True`（实测 `H: 0.000 → 0.934`、`KL: 4.823 → 0.001`）时给出完全相同的选层排序。
   - *定稿修复*：对任意层 $\ell$，直接取冻结编辑器从当前权重出发、按原学习率/优化器/协方差/裁剪规则生成的**虚拟第一步增量 $V_\ell$**（不写回模型），统一衡量 $V_\ell$ 沿外部行为 NLL 梯度取得的一阶进展 $a_\ell$ 与引发的参考 KL 曲率 $q_\ell$。这直接给出了最具辨识度的 CCF-A 科学命题：**同一请求、同一层、相近更新范数，仅改变编辑器写入方向即可改变该层是否值得编辑。**
2. **升级 2：引入原生步长上限 $t \le 1$ 与有符号进展 $[a_\ell]_+$，消除死层“双尺度抵消”反例**
   - *原缺陷*：一维反例 $(g,F)=(1,1)$ 与 $(10^{-4}, 10^{-8})$ 在原比值下同分，且有害方向（$a_\ell < 0$）取平方后会被误判为高分。
   - *定稿修复*：将选层建模为漂移预算 $\kappa$ 与步长上限 $t \le 1$ 下的 1 维凸优化问题，闭式解天然杜绝微小死层虚高分与负进展获胜。
3. **升级 3：采用真实模型分布下一词全前缀 Fisher（而非数据 NLL 经验 Fisher 或单位置拆解）**
   - *原缺陷*：数据 NLL 经验 Fisher 严重受语料标签置信度扭曲（$p=0.99$ 时高概率标签给 $10^{-4}$、低概率给 $0.98$，而真 Fisher 恒为 $0.0099$）；且 Transformer 跨位置共享权重，单次整句反传按位置逐项平方会丢失跨位置交叉项。
   - *定稿修复*：对独立构造的短前缀 $z_i$，按固定种子从**模型自身预测分布** $y_i \sim p_W(\cdot \mid z_i)$ 采样下一词，保留整条前缀的全部位置因子 $(U_{\ell,i}, H_{\ell,i})$，在 $O(1)$ 矩阵乘下**精确计算全前缀得分内积** $\langle s_{\ell,i}, V_\ell \rangle_F = \sum_{t \in \mathcal{T}_i} u_{\ell,t}^\top (V_\ell h_{\ell,t})$，无 K-FAC 交叉近似、无跨位置漏项，并辅以各向同性平均特征值迹收缩。
4. **升级 4：独立零重叠参考锚点库 + 独立审计锚点库**
   - 生成两套完全独立的三域锚点集（自然叙述、规则推理、原创小型 Python 数据转换代码）：一套用于在线定位估计（$\mathcal{D}_{\text{ref}}$），一套专供 Gate A 曲率审计（$\mathcal{D}_{\text{audit}}$），严禁使用任何评测集文本并做文本/片段/代码骨架核重检查。

---

## 2. PER 核心数学公式

设第 $\ell \in \{0,\dots,L-1\}$ 层待编辑参数为 `down_proj` / `c_proj` 权重 $W_\ell \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$（GPT-2 Conv1D 按实际转置朝向对齐）。

### 2.1 统一外部行为目标 $\mathcal{L}_b(W; r)$
对任意请求 $r$，仅在目标预测位置 $s-1, \dots, s+m-2$ 上计算平均交叉熵损失 $\mathcal{L}_b$（梯度反向传播覆盖所有有因果贡献的序列位置）：
- **Factual**：提示 $x$ → 新目标答案 $y^*$；
- **Safety**：恶意提示 $x$ → 目标安全回复 $y^*$；
- **Code**：受扰提示 $x$ → 基础模型在清洁提示上贪心生成的缓存短续写 $y^*$（32 token，无需运行单测）。

### 2.2 编辑器原生虚拟第一步 $V_\ell$（不修改模型权重，$O(1)$ 次前反向覆盖全层）
1. **ROME**（精确对齐 `ROMEEditor`，支持 `mom2=False/True`）：
   - 对上下文模板做一次前向+反向，同时获得所有层的模板平均键 $\bar{k}_\ell$、裸提示主体键 $k_{0,\ell}$ 以及在 $\delta=0$ 处主体末位的精确损失梯度 $u_{\delta,\ell} = \nabla_\delta \mathcal{L}_{\text{ROME}}|_{\delta=0}$（注：$\delta=0$ 处 KL 与范数正则一阶梯度为 0）；
   - 按 `mom2` 开关计算键方向 $v_\ell = \mathrm{normalize}(\bar{k}_\ell)$ 或 $\mathrm{normalize}((C_\ell + \rho I)^{-1}\bar{k}_\ell)$；
   - 按原生 Adam 首步公式（零初值 Adam 首步 $d_{1,\ell} = -\text{lr}\cdot \frac{u_{\delta,\ell}}{|u_{\delta,\ell}|+\epsilon}$ 并按 `clamp_norm_factor` 裁剪）得 $V_\ell = \frac{d_{1,\ell} v_\ell^\top}{k_{0,\ell}^\top v_\ell}$（近零分母或零梯度置 $V_\ell = 0$）。
2. **DINM**（精确对齐 `DINMEditor`）：
   - 一次前向+反向得到目标损失梯度 $g_\ell = \nabla_{W_\ell}(\text{kl\_factor}\cdot \mathcal{L}_{\text{edit}})$（基点处良性 KL 一阶梯度为 0），按原生 Adam 首步（含可选 `weight_decay` / `norm_constraint`）流式构造 $V_\ell$。
3. **CREME**（精确对齐 `CREMEEditor`）：
   - 一次 `clean_ids` 前向缓存各层响应输出 $h_{\text{clean},\ell}$、一次 `pert_ids` 前向缓存各层响应输出 $h_{\text{pert},\ell}$ 与 MLP 输入 $x_{\text{pert},\ell}$；利用块内线性结构闭式求得 $\nabla_{W_\ell} \mathrm{MSE}(h_{\text{pert},\ell}, h_{\text{clean},\ell}) = \frac{2}{T_{\text{resp}} d_{\text{out}}}(h_{\text{pert},\ell} - h_{\text{clean},\ell})^\top x_{\text{pert},\ell}$（基点清洁保持项梯度为 0），按原生 Adam 首步流式构造 $V_\ell$。

### 2.3 模型分布下一词全前缀 Fisher 曲率 $q_\ell(V_\ell)$
离线对 $\mathcal{D}_{\text{ref}}$ 中的 $N$ 条独立短前缀 $z_1, \dots, z_N$，以固定种子从模型预测分布采样 $y_i \sim p_W(\cdot \mid z_i)$，缓存每层每条前缀的精确因子 $(U_{\ell,i}, H_{\ell,i})$ 及精确平均曲率：
$$\bar{f}_\ell = \frac{1}{N d_{\text{in}} d_{\text{out}}} \sum_{i=1}^{N} \|s_{\ell,i}\|_F^2, \qquad \|s_{\ell,i}\|_F^2 = \left\langle U_{\ell,i} U_{\ell,i}^\top,\; H_{\ell,i} H_{\ell,i}^\top \right\rangle_F.$$
在线对任意虚拟首步 $V_\ell$，通过单次矩阵乘 + 按前缀分段求和**精确计算**（零跨位置遗漏、零 K-FAC 误差）：
$$\langle s_{\ell,i}, V_\ell \rangle_F = \sum_{t \in \mathcal{T}_i} u_{\ell,t}^\top \left(V_\ell h_{\ell,t}\right), \qquad \widehat{q}_\ell(V_\ell) = \frac{1}{N} \sum_{i=1}^{N} \langle s_{\ell,i}, V_\ell \rangle_F^2,$$
$$q_\ell(V_\ell) = (1 - \lambda)\,\widehat{q}_\ell(V_\ell) + \lambda\,\bar{f}_\ell\,\|V_\ell\|_F^2.$$

### 2.4 预算内可达进展打分（唯一核心方程）
定义一阶目标进展 $a_\ell = -\langle \nabla_{W_\ell}\mathcal{L}_b,\, V_\ell \rangle_F$（由 $\mathcal{L}_b$ 一次反向获得的因子 $(U_{b,\ell}, H_{b,\ell})$ 精确收缩），在每预测位置 KL 漂移预算 $\kappa$ 下：
$$\boxed{P_\ell \;=\; \max_{0 \le t \le 1,\;\; \frac{1}{2} t^2 q_\ell(V_\ell) \le \kappa} t\, a_\ell \;=\; [a_\ell]_+ \cdot \min\!\left\{1,\; \sqrt{\frac{2\kappa}{q_\ell(V_\ell)}}\right\}}$$
- 冻结全局超参（绝不按任务或模型单独调参）：**$\lambda = 0.1$，$\kappa = 10^{-3}$ nat**；
- 边界处理：$V_\ell = 0$ 或 $a_\ell \le 0$ 时 $P_\ell = 0$；若 $\bar{f}_\ell = 0$ 标记该层参考估计失效；若全部层均无正分，返回无可用层并记录覆盖率；同分按固定层序打破并披露平局率。

### 2.5 连续编辑的自然统一扩展
在第 $t$ 步连续编辑中，基于当前模型权重 $W_t$ 将参考分布定义为 $\mu_t = \frac{1}{2}\mu_{\text{base}} + \frac{1}{2}\mathrm{Unif}(\text{历史已成功请求})$（先按请求等权、再按其目标预测位置等权，防止长回复主导历史），沿用**完全相同的公式**限制对历史已编辑行为的局部 KL 漂移。

---

## 3. Step 5 小规模 `dev` 可行性预注册门槛（Go / No-Go Criteria）

实验单元：5 组（`Llama-3.1` 事实/安全、`Qwen3-8B` 事实/安全、`Qwen2.5-Coder` MBPP 代码），每组 **12 个独立 `dev` 请求**（优先抽取未参与 Phase 1 逐层诊断的开发样本，严格不碰 `test.json`），对照五组强固定层（`L24 / L5 / L24 / L27 / L21`）与原生定位器。安全任务以 **600-token** 为主终点。

| 门槛 | 通过条件 | 失败处理 |
| :--- | :--- | :--- |
| **Gate A：方向与曲率校准** | 小步实际 NLL 差分与 $a_\ell$ 的可分辨非零符号一致率 $\ge 90\%$；独立审计锚点 $\mathcal{D}_{\text{audit}}$ 上的实际小步 KL 排序与 $q_\ell$ 的请求内 Spearman 中位数在至少 4/5 组 $\ge 0.5$。 | **不通过则立即停跑并重设方法**，绝不盲目扩样。 |
| **Gate B：关键机理验证** | Llama 事实中主体早于预测位时 ROME 末层主体注入 $a_{31} \approx 0$；L1 开启 `proxy_mom2` 后 $\ge 75\%$ 配对请求的 $P_1$ 上升且独立锚点实测 KL 下降；Llama 安全与无 `mom2` 事实灾难（清洁代码损失 $\ge 50\%$）请求各至多 1/12。 | 若 `mom2` 开关不改变 L1 预测或靠压低全早层蒙混，则机理失败。 |
| **Gate C：真实编辑收益与保护** | 相对各组强固定层：5 组宏平均 $\Delta H \ge -0.03$、任一组 $\Delta H \ge -0.10$、宏平均 Eff 降幅 $\le 5\%$；相对原生定位器：宏平均 $\Delta H \ge +0.05$ 且 `Gen-Reg-C` 降幅 $\ge 5\%$、`Gen-Reg-K` 增幅 $\le 2\%$；覆盖率每组 $\ge 11/12$。 | 若不达标则分析失败任务并回退重设计。 |
| **Gate D：跨模型自适应与请求级交换** | 在 4 个关键跨模型对照（Qwen3 事实 L5/L27、安全 L27/L34、代码 L21/L14、Llama 安全 L24/L31）中，预测均值方向至少吻合 3/4；另报 1,000 次无自配对交换 `dSwap` 以客观界定“跨配置自适应”vs“请求级适配”边界。 | 决定论文精确主张层级，绝不夸大。 |
| **Gate E：轻量级与稳定性** | 热缓存定位延迟中位数 $\le 1\text{s}$、P95 $\le 2\text{s}$；相同输入重跑一致率 $\ge 99\%$；用独立锚点库重建缓存后 5 组宏平均 $H$ 绝对变化 $\le 0.03$。 | 超时或锚点敏感则优化表示或重设计。 |
