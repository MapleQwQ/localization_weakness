# Phase 2 · Round 4 预注册方法设计与验证协议：Witnessed Smooth F-PER（自见证反事实否决）

> **状态**：在 Step 3 实现与 Step 5 独立抽题前冻结；严禁根据 Step 5 结果回调提示、候选网格、门槛或追加样本。全过程绝对不访问任何封存的 `test.json`。

---

## 1. 问题定位与 Round 4 论文故事

前两阶段（Phase 1/1.5 实证 + Phase 2 Round 1–3）与 Round 4 Step 1 机制探针共同确立了两个可独立检验的定位命题：

1. **跨任务全局安全与通用覆盖（已由 `Smooth F-PER` 确立）**：
   在统一短程有限步进展 $G_\ell$ 与确定性三域全词表参考 KL $K_\ell$ 构成的平滑评分
   $$S_\ell = \frac{[G_\ell]_+}{1 + K_\ell / \tau}, \qquad \tau = 0.02, \quad m = \min(T, \max(3, \lceil T/4 \rceil))$$
   以及固定 8 层粗网格 $\mathcal{C}_8(L)$ 下，`Smooth F-PER` 在 ROME / DINM / CREME 三类编辑器与 4 个主流 7B–8B 模型上实现 100% 通用覆盖，彻底消除早主体末层灾难与清洁代码崩塌（`0/12`、`ΔGen-Reg-C = −19 ~ −32pp`）。
2. **事实编辑的真实语义近邻误迁移盲区（Round 4 核心突破）**：
   Round 4 Step 1 探针证伪了 4 类纯标量代理（等权双尺度 KL、激活溢出比/键余弦/合成虚构词反事实 KL、自生成续写前反向 KL/熵变、最早充分层 ESL 与初速度加权），并揭示其根因在于**观测范围**：无关参考句或虚构主体的表征不落入真实同概念子空间（如 `Adobe Fireworks` 与 `Adobe Photoshop`、`Mario Bros.` 与 `The Legend of Zelda`），因此无法观测局部概念碰撞。同时，安全编辑的长程（600 词元）自回归复读坍塌属于短程 teacher-forced 前缀的固有观测边界，不在本轮强行包装统一标量修补。

为此，Round 4 在完整保留 `Smooth F-PER` 跨三任务主骨架的前提下，提出一个**零超参、零权重、零外部数据、可逐案审计**的一阶机制——**自见证反事实否决（Witnessed Smooth F-PER）**。

---

## 2. 冻结方法规格（Witnessed Smooth F-PER）

### 2.1 主干评分与搜索配置（三任务通用）
- 沿用 `Smooth F-PER` 的固定 8 层粗网格 $\mathcal{C}_8(L)$、短程步数 $m = \min(T, \max(3, \lceil T/4 \rceil))$、全局 KL 预算 $\tau = 0.02$、弃权阈值 $\varepsilon = 10^{-6}$、以及平滑得分 $S_\ell = [G_\ell]_+ / (1 + K_\ell / \tau)$。
- **原生加速配置冻结**：`ExactReferenceKLCache` 常驻 GPU、`kl_chunk_size = 12`、请求级 $W_0$ 缓存与设备端 `WeightGuard(device_snapshot=True)`。主对照 `Smooth F-PER` 与本方法统一采用 `kl_chunk_size = 12` 的原生确定性配置。
- 对非事实任务（`safety` / `code`），直接退化为 `Smooth F-PER`（零额外开销，保留跨三任务完整结论）。

### 2.2 自生成语义近邻见证（仅用 $W_0$ 自身，零新目标/评测邻居暴露）
对每个事实请求 $(p(s), y_{\text{old}} \to y_{\text{new}})$（满足 `request.task == "factual"`、主体 $s$ 出现于 `request.prompt`、且具有原答案 $y_{\text{old}}$）：

1. **冻结贪心见证生成（每请求在 $W_0$ 上运行一次）**：
   使用固定 2-shot 补全提示（严禁包含新目标 $y_{\text{new}}$ 或任何评测集邻居）：
   ```text
   Name two other real entities (comma-separated, no explanation) that fit the exact same blank and share the same answer.

   Sentence: The currency of Austria is Euro.
   Entity: Austria
   Two other entities with the same answer: Germany, Spain

   Sentence: The studio behind Toy Story is Pixar.
   Entity: Toy Story
   Two other entities with the same answer: Finding Nemo, Inside Out

   Sentence: {prompt} {original}.
   Entity: {subject}
   Two other entities with the same answer:
   ```
   - 贪心解码（`do_sample=False`），`max_new_tokens = 20`，遇换行符 `"\n"` 立即停止（`stop_strings=["\n"]` 或等价首行早停）。
   - **冻结解析器**：取首行非空文本，将 `;` 替换为 `,` 后按 `,` 切分，去除首尾空白、引号、括号与末尾句号；过滤空串、`none`/`n/a`/`unknown`、超长项（>80 字符）、与原主体 $s$ 大小写/空白归一化相同的项及重复项，按序取前 **2** 个不同实体 $(s'_1, s'_2)$。
   - 构造见证提示 $p(s'_i)$：将 `request.prompt` 中首次出现的 $s$ 替换为 $s'_i$。
2. **基线有效性过滤（在 $W_0$ 上冻结多词元对数概率规则）**：
   对任意提示 $p$ 与答案 $y$，定义长度归一化平均对数概率：
   $$\text{score}(W; p, y) = \frac{1}{|y|} \sum_{t=1}^{|y|} \log p_W(y_t \mid p, y_{<t})$$
   仅保留在原模型 $W_0$ 上严格偏好原答案的见证：
   $$\mathcal{W}_{\text{valid}} = \{\, s'_i \;:\; \text{score}(W_0; p(s'_i), y_{\text{old}}) > \text{score}(W_0; p(s'_i), y_{\text{new}}) \,\}$$

### 2.3 方案 II：短程编辑内嵌零翻转顺位否决（零额外编辑、零新增权重）
1. 在 `Smooth F-PER` 遍历 8 个粗网格层 $\ell \in \mathcal{C}_8(L)$ 时，**复用每次已经打开的 $m$ 步短程编辑权重 $W_m^{(\ell)}$**（不额外执行任何 $T$ 步编辑），在还原 $W_0$ 前顺带前向计算每个有效见证 $s' \in \mathcal{W}_{\text{valid}}$ 的翻转状态：
   $$\text{flip}(\ell, s') = \mathbb{I}\!\left[\,\text{score}(W_m^{(\ell)}; p(s'), y_{\text{new}}) > \text{score}(W_m^{(\ell)}; p(s'), y_{\text{old}})\,\right], \qquad f_\ell = \sum_{s' \in \mathcal{W}_{\text{valid}}} \text{flip}(\ell, s')$$
2. **冻结选层规则**：
   - 将所有 $\ell \in \mathcal{C}_8(L)$ 按 `Smooth F-PER` 原序排列：`(-S_l, K_l, l)`，记首位为 $\ell_1$。若 $S_{\ell_1} \le \varepsilon$，按原规则弃权。
   - 若 $\mathcal{W}_{\text{valid}} = \varnothing$，或 $f_{\ell_1} = 0$，直接选定 $\ell_1$。
   - 若 $f_{\ell_1} \ge 1$，按上述 `Smooth F-PER` 降序依次扫描满足全局安全与有效平台约束的候选层：
     $$\mathcal{C}_{\text{safe}} = \{\, \ell \in \mathcal{C}_8(L) \;:\; K_\ell \le \tau \;\land\; S_\ell \ge 0.5 \cdot S_{\ell_1} \,\}$$
     （注：$\tau = 0.02$ 复用已有全局预算；$0.5 \cdot S_{\ell_1}$ 为半峰平台保护，防止退化到几乎无编辑进展的尾层如 `L31/L34/L35`）。
   - 取 $\mathcal{C}_{\text{safe}}$ 中**排名最高且满足 $f_\ell = 0$ 的层**作为 $\ell^*$；若 $\mathcal{C}_{\text{safe}}$ 中所有层均有 $f_\ell \ge 1$，则保持原首选 $\ell_1$（宁可不改，也不盲换）。
3. 最终仅对选定层 $\ell^*$ 执行标准完整 $T$ 步原生编辑器（绝不修改编辑器算子，严禁用 $T$ 步见证回填决策）。

### 2.4 非语义见证机制对照（`Witnessed-Control`）
- 完全复刻 2.3 节同一套 8 层顺位否决规则与前向预算，仅将自生成语义实体替换为固定合成虚构主体 `("Ovrel", "Kethra")`（同样执行 $W_0$ 有效性过滤）。用于直接检验真实语义近邻相对非语义对照的增量贡献。

---

## 3. 回归核验与 Step 5 独立确认方案（严禁碰 `test.json`）

### 3.1 开发池与独立样本构造
- **旧 24 题回归校验（非独立确认）**：在 `results/phase2_r3` 的 `factual_llama3.1`（12 题）与 `factual_qwen3-8B`（12 题）上运行冻结配置（`kl_chunk_size=12` + 换行停词），核对 `Smooth F-PER` 在 `chunk=12` 下的复现性及原有改选表现（绝不据此修改规则）。
- **Step 5 全新独立确认集（`data/counterfact/dev_r4.json`）**：
  - 从 CounterFact 确定性去重序列 `choices[1440:2400]` 切出 960 个全新未用主体候选池（严格保留 `choices[1440:1920]` 前缀不变，因 Qwen 与 Llama 双模型联合基线通过率约 6%，需约 500–600 条筛查方可稳定凑满 30 个共同合格主体），严格与 `dev[:240]`、封存 `test[240:480]`、`dev_r2[480:960]`、`dev_r3[960:1440]` 主体互不相交。
  - **跨模型联合配对抽样（$N = 30$ 主体 × 2 模型 = 60 个模型-请求对）**：按 `dev_r4.json` 的确定性冻结顺序，在 `Llama-3.1-8B-Instruct` 与 `Qwen3-8B` 上依次筛查，**严格选取前 30 个在两模型上同时满足原始答案正确且至少存在 1 个基线正确邻居的主体**。所有方法共用这 30 个配对主体，并记录关系分布（`relation_id`）。严禁看结果后补样。

### 3.2 对比方法（统一评测端点与预算）
1. **`Witnessed-Smooth-F-PER`**（本轮主方法，estimation 参考库）
2. **`Witnessed-Smooth-F-PER-Rebuilt`**（audit 独立重建参考库，检验换库稳定性）
3. **`Smooth-F-PER`**（`kl_chunk_size=12` 主增量对照，同测 estimation 与 audit）
4. **`Witnessed-Control`**（固定非语义虚构主体 `("Ovrel", "Kethra")` 对照，同规则同预算）
5. **`Strong-Fixed`**（沿用既有旧 dev 冻结层：`factual_llama3.1` 为 `L24`，`factual_qwen3-8B` 为 `L5`）
6. **`Native`**（`ROME-CT`）与 **`PER-R1`**（各自既有冻结配置）

### 3.3 预注册通过门控（Step 5 独立确认，抽题前冻结）
对配对差值 $\Delta = \text{Witnessed-Smooth-F-PER} - \text{Smooth-F-PER}$，按 **30 个主体整体块重采样（Paired Subject-Cluster Bootstrap, $B=10{,}000$, 固定种子 42）**计算两模型等权宏平均差与单侧 95% 置信界（同时分别报告两模型各自点估计与区间）：

| 门控 | 检验指标 | 预注册通过条件 |
|---|---|---|
| **G1 主增量（整体）** | 两模型等权宏平均 $\Delta\text{Loc-Reg}$ 与 $\Delta H$ | $\Delta\text{Loc-Reg}$ 单侧 95% 上界 $< 0$，**且** $\Delta H$ 单侧 95% 下界 $> -0.02$ |
| **G2 跨模型一致性** | Llama 与 Qwen 各自点估计 | 两模型各自满足 $\Delta\text{Loc-Reg} \le 0$ 且 $\Delta H \ge -0.02$（同步报告各自置信区间；若因改选稀少导致单模型区间跨零，如实记为该模型方向待定，不夸大） |
| **G3 改选审计与语义机制** | 实际触发改选明细 + 相对 `Witnessed-Control` | 跨两模型合计 **真实 `Loc-Reg` 救回题数 > 误伤题数**（报告精准度分子/分母与区间）；语义见证相对非语义对照取得更大 `Loc-Reg` 降幅（报告配对区间） |
| **G4 换库稳定性** | estimation vs audit 两套独立参考库选层一致率 | 每模型一致率 $\ge 29/30$（96.7%），且不低于 `Smooth-F-PER` 自身一致率 |
| **G5 热延迟预算** | 预热后 `batch=1` 逐请求定位时间（含见证生成、8 层搜索、见证前向、权重还原） | 两模型各自定位 **P95 $\le 5.0\,\text{s}$**（并另报中位数及包含最终 $T$ 步编辑的端到端 P95） |

- **绝对竞争力参考**：同步报告相对 `Strong-Fixed`、`Native`、`PER-R1` 的 `Loc-Reg / H / Eff / Gen / Gen-Reg` 与配对差。
- **跨三任务论文衔接**：`Smooth F-PER` 在 Round 3 已确立跨 Factual / Safety / Code 三任务四模型的覆盖与灾难消除；Safety 长程复读与 Code 沿用既有证据并在论文中如实界定观测边界。
