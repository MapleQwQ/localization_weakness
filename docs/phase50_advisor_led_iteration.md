# Phase 50：GPU 0–3 启用后的导师主导五轮深度迭代日志

## 核心原则（用户硬性约束）
1. **严格把控实验，绝不无限堆叠**：只在论文中保留**最重要、最服务于核心科研故事主线**的实验；每引入一项高价值新证据，同步删减旧的防御性段落与次要审计数字。
2. **严格 GPU 与冻结边界**：仅允许使用物理 **GPU 0, 1, 2, 3**（严禁触碰 GPU 4–7）；三项冻结文件 SHA-256 保持逐字节不变（`acl.sty`、`oprank_frozen.py`、`multibank_manifest.json`）；全部新 GPU 缓存写入独立隔离目录 `results/phase50_gpu/r1/`，严禁覆盖任何历史结果或触碰 `"paper_ACL 12.25/"`。
3. **固定轮次节奏与终止条件**：最多 5 轮（每轮 `Step 1 导师方案 → Step 2 执行/核验/编排 → Step 3 三位全新独立盲审 A/B/C`）；正文严格保持 **8.00 页整**、全稿 $\le 18$ 页、附录 $\le 10$ 表、0 Warnings / 0 Overfull；达到 **Avg Overall $\ge 4.0$**、完成 5 轮（Condition B）或连续两轮边际收益不足且经导师确认（Condition C）即停止并交付。

---

## Round 1

### 1. 起始基线与导师方案
- **起始版本**：Phase 49 Round 5 交付稿 [phase49_round5_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase49_round5_main.pdf)（commit `ace05ec`，三审 `A 3.5 / B 3.5 / C 3.5`，Avg Overall `3.50`，正文精确 8.00 页整，全稿 18 页）。
- **Step 1 资深导师完整方案**：[phase50_r1_advisor.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r1_advisor.md)（`phase50-r1-advisor`，`gpt-6.3-astra · high`，`read_only`）。
- **按“故事优先、严控实验”原则裁定本轮实际执行包**：
  - **10 点零误差门禁**：**10/10 PASS**（GPU 0 DeepSeek 3/3、GPU 1 Llama-3.1 4/4、GPU 2 Qwen3 3/3，全部满足 `|H_new - H_cached| < 1e-6`、四分量/MMLU `204/349/376`/局部性计数逐项一致、`weight_restored=True`）。
  - **Exp 1 核心包（100% 完成 — 17,676 / 17,676 端点）**：plan SHA-256 `68e416d3bc3af0b59a9b71a19fae4643c88dc5d4132cf3560428411570b369ac`；四卡分片 `4,619 / 4,789 / 4,141 / 4,127` 全数零错完成，补齐全部 **36/36 原始定位器留出重排面板** + **60/60 十组 ZsRE Dynamic** + 全部 **`C0 Quad`**。
  - **Exp 2 真实更新机制干预（100% 完成 — 1,800 / 1,800 端点）**：30 条关系分层扫描请求 × L1/L6/L16 × 3 模型（`RR/AR/RP/AP` + DS/LL 桥接干预 `P=I`、`λ=1`、`block_out`、`Native_AE`）。
  - **Exp 3a ZsRE 生成正确性核查（100% 完成 — 600 / 600 端点）**：Llama-3.1/ROME 在 `L1/L23/L5` 全部 200 请求（400 局部性提示：27 原始正确 + 373 原始错误）完整解码并构建精确 2×2 正确性转移矩阵。
  - **主动裁剪不做项**：按用户“严控实验、避免堆叠”原则，主动跳过 P2 附带补全（898 条）与 Exp 3b 边缘变体，防止实验与篇幅膨胀。

### 2. 核心实验结果汇总（源自 `results/phase50_gpu/r1/analysis/phase50_r1_summary.json`）
1. **Exp 1 — 完整 36/36 留出重排验证（零缺失端点）**：
   - **`CF-Conf`（18/18）**：`D = 0.5144`, `Q = 0.5151`, **`M = -0.0007 [-0.0081, +0.0066]`**, `|M| = 0.0172`, `U = 0.1734`, 关系内 `W = +0.0016 [-0.0039, +0.0075]`；`ROME M = -0.0062`, `AlphaEdit M = +0.0048`, `AE − R = +0.0110 [-0.0013, +0.0230]`（`Llama-3.1/FiDAL = +0.0579 [+0.0278, +0.0876]`，而 `Qwen3 = -0.0153 [-0.0379, +0.0091]`）。18 面板中仅 1 个通过 Holm-18 且为**负向**（`Llama-3.1/ROME FiDAL`, `-0.0414`, `p_H18 = 0.045`）。
   - **`ZsRE-Conf`（18/18）**：`D = 0.1906`, `Q = 0.1909`, **`M = -0.0003 [-0.0082, +0.0073]`**, `|M| = 0.0172`, `U = 0.3250`, `AE − R = -0.0001 [-0.0140, +0.0140]`，0/18 通过 Holm-18（两数据集共 **0/36** 正向 Holm 显著）。
   - **十组 `ZsRE-Conf` Dynamic 精确分解（60/60）**：`D − V = +0.0262 [+0.0055, +0.0470]` 精确拆分为**层频偏移 `F = +0.0206 [+0.0074, +0.0338]`（78.5%）** 与请求匹配 `M = +0.0056 [-0.0092, +0.0204]`（`F − M = +0.0149 [-0.0036, +0.0337]`；去 `Llama-3.1/ROME` 后 `D − V = +0.0067`）。
   - **完整 $\mathcal{C}_0$ 尺度对照**：`CF-Conf` 上 `Full 0.635` vs `Quad 0.599`（`+0.036 [+0.017, +0.056]`，由 DeepSeek `+0.144` 驱动）；`ZsRE-Conf` 上 `Full 0.302` vs `Quad 0.347`（`-0.045 [-0.079, -0.013]`），而编辑器无关的深度先验 $\sqrt{(\ell+1)/L}$ 跌至 `0.228`（`Full − Sqrt = +0.074 [+0.049, +0.101]`，Qwen3 被推至 L28–30 仅得 `0.015`）。
2. **Exp 2 — 早层跨编辑器失效的真实更新干预（1,800 编辑）**：
   - **L1 算子效应主导三模型**：`Llama-3.1` 算子效应 **`+0.609 [+0.504, +0.711]`**（拟合效应 `+0.046`；`AR = 0.629` vs `RP = 0.067`），`DeepSeek` **`+0.302 [+0.215, +0.392]`**（拟合 `+0.201`），`Qwen3` **`+0.167 [+0.092, +0.244]`**（拟合 `+0.158`）；L1 相对 L6/L16 均值的算子 DID 在三模型均严格为正（`+0.475 / +0.226 / +0.144`）。
   - **岭收缩 vs 零空间投影的手术级解耦**：移除零空间投影（`P = I`, 保持 `λ = 10`）几乎不改变 L1（Llama-3.1 `+0.000`, DeepSeek `+0.028`）；而仅放松岭正则化（`λ: 10 → 1`, 保持相同投影 `P` 与拟合向量 `v`）即大幅恢复 L1（Llama-3.1 **`+0.485 [+0.365, +0.605]`**, `0.033 → 0.518`, `c_0: 0.159 → 0.636`；DeepSeek **`+0.271 [+0.151, +0.396]`**, `0.157 → 0.428`, `c_0: 0.441 → 0.863`）。证明早层转移失效源于固定岭惩罚对小范数早层键的衰减，与 OpRank 的编辑前尺度 $c_0$ 直接贯通。
3. **Exp 3a — `ZsRE-Conf` 解码正确性核查（Llama-3.1/ROME，400 局部性提示）**：
   - 从 `L1` 移至 `L23` 使前缀保留率翻倍（`0.268 → 0.548`, `H: 0.232 → 0.487`），但别名事实准确率基本不变（`4.0%` vs `3.5%`, `Δ = -0.5% [-2.3%, +1.3%]`；`L5 = 5.3%`；`1→1` 仅从 `8` 升至 `12`，`0→1` 从 `8` 降至 `2`），证实 ZsRE 局部性差距主要反映初始错误输出上的行为前缀稳定性。
4. **十组 `CF-Conf` 零分转移归因修正（回应 Reviewer B M1）**：精确六对等权十组增益 `+0.0282 [+0.0139, +0.0437]` 中净零转移贡献为 `+0.0209 [+0.0069, +0.0362]`（**`74.0%`**），与主集 Table 8 合并统计（`77.5%`）严格分离。

### 3. 论文重构、图表升级与编译核验
- **新增核心双栏图 Figure 4**（[fig4_heldout_and_intervention.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/figures/fig4_heldout_and_intervention.pdf)，生成脚本 [make_phase50_fig4.py](file:///data0/shuhanliu/code/localization_weakness/scripts/make_phase50_fig4.py)）：左图直呈 Scan / CF-Conf / ZsRE-Conf 完整 18 面板请求匹配，右图直呈 L1 算子与岭收缩受控干预；彻底删除正文旧版 `3/36` 缺失界限与防御性段落。
- **Table 2 精简去臃肿**：从 15 行精简为 6 行核心故事策略（`Fixed`, `Scan-best`, `Dynamic OpRank`, `OpRank-Static`, `Simplified`, `Share AE`），无重复破折号，其余基线完整保留于附录 Table 9 并在正文如实点明 `Max-Mean = 0.677` 与历史四对 20 请求监督校准数据。
- **附录严格 10 表（Tables 5–14）**：彻底重构 Table 6 消除列义重载（修复 Reviewer B M2），Table 8 增补十组 `74.0%` 与 Exp 3a 2×2 正确性矩阵，Table 10 升级为精确 60/60 ZsRE Dynamic 分解，Table 14 补齐完整 $\mathcal{C}_0$ Quad/Sqrt 与 Exp 2 干预总表。
- **硬性验收全通过**：
  - 正文精确 **8.00 页整**（Conclusion 齐平第 8 页底端第 558 行，`Limitations` 起于第 9 页顶行第 559 行），全稿 **18 页**（$\le 18$），附录 **10 表**，**0 Warnings / 0 Overfull / 0 Undefined**。
  - 交付快照 PDF SHA-256：`bd9655df3e2fc2dee6d2bfd2188aa43a9d4ed42105cdb5adcc80350992e68051`（[phase50_round1_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase50_round1_main.pdf)）。
  - 三项冻结文件 SHA-256 逐字节未变（`acl.sty`: `19dfeddc...`, `oprank_frozen.py`: `6a9e9e04...`, `multibank_manifest.json`: `f306e2a3...`）；匿名性与防泄漏检查 0 异常。

### 4. Step 3 三位全新独立盲审结果（Commit `371f54c`）
| 审稿人 | 角色视角 | Soundness | Excitement | Presentation | **Overall** | 置信度 | 完整报告 |
|---|---|---:|---:|---:|---:|---:|---|
| Reviewer A | 知识编辑领域专家（创新性导向） | 3.5 | 3.5 | **4.0** | **3.5** (Borderline Accept) | 4/5 | [phase50_r1_reviewer_a.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r1_reviewer_a.md) |
| Reviewer B | 实证与机制分析专家（严谨性导向） | 3.5 | **4.0** | 3.5 | **3.5** (Borderline Accept) | 4/5 | [phase50_r1_reviewer_b.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r1_reviewer_b.md) |
| Reviewer C | 通用 NLP 研究者（整体价值与表达） | **4.0** | 3.5 | 3.5 | **3.5** (Borderline Accept) | 4/5 | [phase50_r1_reviewer_c.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r1_reviewer_c.md) |
| **三审均值** | — | **3.67** | **3.67** | **3.67** | **3.50 / 5.0** | — | 未达 4.0，进入 Round 2 |

- **三审高度收敛的核心突破口**：
  1. **一致第一阻塞项（A #1、B #1、C #3）**：现有 $\lambda=1$ 与 $P=I$ 干预仅在受控 `down_proj` AP 配置的 L1 上执行，尚未在**原生单层 AlphaEdit（`block_out` 与原生模板）的实际 ROME LORO 迁移层**上直接验证：仅放松 $\lambda$ 能恢复多少原始 `0.154` 跨编辑器迁移损失？
  2. **一致第二提分项（C #1–#2、A #2–#3、B §7）**：当前第 4–6 节在“发现 → 方法 → 回到发现验证 → 方法评估”之间来回跳跃且第 6–7 页数字过密；按**三大连贯科学问题（§4 请求匹配 → §5 跨编辑器迁移与真实机制 → §6 编辑前响应与层复用）**重组正文，并将 Alias Accuracy 合并入正文表 3，可大幅提升可读性与 Presentation。
  3. **B 审精确统计与口径修补（零增幅）**：统一 Qwen3 对比层级、表 10 正反区间舍入对称性、附录第 860 行宏平均标注、表 3 票数列含义、明确 $\mathcal{C}_1$/Piecewise 定义、收窄 Qwen3 L1 主导表述与 `Scan-best` 等效措辞。

---

## Round 2

### 1. Step 1 资深导师方案（已完成）
- **导师报告**：[phase50_r2_advisor.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r2_advisor.md)（`phase50-r2-advisor`，`gpt-6.3-astra · high`，`read_only`）。
- **核心裁决**：严格执行“只做一项原生迁移干预、随后冻结实验”的极简故事优先原则，拒绝一切方法研发/模型扩展/多折补全请求。

### 2. Step 2 原生 Single-Layer AlphaEdit LORO 恢复干预（100% 完成，16m29s）
- **独立隔离代码与输出**：[run_r2_native_loro.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase50_gpu/run_r2_native_loro.py)、[analyze_r2_native_loro.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase50_gpu/analyze_r2_native_loro.py)，结果独立保存于 `results/phase50_gpu/r2/`。
- **8 点原生零误差门禁**：**8/8 PASS（全部误差 `0.00e+00` 逐位一致）**，覆盖全部 8 个实际 ROME LORO 选层（DS `L2/L3/L4`、LL `L0/L3`、QW `L5/L6/L7`）。
- **600 次真实原生编辑结果**（固定历史 30 折，10,000 次关系分层配对 bootstrap，seed `4904`，原始迁移差距 $L = 0.1545\;[0.1176, 0.1925]$）：
  - **3 模型宏平均**：原生移除零空间投影（$P{=}I, \lambda{=}10$）仅恢复 **`+0.0016 [-0.0072, +0.0107]`（1.0%）**；仅放松岭正则化（$\lambda{=}1$，保持原生 $P$、原生 `block_out` 与原生 6 模板拟合 $\mathbf{v}_\ell$）恢复 **`+0.1479 [+0.1128, +0.1844]`（95.7% 宏恢复；$G_\lambda - 0.5L = +0.0707\;[+0.0429, +0.0982]$；$G_\lambda - G_I = +0.1463\;[+0.1116, +0.1822]$；剩余差距 $+0.0066\;[-0.0240, +0.0384]$；去 Qwen3 同层折后恢复 95.5%）**！宏子指标：\texttt{Eff} `0.759 → 0.948`、\texttt{Gen} `0.384 → 0.525`、\texttt{Loc} `0.941`（高于 AE 自选层 `0.923`）、\texttt{KR} `0.992`。
  - **Llama-3.1（L0/L3，$E_\ell = 4.5$，98% 被 $P$ 保留）**：$c_0: 0.284 \to 0.731$，$H: 0.219 \to 0.503$（恢复 **`+0.2843 [+0.2151, +0.3550]` = 83.9%**；$P{=}I$ 仅 `+0.0080`）。
  - **DeepSeek（L2/L3/L4，$E_\ell = 14.4$，99% 被 $P$ 保留）**：$c_0: 0.558 \to 0.925$，$H: 0.512 \to 0.671$（恢复 **`+0.1591 [+0.0995, +0.2199]`**，超过原生自选参照 `0.624`；$P{=}I$ 仅 `+0.0075`）。
  - **Qwen3（L5/L6/L7，$E_\ell = 327.1 \gg 10$）**：$\lambda{=}1$ 基本不变（`+0.0002 [-0.0031, +0.0040]`），作为天然阴性对照证实恢复严格对应小范数早层岭衰减。

### 3. 三幕式正文重构、图表升级与 B 审精确口径清零
- **三幕式连贯结构**：
  - **§4 Do Dynamic Localizers Match Layers to Requests?**（合并 Scan-100 与 36/36 留出重排 + 升级版 **Figure 2** [fig2_swap_and_heldout.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/figures/fig2_swap_and_heldout.pdf) + Table 1）。
  - **§5 Why Does Cross-Editor Layer Transfer Fail?**（Figure 1 + LORO + 更新规则公式 + 新 **Figure 3** [fig3_mechanism_interventions.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/figures/fig3_mechanism_interventions.pdf) 联呈受控 L1 与原生 LORO 恢复）。
  - **§6 Can Pre-Edit Response Scale Guide Layer Reuse?**（Figure 4 OpRank 探针 + 升级 8 行 **Table 2** [含 `Random` 与 `Max-Mean` 及精确 `19,600` 预算] + 升级 **Table 3** [含 `Main /20`、`Add. /200`、`Wins`、`Gen`、`Loc`、`H`、`Alias Acc.`] + **Table 4** 方向×尺度 + 1 句效率与三情景实践决策规则）。
- **附录精简至 9 张清晰表格（Tables 5–13）**：全面修复 B 审全部 7 项统计口径瑕疵（Qwen3 同级 `FiDAL` 对比、Table 10/12 正反区间严格对称 `±.005`、附录 A 宏平均 `.319→.287` 单位明确、Table 3 票数双列、精确列名替代笼统句、完整定义 $\mathcal{C}_1$/Piecewise/17,676 去重组成、收窄 Qwen3 主导与 `Scan-best` 等效表述、新增独立 Mechanism Table 7 含交互项 $I$ 与 `Op−Fit` 区间）。
- **硬性验收全通过**：正文精确 **8.00 页整**（Conclusion 齐平第 8 页底端第 536 行，`Limitations` 起于第 9 页顶行第 537 行），全稿 **17 页**（$\le 18$），附录 **9 表**（$\le 10$），**0 Warnings / 0 Overfull / 0 Undefined**，三项冻结 SHA-256 逐字节未变，零匿名泄漏。
- **交付快照 PDF SHA-256**：`deaa04ba1b766d47444a34487a2bef155106b089bbc691f2011e860c9aaac299`（[phase50_round2_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase50_round2_main.pdf)）。

### 4. Step 3 三位全新独立盲审结果（Commit `7142898`）
| 审稿人 | 角色视角 | Soundness | Excitement | Presentation | **Overall** | 置信度 | 完整报告 |
|---|---|---:|---:|---:|---:|---:|---|
| Reviewer A | 知识编辑领域专家（创新性导向） | **4.0** ($\uparrow$) | 3.5 | **4.0** | **3.5** (Borderline Accept) | 4/5 | [phase50_r2_reviewer_a.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r2_reviewer_a.md) |
| Reviewer B | 实证与机制分析专家（严谨性导向） | 3.5 | **4.0** | 3.5 | **3.5** (Borderline Accept) | 4/5 | [phase50_r2_reviewer_b.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r2_reviewer_b.md) |
| Reviewer C | 通用 NLP 研究者（整体价值与表达） | **4.0** | 3.5 | 3.5 | **3.5** (Borderline Accept) | 4/5 | [phase50_r2_reviewer_c.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r2_reviewer_c.md) |
| **三审均值** | — | **3.83** ($\uparrow$) | **3.67** | **3.67** | **3.50 / 5.0** | — | 未达 4.0，进入 Round 3 |

- **三审一致确认的最后冲刺 4.0 关键点**：
  1. **原生 $\lambda{=}1$ 的参照与泛化闭环（A M1、B #1、C M2 & AC 意见）**：当前 95.7% 恢复是以 $\lambda{=}10$ 下的 `AE_own` 为参照且仅测于 100 条扫描集；三位审稿人一致询问：（a）$\lambda{=}1$ 下 `AE_own` / 重新选层后的跨编辑器差距还剩多少？（b）该机制在独立留出新主体 `CF-Conf` 上是否同样成立？
  2. **零 GPU CPU 核查 + 具体瑕疵修复（B #1、C M4/M5）**：修正第 8 页第 485–486 行 `0.228`（三模型宏均）与 `0.015`（Qwen3 单模型）的数值归属误写；用已有 17,676 缓存零 GPU 补齐 36 个留出面板在 `AM4`/`H3` 下的重排匹配（消除零分伪影质疑）；将表 5 的 `Spec/Joint/ShAE` 与表 8b 原本正确事实的保持/丢失计数简要提入正文。
  3. **第 6 节进一步减负约 25%（C M1/M3/M5）**：第 4 节前加清晰研究设计总览，第 6 节把缓存/检查/次级敏感性数字迁出，让叙事更轻盈聚焦。

---

## Round 3

### 1. Step 1 资深导师方案（已完成）
- **导师报告**：[phase50_r3_advisor.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r3_advisor.md)（`phase50-r3-advisor`，`gpt-6.3-astra · high`，`read_only`）。
- **核心裁决**：严格执行“只做一次机制闭环、拒绝实验无限堆叠”原则，批准 **571 次分析编辑 + 14 点零误差门禁 = 585 次编辑**（物理 GPU 0–3 隔离执行，`results/phase50_gpu/r3/`），并配套零 GPU `CF-Conf` 全量 587 主体迁移复核、36 面板 `AM4/H3` 留出匹配、第 6 节降密 $\ge 25\%$ 与 B 审复现协议清零。

### 2. Step 2 机制闭环实验与 CPU 核验（100% 完成，13m23s 墙钟）
- **独立隔离代码与输出**：[run_r3_closure.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase50_gpu/run_r3_closure.py)、[analyze_r3_closure.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase50_gpu/analyze_r3_closure.py)，完整分析保存于 `results/phase50_gpu/r3/analysis/phase50_r3_closure.json`。
- **14 点零误差门禁**：**14/14 PASS（`max_diff = 0.00e+00`，100% `weight_restored=True`）**，覆盖全部 7 个新增扫描层、3 个 CF 迁移层、3 个 R2 $\lambda{=}1$ 复核点及 GPU 2 换模点。
- **571/571 分析编辑全部零错完成**（`scan=379`, `cf64=192`，0 重复键，100% `torch.equal` 恢复权重；全部预冻结可证伪判据均严格通过）：
  1. **Part A1 — 原生固定折同 $\lambda$ 配对闭环**（300 迁移 + 270 新增自身层，10,000 次关系分层配对 bootstrap，seed `4904`）：
     - $\lambda{=}1$ 下 `AE Own` 由 `0.583` 微升至 `0.616`（`+0.033 [+0.011, +0.054]`，以 \texttt{Loc} `0.923→0.881` 换取 \texttt{Gen} `0.535→0.592`），而 `Trans` 由 `0.429` 跃升至 `0.576`（`+0.148`），使**同 $\lambda$ 迁移差距由 $L_{10}=0.154$ 锐减至 $L_1=0.039\;[+0.010, +0.070]$**，配对降幅 **$\Delta = +0.115\;[+0.075, +0.155]$**（DeepSeek 归零 `-0.019`，Qwen3 不变 `+0.016`，Llama-3.1 降幅近三分之二 `0.339→0.121`，残余差距来自 28 个 L0 折）。
  2. **Part A2 — 探索性双候选 LORO 重选**（每模型 2 个 Scan-best 层 `{2,5}`/`{3,16}`/`{6,7}`，2,000 次分层重选 bootstrap，seed `202706`）：
     - $\lambda{=}10$ 迁移损失 `0.144 [+0.093, +0.177]` 在 $\lambda{=}1$ 重选下归零至 **`-0.003 [-0.029, +0.018]`**（**$\Delta = +0.147\;[+0.095, +0.189]$**）：Llama-3.1 上 AlphaEdit 在 10/10 折全数切至 L3（与 ROME 一致），DeepSeek 在 8/10 折切至 L2，Qwen3 保持 10/10 L6。
  3. **Part B — 独立留出新主体 `CF-Conf` 迁移验证与恢复**（与 Scan-100 零主体交集，冻结 Scan-best 层 DS L2/5、LL L3/16、QW L7/6）：
     - **全量 587 独立主体（$\lambda{=}10$，1,174 历史缓存端点，0 缺失）**：跨编辑器迁移损失 **`+0.137 [+0.106, +0.168]`**（DeepSeek `+0.155`、Llama-3.1 `+0.250`、Qwen3 `+0.006 [-0.027, +0.038]`）。
     - **预冻结 64 共同主体（192 次新增 $\lambda{=}1$ 编辑，名单 SHA-256 `52b7e039...`）**：配对基线 $L_{10}=0.129\;[+0.081, +0.179]$；放松 $\lambda\!: 10{\to}1$ 使宏均迁移得分由 `0.514` 升至 **`0.672`**（**$G = +0.158\;[+0.110, +0.208]$**，$G - 0.5 L_{10} = +0.093\;[+0.061, +0.128]$，超过 $\lambda{=}10$ 自身层参照 `0.643`；DeepSeek `+0.172`、Llama-3.1 `+0.305`、Qwen3 `-0.003`）。
  4. **零 GPU CPU 补全**：36 面板留出重排匹配在 `AM4`（CF `-0.0002`、ZsRE `-0.0000`）与 `H3`（CF `+0.0010`、ZsRE `+0.0079 [-0.0023, +0.0175]`）下并入 Table 12；严格给出 ZsRE 未知全层均匀期望的确定性样本界限 `[-0.1141, -0.1004]`（555 缺失端点，宽度 `0.0137`）。

### 3. 图表重构、正文降密与硬性验收
- **升级 Figure 3**（[make_phase50_r3_figures.py](file:///data0/shuhanliu/code/localization_weakness/scripts/make_phase50_r3_figures.py) → [fig3_mechanism_interventions.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/figures/fig3_mechanism_interventions.pdf)）：左图改用清晰双行横轴（Fit / Operator）；右图一图同时呈现 Scan LORO 同 $\lambda$ 参照（`Own(10)` 虚线 + `Own(1)` 菱形，$\Delta{=}+.115$）与独立留出 `CF-64` 恢复（$G{=}+.158$），0 重叠、0 裁切。
- **叙事与定量降密**：摘要收紧至 162 词并准确限定 `95.7% (95% CI 77.3%–117.5%)` 参照；第 4 节加入无编号三行研究设计总览框；第 5 节提炼共享层对照并闭环呈现同 $\lambda$ 与留出恢复；**第 6 节正文小数数值由 63 降至 42（下降 33%，优于 $\le 47$ 目标）**；修正第 8 页 `0.228`（三模型宏均）与 `0.015`（Qwen3 单模型）的归属误写并融入表 8b 初始正确提示保持/丢失计数；附录 B 增设无编号协议与 ROS 汇总框，消除第 14 页留白与孤立标题，Table 5b 拆清复用表头，Table 7 整合四面板机制结果，Table 12 增补留出 `AM4/H3` 匹配并消除 F2/F3 缩写。
- **硬性验收全通过**：正文精确 **8.00 页整**（第 8 页末行 `yMax=775.19`，第 9 页 `Limitations` 首行 `yMin=73.58`），全稿 **17 页**（$\le 18$），附录严格 **9 表**（$\le 10$），**0 Warnings / 0 Overfull / 0 Undefined**，三项冻结 SHA-256 逐字节未变，零匿名与元信息泄漏。
- **交付快照 PDF SHA-256**：`ff40a143ba9af385433aeee4536c3786ea7d2aa02af4824301e4465633afe71f`（[phase50_round3_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase50_round3_main.pdf)）。

### 4. Step 3 三位全新独立盲审结果（Commit `d1a297f`）
| 审稿人 | 角色视角 | Soundness | Excitement | Presentation | **Overall** | 置信度 | 完整报告 |
|---|---|---:|---:|---:|---:|---:|---|
| Reviewer A | 知识编辑领域专家（创新性导向） | **4.0** | **4.0** ($\uparrow$) | 3.5 | **4.0 (Accept ↑)** | 4/5 | [phase50_r3_reviewer_a.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r3_reviewer_a.md) |
| Reviewer B | 实证与机制分析专家（严谨性导向） | 3.5 | **4.0** | **4.0** ($\uparrow$) | **3.5** (Borderline Accept) | 4/5 | [phase50_r3_reviewer_b.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r3_reviewer_b.md) |
| Reviewer C | 通用 NLP 研究者（整体价值与表达） | **4.0** | **4.0** ($\uparrow$) | 3.5 | **3.5** (Borderline Accept) | 4/5 | [phase50_r3_reviewer_c.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r3_reviewer_c.md) |
| **三审均值** | — | **3.83** | **4.00** ($\uparrow$) | **3.67** | **3.67 / 5.0 ($\uparrow$)** | — | 距 4.0 仅差 0.33，进入 Round 4 精准收官 |

- **三审高度收敛的最终 4.0 锁定清单**：
  1. **共同第一纠错（A M3、B M1、C M1）**：修正 `"587 new subjects"` 措辞错误 → 统一准确表述为 `200 个留出 CounterFact 主体上的 587 条有效模型–请求评估记录`，并明确核验与说明 `+0.137 [+.106, +.168]` 采用共享 200-ID 联合配对 bootstrap。
  2. **共同唯一微实验缺口（A M2/Q1、B M2/Q2、C M2/Q2）**：在已预冻结的 64 个共同留出 `CF-Conf` 主体上补齐 `AlphaEdit` 自有扫描最优层（DS L5、LL L16、QW L6）的 $\lambda{=}1$（`A1`），仅需 **192 次编辑（~5 分钟）** 即可在独立留出主体上完全闭环同 $\lambda$ 比较！
  3. **三审共同机制表述校准（A §4/M1、B W1/M2、C W3/M2）**：以同 $\lambda$ 差距缩减（`0.154 → 0.039`，降幅 `74.4%`，$\Delta{=}+0.115$）作为主机制效应量并与固定 $\lambda{=}10$ 参照恢复率（`95.7%`）清晰并列；收紧对零空间投影的排他性措辞；用 `Gap(λ)` 消除与第 1 层 `L1` 的符号冲突；零 GPU 补齐 Llama-3.1 `L0` vs `L3` 请求级分拆与 `ZsRE` 400 提示按初始正确性分层及 `Loc`/`Gen` 反事实贡献。
  4. **文字与统计口径清零（A/B/C Minor）**：修正 `All 300 LORO Folds`、`28 L0 folds`、表 7 注 `Relative to A10 (.154453)`、第 4 页箭头方向、`|\lambda|<.02` 符号冲突、表 11 星号冲突、0.686 四模型舍入核查与第 6 节/摘要轻量化润色。

---

## Round 4

### 1. Step 1 资深导师方案（已完成）
- **导师报告**：[phase50_r4_advisor.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r4_advisor.md)（`phase50-r4-advisor`，`gpt-6.3-astra · high`，`read_only`）。
- **核心裁决**：严格反臃肿，仅批准 **CF-64 自有层 $\lambda{=}1$（`A1`）一项最小 GPU 补测（192 分析 + 3 门禁 = 195 编辑，物理卡 0/1/3，480 秒硬截止）**，果断否决 $P{=}I \times \lambda{=}1$ 第四条件、统一缩放、新定位器与额外模型；全部其余问题通过已有缓存复算与高精度文字/符号校准解决。

### 2. Step 2 留出 `CF-64 A1` 同 $\lambda$ 闭环与 CPU 审计（100% 完成，388.1 秒）
- **独立隔离代码与输出**：[run_r4_cf64_a1.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase50_gpu/run_r4_cf64_a1.py)、[analyze_r4_closure.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase50_gpu/analyze_r4_closure.py)，完整机器可复算结果保存于 `results/phase50_gpu/r4/analysis/phase50_r4_closure.json`。
- **3 点零误差门禁**：**3/3 PASS（`max_diff = 0.00e+00`，100% `torch.equal` 恢复权重）**，三卡门禁屏障全部通过后才启动分析计算（`cf_confirm_5286`：DS L5 `.797619047619`、LL L16 `.799078871618`、QW L6 `.799573560768`）。
- **192/192 `CF-64 A1` 编辑零错完成**（GPU 1 `248.7s`、GPU 0 `261.9s`、GPU 3 `388.1s`，远低于 480s 硬截止；0 重复键，100% 权重恢复）：
  1. **独立留出 `CF-64` 同 $\lambda$ 完整闭环（全部预设判据严格通过！）**：
     - 3 模型宏平均：`A10 = 0.643 → A1 = 0.681`（`+0.037 [+0.008, +0.069]`），`T10 = 0.514 → T1 = 0.672`（`G = +0.158 [+0.110, +0.208]`）。
     - **同 $\lambda$ 迁移差距由 $\mathrm{Gap}_{64}(10) = +0.129\;[+0.081, +0.179]$ 降至 $\mathrm{Gap}_{64}(1) = +0.009\;[-0.023, +0.041]$（未检出残差）**，配对降幅 **$\Delta_{64} = +0.120\;[+0.068, +0.175]$**（超出半差距 $+0.056\;[+0.020, +0.092]$）！
     - 分模型：DeepSeek `Gap10 +.125 → Gap1 +.021`（$\Delta_{64} = +.104\;[+.019, +.189]$）；Llama-3.1 `Gap10 +.256 → Gap1 +.008`（$\Delta_{64} = +.248\;[+.131, +.367]$；自有层 `Gen .555→.664`、`Loc .938→.853`）；Qwen3 阴性对照不变（`Gap10 +.006 → Gap1 -.003`，$\Delta_{64} = +.009\;[-.008, +.038]$）。
  2. **机器归档的全量 CPU 复算结果**：
     - `CF-Conf` 全量 200 共享主体（587 有效模型–请求评估，字符串排序共享 200-ID 联合配对 bootstrap，seed `4904`，10,000 次）：宏均 `0.648 → 0.511`，`+0.137 [+0.106, +0.168]`（DS `+.155`、LL `+.250`、QW `+.006`）。
     - 扫描 LORO 同 $\lambda$ 精确缩减比率 `74.4% [54.7%, 93.5%]`（固定 $A_{10}$ 参照 `95.7% [77.3%, 117.5%]`），Llama-3.1 直接分折拆解：`7 个 L3 折（72 请求）` `Gap(1) = .007 [-.050, +.064]`，`3 个 L0 折（28 请求）` `Gap(1) = .389 [+.220, +.563]`（占 96.1% 残差）。
     - `ZsRE` 400 提示分层与反事实交换：初始正确保留 `8/27 → 12/27`，初始错误保留 `99/373 → 207/373`（108/112 = `96.4%` 新增保留来自初始错误组）；单项反事实交换 `H` 增幅：`仅换 Loc +.185 [+.129, +.243]` vs `仅换 Gen +.050 [+.012, +.091]`；25 请求仅正确事实保留敏感性排序维持（L23 `.400` vs L1 `.240`）。
     - 表 2 精确并列修正：主 `CF-Conf` 上 `OpRank-Static` 与 `Max-Mean` 选层完全相同，精确并列 `.6765`；附录 B 四模型均值 `.68574 → .686` 确认无误。

### 3. 图表精修、全稿口径清零与硬性验收
- **升级 Figure 3b**（[make_phase50_r4_figures.py](file:///data0/shuhanliu/code/localization_weakness/scripts/make_phase50_r4_figures.py) → [fig3_mechanism_interventions.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/figures/fig3_mechanism_interventions.pdf)）：在 `CF-64 Held-out` 组补齐 `Own(1)` 菱形并将顶标统一为 `Δ=+.120`（与 `Macro LORO Δ=+.115` 严格对称），0 重叠、0 裁切。
- **全稿 P0/P1/P2 精度清零**：彻底消除 `587 new/independent subjects`、`All 300 LORO Folds`、`28 L0 folds`、`30 identical Qwen3 folds`、表 7 分母误写、`|\lambda|<.02` 符号冲突、表 11 `*` 符号冲突及 `L1` 层号/损失冲突（统一改用 $\mathrm{Gap}(\lambda)$）；摘要/引言/§5/结论全面以同 $\lambda$ 差距缩减为主效应并收紧对零空间投影的排他措辞；正文补充四组合历史 20 请求监督对照及明确协议演进；伦理与局限性补齐错误注入、旁路知识损伤与已知旧事实前提。
- **硬性验收全通过**：正文精确 **8.00 页整**（第 8 页末行 `yMax=774.56`，第 9 页 `Limitations` 首行 `yMin=73.58`），全稿精确 **17 页**（$\le 18$），附录严格 **9 表**（$\le 10$），第 6 节正文小数 **43 个**（$\le 47$），**0 Warnings / 0 Overfull / 0 Undefined**，三项冻结 SHA-256 逐字节未变，零匿名/元信息/单位误写泄漏。
- **交付快照 PDF SHA-256**：`b17dac969a47c74acb4b24864c11190f2dc80aad9a8ee45ad71984f935a45399`（[phase50_round4_main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/snapshots/phase50_round4_main.pdf)）。

### 4. Step 3 三位全新独立盲审结果（Commit `f6894d4` — **Condition A 达标收官！**）
| 审稿人 | 角色视角 | Soundness | Excitement | Presentation | **Overall** | 置信度 | 完整报告 |
|---|---|---:|---:|---:|---:|---:|---|
| Reviewer A | 知识编辑领域专家（创新性导向） | **4.0** | **4.0** | **4.0** ($\uparrow$) | **4.0 (Accept)** | 4/5 | [phase50_r4_reviewer_a.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r4_reviewer_a.md) |
| Reviewer B | 实证与机制分析专家（严谨性导向） | **4.0** ($\uparrow$) | **4.0** | 3.5 | **4.0 (Accept ↑)** | 4/5 | [phase50_r4_reviewer_b.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r4_reviewer_b.md) |
| Reviewer C | 通用 NLP 研究者（整体价值与表达） | **4.0** | **4.0** | 3.5 | **4.0 (Accept ↑)** | 4/5 | [phase50_r4_reviewer_c.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase50_r4_reviewer_c.md) |
| **三审均值** | — | **4.00** ($\uparrow$) | **4.00** | **3.67** | **4.00 / 5.0 (全票 Accept!)** | — | **触发 Condition A，正式停止迭代并移交人工定稿** |

---

## Phase 50 全周期四轮评分演进总表
| 轮次 | Commit | 正文 / 总页 / 附录表 | A (O / S-E-P) | B (O / S-E-P) | C (O / S-E-P) | **Overall 均值** | 关键突破 |
|---|---|---|---:|---:|---:|---:|---|
| 起点 (P49 R5) | `ace05ec` | 8.00p / 18p / 10表 | 3.5 | 3.5 | 3.5 | **3.50** | 零 GPU 精修基线 |
| **Round 1** | `371f54c` | 8.00p / 18p / 10表 | 3.5 (3.5/3.5/4.0) | 3.5 (3.5/4.0/3.5) | 3.5 (4.0/3.5/3.5) | **3.50** | 补齐 36/36 留出重排 + 受控 L1 干预 + ZsRE 解码审计 |
| **Round 2** | `7142898` | 8.00p / 17p / 9表 | 3.5 (4.0/3.5/4.0) | 3.5 (3.5/4.0/3.5) | 3.5 (4.0/3.5/3.5) | **3.50** | 原生 LORO 600 编辑恢复 + 三幕式结构重塑 |
| **Round 3** | `d1a297f` | 8.00p / 17p / 9表 | **4.0** (4.0/4.0/3.5) | 3.5 (3.5/4.0/4.0) | 3.5 (4.0/4.0/3.5) | **3.67** | 扫描同 $\lambda$ 闭环 + 全量 CF 迁移复核 + §6 降密 |
| **Round 4 (终版)** | `f6894d4` | **8.00p / 17p / 9表** | **4.0** (4.0/4.0/4.0) | **4.0** (4.0/4.0/3.5) | **4.0** (4.0/4.0/3.5) | **4.00 (全票 Accept)** | 留出 CF-64 `A1` 同 $\lambda$ 闭环 + 200 共享主体与全部符号口径清零 |



