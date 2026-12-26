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

### 4. Step 3 三位全新独立盲审（进行中）
- 正在以 Round 2 本地 commit 为 `base_ref`，在独立只读 worktree 中并行派发三位全新盲审（Reviewer A / B / C，仅阅读 `paper_ACL/snapshots/phase50_round2_main.pdf`）。


