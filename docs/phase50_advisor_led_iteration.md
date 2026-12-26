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

### 4. Step 3 三位全新独立盲审（进行中）
- 正在以最新本地 commit 为 `base_ref`，在独立只读 worktree 中并行派发三位全新盲审（Reviewer A / B / C，仅阅读 `paper_ACL/snapshots/phase50_round1_main.pdf`）。
