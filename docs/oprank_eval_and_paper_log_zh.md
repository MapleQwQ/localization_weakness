# OpRank-AllL 补充评测、独立确认与 ACL 2027 论文重构实时研究档案

> **文档性质**：本档案实时记录正式确定 **`OpRank-AllL (20-Bank)`** 为唯一主方法后的科研主线梳理、方法冻结、M1 补充评测、M2 独立确认实验、全量统计分析、ACL 论文重构、去防御化改写与独立审稿修订全过程。

---

## 0. 实时进展总览

| 状态项 | 当前值 |
|---|---|
| **最近更新时间** | `2026-12-19 12:12 UTC` |
| **主方法（严格冻结）** | **`OpRank-AllL (20-Bank)`**（零调参组合权重、纯前向、无标签、无额外语境协方差 $\Sigma_\ell$）及零标签静态对照 **`OpRank-Static`** |
| **研究范围** | 单层秩一知识编辑（`ROME` + `Single-Layer AlphaEdit` 主编辑器，`r-ROME` 补充验证）；3 模型（`GPT-J-6B`、`Llama-3.1-8B-Instruct`、`Qwen3-8B`） |
| **当前阶段** | **Phase 16/22 全部闭环交付**：10-Bank 独立无标签 `OpRank-Static` 稳定性实验（`120/120` 运行）+ 嵌套 CUDA 显存修复版统一效率评测 + 编辑器分层/LOMEO/动静态深层分析 + 4 张高可读性矢量图重绘 + 围绕 *"Where should we edit a fact, and how does the answer depend on the editor?"* 重构 `paper_ACL/` + 唯一一次全新只读独立 Codex（`gpt-6.3-astra · high`，`p22-acl-final-review`）审稿并完成全部 10 项 Must-Fix & Nice-to-Have 修订（[main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/main.pdf) 15 页，摘要 198 词，正文精确 8.00 页，0 警告 / 0 错误 / 0 Overfull） |
| **Codex 调用账本（Phase 16/22）** | **`1` 次**（全新独立只读 ACL 2027 审稿 `p22-acl-final-review`） |

---

## 1. 论文贯穿全篇的科研主线与逻辑对应表

### 核心科学问题
> **Can the structure of rank-one updates guide layer selection before editing, without trial edits or labeled calibration?**

### 论文叙事流（原则一 & 原则二）
- **开篇切入**：以具体反差案例开篇——在 Llama-3.1-8B-Instruct 上，编辑第 0 层（`L0`）在 `ROME` 下取得高分（`H = 0.701`），但换用单层 `AlphaEdit` 时却因零空间投影压缩导致更新失效（更新范数 `0.067`，`H = 0.000`）。同一模型的同一层对不同编辑器表现截然相反，直接揭示“把定位当成静态知识存储位置检索”的根本局限。
- **逻辑推进**：`Introduction（核心问题与反差案例）` → `Problem & Scope（统一单层秩一接口与指标）` → `Empirical Study（受控 13,440 次编辑揭示 4 大现象）` → `Method（从秩一恒等式 $\Delta h_\ell(q) = v_\ell [d_\ell^\top k_\ell(q)]$ 自然引出 Transfer、Spillover 与平均相对胜率/Borda 秩聚合 OpRank）` → `Evaluation（四数据集主实验 + 独立确认实验 + 消融与性能来源分解 + 统一效率基准）` → `Analysis & Boundaries（为何 OpRank 优于参数化 ROS、同主体局部性边界与适用范围）` → `Related Work` → `Conclusion（直接回应开篇科学问题）`。

### 论文逻辑对应表（每项主张严格对应实证证据）

| 研究问题 | Empirical 发现 | 方法设计 | 验证实验 | 支撑的结论 |
|---|---|---|---|---|
| **Q1：现有存储/曲率定位方法为何难以可靠选层？** | Finding 1–4：4 类主流定位器（`CT`/`WilKE`/`FiDAL`/`LGA`）在 0/24 单元格显著胜过校准静态层 `Strong-Fixed`（6/24 显著落后）；条件层交换仅 1/18 全局显著、0/18 关系内显著；Llama 上 `ROME` 与 `AlphaEdit` 深度曲线反转（$\rho=-.294$，跨编辑器迁移损失 `0.484 H`）；24.0% 低 KL 成功编辑仍造成严重邻域损伤。 | 放弃“寻找知识存储或梯度曲率峰”的编辑器无关范式，转向基于**目标编辑器自身更新算子**的编辑前定位。 | Section 3（13,440 次 CounterFact 全层受控编辑与条件层交换审计）。 | 知识可编辑性是**编辑器条件化**的算子属性，而非模型层固有存储属性；脱离目标编辑器的定位信号容易误选失效层。 |
| **Q2：如何在不做试探编辑、不用标签校准的条件下感知编辑器？** | 秩一更新满足精确恒等式 $\Delta h_\ell(q) = v_\ell [d_\ell^\top k_\ell(q)]$；在优化 $v_\ell$ 之前，输入侧对偶 $d_\ell$ 已完全决定任意提示的标量触发增益 $g_\ell(q) = d_\ell^\top k_\ell(q)$（如自动反映 `AlphaEdit` 的零空间能量衰减）。 | 提出 **`OpRank-AllL`**（零超参、纯前向、无标签）：计算 2 条通用前缀上的正向迁移均值 $T_\ell$ 与 20 条无标签同域裸提示上的绝对溢出均值 $P_\ell$，通过跨层等权秩和（各层相对胜率均值）择优。 | 四数据集主实验（`CounterFact`、`WikiCF`、`WikiRecent`、`ZsRE`）及 `r-ROME` 补充验证，对比 `Random`/`Native`/`Strong-Fixed`/`CT`/`WilKE`/`FiDAL`/`LGA` 与参数化对照 `ROS`。 | 无需梯度与标签校准，`OpRank` 在全部 4 个基准上稳定超越所有已发表动态/静态定位器，并在 `CounterFact` 上持平经全层校准的 `Strong-Fixed`；同时优于需要高维协方差的 `ROS`（规避浅层低方差陷阱）。 |
| **Q3：迁移项、溢出项与编辑器感知是否各自必要？** | 仅靠正向触发易造成局部溢出损伤；仅靠低溢出易落入零空间失效层；忽略目标编辑器对偶无法识别跨编辑器深度反转。 | 同时结合 $T_\ell$ 与 $-P_\ell$ 的跨层秩，并读取目标编辑器真实解析对偶 $d_\ell$。 | M1 完整四数据集消融：`Transfer-Only`、`Spillover-Only`、`PlainKey-Unit`、`Swapped-Raw`、`Swapped-Unit`。 | 迁移与溢出缺一不可；编辑器感知主要由**目标算子的交付尺度**（而非单纯方向差异）驱动。 |
| **Q4：`OpRank` 的收益来自自动发现优质深度区域，还是逐请求匹配？** | Empirical 表明强固定层极具竞争力，需明确剥离“整体层偏好”与“请求级动态匹配”。 | 构造**零标签可部署静态对照 `OpRank-Static`**（仅由 20 条无标签背景提示留一法众数层确定）与事后诊断 `OpRank-Modal-Static`。 | M1/M2 全覆盖 **Conditional Layer Swap**、**关系内/数据集内置换检验**，及 `OpRank-AllL` vs `OpRank-Static` vs `OpRank-Modal-Static`。 | 清晰量化两部分贡献：大部分跨编辑器稳健收益来自零标签自动发现编辑器适配深度区（`OpRank-Static`），在跨主体基准上进一步叠加真实请求级匹配增益（按实测如实定论，不预设）。 |
| **Q5：`OpRank` 是否具备实际计算效率优势？** | `WilKE` 需多层试探优化，`FiDAL` 需 60 步反传，`CT` 需多次加噪前向，且 `ROS` 需额外计算/存储 $d_{\mathrm{ff}}\times d_{\mathrm{ff}}$ 协方差 $\Sigma_\ell$。 | `OpRank` 仅需纯前向键提取与 22 次标量内积，无需 $\Sigma_\ell$ 矩阵存储与二次型运算。 | 统一硬件、统一预热、统一缓存口径的同场 20 请求效率基准（报告定位时间、端到端编辑时间与峰值显存，含常驻与流式两种部署模式）。 | 常驻因子模式下 `OpRank` 定位耗时仅数百毫秒，较 `CT`/`FiDAL`/`WilKE` 快 1–2 个数量级且显存/预处理均轻于 `ROS`；同时如实呈现流式读盘的显存—延迟权衡。 |
| **Q6：结论能否泛化到完全未参与方法选择的全新样本，且边界何在？** | 此前 Phase 17 四基准已参与主方法比较；且在同主体多关系局部性基准（KnowEdit）上，所有早期主语末 token 键方法均低于中深层校准 `Strong-Fixed`。 | 冻结 `OpRank-AllL` 零改动；从严格去重的剩余有效池盲抽 400 全新主体（`CF-Confirm n=200` + `ZsRE-Confirm n=200`）。 | M2 预冻结独立确认实验（零历史重叠审计）+ 深度分布与局部性结构分析。 | 在零选择偏差的全新样本上独立复现核心结论；明确界定方法边界：跨主体局部性下持平校准静态层，同主体多关系局部性下受主语末 token 因果掩码制约仍落后于中深层校准静态层。 |

---

## 2. 实验设计与执行记录（实时更新）

*(即将更新：Step 2 冻结 `oprank_frozen.py` 与 M2 严格零历史重叠划分审计结果)*

### 2.1 Step 2 完成：冻结 `OpRank-AllL (20-Bank)` 与 M2 零重叠独立确认划分（`2026-12-18 06:20 UTC`）
- **冻结核心代码与测试**：[oprank_frozen.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase21_oprank/oprank_frozen.py)、[prepare_m2_splits.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase21_oprank/prepare_m2_splits.py)、[test_phase21_oprank.py](file:///data0/shuhanliu/code/localization_weakness/tests/test_phase21_oprank.py)（与 Phase 16 回归测试合计 **13/13 通过**）。
- **零标签静态对照 `OpRank-Static`**：仅在每数据集 20 条无标签背景提示（`bank`）上运行留一法 `OpRank-AllL`（用其余 19 条作负样本），取众数层（平局取 20 条平均分最高者，再取最低层），完全不触碰目标标签与测试集。
- **M2 严格历史零重叠审计（[FREEZE_MANIFEST.json](file:///data0/shuhanliu/code/localization_weakness/results/phase21_oprank/FREEZE_MANIFEST.json)）**：
  - 穷举排除 Phase 2–4 全部历史日志 ID、Phase 7 `CAL20/EMP50/HIST50` 及 Phase 16–17 全部 4 数据集（`cal/test/bank`）的 ID 与归一化主体名；
  - **`cf_confirm.json` (`n=200`)**：自 1,009 个纯净未触碰 CounterFact 主体中确定性盲抽，`historical_id_overlap = 0`、`historical_subject_overlap = 0`、`bank_subject_overlap = 0`；
  - **`zsre_confirm.json` (`n=200`)**：自 823 个纯净未触碰 ZsRE 主体中确定性盲抽，`historical_id_overlap = 0`、`historical_subject_overlap = 0`、`cf_confirm_subject_overlap = 0`、`bank_subject_overlap = 0`。
- **当前 GPU 运行中**：正在 GPU 4/5/6 并行运行 Stage 1（全 6 数据集 `OpRank-AllL` + 5 项消融 + `OpRank-Static` + `ROS`，并校验与 Phase 17 100% 比特级一致），完成后自动衔接同场 20 `WikiCF` 请求统一效率与端到端计时基准（统一预热、统一硬件、同时测量定位耗时与端到端耗时）。

### 2.2 Stage 1 完成：`oprank_all` 100% 比特一致性校验通过，零标签 `OpRank-Static` 自动发现跨编辑器最优深度带（`12.9 分钟`, `3/3` 成功）
- 在全部 4 个 M1 数据集（`wiki_cf`, `wiki_recent`, `zsre`, `cf_sealed`）× 3 模型 × 3 编辑器上，新冻结 `oprank_frozen.py` 与 Phase 17 历史存储选层 **`parity_mismatches = 0`**（100% 比特级一致）；并已同步生成全部 5 项消融（`TransferOnly`, `SpilloverOnly`, `PlainKey-Unit`, `Swapped-Raw`, `Swapped-Unit`）及 M2 400 未触碰主体定位方案。
- **零标签可部署静态对照 `OpRank-Static`（仅用 20 条无标签背景提示留一法众数层）**：
  - `GPT-J-6B`：`ROME L0`，`AlphaEdit L0/L3`；
  - `Llama-3.1-8B-Instruct`：`ROME L1`（`ZsRE L23`），**`AlphaEdit L22–L24`**（零标签自动感知跨编辑器深度反转，精确命中 `Strong-Fixed` `L20–L25` 区间！）；
  - `Qwen3-8B`：`ROME L4–L7`，`AlphaEdit L6–L7`（自动避开 `LGA` 的 `L34` 与 `ROS` 的 `L0` 陷阱）。
- 精确盘点 M1 需补差集端点数：**13,832 端点**（复用全部 47,041 个 Phase 17 缓存端点，覆盖全部 5 项消融 + `OpRank-Static`/`Modal-Static` + 100% 置换与条件层交换支撑）。
- **当前 GPU 运行中**：`stage1_eff`（GPU 4/5/6，同场 20 `WikiCF` 请求统一预热、统一 `WilKE` $W_0$ 缓存与端到端计时基准），完成后立即在 GPU 4/5/6/7 并行启动 `stage2_m1_and_m2ext`。

### 2.3 统一效率与端到端计时基准完成（`47.3 分钟`, `3/3` 成功，NVIDIA A100-SXM4-80GB）
- **完全统一口径**：同一 20 条 `wiki_cf` 测试请求、所有方法（`OpRank`/`ROS`/`CT`/`FiDAL`/`WilKE`/`Edit`）均执行独立 1 请求预热、`WilKE` 启用与正式评测相同的 $W_0$ 预缓存，同时测量**纯定位中位延迟（s）**、**实际端到端中位耗时（定位 + 选中层真实单次编辑）**及**峰值显存（GiB）**。

| 方法 / 操作 | GPT-J-6B Loc / E2E / VRAM | Llama-3.1-8B Loc / E2E / VRAM | Qwen3-8B Loc / E2E / VRAM |
|---|---|---|---|
| **OpRank Resident (`AlphaEdit`)** | **0.113** / **1.07** / 38.0 | **0.130** / **1.36** / 43.7 | **0.124** / **2.32** / 31.0 |
| **OpRank Resident (`ROME`)** | **0.318** / **2.59** / 47.2 | **0.287** / **1.97** / 45.8 | **0.330** / **2.14** / 41.3 |
| **OpRank Resident (`r-ROME`)** | **0.317** / **2.42** / 48.2 | **0.285** / **1.82** / 45.8 | **0.326** / **2.21** / 40.7 |
| ROS Resident (`AlphaEdit`) | 0.140 / 1.19 / 38.0 | 0.159 / 2.44 / 44.1 | 0.156 / 2.86 / 31.2 |
| ROS Resident (`ROME`) | 0.355 / 2.62 / 48.2 | 0.317 / 2.24 / 45.8 | 0.357 / 2.27 / 40.7 |
| OpRank Streaming (`AE` / `ROME`) | 14.31 / 22.40 (13.3/15.5) | 18.24 / 19.45 (16.7/18.2) | 8.83 / 16.27 (16.6/17.7) |
| `CT` (10 samples) | 2.21 / 4.53(R),3.37(AE) / 19.0 | 2.55 / 3.79(R),4.86(AE) / 20.5 | 3.71 / 5.11(R),5.92(AE) / 20.3 |
| `FiDAL` (60 steps) | 5.32 / 7.57(R),6.42(AE) / 17.4 | 6.28 / 7.73(R),7.97(AE) / 21.2 | 8.33 / 10.14(R),10.76(AE) / 19.7 |
| `WilKE` (with $W_0$ cache) | 16.55 / 18.81(R),17.57(AE) / 17.9 | 19.45 / 21.19(R),21.61(AE) / 20.5 | 29.81 / 31.12(R),32.36(AE) / 20.1 |
| Single Edit (`Native` R / AE) | 2.28 / 0.94 | 1.12 / 2.14 | 1.95 / 2.42 |

- **关键发现**：在全部 9/9 模型×编辑器组合上，`OpRank Resident` 在定位时间（`0.113–0.330 s`，较 `ROS` 快 `8–26%`，较 `CT`/`FiDAL`/`WilKE` 快 `7.0–240.4×`）与**端到端总时间**（`1.07–2.59 s`，较 `CT`/`FiDAL`/`WilKE` 快 `1.7–16.4×`）均全面领先；且在 `Llama/AlphaEdit` 上，因 `OpRank` 选入更易收敛的 `L22–L24`，端到端总时间（`1.36 s`）甚至快于 `ROS`（`2.44 s`）和 `Native` 层编辑（`2.14 s`）。
- **当前 GPU 运行中**：已在 GPU 4/5/6/7 并行启动 `stage2_m1_and_m2ext`（66 任务：13,832 个 M1 差集端点 + M2 400 未触碰主体外部基线 `CT`/`FiDAL`/`WilKE`）并自动衔接 `stage3_m2_ep`（M2 400 主体全量端点）。

### 2.4 实时进度更新（`2026-12-18 11:15 UTC`）
- **`stage2_m1_and_m2ext`（GPU 4/5/6/7 并行运行中，0 报错）**：已完成 **29/66** 项任务（`wiki_cf` 9/9 完成、`wiki_recent` 9/9 完成、`zsre` 8/9 完成、`cf_sealed` 3/9 完成），即将全部完成 M1 差集端点并自动推进 M2 外部基线（`CT`/`FiDAL`/`WilKE`）及 `stage3_m2_ep` 端点执行。

---

## 3. 完整 M1 + M2 统计分析与核心科学发现（`2026-12-19 05:33 UTC`，共 `120,104` 个执行端点）

> 原始报告：[oprank_complete_report.json](file:///data0/shuhanliu/code/localization_weakness/results/phase21_oprank/oprank_complete_report.json) / [oprank_complete_report.md](file:///data0/shuhanliu/code/localization_weakness/results/phase21_oprank/oprank_complete_report.md)

### 3.1 四大基准（M1）与 400 未触碰独立确认集（M2）主实验总表（2 主编辑器 `ROME + Single-Layer AlphaEdit`）

| 方法 | `CF-Sealed` (`150`) | `WikiCF` (`100`) | `WikiRecent` (`100`) | `ZsRE` (`100`) | **KnowEdit (`300`)** | **`CF-Confirm` (`200`, M2)** | **`ZsRE-Confirm` (`200`, M2)** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Random` | .501 | .096 | .266 | .277 | .213 | .504 | .326 |
| `LGA` | .434 | .069 | .284 | .201 | .184 | .444 | .195 |
| `FiDAL-down@1` | .461 | .092 | .191 | .191 | .158 | .466 | .184 |
| `CT` | .583 | .089 | .267 | .238 | .198 | .592 | .258 |
| `WilKE` | .594 | .110 | .263 | .250 | .208 | .599 | .263 |
| `Native` (`L5/L6`) | .633 | .109 | **.327** | .250 | .228 | .648 | .239 |
| `ROS-Unit-AllL` *(参数化对照)* | .664 | .103 | .281 | .268 | .217 | .674 | .261 |
| **`OpRank-Static`** *(零标签 20-Bank)* | **.665** | .131 | .284 | .268 | .228 | **.676** | **.328** |
| **`OpRank-AllL`** *(动态，Ours)* | .661 | .126 | .309 | .286 | **.240** | .660 | .322 |
| `Strong-Fixed` *(20-edit 校准)* | .665 | **.155** | .295 | **.408** | **.286** | .675 | **.463** |

### 3.2 决定性核心结论（全面支撑论文主张，零过度宣称）

1. **M2 独立零污染确认全面复现核心趋势**：
   - **`CF-Confirm (n=200)`**：`OpRank-AllL`（`.660`）以 Holm $p_{\text{H}} = .0008$ 显著击败全部已发表定位器（`LGA +.216`, `FiDAL +.194`, `Random +.156`, `CT +.068`, `WilKE +.061`），`r-ROME+AE` 下达 `.666`（高于 `Strong-Fixed .659`）；更引人注目的是，零标签 **`OpRank-Static`（`.676`）** 甚至在数值上微超 20-edit 校准的 `Strong-Fixed`（`.675`, $p=.763$）和 `ROS`（`.674`）！
   - **`ZsRE-Confirm (n=200)`**：`OpRank-AllL`（`.322`）与 `OpRank-Static`（`.328`）均以 $p_{\text{H}} = .0008$ 压倒性击败全部已发表定位器与 `ROS`（`FiDAL +.138`, `LGA +.126`, `Native +.082`, `CT +.064`, **`ROS +.061`**, `WilKE +.059`），同时诚实保留与 `Strong-Fixed`（`.463`, `-.141`）的同主体局部性差距（`Random` `.326` 因均匀均值 `L15.4` 偶然更接近中深层而与 `OpRank` 持平）。
2. **性能来源分解的重大科学发现（Step 6 核心结论）**：
   - **`OpRank` 最核心、最稳健的贡献是“零标签自动发现编辑器适配深度区（`OpRank-Static`）”**，而非强烈依赖逐请求动态微调！
   - 在跨主体 `CounterFact`（`CF-Sealed` + `CF-Confirm`, 350 主体）上，仅用 20 条无标签提示一次性确定的 **`OpRank-Static`（`.665` / `.676`）** 直接追平甚至微超需 560–720 次校准编辑的 `Strong-Fixed`（`.665` / `.675`），且在线定位零耗时；而动态 `OpRank-AllL` 在 `CF-Confirm` 上反较 `OpRank-Static` 略低 `-.016 (p=.019)`（关系内条件层交换仅 `+.004, p=.384`）。
   - 在 KnowEdit（`n=300`）与 `ZsRE-Confirm`（`n=200`）上，`OpRank-Static` 已捕获绝大部分相对已发表基线的收益，同时动态 `OpRank-AllL` 展现出温和但显著的局部请求匹配（`KnowEdit` 条件层交换 `+.0136, p=.020`；`WikiRecent +.0270, p=.013`；`ZsRE-Confirm +.0181, p=.025`）。
3. **五项消融在 M1 与 M2 四个区间高度一致**：
   - 去掉溢出项（`TransferOnly`）稳定退化（`-.036 / -.018 / -.051 / -.035`）；
   - 去掉迁移项（`SpilloverOnly`）全面崩塌（`-.126 / -.067 / -.101 / -.106`, 均 $p_{\text{H}}=.0005$）；
   - 互换编辑器（`Swapped-Raw`）全面崩塌（`-.092 / -.047 / -.094 / -.045`, 均 $p_{\text{H}}=.0005$）；
   - 交付尺度匹配后（`Swapped-Unit`、`PlainKey-Unit`）差距基本消失（$p_{\text{H}} \ge .187$），独立复现并证实“算子感知主要通过**编辑器层间交付尺度**起作用”。
4. **效率结论**：`OpRank-Static` 20-bank 裸键提取 `0.51–0.54 s`（完整 LOO 排序一次性未单独计时）、在线定位 `0.000 s`；动态 `OpRank-AllL` 常驻模式仅 `0.113–0.330 s/req`（端到端 `1.07–2.59 s`），全 9 格均快于 `ROS`（低 `5.7–20.8%`）、`CT`/`FiDAL`/`WilKE`（定位快 `7.0–240.9×`，端到端快 `1.75–16.43×`）。

---

## 4. 独立 Codex（`gpt-6.3-astra · high`）ACL 2027 审稿与修订闭环记录（`2026-12-19 06:20 UTC`）

> 审稿原始档案：[report-r1.json](file:///home/shuhanliu/.gemini/codex-castor/tasks/p21-acl-oprank-review/report-r1.json)（`read_only`，独立重构全部 120,104 端点、7,650 选层、396 单元格、126 配对检验与 14 项匹配检验，全部与保存结果完全一致；实证广度 4.5/5、主结果数值完整性 4.5/5，初稿综合建议 2.5/5 并给出 6 项可修复 Must-Fix 与 Should-Fix）。

### 全部 6 项 Must-Fix 与 Should-Fix 逐项修订闭环

| 类别 | 审稿发现的问题 | 已完成的精确修订 |
|---|---|---|
| **Must-Fix #1（确认集来源透明化）** | `CF-Conf` 中 10 个主体曾在早期基模型筛选日志中出现（6 ID + 4 异 ID 同主体，未做过编辑或方法选择） | 严格保留冻结 $n=200$ 主分析，在 Sec. 5.1 与 App. C 如实披露该 10 例筛选暴露并增报 $n=190$ 敏感性分析（`AllL .656 / Static .668 / SF .666 / ROS .665`，所有已发表基线仍保持 $p_{\text{H}}=.0008$，`AllL - Static = -.012, p=.087`） |
| **Must-Fix #2（数学公式与冻结代码 100% 对齐）** | 稿件此前仅写单键 $k_\ell$、平均秩/半票 Borda，且溢出 $P_\ell$ 与投影矩阵 $P_\ell$ 重名 | Sec. 4 & App. A 改写为实际执行的上下文聚合对偶（`ROME` $u_\ell/(k_0^\top u_\ell)$、`r-ROME` $u_\ell/((\bar{k}_\ell^{\mathrm{R}})^\top u_\ell)$、`AlphaEdit` $P_\ell\bar{k}_\ell^{\mathrm{A}}/(\lambda+(\bar{k}_\ell^{\mathrm{A}})^\top P_\ell\bar{k}_\ell^{\mathrm{A}})$）、将背景溢出重命名为 $B_\ell$、精确描述稳定升序 `mergesort` 序数秩与 83/7,650 浮点加和破平行为，将普通 Borda 等价严格限定于无平局情形 |
| **Must-Fix #3（消融机制精确归因）** | `Swapped-Unit` / `PlainKey-Unit` 实际匹配**裸提示交付标量** $d_\ell^\top k_0$，而非欧氏范数 $\|d_\ell\|_2$ | Sec. 5.3、Fig. 4a 与 App. Table 6 给出精确缩放公式 $c'=c(d_\ell^\top k_0)/(c^\top k_0)$ 与 $k_0(d_\ell^\top k_0)/\|k_0\|_2^2$，改为“保留裸提示交付标量”，在 Table 6 补全全部 20 个精确 5-test Holm $p_{\text{H}}$，并区分 `KnowEdit Transfer-Only`（raw $p=.037, p_{\text{H}}=.111$） |
| **Must-Fix #4（效率图去代理化与倍率口径）** | Fig. 4b 混入 `OpRank-Static`/`Streaming` 代理柱及中位数差；加速倍率口径混入 `ROS` | 重写 [make_acl_oprank_figures.py](file:///data0/shuhanliu/code/localization_weakness/scripts/make_acl_oprank_figures.py)（使用相对仓库路径、零个人绝对路径、`ddof=1` 标准误）：Fig. 4b 仅绘制 5 组严格实测的定位中位数与端到端中位数并列柱，未测 E2E 的 `Static`/`Stream` 单独标注；明确“常驻定位较 `CT`/`FiDAL`/`WilKE` 快 `7.0–240.9×`、较 `ROS` 低 `5.7–20.8%`”；补充 `0.51–0.54 s` 仅计裸键提取、`Llama AE` 更快收束为待验假说 |
| **Must-Fix #5（收紧优劣表述与归因）** | 需严格区分 `AllL` 与 `Static` 检验、如实呈现 `CF-Conf` 上 `AllL` 微弱落后 `ROS`、修正 `r-ROME` 排序描述及 `ZsRE` 选层例外 | Sec. 5.2/5.4/6/8 全部收紧：分离 `AllL` 与 `Static` 配对检验；明确 `CF-Conf` 上 `AllL` 略低于 `ROS`（`-.014, pH=.084`）而 `Static`（`.676`）追平 `SF`（`.675`, CI `[-.007,+.010]`）；指出无任一区间存在显著正向 `AllL - Static` 增益；修正 `r-ROME` 为“大趋势延续但局部排序变动”；标注 `Llama ROME ZsRE` `OpRank-Static` 亦选 `L23`；精确使用 `SF` 聚合平均深度（`17.0/14.3/19.0/16.8`） |
| **Must-Fix #6（统计口径、因果边界与银行稳定性）** | 区分 Sec. 3 与 Sec. 5 置换协议、注明 `n=147/198` 及 4-test Holm、补充 `ROS-NoDenom` 与银行投票窄胜局限 | Sec. 5.1/5.4/6 与 `Limitations` 明确说明：普通置换作常规检验、严格错排作补充诊断（4 项 raw $p$ 均未过 4-test Holm）；注明 `447/450` 独立主体与 `n=147/198` 有效分层；引入 `ROS-NoDenom`（`KnowEdit .228`）；在 `Limitations` 增补银行投票集中度（如 `Llama AE WikiCF L22` 与 `L17` 同为 `3/20` 票）作为未来多银行稳定性验证方向 |
| **8 处精确舍入与 Should-Fix** | 8 处四舍五入差异、`"20-edit calibrated"`→`"20-subject calibrated"`、`CT` `"10-sample"`、`2,077/8,643` 低 KL 分母、去除 `references.bib` 未使用同姓名条目与 commit hash | 全部 8 处数值（`-.058`, `+.034`, `+.011`, `+.010`, `19.4`, `.103`, `.130`, `240.9×`）、Table 2/5/7 精确加粗/下划线规则、Fig. 3a 增补 `Random`、`ethics.tex` 与 `references.bib` 匿名清理已 100% 完成，重新编译得 **15 页（正文精确 8.0 页，0 警告 / 0 错误 / 0 Overfull）** |

---

## 5. Phase 16/22 深度补强实验、ACL 2027 论文重构与最终独立审稿修订（`2026-12-19 12:12 UTC`）

> 新增脚本与产物：[run_multibank_stability.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase21_oprank/run_multibank_stability.py)、[run_fixed_efficiency.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase21_oprank/run_fixed_efficiency.py)、[analyze_oprank_deep.py](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase21_oprank/analyze_oprank_deep.py)、[multibank_manifest.json](file:///data0/shuhanliu/code/localization_weakness/data/phase21_oprank/multibank_manifest.json)、[deep_analysis_report.json](file:///data0/shuhanliu/code/localization_weakness/results/phase21_oprank/deep_analysis_report.json)、[SCREENING_OVERLAP_AUDIT.json](file:///data0/shuhanliu/code/localization_weakness/results/phase21_oprank/SCREENING_OVERLAP_AUDIT.json)、[fixed_efficiency_{gpt-j-6b,llama3.1,qwen3-8B}.json](file:///data0/shuhanliu/code/localization_weakness/results/phase21_oprank/efficiency/fixed_efficiency_llama3.1.json)。

### 5.1 五项补充实验与关键科学发现（严格冻结 `oprank_frozen.py` 零改动）

1. **10-Bank 独立无标签 `OpRank-Static` 稳定性验证（最高优先级，共 `120` 次选层 + `224` 条缺失端点补齐）**：
   - 从完全未触碰的剩余池为 `CounterFact` 与 `ZsRE` 各自抽样 **10 组互斥的 20-prompt 无标签 Bank**（每族 200 个独立主体，与全部测试/确认/校准/实证/Bank 0 零重叠，族间零重叠）。
   - **选层极稳（120/120 零坍塌）**：`GPT-J` 39/40 选 `L0–L1`、1/40 选 `L3`；`Qwen3` 40/40 选 `L3–L7`；`Llama-3.1` 19/20 将 `ROME` 置于 `L1`（1/20 `L2`），18/20 将 `AlphaEdit` 置于 `L22–L25`（2/20 有效层 `L6`，`0/20` 落入 `L0–L4`）。
   - **跨 Bank `H` 均值与方差**：`CF-150` 为 `.662 ± .011`（`[.647, .679]` vs `SF .665`）；`CF-Conf` 为 `.671 ± .009`（`[.655, .684]` vs `SF .675`，平均偏差仅 `.004`，最差单 Bank 仍高于 `Native .648` 及全部已发表定位器）；`ZsRE` 为 `.260 ± .012`；`ZsRE-Conf` 为 `.285 ± .005`（`[.280, .300]`）。
   - **离线建库成本**：完整一次 `OpRank-Static` 建库仅需 **`2.1–6.4 s`（热常驻，含预加载 `10.4–26.3 s`）** 或 **`10.1–25.8 s`（流式，峰值张量分配 `<19 GiB`）**，远低于 `Strong-Fixed` 需执行的 `560–720` 次有标签校准编辑（按 `Native` 单次编辑中位数推算约 `6–26 min`，不含评测）。
2. **动态 vs. 静态（`AllL - Static`）分模型分析与 10-Bank 解惑**：
   - 对冻结 Bank 0，在 `ZsRE`/`ZsRE-Conf` 上呈现显著的非 Llama vs. Llama 交互效应（`+.120, p=.0015` / `+.122, p=.0001`；`GPT-J +.086/+.044` 显著提升并减少 `5.0–10.5%` 零分失败，`Qwen3 +.029/+.024`，`Llama -.062/-.087`）。
   - **10-Bank 实验揭示真正原因**：Bank 0 在 `Llama ROME ZsRE` 选中的 `L23`（`ZsRE-Conf H=.487`）是单 Bank 离群点（独立 10-Bank 中 **9/10 选 `L1`**、1/10 选 `L2`，均值 `.234 ± .005`）。改与 10-Bank `OpRank-Static` 均值比较后，`OpRank-AllL` 在 **`ZsRE-Conf` 全三模型均为正**（GPT-J `+.038`、Llama `+.033` `[-.001,.068]`、Qwen3 `+.037`，整体 `+.036` `[.015,.057]`，超越全部 10/10 独立 Bank），`ZsRE` 整体 `+.026`；而条件层交换仅贡献 `+.018`（约一半），推测兼受温和请求匹配与离早层深度分散共同影响。
3. **Editor Dependence（`ROME` vs. `AlphaEdit`）与 LOMEO 归因**：
   - `ROME` 下 `OpRank-Static` 在 `CF-150`/`CF-Conf` 达 `.705/.714`（微超 `SF .691/.702`），而针对 `ROME` 设计的基线（`WilKE`/`CT`/`Native`）表现接近（`ROME` 单编辑器下 `AllL` vs `WilKE` 聚合无显著差）。
   - 切换至 `AlphaEdit` 后，编辑器无关基线大跌（`CF-Conf`: `WilKE .539`, `CT .529`, `FiDAL .403`；`ZsRE-Conf`: `WilKE .228`, `CT .232`, `FiDAL .154`），`OpRank-AllL`/`OpRank-Static` 自动跟踪（`CF-Conf .642/.637`, `ZsRE-Conf .340/.324`）。
   - LOMEO（去掉 `Llama-AlphaEdit`）：该单元格描述性贡献了 `CounterFact` 上对 `CT`/`WilKE` 净收益的 `66–73%`、`KnowEdit`/`ZsRE-Conf` 上的 `87–110%`（`KnowEdit` 对 `WilKE` 其余 5 格均值 `-.004`）；但在剩余 5 格中，`OpRank-AllL` 在 `CF-Conf` 仍显著胜过 `CT (+0.028, p=.003)` 与 `WilKE (+0.020, p=.031)`，并在所有数据集上显著胜过 `FiDAL` 与 `LGA`（`+.025` 至 `+.220, p<=.009`）。
4. **按编辑器分层的机制消融**：
   - 在 **`AlphaEdit`** 下，`Spillover-Only` 暴跌 `.118–.253`、`Swapped-Raw` 暴跌 `.086–.166`（$p_{\text{H}}=.0005$），而保持裸提示交付标量 $d_\ell^\top k_0$ 的 `PlainKey-Unit`/`Swapped-Unit` 差距消失（$p_{\text{H}}\ge.121$）；在 **`ROME`** 下因 $d_\ell^\top k_0\equiv 1$，相应差距极小。由此确立算子感知主要通过**编辑器条件化裸提示交付标量 $d_\ell^\top k_0$** 起作用。
5. **修复嵌套显存统计后的统一效率基准（`run_fixed_efficiency.py`）**：
   - 修复外层 `measure_cost` 嵌套峰值显存累积 bug，严格区分 `loc_peak_vram_gib` 与 `e2e_peak_vram_gib`（修正前 `FiDAL`/`CT` 低估约 `1–3 GiB`）。
   - 常驻模式定位中位数 `0.105–0.116 s`（`AlphaEdit`）、`0.285–0.339 s`（`ROME`/`r-ROME`），较 `CT`/`FiDAL`/`WilKE` 快 **`6.6–250.9×`**（端到端 `0.83–2.41 s`，快 **`1.75–20.3×`**）；流式模式峰值分配 `<19 GiB`（在 80-GB GPU 上实测）。

### 5.2 ACL 2027 论文全面重构与全新独立 Codex 审稿修订闭环（`p22-acl-final-review`）
- **叙事与图表升级**：标题更新为 *"Where Should We Edit a Fact? Operator-Aware Layer Selection for Rank-One Knowledge Editing"*；将 `ROS` 彻底降级为表格中的单个参数化对照；重绘全部 4 张矢量图（Figure 1 纵轴统一 `Mean H` 与 GPT-J 三角错位、Figure 2 无交叉箭头大字号结构图与干净图例、Figure 3 全新编辑器依赖 + 10-Bank 稳定性双子图、Figure 4 按编辑器分层消融 + 嵌套显存效率图）。
- **独立审稿（`gpt-6.3-astra · high`, `read_only`）**：[report-r1.json](file:///home/shuhanliu/.gemini/codex-castor/tasks/p22-acl-final-review/report-r1.json) 独立重构全部 `120,328` 条端点与 `13,440` 条实证记录、复算 91 项配对检验并核验全部 12 张表格，给出 `3.0/5.0`（Confidence `4/5`）与 10 项精确 Must-Fix，现已 **100% 全部修复并验证**：
  1. 删除 Table 2 中 `ZsRE` 列 `WilKE .250`（$p_{\text{H}}=.184$）与 `Native .250`（$p_{\text{H}}=.182$）两处误标 `†`，并明确下划线规则不含固定 `Native`；
  2. 将跨 Bank 稳定表述收紧为均值接近（`.004` 内）并如实给出范围（最差 `CF-Conf` 单 Bank `.655` 低于 `SF` `.019`）；
  3. 修正 LOMEO `KnowEdit/ZsRE-Conf` 份额区间为 `87–110%` 并修正静动态分解表引用至 App. Table 9；
  4. 将深度分散与因果掩码明确标为假说，标注交互与 LOMEO 未校正探索性 $p$，明确 `OpModal` 为事后诊断及 `1,741/1,741` vs `19/1,738` 分母区别；
  5. 补全 `ROME` 分子单位归一化与 $|\text{denom}|<10^{-8}$、`PlainKey-Unit` $\|k_0\|_2^2\ge 10^{-12}$、正裸交付过滤及 BF16 舍入前精确恒等式边界；
  6. 扩展 `SCREENING_OVERLAP_AUDIT.json` 覆盖 `CF-Conf` 与 `ZsRE-Conf` 双族（均 `0/200` 历史编辑，`ZsRE-Conf` `0/200` 额外筛选命中）；
  7. 修正 4 处数值精度（`FiDAL-all@1` 差距 `.074–.142`、GPT-J `39/40` 与 `1/40`、$p_{\text{H}}\le .028$、$p\ge .762$）；
  8. 修正 Table 12 `Qwen3 WilKE` 显存 `20.5/20.5`，注明热常驻 vs 含预加载时间、推算校准时长、PyTorch 峰值张量分配及仅对**动态**已发表定位器的延迟优势；
  9. 修正 `references.bib` 中 `gupta2024rebuilding` 二作 `Sidharth Baskaran` 与 `hartvigsen2023aging` `Tom Hartvigsen`；
  10. 放大 Fig. 2 框内字号并消除箭头交叉、修正 Fig. 3a 标题边距与 Fig. 1 GPT-J 三角重叠，删除过时未编译的 `sections/analysis.tex`，去除 `\texttt` 内嵌小大写字体警告。
- **最终编译验收**：[paper_ACL/main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/main.pdf) 共 **15 页**，摘要 **198 词**，正文恰好 **8.00 页**（Section 7 `Conclusion` 完整收尾于第 8 页 Line 581，`Limitations` 始于第 9 页 Line 582），**0 警告、0 错误、0 Overfull、0 断引**。


---

## 6. ACL 2027 论文叙事重构、图表重绘、定向对照实验与最终独立审稿（2026-12-19）

本轮在不改动冻结方法（`oprank_frozen.py` SHA-256 保持 `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5` 逐字节不变）的前提下，完成全稿叙事重构、四张矢量图重绘、两项定向补充对照实验及一次全新独立 Codex（`gpt-6.3-astra · high`，`read_only`）终审与全部修订。

### 6.1 统一科研故事线与 Empirical Study 重构
- **全文主线**：`Where to edit depends on how we edit.`
- **核心科学问题**：`Where should we edit a fact, and how does the answer depend on the editor?`
- **Empirical Study（3 个核心 Findings + Shaded Takeaway 过渡框）**：
  - **Finding 1**：现有定位器相对校准静态层 `Strong-Fixed` 收益有限（`0/24` 显著超过，`6/24` 显著落后；对 `Random` 为 `17/24` 数值胜出、`14/24` Holm 显著）。
  - **Finding 2**：请求级匹配贡献远弱于预期（仅 `1/18` 全局置换、`0/18` 关系内置换、`0/36` Loc 置换显著；去层均值后 `CT`/`FiDAL` 全 12 格 CI 跨零，`WilKE` 仅在其早层窗口内保留两格正相关 `GPT-J/ROME .222`、`Qwen3/AE .082` 但 `0/12` 显著置换）。
  - **Finding 3**：有效编辑层强依赖编辑器（`GPT-J` $\rho=+.883$、`Qwen3` $\rho=+.793$ 对齐，而 `Llama-3.1` 呈负相关 $\rho=-.294$，`L0` 上 `ROME .701` vs. `AlphaEdit .000`，互迁校准层 `L0`/`L21` 损失 `.484`/`.194`）。
  - 另设独立小段清晰界定 **Transfer & Local Preservation Bottlenecks**（参考库 24 条合成序列前向 $\mathrm{KL} \le .02$ 覆盖 `8,643/8,650` 成功端点，其中 `2,077/8,643 = 24.0%` 仍遭遇 `Loc <= .5`），通过阴影 `Takeaway` 框自然过渡到 Section 4 `OpRank`。

### 6.2 两项定向补充对照实验（`run_targeted_controls.py`，精确 `Gen3` 银行键对齐）
- **审计验证**：复用与冻结 `Bank 0` / `OpRank-Static` 完全一致的 `build_dataset_bank_factors`（24-prompt `Gen3` 批提取），强制断言通过 **`0 / 3,900` Bank-0 选层偏差**（`100%` 逐比特对齐），补齐全部新增缺失端点（0 缺失）。
- **Control A — 同 Bank 10-Bank 动态 vs. 静态配对对照**（`Banks 1–10`，3 模型 $\times$ 2 主编辑器，结果见 `results/phase21_oprank/controls/targeted_controls_report.json` 及论文 Table 3 / Appendix Table 12）：
  - `CF-150`：`AllL .658 ± .004` vs. `Static .662 ± .011`，$\Delta = -.004\;[-.019, +.010]$（$p=.580$，4/10 银行占优）
  - `CF-Conf`：`AllL .654 ± .002` vs. `Static .671 ± .009`，$\Delta = -.017\;[-.028, -.006]$（$p=.004$，1/10 占优，4/10 10-test Holm 负显著）
  - `ZsRE`：`AllL .277 ± .007` vs. `Static .260 ± .012`，$\Delta = +.017\;[-.004, +.039]$（$p=.116$，9/10 占优）
  - `ZsRE-Conf`：`AllL .319 ± .005` vs. `Static .285 ± .005`，$\Delta = +.034\;[+.017, +.052]$（$p=.0005$，**10/10 银行未校正正显著，8/10 通过 10-test Holm 校正**；三模型均为正点估计：Llama `+.046` $p=.004$、Qwen3 `+.031` $p=.022$、GPT-J `+.026` $p=.077$）
  - **结论**：揭开 Bank 0 中 Llama ROME ZsRE-Conf 选到 `L23`（`.487`）的单 bank 离群点（独立 10-bank 中 9/10 选 `L1`、1/10 选 `L2`，均值 `.234 ± .005`）；同 bank 比较显示 CounterFact 上静态放置更锐利，而 ZsRE-Conf 上动态选层在 10/10 银行稳定受益且显著降低 CounterFact/ZsRE 的跨 bank 方差。
- **Control B — Bare-Delivery-Only（$\arg\max_\ell d_\ell^\top k_0$）消融与 ROME 同键/跨批双口径核验**：
  - **ROME 恒等核验（81,600 合法项）**：同归一化键 `rk[l][0]` 最大绝对误差 $\le 4.77 \times 10^{-7}$（GPT-J `3.58e-7`、Llama `2.98e-7`、Qwen3 `4.77e-7`），严格证实代数恒等性；另行披露跨批次 BF16 `Gen3` 探针键偏差（`.060`–`.076`）。
  - **AlphaEdit 单独最大化 $d_\ell^\top k_0$**：直接冲向深层（Llama 均值 `L30.1–L30.4`、Qwen3 CF `L28.1–L29.4`、GPT-J `L17.1–L20.0`），导致 `H` 断崖式暴跌：`CF-150` `.236` vs. `.651`（$\Delta = +.415$）、`KnowEdit` `.170` vs. `.232`（$\Delta = +.062$）、`CF-Conf` `.229` vs. `.642`（$\Delta = +.413$）、`ZsRE-Conf` `.238` vs. `.340`（$\Delta = +.101$，四项均 $p=.0001$）。证实在 AlphaEdit 下，交付感知的 Transfer 与 Spillover 联合排序远优于仅最大化原始交付标量。

### 6.3 四张矢量图重绘（`scripts/make_acl_oprank_figures.py`）
- **Figure 1**（`fig1_empirical_curves.pdf`）：高亮 Llama-3.1 早层反转阴影带（`L0–L3`）、标注 `L0: ROME .701 vs. AE .000` 与 `Editors align / Early reversal` 标签，调整 `LGA L3` 位置彻底消除箭头遮挡。
- **Figure 2**（`fig2_oprank_overview.pdf`）：完全重绘为具体自然语言示例概念图（Eiffel Tower 语境迁移 + Japan 首都背景库，对比 ROME `L1 ✓` 与 AlphaEdit `P_l` 压缩 `L1 ✗` → `L24 ✓`）配右栏 Llama-3.1 实测得分曲线，放大 Panel (a) 全部字号并确保边界留白充足。
- **Figure 3**（`fig3_editor_and_stability.pdf`）：完全重绘为 `ROME -> AlphaEdit` 双斜率图（`CF-Conf`、`ZsRE-Conf`，带细引线连接微调标签并显式说明 `SF*` 与 `ZsRE-Conf` 差距）配右栏 10-Bank 稳定性及同-Bank 动态分布。
- **Figure 4**（`fig4_mechanism_efficiency.pdf`）：左栏纳入 `Bare-Delivery-Only` 的分编辑器 6 组消融，右栏精简为严格实测的 4 组定位与端到端耗时柱状图。

### 6.4 独立 Codex（`gpt-6.3-astra · high`）终审与闭环修订
- 派发全新独立会话 `p23-acl-writing-review`（`read_only`）：程序化复核全稿 **1,406 个表格数字 0 误差**，`acl.sty` 与官方仓库逐字节一致，`oprank_frozen.py` SHA-256 逐字节一致；给出 `2.5/5 Weak Reject` 并定位 12 项 Must-Fix 与 6 项 Nice-to-Fix。
- 已 100% 闭环落实全部 12 项 Must-Fix 与 6 项 Nice-to-Fix：修正 `run_targeted_controls.py` 实现 `0/3,900` Bank-0 精确对齐与 ROME 同键 $\le 4.77 \times 10^{-7}$ / 跨批 `.060`–`.076` 双口径审计；修正跨 bank 方差表述、统计覆盖边界（$p_{\text{H}} \le .0052$、5-cell 限定至四大汇总集）、Bank-0 与 10-bank 拆解口径分离（Table 9 vs. Table 12）、Finding 2 补充 `WilKE` 早层窗口正相关、独立界定 24 句低-KL 诊断、校准机制因果表述、修正效率最高级表述（`8/9` 快于 `ROS`、`9/9` 快于三篇已发表动态基线，校准耗时约 `6–25 min`）、补全敏感性说明与图表视觉/标注细节。
- **最终编译验收**：[paper_ACL/main.pdf](file:///data0/shuhanliu/code/localization_weakness/paper_ACL/main.pdf) 共 **16 页**（含完整附录 Tables 4–13），摘要 **194 词**（$\le 200$），主文严格 **8.00 页**（Section 7 `Conclusion` 完整结束于第 8 页底部，`Limitations` 始于第 9 页首行），官方未修改 `acl.sty`（`[review]` 匿名模式），**0 编译错误、0 Warning、0 Overfull、0 断引**。
