# OpRank ACL 2027 重构日志：以 Native Fixed 替代 Strong-Fixed

> **项目约束与原则**：
> 1. 严格冻结已确定的 `OpRank` 与 `OpRank-Static` 方法（`src/locweak/phase21_oprank/oprank_frozen.py`, SHA-256 `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`），不修改评分公式、探针或超参数。
> 2. 全文（摘要、引言、问题定义、实证研究、方法、评测、相关工作、结论、局限与附录、全部图表）移除 `Strong-Fixed`，统一采用原 Evaluation 中的预设固定层作为 **`Fixed`** 基线（GPT-J: ROME `L5` / AlphaEdit `L5`；Llama-3.1: ROME `L5` / AlphaEdit `L6`；Qwen3: ROME `L5` / AlphaEdit `L6`）。
> 3. 完整保留历史代码、原始结果与研发日志（位于 `results/` 与 `docs/`），确保全过程可追溯。
> 4. 实时维护本文档，记录 `Fixed` 溯源核查、实验设计、代码实现、实验结果、数据分析、论文改写与独立审稿全过程。

---

## 一、全流程进度追踪

| 阶段 | 状态 | 任务说明 |
|---|---|---|
| Step 1 | 完成 | 核查 `Fixed`（原 `Native`）代码/文献溯源与独立性，与 Codex（`p28-fixed-design`）共同确定实证重构、补充实验协议、叙事主线与图表设计方案 |
| Step 2 | 完成 | Codex（`p28-impl-suite`）完成 `src/locweak/phase28_fixed/` 与 `tests/test_phase28_fixed.py`，Gemini 独立审核代码并复验 **27/27 pytest 通过**、`oprank_frozen.py` 哈希未变 |
| Step 3 | 完成 | 全部 1,742 个补充端点（去重缺失归零）与 `WikiCF LGA` 耗时实测全部完成，生成权威报告 `results/phase28_fixed/fixed_revision_report.json` 与 `.md` |
| Step 4 | 完成 | Codex（`p28-fig-redesign`）按 ACL 1:1 规范（精确宽度 `453.60 pt`、零光栅图像）重绘全部 4 张矢量图（彻底移除 Strong-Fixed，升级带具体案例的 Figure 2、3 面板 Figure 3 与含 LGA 离/在线对比的 Figure 4），Gemini 逐张 300-DPI 视觉审核通过 |
| Step 5 | 完成 | 围绕"Where to edit depends on how we edit"重写全部章节（`paper_ACL/`），彻底清除 `Strong-Fixed`；编译通过：**正文精确 8.00 页**（Conclusion 止于第 8 页，Limitations 始于第 9 页）、Abstract 189 词、**零 Overfull/Warning/Error**，Gemini 完成全部 18 页视觉巡检 |
| Step 6 | 完成 | 全新独立只读 Codex（`p28-acl-review`）完成严格 ACL 主会审稿（验证 731 个数字零误差，指出 7 项 Major + 9 项 Minor）；已逐条落实 Major 2–7 与 Minor 1–8（尊重用户移除 `Strong-Fixed` 的明确要求，并在 Limitations 明确资源范围对比边界），同步重绘 Figure 2/3 并完成正文精修，重新编译仍为**精确 8.00 页、零 Overfull/Warning/Error** |
| Step 7 | 完成 | Gemini 全文通读去冗精修 + 全新独立只读 Codex（`p28-final-audit`）执行零容忍终审（核验 1,897 个数字、922 项 Holm 校正、9,600 实证 + 115,802 评测端点、全部 15 张表与 4 张图，判定 `PASS-WITH-MINOR-FIXES`）；已将全部 13 项微小精度与视觉细节（含 Figure 2 标签宽度）100% 修正清零 |
| Step 8 | 完成 | 终版 PDF 重编译通过（**精确 8.00 页正文**、第 9 页 `Limitations`、总计 19 页、**零 Overfull/Warning/Error**、`oprank_frozen.py` 与 `acl.sty` 哈希未变），同步更新 `docs/REPRODUCE_OPRANK.md` 与本文档完整交付报告 |

---

## 二、Step 1 初步核查记录

### 2.1 仓库与冻结方法核查
- 仓库 `/data0/shuhanliu/code/localization_weakness` 已回退至 GitHub `origin/main`（`96acef6`）。
- `NATIVE_LAYER` 最早于 Phase 16 评估代码 `src/locweak/phase16_eval/run_cal.py:55-65`（commit `f68f55e`）硬编码确定：
  - `gpt-j-6b`: ROME `L5`, r-ROME `L5`, AlphaEdit `L5`
  - `llama3.1`: ROME `L5`, r-ROME `L5`, AlphaEdit `L6`
  - `qwen3-8B`: ROME `L5`, r-ROME `L5`, AlphaEdit `L6`
- 文献初步核查：
  - **ROME**（Meng et al., 2022）：GPT-J-6B 官方默认编辑层为 **`L5`**（因果效应中心）；EasyEdit 标准配置在 Llama-3-8B / Qwen 系列 ROME 中亦采用单层 **`L5`**。
  - **AlphaEdit**（Fang et al., ICLR 2025）：官方多层编辑窗口为 GPT-J **`[3, 4, 5, 6, 7, 8]`**（下中位 `L5`）与 Llama-3-8B **`[4, 5, 6, 7, 8]`**（精确中点 **`L6`**）；Qwen3-8B 尚未被原论文直接覆盖，迁移 Llama-3 同构 8B 窗口中点 **`L6`** 作为单层适配预设（须在论文中明确区分官方多层窗口与本文单层中点适配，不将其表述为原作者官方单层推荐）。

### 2.2 Empirical-50 全层扫描（9,600 次编辑）中 `Fixed` 的初步真值提取
从 `results/phase7_empirical/scans/*_empirical_shard*.jsonl`（$50 \times (28+32+36) \times 2 = 9{,}600$ 次全层编辑）直接提取 `Fixed` 对应层真实指标：

| Model / Editor | Fixed Layer | $H$ | Eff | Gen | Loc | KR | 备注（L5 / L6 对照） |
|---|---:|---:|---:|---:|---:|---:|---|
| GPT-J / ROME | `L5` | **0.7137** | 1.000 | 0.700 | 0.821 | 0.959 | L5=0.7137, L6=0.6814 |
| GPT-J / AlphaEdit | `L5` | **0.6639** | 1.000 | 0.620 | 0.907 | 0.962 | L5=0.6639, L6=0.6798 |
| Llama-3.1 / ROME | `L5` | **0.5885** | 1.000 | 0.640 | 0.765 | 0.996 | L5=0.5885, L6=0.5838 |
| Llama-3.1 / AlphaEdit | `L6` | **0.5009** | 0.920 | 0.450 | 0.982 | 0.996 | L5=0.5222, L6=0.5009 |
| Qwen3 / ROME | `L5` | **0.5839** | 1.000 | 0.550 | 0.925 | 0.999 | L5=0.5839, L6=0.5838 |
| Qwen3 / AlphaEdit | `L6` | **0.5990** | 1.000 | 0.540 | 0.957 | 1.000 | L5=0.5893, L6=0.5990 |

> 初步观察：`Fixed` 在 **5/6** 组中取得全部非 Oracle 方法最高均分（仅 Llama-3.1/ROME 低于 CT `.671` 与 LGA `.658`，尚待完成配对显著性检验与 Holm 校正）。
>
> **下一步**：等待 Codex（`p28-fixed-design`）完成独立溯源审查、补充实验可行性摸底与重构设计方案后，汇总确认正式实验协议。

### 2.3 Codex 独立溯源与设计审查结论（`p28-fixed-design`）及已冻结的实验协议

1. **`Fixed` 溯源与独立性核查结论**：
   - `NATIVE_LAYER` 在 `src/locweak/phase16_eval/run_cal.py:55-65` 中为硬编码常量字典（`SHA-256` 自首次提交 `f68f55e` 至今未变），**机械上完全独立于校准扫描结果**；`results/phase16_formal/cal/static_picks.json`（Dec 16, 18:16 UTC）早于正式评测端点（Dec 17, 07:52 UTC），`f68f55e`（Dec 18, 04:51 UTC）早于 Confirmation 端点（Dec 18, 15:40 UTC）。
   - **诚实边界**：因该字典晚于 Phase 7 实证扫描完成时间（Dec 14），论文将如实表述该预设源于常规 ROME 深度（`L5`）与 AlphaEdit 多层窗口下中点适配（GPT-J `[3..8]→5`、Llama-3 `[4..8]→6`，并迁移至 Qwen3-8B），回顾性应用于实证全层扫描，并同步报告 `Uniform L5` 与 `Uniform L6` 邻近预设敏感性（绝不事后挑层）。
2. **新版实证研究（9,600 次编辑）核心框架**：
   - **Finding 1**：`Fixed` 在 5/6 组取得最高非 Oracle 均值；24 组已发表定位器对比 `Fixed` 为 **0/24 显著胜出、8/24 显著落后**（每组 6-comparator Holm，含 Random 与 Oracle；Llama/ROME 上 CT `+.082` 与 LGA `+.069` 经 Holm 校正后均为 `p_H=.102`）。
   - **Finding 2**：条件层置换（全局 1/18、关系内 0/18 显著）+ 精确宏观增益分解（`+.073 = +.069` 深度偏好 `+ .004` 请求匹配）+ 真实扫描案例（CF `7005` Iraq→Milan 与 CF `10443` Portugal→Rome，明确标注为说明性案例）。
   - **Finding 3（新版无事后挑层 Table 2）**：采用**架构归一化深度区间** `Early [0,25%)` / `Middle [25%,75%)` / `Late [75%,100%)`（28/32/36 均被 4 整除，不依赖任何结果挑层），结合跨编辑器 Spearman $\rho$（`+.883`、`-.294`、`+.793`）与 9-test Holm 编辑器×深度交互检验（Llama Early–Middle `+.244 [.162,.324]`, `p_H=.0009`；Qwen Middle–Late `-.200`, `p_H=.0009`），并在附录补充三等分与 Leave-One-Relation-Out 敏感性。
3. **Evaluation 统计契约与补充实验计划（Step 2–3）**：
   - **主统计族**：为 `OpRank` 与 `OpRank-Static` 分别构建 7-comparator Holm 族（`Random, Fixed, LGA, CT, FiDAL-down@1, WilKE, ROS`），并单独检验 `OpRank` vs. `OpRank-Static`（7 列原提示池 + 4 列配对 10 组提示池）。
   - **高价值补充 GPU 实验束（全部写入独立目录 `results/phase28_fixed/`，绝不覆盖历史数据）**：
     1. `OpRank-Static` 20 提示池 Leave-One-Out 消融重放（`TransferOnly`、`SpilloverOnly`、`SwappedRaw` / `Shared-ROME` / `Shared-AlphaEdit`、`SwappedUnit`、`PlainKeyUnit`）及补跑确认集/主集缺失端点；
     2. `Fixed` 邻近预设敏感性完整补齐：`Uniform L5`（仅缺 30 端点）+ `Uniform L6`（缺 1,122 端点）；
     3. 无过滤 `LGA` CounterFact 敏感性（`L2/L1/L6`，净增仅 11 端点）；
     4. 同口径 `WikiCF` 20 校准样本 `LGA` 离线梯度定位耗时与显存实测（3 模型并行，验证选层 `0/4/3`）。
   - **纯缓存保留分析**：`OpRank` 分层条件层置换、Dynamic 共享几何对照与全部 10 组提示池稳定性分析（`OpRank-Static` 相对 `Fixed` 胜率：`CF-150 10/10`、`CF-Conf 10/10`、`ZsRE 9/10`、`ZsRE-Conf 10/10`）。

---

## 三、Step 3 补充实验执行进展

### 3.1 `OpRank-Static` 20 提示池留一法消融重放与 `WikiCF LGA` 离线耗时（已完成）
- **一致性校验**：GPT-J、Llama-3.1、Qwen3 三模型在全部 4 组原始提示池（`cf_sealed`, `wiki_cf`, `wiki_recent`, `zsre`）上 **100% 复现** 冻结版 `OpRank-Static` 选层与投票分布。
- **同步 `WikiCF LGA`（20 校准样本，独占 A100-80GB）实测结果**：
  - GPT-J-6B：选中 `L0`，耗时 **`291.5 s`**（对比常驻 `OpRank-Static` `2.15–6.24 s`）
  - Llama-3.1-8B-Instruct：选中 `L4`，耗时 **`363.0 s`**（对比常驻 `OpRank-Static` `2.49–5.81 s`）
  - Qwen3-8B：选中 `L3`，耗时 **`402.2 s`**（对比常驻 `OpRank-Static` `2.16–6.36 s`）
- **关键机制发现（`OpRank-Static` 消融选层）**：在 Llama-3.1/AlphaEdit 上，完整 `OpRank-Static` 稳定选中 `L22–L24`，而去掉 Transfer（仅 Spillover）会坍缩至 `L0/L1`、去掉 Spillover（仅 Transfer）会漂移至末层 `L30/L31`（`cf_sealed` 为 `L18`）、换用 ROME 原始对偶（`SwappedRaw`）同样回落至 `L1`。说明 Transfer、Spillover 与编辑器条件化对 `OpRank-Static` 同样不可或缺。

### 3.2 全部 6 个补充实验束的缺失端点补全（GPU 4/5/6 并行运行中）
- 去重总计仅 **1,742 个缺失端点**（`uniform_l5`: 30、`uniform_l6`: 1,122、`unfiltered_lga_cf`: 42、`static_shared_raw`: 145、`static_ablations_confirm`: 246、`static_ablations_primary`: 188）：
  - GPU 4 (`gpt-j-6b`): 654 端点
  - GPU 5 (`llama3.1`): 1,037 端点
  - GPU 6 (`qwen3-8B`): 51 端点

### 3.3 补充实验完整结果总结（`results/phase28_fixed/fixed_revision_report.json`，缺失数 = 0）
1. **`Fixed` 预设敏感性（`Fixed` vs. `Uniform L5` vs. `Uniform L6`，6 数据集全覆盖）**：
   - `CF-150`：`Fixed .633` / `L5 .635` / `L6 .627` → `OpRank-Static (.665)` 均显著领先（`+.032 / +.031 / +.038`, $p\le .0036$）。
   - `CF-Conf`：`Fixed .648` / `L5 .646` / `L6 .635` → `OpRank-Static (.676)` 均显著领先（`+.028 / +.030 / +.041`, $p\le .0012$）。
   - `ZsRE-Conf`：`Fixed .239` / `L5 .236` / `L6 .259` → `OpRank-Static (.328)` 与 `OpRank (.322)` 均大幅领先（`+.063` 至 `+.092`, $p=.0001$）。
   - `KE Avg.`：`Fixed .228` / `L5 .220` / `L6 .225` → `OpRank (.240)` 均高于三者（对 `Uniform L5` `+.020`, $p=.036$）；`WikiRec` 上 `OpRank (.309)` 与 `Uniform L5 (.309)` 持平。
2. **无过滤 `LGA` CounterFact 敏感性（`L2/L1/L6`，消除 Qwen `L34` 边界异常）**：
   - `LGA unfiltered` 升至 `.589`（CF-150）/ `.600`（CF-Conf），但 `OpRank-Static` 仍以 `+.0765` / `+.0762`（$p=.0001$）大幅领先；即使完全剔除 Qwen3，`Static - LGA` 仍达 `+.0440` / `+.0568`（$p\le .0004$）。
3. **`OpRank-Static` 消融与编辑器感知（6 数据集全覆盖）**：
   - **共享几何对照**：在 `CF-Conf` 上，接收编辑器条件化的 `OpRank-Static (.676)` 同时显著优于 `Shared-ROME (.589, +.087, p=.0001)` 与 `Shared-AlphaEdit (.641, +.035, p=.0001)`；`CF-150` 同样双赢（`+.086 / +.025`, $p=.0001$）。（`ZsRE` 原始池下两编辑器原本选中同层 `0/23/7`，故精确打平。）
   - **组件消融**：在 `CF-Conf` 上去掉 Transfer（`SpilloverOnly`）导致下降 `+.100`（AlphaEdit `+.201`），去掉 Spillover（`TransferOnly`）下降 `+.030`（ROME `+.071`），换用对方原始对偶（`SwappedRaw`）下降 `+.122`（全部 $p_{\text{H}}=.0005$）；`ZsRE-Conf` 上 `SpilloverOnly` 与 `TransferOnly` 分别下降 `+.183` 与 `+.077`（全部 $p_{\text{H}}=.0005$）；幅度匹配对照（`SwappedUnit` / `PlainKeyUnit`）在 `CF-Conf` 上差值微小不显著（`-.004 / +.008`），与动态版机制结论完全一致。
4. **效率对照（不含 Strong-Fixed，纳入同口径 `WikiCF LGA`）**：
   - 离线一次性配置：`Fixed = 0 s`、`OpRank-Static` 常驻 `2.15–6.36 s`（流式 `10.1–25.8 s`）、`LGA` 20 标注梯度 `291.5–402.2 s`（`OpRank-Static` 快约 **47–186×** 且零标签）。
   - 在线逐请求定位：`Fixed / OpRank-Static / LGA = 0 s/req`、常驻 `OpRank` `0.11–0.34 s/req`（均值 `0.21 s`）、`CT` `2.70 s`、`FiDAL` `6.53 s`、流式 `OpRank` `15.7 s`、`WilKE` `21.2 s`。


---

## 四、论文逐章修改与四张矢量图重构总结

本次重构彻底移除了 `Strong-Fixed` 及旧版校准预算叙述（全文、正文表、附录表、全部 4 张活跃矢量图及 PDF 均经严格检索清零），以统一核心论点 **“Where to edit depends on how we edit”** 贯穿全文，最终定稿 `paper_ACL/main.pdf` 精确满足 **ACL 2027 主会 8.00 页硬性要求**（`7 Conclusion` 止于第 8 页第 546 行，`Limitations` 始于第 9 页第 547 行，总计 19 页，渲染后 Abstract 约 195 词 $\le 200$ 词，**零 Overfull/Warning/Error**，官方 `acl.sty` 与冻结核心 `oprank_frozen.py` 哈希分毫未改）：

| 章节 / 图表 | 核心改动与设计理由 |
|---|---|
| **Abstract** (`sections/abstract.tex`) | 约 195 词；紧扣 9,600 次实证编辑 → 预设 `Fixed` 与跨编辑器深度反转 → `OpRank`/`OpRank-Static` 无标签预编辑对偶排序 → 同时报告原提示池（`+.028/+.089`）与 10 组提示池（`+.023/+.046`）确认集收益，并坦诚标注 10 组 `ZsRE-Conf` 落后于 `Random` 的边界及相对分层梯度 `LGA` 约 `84×` 的 warm-resident 离线配置提速。 |
| **§1 Introduction** (`sections/intro.tex`) | 精炼引出两大实证张力（预设层已匹敌四类已发表定位器适配、Llama-3.1 上 ROME 与单层 AlphaEdit 深度排序反转），清晰界定相对 Hase et al. (2023)、Datta et al. (2026)、Yan et al. (2025) 的核心创新：在目标优化之前跨全部候选层评估接收编辑器的归一化输入侧对偶向量，统一无标签离线静态发现与动态定位。 |
| **§2 Problem Formulation** (`sections/formulation.tex`) | 拆分为 **2.1 Knowledge Editing** 与 **2.2 Layer Selection** 两小节，明确区分 **preset (`Fixed`) / static (`LGA`, `OpRank-Static`) / dynamic** 三类选层范式，以及 `OpRank` 严禁接触目标答案 $y^*$、梯度或试编辑的信息边界。 |
| **§3 Empirical Study** (`sections/empirical.tex`) | 全面基于 9,600 次无缺失单层扫描重写；Table 1 统一以 `Fixed` 为参照并报告 6-comparator Holm 检验；新增预设无挑层架构归一化四分深度表 **Table 2**（`Early [0,25%) / Middle [25%,75%) / Late [75%,100%)`）；重构三大 Finding，并在 Finding 2 中加入两例真实扫描事后说明案例（CF 7005 与 CF 10443）。 |
| **§4 Method** (`sections/method.tex`) | 严格限定预目标对偶性质适用于本文配置的秩一编辑器（`ROME`/`r-ROME`/单层 `AlphaEdit`），精确定义 $k_\ell(q)$ 为 MLP 输出投影输入、明确 `ROME` 的 $u_\ell$ 定义与 `AlphaEdit` 在小投影能量极限下的收缩效应，区分层内精确比值与跨层启发式排序，将 `OpRank-Static` 清晰定义为 20 条提示逐一留一法胜出层的众数。 |
| **§5 Evaluation** (`sections/evaluation.tex`) | 移除 `Strong-Fixed`，Table 3 改标 `FIXED (Table 5)` 并采用 7-comparator Holm 检验；§5.2 呈现原提示池 + 10 组无交叠提示池（`Fixed` 胜率 `10/10, 10/10, 9/10, 10/10`、`LGA` `40/40` 提示池-划分对比）及 `Uniform L5/L6`、无过滤 `LGA` 敏感性；§5.3 拆清静态 vs 动态双模态与 `ZsRE` 前缀代理归因；§5.4 新增 **Table 4** 同步展示 `OpRank-Static` 与动态 `OpRank` 的 `Shared-ROME/AE` 直接编辑器条件化对照及 5 项机制消融，精准披露 `ROME` `Spillover only` 例外（`-.026`, $p_{\text{H}}=.020$）与 `Matched` 对照边界；效率分析统一纳入同口径 `WikiCF LGA`（warm-resident `~84×`，含预加载 `~18×`）。 |
| **§6–7 Related Work & Conclusion** | 准确区分 `WilKE`（终身编辑适配至独立编辑）与 `FiDAL`（FFN 矩阵定位适配至单输出投影），收束全文主线至第 8 页底部。 |
| **Limitations, Ethics & Appendix A–E** | 坦诚披露 `Fixed` 回顾性应用于实证扫描、`ROS` 择优冻结流程、`WikiRec`/`ZsRE-Conf` 边界、`OpRank` 作为结构启发式定位器的科学定位；附录提供完整 11 张支撑表（Table 5–15），含上游超参路径溯源、修正后的 Table 6（`Conf. Orig. Static/Fix`）、补全 `Rnd` 列的 Table 8 及补充含预加载提速与 `LGA` 内存受限分层梯度实现披露的 Table 15。 |
| **4 张 1:1 矢量图** (`scripts/make_acl_oprank_figures.py`) | 精确 `453.60 pt` 宽度、0 光栅图、0 旧标签：**Fig. 1** 标注四分深度虚线与空心 `Fixed` 标记；**Fig. 2** 以具体事实案例（*“The Eiffel Tower is located in ___”* → *“Rome”*，虚线展示 $y^*$ 绕过 `OpRank` 直达编辑器）直观呈现全流程并标注 `AlphaEdit · λ (Eq. 4)`；**Fig. 3** 含确认集编辑器交互、10 组 `Static − Fixed` 与 `Dynamic − Static` 蜂群对比；**Fig. 4** 含分编辑器动态消融与整合 `Fixed / OpRank-Static / LGA` 离在线对数耗时图。 |

---

## 五、新版 Empirical Study 三大 Finding 与旧版 Strong-Fixed 核心差异

### 5.1 新版三大 Empirical Findings（9,600 次编辑，0 缺失）
1. **Finding 1（固定层与现有定位器具有竞争力）**：在 6 组模型–编辑器中，零成本预设 `Fixed` 在 **5/6 组**取得最高可部署均值（仅 Llama/ROME 上 `CT .671` 与 `LGA .658` 数值高于 `Fixed .588`，但 Holm 校正后均为 $p_{\text{H}}=.102$）。全部 24 组对比中，已发表定位器适配版 **0/24 显著优于 `Fixed`**、**8/24 显著落后**。替换为 `Uniform L5`（0/24 显著胜、7/24 落后）、`Uniform L6`（0/24 显著胜、8/24 落后）或无过滤 `LGA`（0/24 显著胜、6/24 落后）均保持同一结论。
2. **Finding 2（现有定位器缺乏稳健的请求级匹配证据）**：在条件层置换检验中，全局仅 **1/18** 达 Holm 显著（Llama/AlphaEdit `FiDAL +.075`，处于已坍缩的 `.132` 策略内），关系内为 **0/18**；相对 `Random` 的精确普通置换分解表明，$+.073$ 宏平均增益中 $+.069$ 来自深度分布偏好，仅 $+.004$ 来自请求级匹配（并辅以 CF 7005 / CF 10443 真实扫描事后案例直观展示）。
3. **Finding 3（有效编辑层显著依赖配置的编辑器）**：在预设无挑层的四分深度区间中（Table 2），GPT-J 上 ROME 与单层 AlphaEdit 高度一致（$\rho=+.883$，Early–Middle 交互 $-.004, p_{\text{H}}=.878$）；Llama-3.1 上出现显著排序反转（$\rho=-.294$，ROME 峰值在 Early `.626 > .526`，AlphaEdit 峰值在 Middle `.460 > .316`，`ROME−AE` 交互 **`+.244 [.162, .324]`**，9-test $p_{\text{H}}=.0009$，精确 10 关系检验 $p=.012$）；Qwen3 上则在晚层显著分化（Middle–Late 交互 **`-.200`**, $p_{\text{H}}=.0009$）。三等分与留一关系迁移均一致复现。

### 5.2 与旧版 `Strong-Fixed` 论文的关键差异
- **对比范式更清晰、无额外编辑校准负担**：旧版 `Strong-Fixed` 需要每组 20 条有标签请求全层扫描（560–720 次真实编辑），导致实证与评测需反复辩护校准成本；新版统一聚焦零成本预设 `Fixed` 与 20 标注梯度静态方法 `LGA`，让 `OpRank-Static` 的“零标签、极低离线配置成本、零在线选层开销”实践定位更加鲜明。
- **统计基准与结论边界同步校准**：
  - 相对零成本预设 `Fixed`，`OpRank-Static` 在 `CF-150`（`+.032`）、`CF-Conf`（`+.028`）与 `ZsRE-Conf`（`+.089`）均取得 Holm 显著领先，且在 10 组无交叠提示池上对 `Fixed` 取得 `10/10, 10/10, 9/10, 10/10` 胜率（在 `CF-150/CF-Conf/ZsRE-Conf` 上均显著）。
  - 同时，对比历史归档的高预算编辑扫描基线（保留于 `results/phase21_oprank/` 备查），我们诚实界定了低资源无标签发现的适用范围：论文仅主张相对零成本预设与梯度 `LGA` 的优势，不宣称超越昂贵的有标签全层真实编辑搜索。

---

## 六、独立 Codex 审稿与零容忍终审闭环记录

### 6.1 独立 ACL 主会审稿（`p28-acl-review`, `gpt-6.3-astra · high`, 只读）
- **核验亮点**：自动程序化核验 731 个印刷数值零误差，确认方法数学推导与冻结代码 `oprank_frozen.py` 100% 一致，高度评价无标签编辑器条件化静态发现与控制实验体系（Excitement 4/5）。
- **核心批评与逐条落实**：
  - **Major 1（旧版高预算对比项移除）**：审稿人因能读取仓库内 `FREEZE_MANIFEST.json` 而指出移除了原第 8 个对比项。我们严格遵循您的明确要求不在论文正文/附录恢复 `Strong-Fixed`，同时在 `Limitations` 中明确界定本研究聚焦于零成本预设与梯度 `LGA`（而非高预算全层试编辑校准），并在下方第七节提示匿名投稿代码打包须清理历史清单。
  - **Major 2（`ZsRE-Conf` 标题宣称与 10 组敏感性）**：在 Abstract 与 §5.2 同步报告原提示池与 10 组提示池增益（`+.028/+.089` 与 `+.023/+.046`），显式指出 Llama/ROME `L23→L1/L2` 贡献约 `.042/.043` 落差、10 组 `ZsRE-Conf` 落后 `Random` 以及去除全部 Llama-3.1 后的 LOMO 结果（`-.011`）。
  - **Major 3（§5.4 消融叙述与表 4/12 不符）**：精准修正为 3 句陈述：移除任一组件均降低汇总表现但存在 `ROME` `Spillover only` 例外（`-.026, p_H=.020`）；原始对偶互换损害 3/4 组合（`ZsRE-Conf` 原池 Static 精确为 0）；幅度匹配对照在 `CF-Conf`（`-.004` 至 `+.010`，修正原 `+.012` 笔误）与动态 `ZsRE-Conf` 不显著，仅在原池 Static `ZsRE-Conf` 显著（由 `ROME` 驱动）。
  - **Major 4（编辑器交互与直接条件化证据分离）**：§5.4 改以 Table 4 的 `Shared-ROME/AE` 直接共享几何对照为首，明确界定 Fig. 3a 仅展示 8 项确认集交互（`+.084`–`+.124`，全 16 项为 `+.044`–`+.154`）并标注 `Static vs. Fixed` 在 `CF-Conf` 的负向交互 `-.047`。
  - **Major 5（效率比较条件化）**：全文将 `~84×` 精确限定为 warm-resident 选层配置相对本实现分层梯度 `LGA` 的提速，附录 E 补齐含因子预加载的 `~18×`（`19.63 s` vs `352.2 s`）并公开 `LGA` 逐块重算与 CPU FP64 归约开销，明确“零在线开销”指零额外选层开销。
  - **Major 6–7 & Minor 1–8**：全部逐条落实（含 Table 1 “0/24 significantly beat Fixed”、Table 3 改标 `Fixed (Table 5)`、Table 6 末列修正为 `Conf. Orig. Static/Fix`、Table 8 补全 `Rnd` 列、Appendix B 补充上游配置路径、Appendix E 消除第 16 页孤立段落与 Table 15 图注澄清、重绘 Figure 2/3）。

### 6.2 独立零容忍终审（`p28-final-audit`, `gpt-6.3-astra · high`, 只读）
- **核验规模**：独立重算 9,600 实证 + 115,802 评测端点、核验 **1,897 个印刷数值**、**922 项 Holm 校正**、全部 15 张表（零单元格误差）、4 张矢量图、`oprank_frozen.py` 与 `acl.sty` SHA-256 哈希、渲染 Abstract 词数（195 词）及匿名性，给出 **`PASS-WITH-MINOR-FIXES`** 结论。
- **全部 13 项微小细节已 100% 清零**：修正 `appendix.tex` $n=190$ 下界 `[-.0001,.0273]`、平均预加载 `15.43 s` / 总计 `19.63 s`、整数平局 `.0505`（跨过 `.05` 阈值）、Table 8 `GPT-J/R CF-Conf` 仅加粗 `LGA .761`、`evaluation.tex` 分离主检验 $p_{\text{H}}\le.0052$ 与 `r-ROME`、修正 `driven by ROME` / `at 4 decimals` / `tied at 3 decimals` / `30–48 GiB` 主编辑峰值内存 / `per-editor mechanism breakdown` / `0/24 significant wins` / `Limitations` 中 `LGA` 与 `Qwen/AlphaEdit` 归因、以及缩短 Figure 2 标签为 `AlphaEdit · λ (Eq. 4)` 使其完全内收于 Stage 2 边框内。终版重编译零 Overfull/Warning/Error，第 8 页与第 9 页边界经视觉核验完美无瑕。

---

## 七、诚实的剩余科学风险与投稿前须知

1. **机制归因仍属部分识别**：幅度匹配对照（`Matched key` / `Matched swap`）表明，除原池 `ZsRE-Conf` 静态 `ROME` 外，精确对偶方向相对“编辑器条件化缩放 + Transfer/Spillover 排序”的增量价值尚未得到普遍证实；论文已诚实将 `OpRank` 定位为受结构启发的实证排序准则，而非完整的跨层因果理论。
2. **收益在架构与编辑器维度存在集中性**：相对 `CT`/`WilKE`/`FiDAL` 的显著优势高度集中于 Llama-3.1 单层 `AlphaEdit`；去除整个 Llama-3.1 后，`OpRank-Static` 在 `ZsRE-Conf` 上对 `Fixed` 为 `-.011`（`CF-150`/`CF-Conf` 仍为正 `+.018/+.008`）。三款 6–8B 英文模型为固定架构样本，外推至更大规模或非秩一编辑器（如 `MEMIT`/`LoRA`）仍需后续工作。
3. **`KnowEdit` 同主体保持与 `ZsRE` 指标局限**：`WikiRec` 上 `Fixed` 仍居首（`.327` vs `.284/.309`）；10 组 `ZsRE-Conf` 上 `OpRank-Static`（`.285`）显著落后于 `Random`（`.326`），且动态 `OpRank` 相对静态的 `+.034` 优势主要来自规避 `L0–L1` 并集中于 `ZsRE` 操作性前缀保持代理（去掉 `Loc` 后仅 `+.004`）。根本原因在于无关提示库 $\mathcal{Q}^-$ 不直接防护同主体邻近事实干扰。
4. **低资源静态发现的资源–质量权衡**：论文主线明确聚焦零成本预设（`Fixed`）与 20 标注梯度基线（`LGA`）。若未来审稿人追问“为何不与昂贵的有标签全层真实编辑校准对比”，核心回应是资源范式差异（20 条无标签提示数秒完成 vs. 数百次真实编辑扫描），但历史上归档的高预算扫描在 `KnowEdit`/`ZsRE` 上确有更高上限（已完整留档于 `results/phase21_oprank/`）。
5. **投稿打包与 ACL 2027 流程提醒（极重要）**：
   - 打包匿名 LaTeX 源码或开源匿名代码附件时，**务必排除** `paper_ACL/main.log`、`paper_ACL/main.aux`（含本地路径）、`paper_ACL/figures/` 中未使用的历史图文件（仅保留 4 张活跃矢量图 `fig1_empirical_curves.pdf`、`fig2_oprank_overview.pdf`、`fig3_editor_and_stability.pdf`、`fig4_mechanism_efficiency.pdf`）以及历史 `FREEZE_MANIFEST.json` / 旧报告目录，以免引发匿名性或旧版对比项混淆。
   - 提交 ARR / ACL 2027 OpenReview 系统时，作者仍需独立完成 Responsible NLP Checklist、AI 辅助披露声明及作者注册等系统填报义务。
