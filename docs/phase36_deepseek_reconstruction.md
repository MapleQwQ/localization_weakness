# Phase 36：正式采用 DeepSeek 替换 GPT-J、补齐实验与 ACL 2027 论文整体重构日志

> **当前阶段**：**全部完成（交付终版 `paper_ACL/main.pdf`，21 页 A4，正文精准止于第 8 页第 517 行，零编译报错/警告/过宽/遗留词元）**。  
> **最终模型组合**：`DeepSeek-LLM-7B-Base`（30 层）、`Llama-3.1-8B-Instruct`（32 层）、`Qwen3-8B`（36 层）。  
> **核心冻结与资产保护原则**：
> - `src/locweak/phase21_oprank/oprank_frozen.py`（SHA-256 `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`）与 `data/phase21_oprank/multibank_manifest.json`（SHA-256 `f306e2a31ad45f5f3af22cc9135d2350a42110a7edb0ee0f1302921a6c9cd715`）**绝对不变**；
> - 全部 GPT-J 历史实验数据、代码与科研记录**完整保留、零删除、零覆盖**；
> - 本轮全部新增代码、数据、结果与测试严格隔离于 `src/locweak/phase36_deepseek_paper/`、`data/phase36_deepseek_paper/`、`results/phase36_deepseek_paper/` 与 `tests/test_phase36_deepseek_paper.py`；
> - 仅在完成全部新增实验、统计复算与独立 Codex 数据审计后，才启动 `paper_ACL/` 的整体重构与多轮独立 ACL 审稿。

---

## 一、冻结的 Phase 36 实验覆盖矩阵与补充实验清单（Step 1 完成）

与独立只读 Codex（`gpt-6.3-astra · high`, `p36-step1-plan`）共同核查了现行 `paper_ACL/` 全部 7 张活跃图表、19 张主文与附录表格及全部正文统计诊断，并已完成 DeepSeek 在既有 `EMP50` 上的 W0 有效性初筛。

### 1.1 EMP50 共同有效平衡面板冻结规则（9,800 次独立编辑）
- **既有 `EMP50` DeepSeek W0 初筛结果**：**48 / 50 条通过**，仅 **2 条无效**：
  - `13196`（关系 `P937`，`Fridtjof Frank Gundersen`）：`reason = neighborhood`（0 条基线答对邻近题）；
  - `21411`（关系 `P30`，`Brahms Inlet`）：`reason = rewrite`（基础模型未输出旧答案）。
- **确定性、与编辑结果完全无关的替换规则（`k = 2`）**：
  1. 保留 48 条在 DeepSeek、Llama-3.1 与 Qwen3 上共同有效的原 `EMP50` 样本及其原始顺序；
  2. 为 `P937`（储备池 5 个唯一主体）与 `P30`（储备池 ≥ 43 个唯一主体）各按 `SHA-256("Phase36-EMP50-v1|relation_id|raw_case_id")` 升序筛选在 Llama-3.1 与 Qwen3 历史筛查中 `reason == "valid"`、在 DeepSeek 上通过相同 `_screen`（batch size 64）、且与全部原 `EMP50`、`CAL20`、`independent_eval`、`CF-150`、`CF-Conf`、原 `cf_bank`、十组 `cf_banks`、`splits.HISTORY` 及其他数据集所有测试/校准/Bank 主体严格不重叠（并保持 `CAL20`/`independent_eval` 提示词互斥）的首个可行候选；
  3. 冻结最终 50 条面板（10 关系 × 5 主体），严格在读取任何编辑结果前写入 `data/phase36_deepseek_paper/emp50_manifest.json`。
- **EMP50 新增 GPU 工作量**：
  - DeepSeek 全层扫描：`50 × 30 × 2 = 3,000` 次独立编辑（同步记录 24 序列精确 KL 与 FP32 权重范数以支持 `WilKE` 25-step 重建）+ 50 次 `CT`、`FiDAL (down@1 & all@1)`、`WilKE`（20-step / `v_wd=0.5`, ceiling 15, 共 750 次试编辑）；`LGA` 直接复用 Phase 35 `CAL20` 剖面（`L25` / 未过滤 `L1`）；
  - Llama-3.1 与 Qwen3 仅需为 2 条替换请求补跑 `2 × (32 + 36) × 2 = 272` 次扫描 + 2 次外部定位器；
  - 最终 Empirical Study 总编辑数：**`50 × 2 × (30 + 32 + 36) = 9,800` 次**。

### 1.2 Evaluation 与附录补齐清单（总计需新增的 GPU 实验）

| 工作包 | 覆盖图表 / 表格 | 新增 GPU 工作量（去重前上界） | 口径与协议 |
|---|---|---|---|
| **1. EMP50 全层扫描与定位器** | Fig 1–2, App Fig 1, Tab 1, `depth_bands`, 低 KL / 零分诊断, `WilKE` 重建 | DeepSeek 3,000 编辑 + 50 定位器；Llama/Qwen 272 编辑 + 4 定位器 | 严格对齐 Phase 7 `empirical/runner.py` 与 `fast_eval.py` |
| **2. 原 Bank Dynamic 评估置换（`app_swaps`）** | App Tab `app_swaps` | DeepSeek **10,679** 条缺失供体端点（Llama/Qwen 0 缺失） | 在三模型 `common_valid`（821 活跃请求）上执行同层共享置换 |
| **3. DeepSeek `r-ROME` 替换验证（`app_rrome`）** | App Tab `app_rrome`, `opstatic_layers` | 827 次前向选层 + **~4,526–7,007** 条去重 `r-ROME` 端点 | 严格使用 `RROMEUpstreamEditor`，与现有 DeepSeek AE 配对 |
| **4. 靶向机制/敏感性前向重放与稀疏补点** | Tab 4, `app_ablations`, `app_controls`, 整数秩平局敏感性, 10-Bank Spillover 稳定性 | DeepSeek `Bare Resp. Only` AE + 整数秩平局 + 目标占位符一致性 + **三模型 10-Bank `Static Transfer-Only`**（仅补跑未缓存选层） | 复用前向提取；不改任何冻结公式 |
| **5. 统一独占 GPU 效率基准（Fig 5, `app_efficiency`）** | Fig 5, App Tab `app_efficiency` | DeepSeek 在精确 20 条 `WikiCF` + `wiki_cf_598` 预热 + 20 条 `WikiCF LGA`（300 次计时编辑 + 定位器） | 独占单张 A100-80GB，`run_fixed_efficiency.py` + `run_lga_wikicf_efficiency.py` 精确口径 |
| **6. Phase 35 遗留诊断复现（Check 3 + Check 2 文本核验）** | Phase 35 Check 3（15/805 差异）& Check 2（ZsRE 300 出力检视） | 固定权重 A/B/B/A 批布局重放（15 条端点）+ 300 条 ZsRE W0 解码输出核查 | 仅作因果诊断，正式主结果唯一采纳 Phase 35 统一路径 |

### 1.3 Phase 35 六项重点核查（Step 1 初步结论）
1. **晚层动态损失分母（已精确核实）**：双编辑器总分母下，晚层 `L15–L29` 占比为 **`CF-150: 77.28%`**（其中 AE 晚层占双编辑器总损失 `72.95%`）、**`CF-Conf: 81.62%`**（其中 AE 晚层占 `75.70%`）；此前报告的 `99.09% / 90.36%` 仅针对 AlphaEdit 单编辑器分母。
2. **ZsRE `base_knows_old=False`（已核实字段与评分逻辑）**：原始 `zsre_test.json` 全部具备 `ground_truth`，300 条制备样本均有非空 `original_aliases`，并非字段缺失；DeepSeek 在贪婪前缀匹配口径下 100/100 与 200/200 均未匹配旧答案（`11/100` 与 `12/200` 仅指至少答对 1 道邻近题）。Step 3 将补充 300 条 W0 输出文本与子串敏感性诊断。
3. **Phase 34 vs Phase 35 共享 805 端点中 15 处 H 差异（待 Step 3 固定权重重放确证）**：全部 805 条更新范数完全一致，发生差异的 10 个请求均存在解码批大小变化（Phase 34 批含全部 10 条 locality vs Phase 35 统一路径）。Step 3 将在同一编辑权重下执行 A/B/B/A 批布局对比。
4. **编辑器×层交互（`+0.3045 / +0.3001`）与 `OpRank − Fixed`（`+0.0111 / +0.0393`）**：严格区分物理层交叉反转交互与相对预设层的方法增益，绝不混淆。
5. **原始 Bank / 十组 Bank / 主集 / 确认集隔离**：已通过全量哈希与索引校验，十组均分严禁混入原始 Bank，且先在请求内对 10 组取均值再做请求级重采样。
6. **模型组合确定时序（诚实披露）**：`OpRank` 评分规则与静态投票在 DeepSeek 扩展前即已冻结，但最终三模型组合（`DeepSeek + Llama-3.1 + Qwen3`）是在观察更广泛模型评估结果后确定的；正文 Setup 与 Limitations 将如实说明，不作预注册模型选择或跨大类架构多样性过度宣称。

### 1.4 冻结统计口径
- 主 Evaluation 口径：`full_valid`（各模型全有效样本，模型–编辑器单元内先均值再跨 6 单元等权，`KE Avg.` 对三数据集等权；共享请求 ID 同步重采样与符号翻转）；同步报告 `common_valid`（827 共同有效请求）作为敏感性；
- Dynamic 评估置换（`app_swaps`）：在严格 `common_valid` 活跃请求上执行跨 6 单元共享置换并明确标注；
- 主统计检验种子与 Holm 家族严格沿用 Phase 28 / Phase 35 冻结协议（Empirical `seed=42`；Evaluation 原 Bank `seed=2027`、十组 `seed=202705`、单 Bank `202705+b`）。

---

## 二、实时进展日志

- **[Step 1 完成]** 完成全部现行 `paper_ACL/`、历史 Empirical/Evaluation/r-ROME/Efficiency 代码与缓存审计，确认 DeepSeek 在原 `EMP50` 上 `48/50` 有效（仅替换 `P937` 与 `P30` 各 1 条），完成 6 项 Phase 35 核查中 5 项的盘上验证，并冻结上述完整实验覆盖矩阵与统计协议。
- **[Step 2 隔离管线实现与独立代码审计完成]** Codex（`gpt-6.3-astra · high`, `p36-step2-impl`）实现 `src/locweak/phase36_deepseek_paper/` 全部 12 个模块与 `tests/test_phase36_deepseek_paper.py`（20 项单测全通、`ruff check/format` 全通、`git diff --exit-code` 零改动、历史 Plan B 全部 220 项均值 100% 复现）；独立审校全部 7 个 GPU 执行脚本确认解码、恢复、分片与防泄漏逻辑无误。
- **[Step 3 Wave A & B 100% 完成，Wave C 全 8 卡执行中]**
  - `emp50_prepare` 完成并冻结共同有效 `EMP50`（48 条复用原样本，确定性替换 `slot 11 P937: 13196→20802`、`slot 39 P30: 21411→20101`）；
  - **新版 `EMP50` 全层扫描（9,800 次独立编辑：DeepSeek 3,000 + Llama 3,200 + Qwen 3,600）与三模型全部外部定位器已 100% 完成**；
  - 三模型前向重放（DeepSeek `r-ROME` / `Bare Resp. Only` / 整数秩平局 / `1,654/1,654` 目标占位符一致性 + 三模型 10-Bank `TransferOnly`）已 100% 完成；
  - `run_diagnostics_replay` 完成：Check 3（Phase 34 vs 35 15 条差异端点 A/B/B/A 固定权重重放）**15/15 精确复现**，100% 因果确证为 BF16 左填充批形状敏感性而非权重更新差异；Check 2（300 条 ZsRE W0 文本核查）确认 DeepSeek Base 倾向输出问答/列表前缀（严格前缀 `0/100` 与 `0/200`，12-token 子串 `4/100` 与 `26/200`）；
  - Llama-3.1（298 条）与 Qwen3（528 + 1 条）缺失端点已 100% 完成；当前 GPU 0–7 正在全 8 路并行执行 DeepSeek `primary`（11,341 条）+ `r_rome`（5,368 条）共 16,709 条去重缺失端点，完成后立即在独占单卡执行 Wave D 统一效率基准。

- **[Step 3 全部补充 GPU 实验 100% 完成]**
  - 全部 `17,536` 条去重缺失评测端点（Llama `298`、Qwen `528+1`、DeepSeek `primary 11,341` + `r_rome 5,368`）退出码全为 `0`；
  - Wave D 独占单张 A100-80GB（GPU 0）DeepSeek 统一效率基准（`fixed_efficiency_deepseek-llm-7b-base.json` + `lga_wikicf_deepseek-llm-7b-base.json`）耗时 `25m15s` 完成并退出 `0`，确认 `WikiCF LGA == L3`、`OpRank-Static == L2/L7`。
- **[Step 4 三模型全量统计分析完成（`phase36_master_report.json` / `phase36_master_tables.md`）]**
  - **Empirical Study（9,800 次独立编辑，50 共同有效请求 × 2 编辑器 × (30+32+36) 层）**：
    - Finding 1：现有 4 种定位基线在 24 个（方法×模型×编辑器）单元中 **`0/24`** 显著超越 `Fixed`（5/24 数值偏高，`11/24` 显著低于 `Fixed`）；宏平均 `H`：`Fixed .5882`、`CT .5590`、`WilKE .5338`、`FiDAL down@1 .3961`、`LGA .2797`、`Random .4397`，而单层事后 `Best Fixed = .6517`、`Oracle = .7991`。`OpRank-Static` 无标签宏平均达到 **`.6150`**，在 `5/6` 单元中位列全层 Top-3（DeepSeek/ROME `L2` 第 `1/30`，regret `.0000`；DeepSeek/AE `L7` 第 `3/30`，regret `.0326`；Llama/ROME `L1` 第 `3/32`；Qwen/ROME `L6` 第 `3/36`；Qwen/AE `L7` 第 `2/36`；Llama/AE `L24` 第 `13/32`）。
    - Finding 2（18 面板置换分解）：全局跨请求置换平均保留 **`78.7%`**（留一 `78.3%`）相对 Random 的增益（`+.0446 / +.0567`），请求级匹配均仅 `+.0121`（仅 `1/18` 面板 Holm 显著，且为 `Llama/AE FiDAL` 总分深负的边界情况）；同关系内置换保留 **`73.9%`**（留一 `67.4%`，`0/18` 显著）；Locality 全局保留 **`110.7%`**（匹配项为负 `-.0100`，`0/18` 显著）。进一步发现编辑器级匹配差：AlphaEdit 平均匹配项 `+.0349` 高于 ROME `-.0108`（差值 `+.0457`, $p=.0034$，在三模型与 WilKE-25 上均稳健）。
    - Finding 3（编辑器依赖与隐蔽损伤）：Llama-3.1 ROME vs AE 全深度 Spearman **`-0.220`**（早中/早晚交互 `+.251/+.249`, $h\le.0010$，分开 vs 共享最优层差 `+.093`）；DeepSeek Spearman **`+0.549`**（`L2/L7` 交互 `+.327`, $p=.0001$，分开 vs 共享差 `+.043`，ROME 最优 `L2` 迁至 AE 暴跌 `-.151`）；Qwen3 Spearman **`+0.793`**（早晚/中晚交互 `-.113/-.152`, $h=.0009$）。8,615 次低 KL（`KL <= 0.02`）有效编辑中 **`23.35%`**（`2,012` 次）存在严重邻近损伤（`Loc <= 0.5`），`11.03%`（`950` 次）邻近全毁；`Fixed` 层 `102/300`（`34.0%`）零分失败中 **`94/102`（`92.2%`）** 包含 `Gen = 0`。
  - **Evaluation（`full_valid` 主口径；`common_valid` 高度一致）**：
    - 原 Bank 主结果：`OpRank-Static` 在全部 4 项主/确认指标上均 Holm 显著超过 `Fixed` 与全部外部基线：`CF-150 .6704 vs .6424`（`+.0280`, $h=.0010$）、`KE Avg. .2692 vs .2401`（`+.0291`, $h=.0024$）、`CF-Conf .6765 vs .6401`（`+.0363`, $h=.0007$）、`ZsRE-Conf .3186 vs .2231`（`+.0955`, $h=.0007$）；`WikiRec` 上 `Fixed .3669` 略高于 `Static .3459`（$h=.3860$）。
    - 10 组独立无标签 Bank 与新增 10-Bank `Transfer-Only` 消融：`OpRank-Static` 在全部 4 切分上仍 Holm 显著胜 `Fixed`（`CF-150 +.0203`, `ZsRE +.0628`, `CF-Conf +.0282`, `ZsRE-Conf +.0451`, $h\le.0044$），DeepSeek/AE（`L7`）与 Llama/ROME（`L1`）均为 `10/10` 零方差一致；**移除 Spillover（`Static-TransferOnly`）在全部 4 切分上显著降低 10-Bank 均值（`-.0164` 至 `-.0271`, $p\le.0012$）且使跨 Bank 标准差扩大 `1.9×–3.8×`**（`CF-150 .011→.021`、`CF-Conf .009→.021`、`ZsRE .015→.055`、`ZsRE-Conf .016→.061`）。
    - Static vs Dynamic 与评估置换：`OpRank-Static` 在 CounterFact 原 Bank（`+.0376 / +.0353`, $h\le.0018$）及 10-Bank（`+.0297 / +.0377`, $h\le.0015$）均显著胜 `Dynamic OpRank`（DeepSeek 上 `L15–29` 晚层误选贡献双编辑器总损失的 `77.28% / 81.62%`）；`ZsRE-Conf` 10-Bank 上 `Dynamic` 超过 `Static`（`+.0262`, $h=.0092$，`71.2%` 来自移出 `L0–L2` 浅层）。`common_valid` 动态评估置换显示 `Dynamic OpRank` 在 `0/4` 主汇总上具备显著请求级匹配增益（`CF-150 +.0042`, `KE Avg. +.0105`, `CF-Conf +.0070`, `ZsRE-Conf +.0015`）。
    - 机制消融、`r-ROME` 与控制项：`SwappedRaw` 导致大幅退化（`CF-150 -.1617`, `KE Avg. -.0419`, `CF-Conf -.1725`, $h=.0005$）；`PlainKeyUnit` 显著弱于 `OpRank-Static`（`CF-150 -.0199`, `KE Avg. -.0249`, `ZsRE-Conf -.0435`）；`Bare Resp. Only` AE 显著落后 `+.116` 至 `+.479`；`r-ROME` 替换下 `OpRank-Static` 在 `3/4` 主/确认指标上维持 Holm 显著优势（`CF-150 +.0267` $h=.0012$、`KE Avg. +.0219` $h=.0175$、`CF-Conf +.0344` $h=.0007$），`ZsRE-Conf` 为正向但校正后边缘显著（`+.0300`, 原始 $p=.0201$, Holm $h=.0603$）；整数秩平局发生于 `796/5,054` 主向量（`423/2,527` `r-ROME`），仅导致 `37/5,054`（`0.73%`）与 `17/2,527`（`0.67%`）选层变更；目标占位符与动态选层 `1,654/1,654` 零差异。
    - 10-Bank `Full − TransferOnly` 四切分联合 Holm 校正：`CF-150 h=.0018`、`CF-Conf h=.0004`、`ZsRE h=.0018`、`ZsRE-Conf h=.0009`，全部显著。
    - 单张 A100 效率：三模型均值下，`OpRank-Static` 离线选层仅 `3.84 s`（驻留，比 `LGA` `336.03 s` 快 **`87.6×`**；含预加载快 **`20.2×`**；流式低显存 `19.25 s` / `13.6–18.6 GiB` 仍快 **`17.5×`**），在线开销 `0 s`；`Dynamic OpRank` 驻留选层比 `CT/FiDAL/WilKE` 快 **`14.1× / 35.9× / 107.8×`**（端到端快 `2.5× / 5.1× / 13.6×`）。注：DeepSeek 与全部 `LGA` 均通过 `check_exclusive` 显式校验独占 GPU，历史 Llama/Qwen `run_fixed_efficiency` 采用 `ensure_gpu_ready` 空闲显存校验，论文表述按实披露为单张 A100-80GB 实测。
- **[Step 5 独立只读 Codex 数据审计完成（`p36-step5-data-audit`）]**
  - **底层数据与代码零缺陷**：从原始缓存 100% 精确复现全部 9,800 次实证编辑、120,900 条去重缓存端点、800 项评测均值、240 次 10-Bank 选层、全部置信区间/符号翻转/Holm 检验、6 项诊断检查与效率加速比，且全部冻结哈希零变动。
  - **已纠正并纳入论文硬约束的写作口径**：(1) `r-ROME` 显著项为 `3/4`（`ZsRE-Conf` Holm $h=.0603$）；(2) 低 KL 阈值为 `KL <= 0.02`；(3) 历史效率测试不作全部独立验证独占 GPU 宣称；(4) 去重声明限定为“主体与分语料请求 ID 互斥”（不宣称全域提示词互斥），重采样单元称“请求 ID”（850 请求 / 847 唯一主体），并披露排除 80 条 Pilot 重叠与 10 条 `CF-Conf` 预筛请求的敏感性验证；(5) 平局数字明确区分“存在平局向量数（796/423）”与“引发选层变更数（37/17）”；(6) 不宣称对所有对照方法（如 CF 上的 `ROS`、ZsRE-Conf 上的 `Random`）均 Holm 显著，且诚实报告 `leave-Llama-out` 边界；(7) 保留模型组合系在更广泛评估后选定的诚实披露。
- **[Step 6 启动]** 派发 Codex（`gpt-6.3-astra · high`, `p36-step6-story`）共同设计新版三模型 ACL 主会论文的统一科研叙事、主文/附录 8 页篇幅规划与 7 张矢量图表重设计方案。

- **[Step 6 科研叙事、8 页篇幅预算与 7 张图表重设计蓝图定稿（`p36-step6-story`）]**
  - 确定统一科研主线与标题：*Where Should We Edit a Fact? Selecting Reusable Layers for Rank-One Knowledge Editing*；以 DeepSeek `L2/L7` 编辑器交叉反转（ROME `.735 → .526` vs AlphaEdit `.522 → .640`）引出问题，紧扣“层偏好占 `78.7%` 增益 → 编辑器决定有效层 → 无需标签的 `OpRank-Static` 离线众数选层 → Spillover 跨 Bank 稳定机制（均分提升 + SD 降 `1.9×–3.8×`）→ CounterFact 与 ZsRE 的静态/动态机制边界”。
  - 确定精确 8 页无压缩排版方案：P2–P8 每页顶部 1 个通栏图表（`Fig 1`, `Tab 1`, `Fig 2`, `Fig 3`, `Tab 2`, `Fig 4`, `Fig 5`）+ P6/P7 单栏紧凑表（`Tab 3` 稳健性、`Tab 4` Static 机制消融），15 张附录表与 2 张附录图全覆盖且零手抄数字。
- **[Step 7 启动]** 派发 Codex（`gpt-6.3-astra · high`, `p36-step7-figs-tables`）新建 `scripts/make_phase36_figures.py` 与 `scripts/make_phase36_tables.py`，唯一基于 `phase36_master_report.json` 重绘 7 张 ACL 原生尺寸矢量 PDF 并导出全部机器核验表格片段（同时完整保留历史 `scripts/make_acl_oprank_figures.py` 与 GPT-J 数据）。

- **[Step 7 全部 7 张矢量图与 19 张数据驱动 LaTeX 表格完成并通过视觉审校（`p36-step7-figs-tables` + 3 项人工精修）]**
  - 新建 `scripts/make_phase36_figures.py` 与 `scripts/make_phase36_tables.py`（历史 `scripts/make_acl_oprank_figures.py` 完整保留未动）；唯一读取 `phase36_master_report.json`，全部 33 个产物通过 `sha256sum` 逐字节复现、零 Type 3 字体、零过宽/裁剪/重叠、零遗留词元检出；
  - 逐张检查 300-dpi 预览并完成 3 项视觉精修：(1) Fig 1 Qwen3-8B 取消垂直引线偏移，全部标记严格落于精确测量坐标；(2) Fig 3 将 $\hat{L}$ 统一改为小写 $\hat{\ell}$ 以严格对齐全文层索引记号；(3) Fig 4(a) 将 `Full > TO` 四切分 Holm 显著星号移至行标签，使右侧 `1.9× / 2.3× / 3.7× / 3.8×` 清晰表达描述性 SD 比值。
- **[Step 8 启动]** 派发 Codex（`gpt-6.3-astra · high`, `p36-step8-manuscript`）按 Step 6 蓝图全面重写 `paper_ACL/` 全文（`main.tex`、`references.bib`、全部 `sections/*.tex`），嵌入 7 张矢量图与 19 张机器生成表格，完整编译并校验 8 页主文边界、零报错与零遗留污染。

- **[用户反馈调整：保留原版 Phase 33 图表版式与绝大部分正文，执行最小化精准更新]**
  - 已将全量重写初稿备份至 `/tmp/p36_step8_full_rewrite_backup/`，并将 `paper_ACL/` 恢复至 `HEAD`（`d06310f`，Phase 33 定稿基线）；
  - 派发 Codex（`gpt-6.3-astra · high`, `p36-minimal-update`）：
    1. 严格沿用原 `scripts/make_acl_oprank_figures.py` 的 7 张图版式与视觉风格（写入 `scripts/make_phase36_figures.py`，原脚本保持不变），仅替换为 `phase36_master_report.json` 的 DeepSeek+Llama+Qwen 三模型数据（其中 Fig 3 原版即使用仍在模型集合内的 Llama-3.1 实测案例，完整保留）；
    2. 基于 `HEAD` 对 `paper_ACL/` 做最小化精准替换：仅替换模型名（`GPT-J-6B → DeepSeek-LLM-7B-Base`）、更新全部数值与表格、调整受三模型结果影响的结论并补全必要诚实披露，保持原标题、原章节结构与未受影响段落不变。

- **[原版保真最小化更新与视觉审校完成（`p36-minimal-update`）]**
  - `paper_ACL/main.tex`、`formulation.tex`、`method.tex`、`related.tex`、`fig3_oprank_framework.pdf` 保持逐字节不变；其余章节与 6 张数据图完成最小化精准替换（`27 files changed, 616 insertions(+), 616 deletions(-)`）；7 个未被引用的历史遗留图归档至 `archive/acl_figures/`；
  - 完整编译零 LaTeX/BibTeX 错误与警告、零未定义引用、零过宽、零 GPT-J 残留，正文精准止于第 8 页、Limitations 始于第 9 页；300-dpi 6 张新图与 180-dpi 第 1–9 页逐页视觉检查全通。
- **[并行启动独立 ACL 审稿（Round 1）与全量科学准确性审计]** 派发两项全新无上下文只读 Codex（`gpt-6.3-astra · high`）：`p36-step9-acl-review-r1`（ACL 2027 主会严格审稿）与 `p36-step10-accuracy-audit-r1`（逐数字/表格/图/引文对照 `phase36_master_report.json` 核查）。

- **[Round 1 独立 ACL 审稿（`p36-step9-acl-review-r1`）与全量数字审计（`p36-step10-accuracy-audit-r1`）完成]**
  - **ACL 审稿评分**：**`3.5 / 5`（Borderline Accept；Soundness `3.5`，Excitement `3.5`）**；审稿人认为当前结构清晰、透明且具备发表核心，仅需针对性小修（补充 Finding 2 的 ROME `-.011` vs AlphaEdit `+.035` 编辑器异质性、补齐复现细节、修复附录 Table 7 阴影遮挡 `ZsRE` 标签及若干局部表述）即可升至 `4.0 Accept`；
  - **全量数字审计**：**全部 `1,731` 个表格数字、`379` 项正文/图注小数与全部 `7` 张矢量图 100.0% 与 `phase36_master_report.json` 精确一致**，零数字偏差、零遗留词元；仅检出若干统计口径/交叉引用/复现说明细节（Table 8 家族与未校正口径限定、Table 9 补指 ROS 方向、Table 13 池化权重说明、Table 19/Fig 5 中位数均值与固定 20 条 WikiCF 面板说明、深度分箱取整规则、Random 哈希序列化说明等）。
- **[启动第一轮针对性精修（`p36-revise-r1`）]** 合并落实两项审计的全部 Must-Fix / Should-Fix / Minor Polish 与 11 项准确性说明修正，保持原版 8 页主文版式与 7 张图风格不变。

- **[Round 1 精修（`p36-revise-r1`）、Round 2 全新独立 ACL 复审（`p36-step9-acl-review-r2`）、最终科学准确性审计（`p36-step10-accuracy-audit-r2`）与终版收尾编译全部完成]**
  - Round 1 精修落实两轮审计全部 Must-Fix/Should-Fix 与 11 项统计说明修正（补齐共享请求 Bootstrap 置信区间 `47.1%–108.6%`、修复 Table 7 `ZsRE` 阴影遮挡、完善 MMLU/键模板/Random/深度分箱/Table 8/9/13/19 复现说明）；
  - Round 2 全新无上下文 ACL 复审（`3.5 / 5` Borderline Accept）与最终准确性审计共同确认全篇 **1,731 项表格数字、379 项正文小数、7 张矢量图、30 篇参考文献与全部冻结哈希 100% 精确一致**，并捕捉到最后 3 处收尾问题（Table 11 漏掉 `ZsRE` 标签、`method.tex` 中 AlphaEdit 方向向量表述改为“独立于 $y^*$ 而可预计算”、Finding 2 显式给出 ROME `115%` vs AlphaEdit `15%` 分编辑器分解及 Related Work 进一步区分 LGA 与补齐附录优化超参）；
  - 已全部完成最终微调与 4 轮干净重编译，视觉确认第 8 页（Conclusion 止于第 517 行）、第 9 页（Limitations 始于第 518 行）与第 18 页（Table 11 `ZsRE` 标签清晰完整）无误，全文与 PDF 零遗留词元检出。

---

## 三、旧版（GPT-J + Llama-3.1 + Qwen3）与新版（DeepSeek-7B + Llama-3.1 + Qwen3）核心发现与数据对照

| 维度 | 旧版论文（GPT-J-6B 替换前） | 新版论文（DeepSeek-LLM-7B-Base 替换后） | 核心科研变化 |
|---|---|---|---|
| **模型组合与层数** | GPT-J-6B (28L, `fc_out`) / Llama-3.1 (32L) / Qwen3 (36L) | DeepSeek-LLM-7B-Base (30L, `down_proj`) / Llama-3.1 (32L) / Qwen3 (36L) | 统一为三款 7–8B SwiGLU 现代解码器，全部共享 `mlp.down_proj` 与 `L5/L6` 预设；正文中诚实披露回顾性选型与单家族边界 |
| **Empirical 扫描规模** | 9,600 次独立编辑 | **9,800 次独立编辑**（48 原样本 + 2 确定性替换样本） | DeepSeek/ROME 最佳层 `L2`（`.735`），`OpRank-Static` 零标签直接命中 `1/30` 零遗憾 |
| **Finding 1（基线 vs Fixed）** | 0/24 显著胜 Fixed；Fixed 在 5/6 单元最高 | 0/24 显著胜 Fixed（11/24 显著落后）；Fixed 在 3/6 单元最高；Fixed `.588` vs Best Fixed `.652` vs Oracle `.799` | 预设仍有竞争力，但可恢复静态空间增至 `.064`；`OpRank-Static` 宏平均 `.615`，5/6 单元进入全层 Top-3 |
| **Finding 2（置换分解）** | 聚合保留 **94.7%**，匹配极小 | 聚合保留 **78.7%**（共享请求 95% CI `47.1%–108.6%`，LSO `78.3%`，1/18 显著但总分 `-.277`）；**新揭示编辑器异质性**：ROME 匹配 `-.011`（115% 保留）vs AlphaEdit `+.035`（15% 保留，探索性差 `+.046`, $p=.0034$） | 科学结论更细腻准确：聚合层面仍以层偏好为主，但明确暴露 ROME 与 AlphaEdit 的匹配行为分化 |
| **Finding 3（编辑器依赖与隐蔽损伤）** | 低 KL 严重损伤 `24.0%`；Llama 反转最强 | DeepSeek 新增显著 `L2/L7` 交叉反转（`+.327`, $p=.0001$，Spearman `+.549`）；Llama `-.220`；Qwen `+.793`；`KL <= 0.02` 低漂移严重邻近损伤 `23.4%`（`2,012/8,615`）；Fixed 零分中 `94/102`（`92.2%`）含 `Gen=0` | 编辑器依赖不再仅存于 Llama-3.1，在 DeepSeek 上同样出现清晰物理层反转 |
| **Evaluation 主结果（原 Bank `H`）** | `OpRank-Static` 显著胜 Fixed 于 CF-150 / CF-Conf / ZsRE-Conf，KE Avg. 较弱 | **`OpRank-Static` 在全部 4 项主/确认指标上均 Holm 显著胜 Fixed 与全部 4 个外部基线**：CF-150 `.670` vs `.642` (`+.028`)、**KE Avg. `.269` vs `.240` (`+.029`, $h=.0024$)**、CF-Conf `.676` vs `.640` (`+.036`)、ZsRE-Conf `.319` vs `.223` (`+.096`) | 跨基准表现整体增强；同时诚实保留 WikiRec（Fixed `.367` > Static `.346`）、CF 上 ROS 无显著差、ZsRE-Conf 不显著胜 Random 与 Llama-3.1 贡献集中边界 |
| **10-Bank 稳定性与 Spillover 机制** | 10-Bank Static 胜 Fixed | 10-Bank Static **40/40 全部正向且 4 切分均 Holm 显著胜 Fixed**（`+.020 / +.028 / +.063 / +.045`）；**全新 10-Bank 消融证实移除 Spillover 同时显著降低均值（`-.016` 至 `-.027`, 四切分 Holm $h \le .0018$）并使跨 Bank SD 扩大 `1.9×–3.8×`** | 建立了 Spillover 跨无标签提示集稳定选层的强有力新机制证据 |
| **Static vs Dynamic** | CounterFact 接近，ZsRE-Conf 10-Bank Dynamic 占优 | **CounterFact 上 `OpRank-Static` 显著胜 `Dynamic OpRank`**（CF-150 `+.038/+.030`、CF-Conf `+.035/+.038`，DeepSeek 上 `L15–29` 晚层误选占双编辑器总净损 `77.3%/81.6%`）；10-Bank ZsRE-Conf 上 Dynamic 胜 `+.026`（`71.2%` 来自移出 `L0–L2`，去输出前缀 Loc 后降至 `+.013` 不显著）；原 Bank 动态置换 `0/4` 显著 | 静态优先、动态按需的实践结论更鲜明 |
| **单卡 A100 效率** | 基于 GPT-J+Llama+Qwen | `OpRank-Static` 离线 `3.84 s`（驻留，较 `LGA` `336.03 s` 快 **`87.6×`**；含预加载 `16.64 s` 快 `20.2×`；流式 `19.25 s` / `<19 GiB` 快 `17.5×`），在线 **`0 s`**；`Dynamic` 驻留 `0.190 s`（快于 CT/FiDAL/WilKE `14.1× / 35.9× / 107.8×`） | 效率优势跨现代 7–8B 模型全面成立且显存口径透明 |

---

## 四、逐章节与逐图表修改清单（原版保真最小化原则）

- **逐字节零改动保持原版**：`paper_ACL/main.tex`、`paper_ACL/acl.sty`、`paper_ACL/sections/formulation.tex`、`paper_ACL/figures/fig3_oprank_framework.pdf`（使用仍在三模型内的 Llama-3.1 实测案例）、`scripts/make_acl_oprank_figures.py`、`src/locweak/phase21_oprank/oprank_frozen.py`、`data/phase21_oprank/multibank_manifest.json` 以及全部历史 GPT-J 数据与结果资产。
- **最小化精准更新章节**：
  - `abstract.tex` / `intro.tex` / `conclusion.tex`：更新模型表述（7–8B）、9,800 次编辑、78.7%（加聚合/编辑器差异限定）、`+.028 / +.045` 10-Bank 确认增益及结尾句微调。
  - `empirical.tex`：替换 GPT-J → DeepSeek，更新 Table 1 与 Findings 1–3 全部数字，补充 ROME（115%）vs AlphaEdit（15%）分编辑器匹配分解与 `47.1%–108.6%` 共享请求 CI、DeepSeek `L2/L7` 反转（`+.327`）、`23.4%` 低 KL（`<=0.02`）损伤与 `94/102` 泛化失败。
  - `method.tex`：仅微调 2 句（`The two primary editors differ` 与 `determine d_l independently of target y*, permitting ... to be computed before optimizing v_l`）。
  - `evaluation.tex`：更新 Tables 2–4 全部数字，补充回顾性三模型选型披露、引用 `levy2017zero`、补充 LGA 未过滤敏感性与 ROS 对照、补充 DeepSeek 晚层损失分母说明及全新 10-Bank Spillover SD `1.9×–3.8×` 稳定性发现、统一效率中位数均值与固定 20 条 WikiCF 面板说明。
  - `related.tex`：增强与 Datta et al. (2026) 的对比定位。
  - `limitations.tex` / `ethics.tex`：诚实披露回顾性三模型选型与现代 SwiGLU 解码器范围、主体与分语料 ID 去重与 850 请求 / 847 主体口径、监督校准未测试边界、历史效率独占校验差异及 `23.4%` 低 KL 风险警示。
  - `appendix.tex` & `references.bib`：新增 `bi2024deepseek` 与 `levy2017zero`、移除 `wang2021gptj`；全量更新 Tables 5–19（1,731 项数字 100% 核验）、修复 Table 7 `ZsRE` 遮挡与 Table 11 缺失 `ZsRE` 标签、补齐 MMLU 抽样、键模板、优化超参、深度分箱取整、Random 哈希序列化、DeepSeek 15/15 ABBA 批布局复现与 ZsRE W0 审计说明。
- **7 张矢量图表（`scripts/make_phase36_figures.py`）**：严格保留原版 7 张图视觉版式与配色，更新 `fig1`、`fig2`、`fig4`、`fig5`、`fig_app_swap_panels`、`fig_app_editor_interaction` 为三模型 Phase 36 核验数据（`fig3` 逐字节沿用原版），全部通过无裁剪/无重叠/零 Type 3 字体/零遗留词元检查；7 个未被引用的历史遗留图原样归档至 `archive/acl_figures/`。

---

## 五、独立 Codex 审稿与科学准确性审计汇总

1. **独立 ACL 2027 主会审稿 Round 1（`p36-step9-acl-review-r1`，无上下文只读）**：
   - 评分：**`3.5 / 5` Borderline Accept**（Soundness `3.5`，Excitement `3.5`）。高度评价实证分解与透明评测；提出 Must-Fix（Finding 2 补充 ROME/AlphaEdit 匹配异质性、补齐复现细节、修复 Table 7 遮挡）与 Should-Fix，全部已在 Round 1 精修中落实。
2. **独立 ACL 2027 主会审稿 Round 2（`p36-step9-acl-review-r2`，全新无上下文只读）**：
   - 评分：**`3.5 / 5` Borderline Accept**（Soundness `3.5`，Excitement `3.5`）。确认 Table 7 修复与全部 7 图可读，指出最后 3 处精准收尾项（Table 11 补回 `ZsRE` 标签、Finding 2 给出分编辑器分解数值、Related Work 进一步区分 LGA 与补齐附录优化超参），已全部落实。
3. **两轮独立科学准确性与复现审计（`p36-step10-accuracy-audit-r1` & `r2`）**：
   - 全篇 **1,731 项表格数字**、**379 项正文/图注小数**、**`78.7%` 共享请求 Bootstrap CI（`47.1%–108.6%`）**、**全部 7 张矢量图**、**30 篇参考文献**与**5 项核心冻结/保护文件 SHA-256** 均从原始缓存 100% 独立复现；最后余留的 3 处文档问题（Table 11 `ZsRE` 标签、`method.tex` AlphaEdit 执行顺序措辞、Random 哈希版本标签说明）已全部修正并重编译通过。

---

## 六、遗留科研边界与投稿前建议

1. **核心科学边界（正文与 Limitations 已如实披露）**：
   - 跨架构/跨规模外推边界：当前三模型均为 7–8B SwiGLU 现代解码器，且最终三模型组合为更广泛探索后回顾性确定；
   - 收益集中度：在 ZsRE-Conf 十组平均与无 Llama 敏感性中，主要正向增量仍集中在 Llama-3.1（特别是 Llama-3.1/AlphaEdit）；
   - ZsRE 局部保持口径（输出前缀保持而非事实正确性）及 WikiRec 上主体内局部干扰边界；
   - 历史 Llama/Qwen 效率计时仅含空闲显存校验（未像 DeepSeek 与全部 LGA 那样显式执行独占 GPU 进程校验）。
2. **投稿前建议（低成本高回报）**：
   - 打包匿名复现清单（包含 50 条实证请求 ID、850 条评测请求 ID、480 条无标签提示清单、Random 字面版本标签及编辑器 JSON 超参），与代码库一同作为匿名补充材料提交，即可直接消除审稿人对完全复现的最后顾虑；
   - 若投稿周期充裕，可在补充材料中加测一项“将 50 条实证扫描最优固定层迁移至 CF-Conf”的监督校准上界对照，以更直观量化 `OpRank-Static` 无标签方案相对有标签校准的成本—质量权衡；
   - 投稿打包时仅纳入 `paper_ACL/`（不含已移出的 `archive/acl_figures/` 与未引用文件）并确认 `acl.sty` 保持官方原版。
