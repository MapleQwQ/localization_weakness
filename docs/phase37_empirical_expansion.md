# Phase 37：扩展 Empirical Study 至 100 条请求、Finding 2 稳定性验证与针对性论文更新日志

> **当前阶段**：Steps 1–2（零 GPU 缓存诊断、隔离管线单测与 `emp100_manifest.json` 冻结）已完成；Step 3（小规模冒烟验证与 8×A100 并行 9,800 次扫描及定位器）执行中。  
> **严格冻结与隔离原则**：
> - `src/locweak/phase21_oprank/oprank_frozen.py`（SHA-256 `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`）、`data/phase21_oprank/multibank_manifest.json`（SHA-256 `f306e2a31ad45f5f3af22cc9135d2350a42110a7edb0ee0f1302921a6c9cd715`）、`paper_ACL/acl.sty` 以及全部 Phase 36 代码、数据与实验结果**零修改、完整保留**；
> - 本轮全部新增代码、数据、结果与单测严格隔离于 `src/locweak/phase37_empirical_expansion/`、`data/phase37_empirical_expansion/`、`results/phase37_empirical_expansion/` 与 `tests/test_phase37_empirical_expansion.py`；
> - 严格控制 Codex 额度（全流程自行实现、核验与运行，仅在最终验收时调用 1 次全新无上下文独立 ACL 审稿，必要时在核心主线决策点最多额外调用 1 次）。

---

## 一、Step 1 零 GPU 成本缓存诊断

### 1.1 区分模型变化与样本变化对 Finding 2 的影响（48 条共同请求对照）

历史 GPT-J 数据仅作内部诊断归因，不重新加入论文实验表格：

| 集合与模型组合 | 请求数 | Random | Permuted | Observed | Total $\Delta H$ | Preference | Matching | 聚合保留率 $R$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Phase 33 Full-50 (`GPT-J+Llama+Qwen`) | 50 | .4511 | .5205 | .5244 | +.0733 | +.0694 | +.0039 | **94.7%** |
| Phase 33 Shared-48 (`GPT-J+Llama+Qwen`) | 48 | .4694 | .5410 | .5462 | +.0769 | +.0716 | +.0052 | **93.2%** |
| Phase 36 Shared-48 (`DeepSeek+Llama+Qwen`) | 48 | .4542 | .5026 | .5140 | +.0598 | +.0485 | +.0113 | **81.0%** |
| Phase 36 Full-50 (`DeepSeek+Llama+Qwen`) | 50 | .4397 | .4843 | .4963 | +.0567 | +.0446 | +.0121 | **78.7%** |
| 共同模型 P33-50 (`Llama+Qwen`) | 50 | .4187 | .4476 | .4578 | +.0391 | +.0289 | +.0102 | **73.9%** |
| 共同模型 P36-50 (`Llama+Qwen`) | 50 | .4226 | .4487 | .4591 | +.0365 | +.0260 | +.0105 | **71.3%** |

**核心归因结论**：
1. **样本替换（2/50）影响极小**（仅约 `1.5–2.3 pp`）；**约 80% 的降幅来自模型替换（GPT-J → DeepSeek）与定位器间正负抵消**。
2. 共同两模型（`Llama-3.1 + Qwen3`）的保留率本就稳定在 `71–74%`（ROME 约 `120%`、AlphaEdit 偏好为负而匹配约 `+.032`）。GPT-J 在旧版中贡献了极大正向偏好（`+.1505`）和负向匹配（`-.0088`），掩盖了上述分化。
3. 替换为 DeepSeek 后，三个模型各自单看保留率均极高（Shared-48 上 DeepSeek `87.8%`、Llama `111.9%`、Qwen `93.2%`），CT（`81.4%`）与 WilKE（`102.8%`）亦稳健，但 FiDAL 在 DeepSeek/AlphaEdit 上深负拉低了聚合分母 `Total`，同时 DeepSeek 匹配为正（`+.0120`），共同使聚合比例回落至 `78.7%`。

### 1.2 评估集上 `OpRank-Static − Dynamic OpRank` 置换分解（原始提示集缓存，精确恒等式已核验）

在 Phase 36 `app_swaps` 完全相同的层内活跃请求子集（总计 821 条，`1e-12` 精确匹配 `n_active`、`observed` 与 `exact_leave_self_out`）上核验恒等式 $\bar H_S - \bar H_D = (\bar H_S - \mathbb{E}_\pi[\bar H_{\pi(D)}]) - (\bar H_D - \mathbb{E}_\pi[\bar H_{\pi(D)}])$（普通均匀置换 $\mathbb{E}_{\text{ord}}$）：

| Split | $n_{\text{active}}$ | $\bar H_S$ | $\bar H_D$ | $\mathbb{E}_{\text{ord}}[\bar H_{\pi(D)}]$ | $\bar H_S - \bar H_D$ | Static 分布优势 ($\bar H_S - \mathbb{E}_{\text{ord}}$) | Dynamic 匹配收益 ($\bar H_D - \mathbb{E}_{\text{ord}}$) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `CF-150` | 143 | .6757 | .6362 | .6334 | +.0395 | **+.0422** | +.0027 |
| `WikiCF` | 98 | .1760 | .1807 | .1547 | −.0047 | +.0213 | **+.0260** |
| `WikiRec` | 95 | .3475 | .3348 | .3225 | +.0127 | **+.0251** | +.0123 |
| `ZsRE` | 100 | .2849 | .2673 | .2740 | +.0176 | **+.0109** | −.0067 |
| `KE Avg.` | 293 | .2688 | .2602 | .2498 | +.0086 | **+.0190** | +.0104 |
| `CF-Conf` | 185 | .6789 | .6419 | .6351 | +.0370 | **+.0438** | +.0068 |
| `ZsRE-Conf` | 200 | .3186 | .2901 | .2887 | +.0285 | **+.0299** | +.0015 |

**洞见**：在 `CF-150`、`CF-Conf` 与原集 `ZsRE-Conf` 上，`OpRank-Static` 相比 `Dynamic OpRank` 打乱层分布的优势分别高达 `+.0422`、`+.0438`、`+.0299`，是 `Dynamic` 请求匹配收益（`+.0027`、`+.0068`、`+.0015`）的 **6–20 倍**；唯有在 `WikiCF` 上 `Dynamic` 匹配收益（`+.0260`）微弱超过 `Static` 分布优势（`+.0213`），合并到 `KE Avg.` 后仍由 Static 分布优势主导（`+.0190` vs. `+.0104`）。

---

## 二、冻结的 `New-50` 抽样与 `Combined-100` 实验协议（查看任何新编辑结果前冻结）

### 2.1 剩余 CounterFact 候选池审计（经 Llama-3.1 与 Qwen3 筛选通过且与全历史数据互斥）
排除原 `EMP50`、Phase 36 `EMP50`（含 `20802`/`20101`）、`CAL20`、`independent_eval`、`CF-150`、`CF-Conf`、原 Bank、10 组额外 Bank、`KnowEdit`/`ZsRE` 全集及 `splits.HISTORY` 全部主体与 ID 后，原有 10 种关系的剩余唯一主体数：
- `P103`: 82，`P159`: 54，`P17`: 43，`P176`: 83，`P178`: 94，`P27`: 60，`P30`: 90，`P36`: 10，`P37`: 63，`P937`: 4（合计 **583**）。

### 2.2 确定性抽样与分层补充规则（`Phase37-EMP100-v1`）
1. 所有候选按 `SHA-256("Phase37-EMP100-v1|" + relation_id + "|" + case_id)` 升序排列；
2. 在 DeepSeek 上采用与 Phase 36 完全一致的 `_screen(..., batch_size=64)` 对稀缺关系（`P937` 全量 4 条、`P36` 全量 10 条）及充裕关系各前 25 条（共 214 条候选）执行编辑前有效性筛选；
3. 目标为原有 10 种关系各新增 **5 条**三模型共同有效且主体互不重复的请求；
4. 若某关系通过筛选的剩余唯一主体数 $c_r < 5$（如 `P937` 最多 4 条），则取满其全部 $c_r$ 条，剩余总缺口 $K = \sum_r (5 - c_r)$ 严格在原有 10 种关系内按剩余有效池降序（平局按关系 ID 升序）轮转补齐，保持 10 种关系全部具备 $\ge 8$ 条样本，保证同关系内置换与留一关系分析良定义；
5. 一经冻结写入 `data/phase37_empirical_expansion/emp100_manifest.json` 严禁根据编辑效果替换任何样本。

### 2.3 实验与统计协议
- **新增 GPU 工作量**：`New-50` 全层扫描 `50 × 2 × (30 + 32 + 36) = 9,800` 次独立编辑（DeepSeek 3,000 + Llama-3.1 3,200 + Qwen3 3,600）+ 3 模型各 50 条 `CT`、`FiDAL (down@1 & all@1)`、`WilKE`（20-step，并基于保存的 FP32 `w0_down_proj_norms` 同步支持 `WilKE-25` 重建）；`Original-50` 100% 复用既有缓存，合并后 `Combined-100` 共 **19,600 次独立编辑**。
- **统计口径**：分别在 `Original-50`、`New-50`、`Combined-100` 上报告 Finding 1/2/3 全部指标、Global/Within-Relation/LSO 置换、10,000 次配对共享请求 Bootstrap（`seed=42`，每次重采样内重算层频率 $p_\ell$ 与置换期望 $\mathbb{E}_\pi$）、Holm 校正、分定位器/分编辑器/分模型/全 18 面板分解及留一定位器（`CT+WilKE+FiDAL`, `CT+WilKE`, `CT+FiDAL`, `WilKE+FiDAL`）、留一模型、留一关系敏感性分析。

---

## 三、实时实验进展日志

- **[Step 2 完成]** 实现 `src/locweak/phase37_empirical_expansion/` 隔离管线与 `tests/test_phase37_empirical_expansion.py`（4/4 单测通过）；完成 DeepSeek 214 条候选筛选并冻结 `data/phase37_empirical_expansion/emp100_manifest.json`（`manifest_hash = f9ef9b61546e6a9cce7a06206ca56a6668fc1baf45edbe20625dca4b9bfe5c12`）。
  - 实际 `New-50` 分布：`P103: 6, P159: 5, P17: 5, P176: 5, P178: 6, P27: 5, P30: 5, P36: 5, P37: 5, P937: 3`；
  - 实际 `Combined-100` 分布：7 种关系均为 10 条，`P937: 8`，缺口 2 条按最大剩余有效池确定性补入 `P103`（`10450`）与 `P178`（`10149`）（各 11 条）；100 条请求 ID 与规范化主体 100% 唯一且与全历史数据严格互斥。
- **[Step 3 完成]** 全部 **9,800 次 `New-50` 全层扫描**（DeepSeek 3,000 + Llama-3.1 3,200 + Qwen3 3,600）与 **450 次外部定位器**（3 模型 × 50 请求 × CT/FiDAL/WilKE）均以退出码 0 完成（合并 `Original-50` 后共计 **19,600 次独立编辑**）。
- **[Step 4 完成]** 运行 `analyze_emp100.py` 生成完整统计报告 `results/phase37_empirical_expansion/phase37_emp100_report.json` 与 `phase37_emp100_summary.md`：`Original-50` 与 Phase 36 报告精度对齐 `< 1e-10`，Section 6.1 置换恒等式精度 `< 1e-12`。

---

## 四、`Original-50` / `New-50` / `Combined-100` 完整对照与 Finding 2 稳定性判定

### 4.1 Finding 1 宏平均与各 Model–Editor 对照（`Combined-100`, 19,600 次编辑）

| Model / Editor | Random | Fixed | CT | WilKE | FiDAL | LGA | Static Oracle (Best Layer) | Dynamic Oracle | OpRank-Static (Rank) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSeek / ROME | .521 | .631 | .616 | **.660** | .530 | .453 | .686 (`L2`) | .879 | .686 (`1/30`) |
| DeepSeek / AlphaEdit | .423 | **.599** | .597 | .575 | .271 | .116 | .644 (`L5`) | .784 | .638 (`2/30`) |
| Llama-3.1 / ROME | .532 | .573 | .627 | .571 | .320 | **.648** | .648 (`L3`) | .877 | .641 (`3/32`) |
| Llama-3.1 / AlphaEdit | .404 | **.511** | .316 | .263 | .084 | .324 | .569 (`L16`) | .753 | .474 (`14/32`) |
| Qwen3 / ROME | .402 | **.575** | .541 | .514 | .492 | .049 | .579 (`L7`) | .731 | .574 (`3/36`) |
| Qwen3 / AlphaEdit | .342 | **.592** | .509 | .564 | .504 | .000 | .592 (`L6`) | .678 | .579 (`3/36`) |
| **Combined-100 Macro** | **.437** | **.580** | **.534** | **.525** | **.367** | **.265** | **.620** | **.784** | **.599** |
| *Original-50 Macro* | *.440* | *.588* | *.559* | *.534* | *.396* | *.280* | *.652* | *.799* | *.615* |
| *New-50 Macro* | *.435* | *.572* | *.510* | *.515* | *.338* | *.250* | *.617* | *.768* | *.583* |

- **Holm 检验变化（重要细节）**：在 `Combined-100` 上，`Fixed` 在 **4/6** 对中取得已发表选层方法最高分，宏平均 `.580` 领先全部四个已有方法；24 项已有方法 vs `Fixed` 比较中，仅 **2/24** 经 Holm 校正显著高于 `Fixed`——均集中在 `Llama-3.1/ROME`（`LGA` `+.074, p_H=.0032`；`CT` `+.054, p_H=.0411`），而二者在 `Llama-3.1/AlphaEdit` 上均暴跌（`-.188`、`-.195`，`p_H=.0006`）；共有 **14/24** 显著低于 `Fixed`。
- **Static Oracle vs Fixed**：在 `Llama-3.1` 上，Static Oracle 相对 `Fixed` 的增益为 `+.074`（ROME）和 `+.057`（AlphaEdit）（不再是 `Original-50` 时的 `>0.10`，正文与引言须同步修正为准确数值）。

### 4.2 Finding 2 跨队列对照（`Original-50` / `New-50` / `Combined-100`）

| 队列 | 请求数 | Random | Permuted | Observed | Total $\Delta H$ | Layer Preference | Request Matching | Retained % | 95% CI (Retained %) | 95% CI (Matching) | Holm 显著 (of 18) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| `Original-50` | 50 | .4397 | .4843 | .4963 | +.0567 | +.0446 | +.0121 | 78.7% | `[47.1%, 108.6%]` | `[-.0028, +.0263]` | 1/18 |
| `New-50` | 50 | .4352 | .4608 | .4541 | +.0189 | +.0256 | −.0067 | 135.3% | `[-397.7%, 712.5%]` | `[-.0226, +.0090]` | 0/18 |
| **`Combined-100`** | **100** | **.4374** | **.4725** | **.4752** | **+.0378** | **+.0350** | **+.0028** | **92.7%** | **`[70.0%, 142.0%]`** | **`[-.0073, +.0129]`** | **0/18** |

- 同关系内置换（Within-Relation `H`）：`Combined-100` 保留 **`88.3%`**（LSO `87.0%`，`10/18` 正向，**`0/18`** Holm 显著）。
- `Loc` 指标置换：`Combined-100` Global 保留 **`106.2%`**（matching `-.0055`，`0/18` 显著）；Within-Relation 保留 **`100.5%`**（`0/18` 显著）。

### 4.3 `Combined-100` Finding 2 分层与敏感性分析

| 分层维度 | 面板数 | Random | Permuted | Observed | Total $\Delta H$ | Preference | Matching | Retained % | 95% CI (Matching) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Overall (`CT+WilKE+FiDAL`)** | 18 | .4374 | .4725 | .4752 | +.0378 | +.0350 | +.0028 | **92.7%** | `[-.0073, +.0129]` |
| Editor: **ROME** | 9 | .4853 | .5539 | .5411 | +.0558 | +.0686 | **−.0128** | **122.9%** | `[-.0237, -.0016]` |
| Editor: **Single-Layer AlphaEdit** | 9 | .3895 | .3910 | .4093 | +.0198 | +.0014 | **+.0183** | **7.3%** | `[+.0041, +.0320]` |
| Locator: `CT` | 6 | .4374 | .5265 | .5343 | +.0969 | +.0891 | +.0078 | **91.9%** | `[-.0077, +.0224]` |
| Locator: `WilKE` | 6 | .4374 | .5299 | .5245 | +.0871 | +.0925 | −.0054 | **106.2%** | `[-.0221, +.0113]` |
| Locator: `FiDAL-down@1` | 6 | .4374 | .3610 | .3668 | −.0706 | −.0765 | +.0059 | **108.3%** | `[-.0170, +.0288]` |
| Subset: **`CT + WilKE`** | 12 | .4374 | .5282 | .5294 | +.0920 | +.0908 | +.0012 | **98.7%** | `[-.0093, +.0118]` |
| Subset: `CT + WilKE` (ROME) | 6 | .4853 | .5951 | .5880 | +.1027 | +.1098 | −.0071 | **107.0%** | `[-.0179, +.0040]` |
| Subset: `CT + WilKE` (AlphaEdit) | 6 | .3895 | .4613 | .4709 | +.0813 | +.0717 | +.0096 | **88.2%** | `[-.0075, +.0263]` |
| Subset: `CT + FiDAL` | 12 | .4374 | .4437 | .4506 | +.0131 | +.0063 | +.0068 | 48.0% | `[-.0074, +.0207]` |
| Subset: `WilKE + FiDAL` | 12 | .4374 | .4454 | .4457 | +.0082 | +.0080 | +.0002 | **97.2%** | `[-.0131, +.0133]` |
| Model: DeepSeek-LLM-7B-Base | 6 | .4722 | .5340 | .5414 | +.0692 | +.0617 | +.0075 | **89.2%** | `[-.0102, +.0245]` |
| Model: Llama-3.1-8B-Instruct | 6 | .4680 | .3647 | .3635 | −.1045 | −.1033 | −.0012 | **98.9%** | `[-.0178, +.0155]` |
| Model: Qwen3-8B | 6 | .3721 | .5188 | .5207 | +.1487 | +.1467 | +.0020 | **98.7%** | `[-.0162, +.0194]` |
| LOMO: drop DeepSeek | 12 | .4200 | .4417 | .4421 | +.0221 | +.0217 | +.0004 | **98.2%** | `[-.0117, +.0122]` |
| LOMO: drop Llama-3.1 | 12 | .4221 | .5264 | .5311 | +.1090 | +.1042 | +.0047 | **95.7%** | `[-.0071, +.0167]` |
| LOMO: drop Qwen3 | 12 | .4701 | .4493 | .4525 | −.0176 | −.0208 | +.0032 | **117.9%** | `[-.0097, +.0159]` |
| LORO（10 组留一关系区间） | 18 | — | — | — | `+.0237` 至 `+.0477` | `+.0235` 至 `+.0446` | `+.0002` 至 `+.0068` | **`84.3%–99.0%`** | 全部 10/10 > 84% |

- **Editor × Locator 明细（`Combined-100`）**：
  - `ROME/CT`: `pref +.0990`, `match +.0102`, `tot +.1092` (`90.7%`)
  - `ROME/WilKE`: `pref +.1207`, `match -.0245`, `tot +.0962` (`125.4%`)
  - `ROME/FiDAL`: `pref -.0138`, `match -.0241`, `tot -.0379` (`36.5%`)
  - `AlphaEdit/CT`: `pref +.0792`, `match +.0055`, `tot +.0846` (`93.5%`)
  - `AlphaEdit/WilKE`: `pref +.0643`, `match +.0137`, `tot +.0780` (`82.5%`)
  - `AlphaEdit/FiDAL`: `pref -.1391`, `match +.0358`, `tot -.1033` (`134.6%`)
- **探索性编辑器对比（`AlphaEdit − ROME` 匹配收益）**：`+.0311`（`within_model p=.0013`, plug-in CI `[+.0134, +.0476]`；`shared_ids p=.0016`, plug-in CI `[+.0155, +.0463]`；25-step WilKE 重建 `+.0268, p=.0060`），在全部 3 个模型上均为正（DeepSeek `+.0435`、Llama `+.0291`、Qwen `+.0207`），且移除任意一对后仍保持 `+.0266` 至 `+.0373`。
- **全 18 面板请求匹配明细（`Combined-100`）**：均值 `+.0028`，平均绝对值 `.0196`，区间 `[-.0342, +.0413]`，**`8/18` 为负**，**`0/18` 经 Holm 校正显著**（最小调整后 $p_{\text{H}} = .1944$）。

### 4.4 独立科学判断：Finding 2 是否继续成立？

**结论：Finding 2 在 `Combined-100`（19,600 次编辑）上不仅继续成立，而且比 `Original-50` 更加稳固、清晰，无需改变论文核心主线（因此无需额外消耗 Codex 讨论额度）：**
1. **总体结论高度稳健**：聚合保留率从 `78.7%` 提升至 **`92.7%`**（95% CI `[70.0%, 142.0%]`），请求匹配均值为 **`+.0028`**（95% CI `[-.0073, +.0129]`，覆盖零），**`0/18`** 个设置经 Holm 校正显著（此前唯一的 `Llama/AE FiDAL` 异常在 $n=100$ 下消失）。
2. **彻底解开 AlphaEdit 7.3% 的表观假象**：`AlphaEdit` 聚合偏好近零（`+.0014`）完全是因为 `FiDAL` 的极端负向偏好（`-.1391`）与 `CT + WilKE` 的正向偏好（`+.0717`）相互抵消；在两个正向工作的动态定位器 `CT + WilKE` 上，即便在 `AlphaEdit` 下层偏好仍保留 **`88.2%`**（`ROME` 下 **`107.0%`**，合并 **`98.7%`**）。
3. **如实保留有价值的编辑器差异发现**：`Single-Layer AlphaEdit` 的绝对请求匹配收益（`+.0183`，95% CI `[+.0041, +.0320]`）仍显著高于 `ROME`（`-.0128`，95% CI `[-.0237, -.0016]`，探索性差异 `+.0311, p=.0013`），且单层 `AlphaEdit` 与 `ROME` 的偏好层本身差异显著（Finding 3：Llama `Early-Middle +.217`，DeepSeek `L2/L7 +.337, p=.0001`）。
4. **图表与表述策略**：Finding 2 标题采用准确表述（`Layer preference accounts for most of the gain.`），同时在正文与 **Figure 2(b)** 中采用**有符号分组柱状图**并列呈现 `ROME`、`Single-Layer AlphaEdit` 与 `Overall` 的 Layer Preference 与 Request Matching 绝对收益，并标注 `92.7%` 总体保留率——既完整呈现主结论，又直观透明地展示编辑器分化，彻底避免单一堆叠比例条遮蔽负值或掩盖异质性。

### 4.5 Finding 3 与失败模式更新（`Combined-100`）
- **深度分段（Quarters）**：
  - DeepSeek：ROME `Early .652 / Middle .531 / Late .390`，AlphaEdit `Early .467 / Middle .554 / Late .138`（`Early-Middle +.209`, `Middle-Late -.276`, `p_H=.0009`；**`L2/L7` 交叉 `+.337 [+.245, +.437], p=.0001`**；Spearman $\rho = +.518$，去 `L0-L3` 后 `+.804`）。
  - Llama-3.1：ROME `Early .612 / Middle .544 / Late .428`，AlphaEdit `Early .310 / Middle .459 / Late .387`（`Early-Middle +.217`, `Early-Late +.261`, `p_H=.0009`；Spearman $\rho = -.051$，去 `L0-L3` 后 `+.341`）。
  - Qwen3：ROME `Early .515 / Middle .425 / Late .244`，AlphaEdit `Early .435 / Middle .439 / Late .054`（`Early-Middle +.094`, `Early-Late -.110`, `Middle-Late -.204`, `p_H=.0009`；Spearman $\rho = +.862$，去 `L0-L3` 后 `+.932`）。
- **留一关系跨编辑器迁移**：Llama-3.1 `ROME .590 -> .529`、`AlphaEdit .558 -> .219`；DeepSeek `ROME .631 -> .615`、`AlphaEdit .624 -> .512`；Qwen3 `ROME .530 -> .557`、`AlphaEdit .567 -> .554`。
- **失败模式**：600 次 `Fixed` 编辑中（平均 `Eff .987`）有 **211 次** $H=0$，其中 **191 次（`90.5%`）** 为 `Gen=0`（179 次仅 `Gen=0`，8 次伴 `Eff=0`，4 次伴 `Loc=0`）；全量 19,600 次扫描中 17,217 次原提示成功，17,207 次 `KL <= .02`，其中 **4,239 次（`24.6%`）** 满足 `Loc <= .5`（ROME `32.9%`、AlphaEdit `14.8%`；DeepSeek `28.0%`、Llama `20.2%`、Qwen `25.8%`），含 1,864 次（`10.8%`）`Loc = 0`。

---

## 五、论文与图表精准修改清单（保留 Phase 36 成熟结构与语言风格）

1. **图表重绘与核验（`scripts/make_phase37_figures.py`，保留 `make_phase36_figures.py` 不变）**：
   - `paper_ACL/figures/fig1_empirical_curves.pdf`：更新为 100 请求曲线与 $\pm 1$ SE 阴影，增加 DeepSeek `L2/L7 reversal (ROME L2, AE L7)` 简洁标注；
   - `paper_ACL/figures/fig2_swap_decomposition.pdf`：左图保留 Conditional Layer Swap 示意图，右图升级为 `ROME (9)` / `AlphaEdit (9)` / `Overall (18)` 有符号水平分组柱状图（并列展示 Layer Preference 与 Request Matching 绝对收益）+ `Overall: 92.7% retained · 0/18 Holm-sig.` 汇总条；
   - `paper_ACL/figures/fig_app_swap_panels.pdf`：更新为 `Combined-100` 全 18 面板请求匹配散点图（`Macro mean +.0028 · |Δ| mean .0196 · 8/18 < 0`）；
   - `Figure 3`（SHA-256 `9a265cb9...`）、`Figures 4–5`、`Appendix Figure 7` 均保持原样零修改。
2. **术语与表头统一**：
   - 全文（摘要、引言、公式、正文、图表、结论、局限性、附录）统一将 `Best Fixed` 替换为 **`Static Oracle`**，`Oracle` 替换为 **`Dynamic Oracle`**，并在 §2.2 与 Table 1 明确标注二者均为事后回溯参照（retrospective oracle references）；
   - `Table 2`（§5）更新为二级表头 **`Primary Splits`**（`CF, WikiCF, WikiRec, ZsRE`）与 **`Held-out Splits`**（`CF, ZsRE`），并在 §5.1 清晰界定开发切片与冻结后确认切片的时间顺序。
3. **正文各章节针对性更新**：
   - `abstract.tex` / `intro.tex` / `conclusion.tex`：更新为 `19,600` 次编辑、`100` 请求、`92.7%` 符号聚合保留率（`0/18` Holm 显著）、编辑差异及 Llama-3.1 Static Oracle 实际增益（`0.074` / `0.057`）；
   - `empirical.tex`：更新 Table 1 与 Findings 1–3 全量 `Combined-100` 数值、within-pair Holm 检验结果（`2/24` 显著高于 Fixed、`14/24` 显著低于 Fixed）、`ROME` vs `AlphaEdit` 共享 ID 对比（`+.031, p=.0016`）、探索性 `CT+WilKE` 子集（`88.2%` / `98.7%`）、描述性 DeepSeek `L2/L7` 反转（`+.337, p=.0001`）与失败模式（`191/211 = 90.5%`、`24.6%`）；
   - `evaluation.tex`：§5.2 区分数值胜出（`40/40`）与切片内 Holm 显著（`34/40`）；§5.3 补充自身方法在原始提示集活跃样本（如 `CF-Conf` 185 条）上的置换分解（`+.044` vs `+.007`；`+.030` vs `+.001`）；§5.4 独立成段呈现 **`Spillover improves selection stability.`**（移除 Spillover 使十组均值降 `.016–.027`，均值 $p_{\text{H}}\le.0018$，跨组标准差扩大 `1.9–3.8×`）；
   - `limitations.tex` & `ethics.tex`：移除 `Limitations` 中重复的四模型历史叙述及与附录 E 重复的 GPU 独占/块梯度细节，改为简洁范围声明；`Ethical Considerations` 同步更新为 `24.6% of efficacious edits` 及 `no new data collected from human participants`。
4. **附录更新（`appendix.tex`）**：
   - 同步更新 App. A/B/C/D 全部实证诊断、Table 5 深度分段与交互、Table 15 补充自身置换分解列、新增 **Table 9（`Initial-50` / `New-50` / `Combined-100` 队列稳定性对照表）** 与 **Table 10（`Combined-100` Finding 2 全维度分层与敏感性表，含 `CT+FiDAL` 与 `WilKE+FiDAL` 敏感性及负分母符号比标注）**。

---

## 六、独立 Codex（`gpt-6.3-astra · high`）ACL 2027 审稿意见与最终修订

- **审稿配置**：全新、无历史上下文、只读会话（`phase37-acl2027-independent-review`，本轮唯一一次 Codex 调用）。
- **评审结论**：**Soundness 3.5/5 · Excitement 3.5/5 · Overall 3.5/5（Borderline Conference / leaning Findings）**。审稿人独立核对了全部 19 张表的 1,582 项数值，确认 **正文 Tables 1–4 全部数值与 JSON 报告 100% 吻合**，并独立复现了 `92.695%` 保留率及 25-step WilKE 下的 `95.2%` 保留率。
- **独立核实并已采纳修复的全部问题**：
  1. 修复审稿人查出的 **5 处附录双重舍入误差**：App. B `LGA unfiltered` DeepSeek/AE（`.364 -> .363`）、Table 10 `WilKE` 偏好（`+.093 -> +.092`）、`FiDAL` 偏好（`-.077 -> -.076`）、`DeepSeek` 匹配（`+.008 -> +.007`）、`Llama-3.1` 观测值（`.364 -> .363`）；
  2. 明确 `92.7%` 为**有符号聚合增益比（signed pooled gain）**，在正文 Finding 2 中并列列出 `ROME`（`122.9%`）与 `AlphaEdit`（`7.3%`）及共享 ID 编辑器对比 $p=.0016$，注明显著性检验为上尾 LSO 置换，将 `CT+WilKE` 标注为探索性分解并在 Table 10 补全 `CT+FiDAL`（`48.0%`）与 `WilKE+FiDAL`（`97.2%`）且用 $^{\dagger}$ 标注负总增益行；
  3. 修正 §5.4 `Spillover improves selection stability.` 英文主语倒置语法错误，并区分均值 $H$ 的 $p_{\text{H}}$ 检验与描述性标准差倍率；
  4. 明确 Finding 1 为 within-pair Holm 校正、Finding 3 DeepSeek `L2/L7` 为描述性事后反转、§5.2 区分 `40/40` 数值胜与 `34/40` 显著胜、§5.3 标明 `CF-Conf` 置换分解对应 `185` 条活跃共同有效样本（`.037` vs Table 3 `.035`）、§5.1 厘清开发/冻结/加模型时间线、`Table 12` 统一 `FiDAL (down@1)`、`Limitations` 移除与附录 E 重复的工程细节、`Ethical Considerations` 改用 `efficacious edits` 与 `no new data collected from human participants`。
- **最终编译验收**：`paper_ACL/main.pdf`（22 页 A4），**正文 100% 落在第 8 页内（`Conclusion` 结束于第 8 页第 509 行，`Limitations` 紧接开始）**，**零 LaTeX/BibTeX 警告，零 Overfull**，所有冻结文件 SHA-256 校验通过。

---

## 七、仍存的固有科研局限（无法仅靠文字修订消除）

1. **跨模型与架构泛化边界**：移除 Llama-3.1 后，十组额外提示集上 `OpRank-Static` 相对 `Fixed` 的增益降至 `+.0095`（`CF-Conf`）与 `-.0157`（`ZsRE-Conf`）（均不显著），且三模型均为 7–8B SwiGLU 架构，跨尺度与跨架构推广仍需新模型实验验证。
2. **缺少有标签校准静态层基线**：尚未将 100 请求实证扫描选出的静态层直接迁移至 `CF-Conf` 与无标签 `OpRank-Static` 对照。
3. **动态选层的上限未封顶**：`Dynamic Oracle` 仍领先 `Static Oracle` 约 `.164 H`，说明当前结论仅适用于所评估的动态定位器，不能否定更强动态方法存在的可能。
4. **十组 `ZsRE-Conf` 动态反转的机制未完全闭环**：现有置换检验仅覆盖原始提示集，十组 `ZsRE-Conf` 上 `Dynamic` 领先 `+.026` 主要与 Llama/ROME 在静态投票中从 `L23` 滑向 `L1` 有关，但缺少十组全量反事实缓存以彻底区分“动态匹配增益”与“静态投票失稳恢复”。
5. **`ZsRE` 局部性与算子机制边界**：`ZsRE` 的输出前缀局部性衡量的是对原输出（常非真值）的行为保持而非严格事实保持；同时响应尺度匹配对照（`PlainKey-Unit` / `Swapped-Unit`）在多组设置中恢复了大部分性能，说明目前证据更支持“编辑器条件化的响应尺度排序”而非完备的跨层可编辑性因果理论。
