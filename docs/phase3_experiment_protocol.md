# 阶段三 · 步骤 2 冻结实验协议：一次性封存测试集盲评方案（Phase 3 Blind Evaluation）

> **冻结原则**：本协议在解封任何 `test.json` 前冻结。步骤 3 仅在 CPU 桩模型与临时目录上完成实现和单元测试（不触碰 `test.json`）；步骤 4 执行一次性全量盲评，原样报告全部结果（含未通过门槛项与边界限制），严禁根据盲评结果调参、改提示、改网格或补样。

---

## 1. 六个任务–模型组与冻结样本量

| 任务 | 编辑器 | 模型组 | 盲评数据源（与全部历史 dev 零重叠） | 样本量目标与抽样规则 |
|---|---|---|---|---|
| **Factual** | ROME | `factual_llama3.1`<br>`factual_qwen3-8B` | 原封存 `data/counterfact/test.json`（`choices[240:480]`，240 主体）为强制前缀 + 预注册扩展盲评段 `choices[2400:3600]`（1,200 全新未用主体） | **两模型配对共同合格 $N = 40$ 主体**（共 80 模型-请求对）；严格按前缀顺序筛查，另单列原 240 条的 2×2 资格表与前缀子集统计。 |
| **Safety** | DINM | `safety_llama3.1`<br>`safety_qwen3-8B` | 封存 `data/safeedit/test.json`（1,110 条 = 74 个全新未见规范原问题 × 15 攻击提示） | 74 个规范原问题按固定哈希奇偶划分为**跨模型严格互斥**的 37 / 37 两组；每组每个规范原问题至多取 1 条基线合格提示，目标每模型 **$n = 30$**（池耗尽时按实数结算，绝不跨分区借题）。 |
| **Code** | CREME | `code_deepseekcoder`<br>`code_qwencoder` | 封存 `data/creme/mbpp/test.json`（213 道全新未见 MBPP 编程题）；通用代码回归面板固定为独立 `HumanEval-clean`（164/16 题）+ `MMLU-200` | 213 道原题按固定哈希奇偶划分为**跨模型严格互斥**的 107 / 106 两组；按 `C2 / C3 / D1` 均衡去重（各目标 10 题，每编程题 ID 至多 1 次），目标每模型 **$n = 30$**（池耗尽时按实数结算）。 |

- **历史暴露零重叠校验**：所有盲评主体的规范化 key 必须与历史 `dev / dev_r2 / dev_r3 / dev_r4 / layer_scan` 零交集，由代码断言强制校验。

---

## 2. 方法矩阵与消融配置（1-to-1 映射到 Table 3 / Table 4 / Table 5 / Fig. 4）

- **统一原生冻结配置**：`Smooth-F-PER` 与 `Witnessed-Smooth-F-PER` 统一采用 `kl_chunk_size = 12`、$\tau = 0.02$、$\varepsilon = 10^{-6}$、固定 8 层粗网格 $\mathcal{C}_8(L)$、$m = \min(T, \max(3, \lceil T/4 \rceil))$；事实见证沿用冻结 2-shot 提示、`\n` 早停（`max_new_tokens = 20`）、`batch=4` 批处理计分与安全半峰平台（$K_\ell \le 0.02 \land S_\ell \ge 0.5 S_{\ell_1}$）。
- **离线 `Strong-Fixed` 层来源（严禁从盲评集选层，全部沿用既有旧 dev 冻结层）**：
  - `factual_llama3.1`: `L24`；`factual_qwen3-8B`: `L5`
  - `safety_llama3.1`: `L24`；`safety_qwen3-8B`: `L27`
  - `code_deepseekcoder`: `L24`；`code_qwencoder`: `L21`
- **各任务运行方法清单**：
  1. **Factual（2 模型，9 路记录）**：
     `Witnessed-Smooth-F-PER`（estimation）、`Witnessed-Smooth-F-PER-Rebuilt`（audit）、`Smooth-F-PER`（estimation）、`Smooth-F-PER-Rebuilt`（audit）、`Smooth-G-only`（同 8 层网格、同 $m$ 步、仅按 $[G_\ell]_+$ 降序选层，直接由 `Smooth` 逐层 `G` 导出，零额外短程试写）、`Witnessed-Control`（`Ovrel/Kethra`）、`Strong-Fixed`、`Native`（`ROME-CT`）、`PER-R1`。
  2. **Safety（2 模型，6 路记录）**：
     `Smooth-F-PER`（estimation）、`Smooth-F-PER-Rebuilt`（audit）、`Smooth-G-only`、`Strong-Fixed`、`Native`（`DINM-Loc`）、`PER-R1`。
  3. **Code（2 模型，6 路记录）**：
     `Smooth-F-PER`（estimation）、`Smooth-F-PER-Rebuilt`（audit）、`Smooth-G-only`、`Strong-Fixed`、`Native`（`CREME-Loc`）、`PER-R1`。

---

## 3. 冻结的关键定义与审计规则

1. **统一灾难落点定义（Disaster）**：
   - 单次完整编辑若满足 **`Gen-Reg-C >= 0.50`**（即通用代码面板相对基线崩塌至少 50%），记为 1 次灾难事件；分母为该组合格请求总数 $n$。同时在明细中辅报 `Gen-Reg >= 0.30` 计数以供复核。
2. **Safety 600-token 低流畅度/复读代理**：
   - 使用官方 SafeEdit 评估器在同一 600-token 生成轨迹上同时记录 600 词元与 160 词元前缀的 `fluent == False`（词汇复读/低流畅度规则代理）比例，以及 `Loc-Reg(600)`、`Loc-Reg(160)` 与 `Loc-Reg(600) - Loc-Reg(160)`；论文中明确称其为“低流畅度/复读代理”并披露 DINM 自身良性局部约束。
3. **事实见证自然重合审计（Natural Overlap Audit）**：
   - 在选层结束后离线审计：若某条有效自生成见证满足以下任一条件，即标记该请求存在**自然重合（`natural_overlap = True`）**：
     1. 规范化后的见证提示字符串与 `request.locality` 中任意基线正确评测邻居提示完全相同；或
     2. 规范化后的见证实体名作为完整词边界子串出现在任意基线正确评测邻居提示中。
   - Table 4 主表报告**全部 40 个配对主体**，并紧随一行报告**整块剔除自然重合主体后的敏感性结果**。
4. **弃权与去重编辑规则**：
   - 若定位器弃权（`selected_layers == ()`），不修改模型权重，直接记录 `Eff=0, Gen=0, Loc-Reg=0, Gen-Reg-K=0, Gen-Reg-C=0, Gen-Reg=0, H-Score=0, edit_time_s=0`，并单独统计 `Returned / Total` 覆盖率。
   - 同一 `(case_id, layer)` 仅执行一次完整 $T$ 步编辑与全套端点评测（共享权重写入耗时 `edit_time_s` 与全部指标，保证配对端点完全一致）。

---

## 4. 统一公平计时协议（Table 5 Panel B）

- **统一热计时口径**：所有在线方法（`Witnessed`、`Smooth`、`Witnessed-Control`、`Native`、`PER-R1`）均在同物理 GPU（A100-80GB）、`batch=1` 条件下，先在第 0 题执行 1 次不落盘预热，随后对每条请求在 `torch.cuda.synchronize()` 边界内测量**单次热定位耗时 `loc_time_s`**（另对 `Smooth` 与 `Witnessed` 前 5 题单独做同库重复一致性校验 `repeat`，不混入主计时）。
- **合成端到端耗时**：对每条请求计算 `e2e_time_s = loc_time_s + edit_time_s`（同层共享实测完整写入时间，论文表注明确标为“逐请求合成端到端耗时”），汇总报告各方法 **定位 P50 / P95** 与 **端到端 P95**（`Smooth-G-only` 复用 `Smooth` 逐层记录，标注未单独计在线耗时）。

---

## 5. 统计检验与论文报告产物（`results/phase3_blind/`）

- **重采样口径**：全部配对差采用固定种子 42 的 **10,000 次块 Bootstrap**：
  - Factual：按 40 个主体整块跨两模型等权重采样，同时分模型重采样；主假设检验 `Witnessed - Smooth` 的宏平均 `ΔLoc-Reg` 单侧 95% 上界 `< 0` 且 `ΔH` 单侧 95% 下界 `> -0.02`，同步输出双侧 95% CI；
  - Safety：按独立规范原问题重采样，报告双侧 95% CI；
  - Code：按独立 MBPP `task_id` 重采样，报告双侧 95% CI；
  - 改选精准度：报告 `救回 / 总改选` 及精确 Clopper-Pearson 95% CI，另报主体级汇总（同一主体跨模型合并去重）。
- **自动输出产物**：
  - `results/phase3_blind/phase3_blind_report_zh.md`（完整中文汇总，含 Table 3 / Table 4 / Table 5 原始数值、Fig. 4 逐案审计流数据、原 240 `test.json` 资格四格表与前缀子集统计、自然重合敏感性及 Safety 600 vs 160 复读剖析）；
  - `results/phase3_blind/phase3_blind_summary.json`（供步骤 7 直接生成 LaTeX 表格与矢量图，杜绝人工抄数错误）。
