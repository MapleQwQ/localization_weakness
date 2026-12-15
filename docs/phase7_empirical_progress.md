# Phase 7 Empirical Study 实验进展记录（ACL 2027）

> **最后更新时间**：2026-12-14 18:34 UTC  
> **关联设计文档**：`docs/phase7_empirical_design.md`  
> **总体状态**：**全部 11 个阶段 100% 完成！** 三模型 × 双编辑器 **13,440 端点**全层扫描、GPT-J 不动点修复与重扫、全套统计分析、ACL 2027 稿件 Empirical Study（Section 3 + Appendix B + 全文一致性 + 附录图 3/4 重绘）已全部收官，并经 **Codex (`gpt-6.2-astra · high`)** 三轮严格 ACL 2027 审稿人只读审计（Round 1 `4/5` → Round 2 `4/5` 仅余 1 句检验名称 → **Round 3 `Accept — 5/5`，`open_issues = 0`**）正式通过；`paper_ACL/main.pdf` 严格保持 **8.00 页正文（Conclusion 止于第 8 页第 581 行，Limitations 始于第 9 页第 582 行）、0 Overfull、0 未定义引用/交叉引用**。  
> **Codex 协作配置**：`gpt-6.2-astra · high`（`models_cache.json` 当前最新可用 Astra 版本）。

---

## 一、总体流程里程碑

| 阶段 | 内容 | 状态 | 备注 |
|---|---|---|---|
| 1. 实验设计 | 冻结 3 模型 × 2 编辑器 × 4 定位器 + 3 参照 + 3 大 Empirical Study 设计 | 已完成 | `docs/phase7_empirical_design.md` |
| 2. 框架开发与审核 | `src/locweak/empirical/` + CLI + 单元测试（186 passed） | 已完成 | Codex 实现 + 独立 diff/测试审核通过 |
| 3. 数据划分与重叠审计 | CounterFact 21,919 条全量三模型筛选 → 1,505 共同有效 → MILP 划分（Cal 20 / Emp 50 / Eval 50） | 已完成 | `data/phase7_empirical/splits.json`；与全部 8 个历史 manifest 主体零重叠 |
| 4. 共享协方差与零空间缓存 | 3 模型全部 96 层 `MMLU-Cal-512` 协方差 + SVD 零空间投影（`nullspace_threshold=0.02`） | 已完成 | 96/96 层校验通过，无退化零空间 |
| 5. LGA 校准层计算 | 20 条 Calibration Set 上游 `OverallNewOverallHat` + Tukey IQR | 已完成 | GPT-J=`L1`，Llama-3.1=`L3`，Qwen3-8B=`L34` |
| 6. 三模型 Pilot 核验 | 3 模型 × 2 编辑器 × 5 代表层验证编辑有效性与权重 100% 恢复 | 已完成 | `results/phase7_empirical/pilot/pilot_report.json` |
| 7. 零误差加速与实机一致性校验 | 层外循环（防 822 MB 因子换出）+ `PreparedMMLUPanel.prepare_layer` 前缀激活缓存 | 已完成 | 三模型 L0/L5/中层/末层预测差异均为 **0**（中层 2.1×，末层 29–33×） |
| 8. 全层扫描 + 定位器 + 短程探测 | 13,440 扫描端点 + 150 实证定位器 + 60 次 `m=7` 短程探测 | **已完成（100%）** | 13,440 扫描 + 660 定位器 + 1,920 短程探测零报错收官 |
| 9. CPU 统计汇总与出图 | `run_phase7_analyze.py` 生成 Study 1/2/3 报告、表格与 3 张主图 | **已完成** | `results/phase7_empirical/{study1,study2,study3}_*.{json,md}` 与 `figures/*.{pdf,png}` |
| 10. Codex 结果讨论与补充判断 | 与 `gpt-6.2-astra · high` 共同评审结果并完成 GPT-J 不动点重扫 | **已完成** | 全部三模型 `KR(W0)=1.000000`（`121/121`, `349/349`, `376/376`），零 `bad_kr` |
| 11. 更新论文 Empirical Study 并审稿 | 更新 `paper_ACL/` 的 Empirical Study 并与 `gpt-6.2-astra · high` 循环审稿至 ACL 接收标准 | **已完成（5/5 Accept）** | 经 3 轮只读审稿终获 **Accept — 5/5（`open_issues = 0`）**；494 项表格数值、图表与 8.00 页排版 100% 验证通过 |

---

## 二、全层扫描实时进度（共 13,440 端点）

| 模型 | 编辑器 | Split | 已完成 / 目标 | 进度 | 当前状态 | 负责 GPU |
|---|---|---|---:|---:|---|---|
| **GPT-J-6B** (28L) | Covariance-ROME | Calibration (20) | 560 / 560 | **100.0%** | 已完成 | GPU 4 |
| **GPT-J-6B** (28L) | Covariance-ROME | Empirical (50) | 1,400 / 1,400 | **100.0%** | 已完成 | GPU 4 |
| **GPT-J-6B** (28L) | Single-Layer AlphaEdit | Calibration (20) | 560 / 560 | **100.0%** | 已完成 | GPU 4 |
| **GPT-J-6B** (28L) | Single-Layer AlphaEdit | Empirical (50) | 1,400 / 1,400 | **100.0%** | **已完成** | GPU 4 |
| **Llama-3.1-8B** (32L) | Covariance-ROME | Calibration (20) | 640 / 640 | **100.0%** | 已完成 | GPU 5 |
| **Llama-3.1-8B** (32L) | Covariance-ROME | Empirical (50) | 1,600 / 1,600 | **100.0%** | **已完成** | GPU 5 |
| **Llama-3.1-8B** (32L) | Single-Layer AlphaEdit | Calibration (20) | 640 / 640 | **100.0%** | **已完成** | GPU 5 |
| **Llama-3.1-8B** (32L) | Single-Layer AlphaEdit | Empirical (50) | 1,600 / 1,600 | **100.0%** | **已完成** | GPU 7 |
| **Qwen3-8B** (36L) | Covariance-ROME | Calibration (20) | 720 / 720 | **100.0%** | **已完成** | GPU 6 |
| **Qwen3-8B** (36L) | Covariance-ROME | Empirical (50) | 1,800 / 1,800 | **100.0%** | **已完成** | GPU 6 |
| **Qwen3-8B** (36L) | Single-Layer AlphaEdit | Calibration (20) | 720 / 720 | **100.0%** | **已完成** | GPU 7 |
| **Qwen3-8B** (36L) | Single-Layer AlphaEdit | Empirical (50) | 1,800 / 1,800 | **100.0%** | **已完成** | GPU 4 |
| **总计** | — | — | **13,440 / 13,440** | **100.0%** | **12/12 组全部完成** | GPU 4–7 |

---

## 三、定位器与短程探测进度

### 3.1 定位器（Empirical Set，每模型 50 主体 × 4 定位器：CT / WilKE / FiDAL / LGA）

| 模型 | LGA Calibration (20) | CT (Emp 50) | WilKE (Emp 50) | FiDAL (Emp 50) | LGA (Emp 50) | 排队位置 |
|---|---:|---:|---:|---:|---:|---|
| **GPT-J-6B** | **20 / 20** (`L1`) | **50 / 50** | **50 / 50** | **50 / 50** | **50 / 50** | **已完成**（GPU 4） |
| **Llama-3.1-8B** | **20 / 20** (`L3`) | **50 / 50** | **50 / 50** | **50 / 50** | **50 / 50** | **已完成**（GPU 5） |
| **Qwen3-8B** | **20 / 20** (`L34`) | **50 / 50** | **50 / 50** | **50 / 50** | **50 / 50** | **已完成**（GPU 5） |

### 3.2 固定短程探测检查点（`m=7`，Empirical 10 主体 = 每关系 1 个，3 模型 × 2 编辑器）

| 模型 | ROME (`m=7`, 10 cases) | AlphaEdit (`m=7`, 10 cases) | 排队位置 |
|---|---:|---:|---|
| **GPT-J-6B** (280 ep/editor) | **280 / 280** | **280 / 280** | **已完成**（GPU 4） |
| **Llama-3.1-8B** (320 ep/editor) | **320 / 320** | **320 / 320** | **已完成**（GPU 5） |
| **Qwen3-8B** (360 ep/editor) | **360 / 360** | **360 / 360** | **已完成**（GPU 7） |

---

## 四、GPU 资源与并发状态（2026-12-14 16:15 UTC）

| GPU | 状态 | 并发路数 | 当前运行任务 |
|---|---|---:|---|
| **GPU 4** | 已全部正常退出 | 0 | 已完成全部任务 |
| **GPU 5** | 已全部正常退出 | 0 | 已完成全部任务 |
| **GPU 6** | 已全部正常退出 | 0 | 已完成全部任务 |
| **GPU 7** | 已全部正常退出 | 0 | 已完成全部任务 |

> **方法学备注（并发耗时隔离）**：每张 GPU 上 2 路进程使用独立 CUDA Context 与互不重叠的 shard 文件，**对所有质量指标、KL、NLL、参数更新范数和定位分数零影响**；仅单次挂钟耗时（`edit_time_s` / `eval_time_s`）受同卡并发争抢拉长。若论文需报告严格单卡延迟对比，主实验完成后将在独占单卡上补跑 2–3 分钟的干净小样本 timing benchmark。

---

## 五、已确认的关键工程与前期科学观察

1. **严格零泄露数据划分**：对 CounterFact 全部 21,919 条在三模型上完成前置有效性筛选，获得 `1,505` 条三模型共同有效样本（17 种关系各有 ≥5 个主体）；采用 `all_history_subject_disjoint` MILP 方案划分出 `Calibration=20`、`Empirical=50`（10 关系 × 5 主体）、`Independent Eval=50`，与全部 8 个历史实验清单**主体零重叠**，三个新集合之间**主体与提示均零重叠**。
2. **零空间维度健康**：在 `nullspace_threshold=0.02` 下，96/96 层 SVD 零空间均非退化（GPT-J `8,397–15,151/16,384`；Llama-3.1 `10,649–14,335/14,336`；Qwen3-8B `139–12,233/12,288`）。
3. **前缀缓存 100% 精确一致**：`PreparedMMLUPanel.prepare_layer` 经三模型实机逐层扰动校验，预测结果与完整前向传播 **0 差异**（GPT-J `0/127`、Llama-3.1 `0/351`、Qwen3-8B `0/377`）。
4. **Pilot 阶段已观察到的早期现象**：
   - **强编辑器依赖**：Llama-3.1 `L0` 上 ROME 可达 `H=0.76–0.96`，而 Single-Layer AlphaEdit 因 `clamp_norm_factor=0.75` 导致 `Eff=0`；反之 `L10–L15` 上 AlphaEdit 可达 `H=0.95–1.00`，而 ROME 在部分样本出现 `Loc=0.00`。
   - **低全局 KL + 高局部损伤**：在 GPT-J 与 Llama-3.1 多个 `Eff=1` 成功编辑端点上，`kl_global ≈ 0.0004–0.0007` 且 `KR ≈ 0.94–1.00`，但邻近事实保持率 `Loc` 跌至 `0.00`。

---

## 六、更新日志

- **2026-12-14 12:49 UTC**：完成三模型 `prepare_layer` 实机 0 差异校验，在 GPU 4/5 启动 4 路加速并行流水线（初始断点续跑 `2,009` 端点）。
- **2026-12-14 13:20 UTC**：进度达 `3,264 / 13,440`（24.3%）；接入 GPU 6 与 GPU 7，扩展至四卡 8 路全速并行；统一后续 Codex 配置为 `gpt-6.3-astra · high`。
- **2026-12-14 13:34 UTC**：创建本实时进展文档；当前进度 **`4,241 / 13,440`（31.6%）**，四卡利用率 98–100%，GPT-J AlphaEdit 校准已完成，已进入 GPT-J AlphaEdit 实证与 Llama AlphaEdit 实证阶段。
- **2026-12-14 13:52 UTC**：30 分钟节点刷新——总进度升至 **`5,656 / 13,440`（42.1%）**，18 分钟推进 `+1,415` 端点（~79 端点/分钟）；Llama ROME 实证过半（53.9%），GPT-J AlphaEdit 实证接近过半（48.7%），Qwen ROME 校准 shard 0 已 100% 完成并转入 Qwen ROME 实证；四卡利用率均保持 98–100%。
- **2026-12-14 14:18 UTC**：总进度跃升至 **`7,931 / 13,440`（59.0%）**，25 分钟推进 `+2,275` 端点（~91 端点/分钟）并完成全部 **GPT-J-6B 全层扫描（3,920/3,920）+ 4 种实证定位器（200/200）**、**Llama-3.1 ROME 全扫描（2,240/2,240）** 与 **Qwen3-8B ROME 校准（720/720）**；GPT-J 短程探测剩余 ~3 分钟，结束后将立即调度 GPU 4 接手 Qwen3-8B AlphaEdit 实证扫描，使四卡整体瓶颈缩短约 50 分钟。
- **2026-12-14 14:23 UTC**：**GPT-J-6B 全套实验（含 ROME/AlphaEdit 各 280 端点短程探测）100% 完结**；立即释放原排队阻塞在 Qwen ROME 锁上的 GPU 4 进程，并在 GPU 4 上启动 `qwen3-8B` AlphaEdit Empirical 双路扫描，四卡负载均衡，预计 ~1.1–1.3 小时内全部收官。
- **2026-12-14 14:50 UTC**：总扫描进度突破 **75.4%（`10,140 / 13,440`）**；**Llama-3.1 AlphaEdit 校准（640/640）已完成**，Llama AlphaEdit 实证达 `99.3%`（shard 0 已 800/800 完结），GPU 5 已转入 Llama 定位器与短程探测，GPU 7 已开始无缝切入 Qwen3-8B AlphaEdit 校准与 Qwen 定位器/短程探测，预计 **~45–55 分钟**全部完成。
- **2026-12-14 15:17 UTC**：**Llama-3.1-8B 全套实验（4,480 扫描 + 200 定位器 + 640 短程探测）100% 完结**！全层扫描总进度达 **`11,433 / 13,440`（85.1%）**，仅剩 Qwen3-8B 最后部分；立即释放原排队阻塞的 GPU 5，切入 Qwen3-8B 4 种实证定位器与短程探测，四卡并行最后冲刺约 30–35 分钟收官。
- **2026-12-14 15:24 UTC**：全层扫描进度达 **`11,876 / 13,440`（88.4%）**；Qwen3-8B CT 定位器（50/50）与 ROME 实证 shard 0（900/900）均已完成，AlphaEdit 校准达 `61.5%`、AlphaEdit 实证达 `40.1%`，预计约 25–30 分钟全部收官。
- **2026-12-14 15:45 UTC**：全层扫描进度突破 **`12,714 / 13,440`（94.6%，11/12 组完结）**，**三模型全部 4 种实证定位器（600/600）100% 完结**！仅剩 Qwen3-8B AlphaEdit 实证最后 726 端点（约 15–18 分钟）与 Qwen3-8B 短程探测（约 5 分钟），收官后立即执行 `run_phase7_analyze.py`。
- **2026-12-14 15:51 UTC**：**GPU 5 / 6 / 7 全部任务正常退出，三模型全部定位器与短程探测 100% 完结**！全层扫描达 **`12,825 / 13,440`（95.4%）**，等待 GPU 4 最后 615 端点完成后自动进入统计分析阶段。
- **2026-12-14 16:38 UTC**：**Codex (`gpt-6.2-astra · high`) 完成全量只读审计（`phase7-empirical-results-discussion`）**，定位并修复了仅影响 GPT-J 的 `fast_eval.py:84` 二次重分批非不动点瑕疵，归档旧日志并启动四卡重扫。
- **2026-12-14 17:58 UTC**：GPT-J 3,920 端点不动点重扫 100% 完结（0 个 `bad_kr`，`KR(W0)=121/121=1.000000`），重跑 `run_phase7_analyze.py` 刷新全套统计与图表；已按 ACL 2027 主会标准重写 `paper_ACL/sections/empirical.tex`（1 表 + 1 图 + Findings 1–4 + Design Implications）、同步 `abstract`/`intro`/`formulation`/`discussion`/`conclusion`/`limitations`/`references.bib` 并完善 `Appendix B` 全部明细表与附录图；编译 `paper_ACL/main.pdf` 严格达到 **8.00 页正文（Limitations 从第 9 页顶起）**、**0 Overfull、0 警告**；已派发 `phase7-acl-empirical-review-r1` 给 `gpt-6.2-astra · high` 进行 ACL 2027 审稿人严格审核。
- **2026-12-14 18:14 UTC**：收到 Codex Round 1 审稿意见（`Minor Revision — 4/5`），全部 42 项 Table 1 均值、6 个校准层、276 项 Table 6 与 90 项 Table 7 明细及 GPT-J 不动点修复均获通过。随后逐项落实全部 **6 项 Must-Fix + 全部 Optional Polish**：修正 GPT-J $\rho{=}+.883$ 并严格区分残差化全编辑 gain 与原始 7-step probe gain；修正附录 3-term 敏感度 `+.071`（`p_H=.0036/.9072`）、`minimum p_H=.2016`、Table 6 全量 4 位小数 `p_H` 及 Table 9 四处 JSON 直接舍入；收紧校准/显著性/残差信号与 `24.0%` 低 KL 局部损伤表述；补齐 24 关系（17 种 $\ge 5$ 主体）、8 份历史 manifest 联合 prompt 重叠（215/629、46/50 请求）、单层 AlphaEdit 与 WilKE ROME 试编辑配置披露；重绘附录图 3/4 轴标为 $H_{\mathrm{emp}}$ 并以灰斜线 + `N/A` 标注 `n=0` 单元格。重编 `paper_ACL/main.pdf` 维持 **8.00 页整正文（Limitations 位于第 9 页第 1 行）、0 Overfull、0 警告**，并恢复 `phase7-acl-empirical-review-r1` 进入 Round 2 验收审稿。
- **2026-12-14 18:34 UTC**：**阶段 11 正式收官！** Round 2 验证全部 494 项表格数值、图表与版式均 100% 准确，仅指出 `appendix.tex:94` 需将 Table 6 检验名称从 paired-bootstrap 修正为 **paired sign-flip randomization test**（9,999 次随机符号翻转 +1 校正，10,000 次配对 bootstrap 用于 95% 置信区间）；立即修正 `appendix.tex`（正文与 Table 6 表注）与 `empirical.tex` 并重编确认 **8.00 页正文（Limitations 始于第 9 页第 582 行）、0 Overfull、0 警告**。**Round 3 审稿中 Codex (`gpt-6.2-astra · high`) 正式给出 `Accept — 5/5`（`open_issues = []`）**，Phase 7 Empirical Study 实验与论文更新全部圆满完成。
