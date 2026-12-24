# Phase 34：新增模型与数据集的小规模探索性实验完整科研报告

> **状态**：Phase 34 全部步骤（Step 1–Step 7）已完成，已停机等待审核确认。  
> **严格合规与隔离声明**：
> - `src/locweak/phase21_oprank/oprank_frozen.py` SHA-256 全程未变：`6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5`；
> - `paper_ACL/` 全部 50 个追踪文件与历史正式结果目录（`results/phase7_empirical`, `results/phase16_formal`, `results/phase21_oprank`, `results/phase28_fixed`）逐字节未修改（`git diff --exit-code` 为空）；
> - **从未打开或触碰**既有独立确认集（`cf_confirm`, `zsre_confirm`）；Pilot A 按方案复用既有开发面板与原始 Bank（已明确披露），Pilot C/D 全部候选与 Bank 与既有历史数据及未来确认集严格隔离；所有 Pilot 主体均标记为探索性开发数据，不作为未来独立确认样本；
> - 全部 2,815 次独立编辑均已由独立只读 Codex 复核：`weight_restored=True`、更新范数有限、逐次编辑 $H$ 计算及全部 32 个统计面板与 Bootstrap 区间 100% 可复现。

---

## 一、新增模型与数据集的文献依据

### 1.1 `deepseek-ai/deepseek-llm-7b-base`
- **文献定位**：独立从头在 2T 双语语料上预训练的 7B 基础语言模型（Bi et al., 2024, *DeepSeek LLM: Scaling Open-Source Language Models with Longtermism*），**并非**基于 Qwen 或 Llama 的 DeepSeek-R1-Distill 衍生模型，代表独立于 GPT-J、Llama-3.1、Qwen3 的第四个预训练模型家族。需注意其架构仍属 Llama 系解码器（`LlamaForCausalLM`），因此代表“独立预训练第四模型家族”，而非“第四种全新网络架构”。
- **官方架构参数**（核自 `deepseek-ai/deepseek-llm-7b-base/config.json`）：`num_hidden_layers=30`、`hidden_size=4096`、`intermediate_size=11008`、标准 MHA（32 heads）、`vocab_size=102400`、`bfloat16`，MLP 输出投影为 `model.layers.{layer}.mlp.down_proj`（`[4096, 11008]`）。
- **关键工程安全发现（Tokenizer 特殊 ID 失配）**：官方 `config.json` 记载 `bos_token_id=1, eos_token_id=2`，而 `generation_config.json` 与本地 `LlamaTokenizerFast` 实际使用 `bos=100000`（`<｜begin▁of▁sentence｜>`）、`eos=100001`、`pad=100001`（ID 1/2 为普通词元）。隔离加载器 `registry.py` 强制同步 `model.config` 与 `model.generation_config` 至 `100000/100001/100001`，并通过了批处理 vs. 逐条贪婪解码首答案前缀一致、`MMLU-500` 基准正确集（**204/500**）逐层缓存一致及 ROME/AlphaEdit 逐比特（`int16`）权重恢复验证。
- **知识编辑文献参考**：EAMET（ICLR 2026，`ybdai7/EAMET-massive-editing`）收录了 `Deepseek-7B`，其 `hparams/ROME/Deepseek-7B.json` 使用 `layers=[3]`（该库内所有 7B–13B 模型统一设为 `[3]`），`hparams/ALPHAEDIT/Deepseek-7B.json` 使用多层 `layers=[3, 4]`（`nullspace_threshold=2e-2, L2=1`）。EAMET 确立了 DeepSeek-7B 在知识编辑文献中的使用先例，但其多层与优化器设置与本文单层独立协议不同。
- **OpRank 数学适配性**：标准线性 `mlp.down_proj` 与冻结 `oprank_frozen.py` 零修改兼容。

### 1.2 `Orange/WikiFactDiff`（LREC-COLING 2024）
- **来源与推荐配置**：对比 2021-01-04 与 2023-02-27 两期 Wikidata 快照构建的真实事实更新基准，采用官方推荐的 `20210104-20230227_legacy` 配置（327,688 条；官方声明 `20210104-20230227` 仍在开发中勿用）及其 `is_replace=True` 事实替换子集（32,873 条）。
- **结构与映射**：`update_prompt`、`generalization_prompts` 与同关系近邻 `neighborhood` 提示均以 `____` 结尾，剥离末尾占位符后直接映射至 `Eff`、`Gen` 与不同主体邻近 `Loc`（上限 10 条，按各模型 W0 答对子集评测）。
- **知识截止期约束**：Llama-3.1（2024）、Qwen3（2025）与 DeepSeek-7B（2023 末）的训练时间接近或晚于 2023-02，需严格审计 `already_target_new` 与 `base_knows_old`，避免把事实习得误述为严格旧值覆写。

### 1.3 `qizhou/UniEdit`（NeurIPS 2025 Datasets & Benchmarks Track）
- **来源与规模**：基于 Wikidata 25 个学科领域构建的开放域基准（25 个 `test/*.json` 共 103,723 条；另下载 5 个 `train/*.json` 共 41,763 条专供隔离离线 Bank）。
- **官方结构与评测差异**（核自官方 `dataset/llm.py` 与 `evaluation/llm_editor_eval.py`）：
  1. 每条记录仅含 **1 条 `edit`**、**1 条 `generality["0"]`** 和 **1 条 `locality["0"]`**，且混合多跳推理、关系反转、双路径同实体推理与别名样本。
  2. 部分 `wikibase-item` 客体在原始 `edit["target"]` 字段中括号拼接了别名列表，因此采用结构化 `tail_entity.value.label` 作为规范编辑续写目标、以 `[label]+aliases` 作为等价评分集。
  3. **核心评测协议差异**：UniEdit 官方 `llm_editor_eval.py` 采用编辑前 teacher-forced token 预测保持（`before_edit_ids` 对比），而非原模型真实事实正确率，亦非贪婪词前缀保持；且大量目标为长尾日期/数值/化学式/坐标字符串（独立 tokenizer 审计显示 fallback 样本中有 1 条化学字符串需 33–41 token、1 条坐标需超 12 token，超出当前 12-token 生成上限）。

---

## 二、实验设计与具体配置（全部在查看新实验结果前冻结）

1. **冻结定位方法**：直接调用未改动的 `src/locweak/phase21_oprank/oprank_frozen.py`：
   - `Random`（确定性哈希均匀选层 `Phase34-Random-v1|dataset|model|editor|case_id`）
   - `Fixed`（预注册固定层，见下表）
   - `OpRank-Static`（20 条无标签领域内提示集 LOO 众数投票，平局按均值再按最低层号打破）
   - `Dynamic OpRank`（`OpRank-AllL` 全合法层无标签动态选层）
2. **冻结编辑器配置（跨 7B/8B 模型严格一致，不针对 DeepSeek 调参）**：
   - **Covariance-adjusted ROME**：`mom2_adjustment=True`, `mom2_ridge=0.01`, `v_lr=0.5`, `v_weight_decay=0.001`（GPT-J `0.5`）, `clamp_norm_factor=4.0`, `kl_factor=0.0625`, `v_num_grad_steps=25`, `v_stop_loss=0.05`, 3 模板平均键。
   - **Single-Layer AlphaEdit**：`v_lr=0.1`（GPT-J `0.5`）, `v_weight_decay=0.5`, `clamp_norm_factor=0.75`, `kl_factor=0.0625`, `v_num_grad_steps=25`, `v_stop_loss=0.05`, `nullspace_threshold=2e-2`, `l2=10.0`, 零累积缓存，裸提示与 5 模板均值等权平均键。
   - **DeepSeek 协方差与零空间**：基于 `MMLU-Cal-512` 在 `data/phase34_pilot/cov_cache/deepseek-llm-7b-base/` 独立构建 30 层 `11008×11008` 矩阵（零空间维数自 L0 `11,003/11,008` 递减至 L28 `3,145/11,008`，Cholesky 残差校验全通）。
3. **预注册 `Fixed` 层配置**：

| Model | Depth | ROME `Fixed` | AlphaEdit `Fixed` | 来源说明 |
|---|---:|---:|---:|---|
| `gpt-j-6b` | 28 | L5 | L5 | 与现行论文 `Fixed` 一致 |
| `llama3.1` | 32 | L5 | L6 | 与现行论文 `Fixed` 一致 |
| `qwen3-8B` | 36 | L5 | L6 | 与现行论文 `Fixed` 一致 |
| `deepseek-llm-7b-base` | 30 | **L5** | **L6** | 沿用 7B/8B 统一迁移规则作为唯一主 `Fixed`；Pilot B 中另行透明汇报 EAMET 参考层（ROME L3、AlphaEdit L3/L4），绝不事后替换主 `Fixed` |

4. **统一评价指标与统计方法**：BF16 确定性贪婪解码 `max_new_tokens=12`、规范词边界前缀匹配、独立 `MMLU-500` 基准正确集 `KR`（GPT-J `121`、DeepSeek `204`、Llama-3.1 `349`、Qwen3 `376`）；先逐次编辑计算四项调和平均 $H$（任一项为 0 则 $H=0$），再取均值；采用 10,000 次配对 Bootstrap（种子 42）给出探索性 95% CI（$n \le 20$，不做确认性显著性宣称）。同一 `(dataset, model, editor, case_id, layer)` 严格去重仅编辑一次。

---

## 三、数据筛选与有效性统计

### 3.1 Pilot A：DeepSeek-LLM-7B-Base 在 4 个既有开发集上的 W0 筛选

严格复用 `data/phase16_formal/prepared/{cf_sealed,wiki_cf,wiki_recent,zsre}.json` 开发池与原始 20 条 Bank（注意：Pilot A 明确复用了历史开发主体与 Bank，与未来确认集隔离严格区分；另 `wiki_recent` 原始数据不含 `original_aliases`，其 `knows_old=0` 表示未提供旧值别名而非验证不知旧值）：

| Dataset | 开发池总量 | 对齐通过 | `already_new` | `knows_old` | 真实知识保持 (`factual`) | 原输出保持 (`preservation`) | Pilot A 抽取数 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cf_sealed` | 150 | 150 | 0 (0.0%) | 147 (98.0%) | **147 (98.0%)** | 147 (98.0%) | 20（要求 `knows_old`） |
| `wiki_cf` | 100 | 100 | 1 (1.0%) | 16 (16.0%) | **98 (98.0%)** | 99 (99.0%) | 20 |
| `wiki_recent` | 100 | 100 | 3 (3.0%) | 未提供旧别名 | **95 (95.0%)** | 97 (97.0%) | 20 |
| `zsre` | 100 | 100 | 0 (0.0%) | 未提供旧别名 | 11 (11.0%) | **100 (100.0%)** | 20（沿用 ZsRE 口径） |

### 3.2 Pilot C：`WikiFactDiff` 漏斗与四模型联合 W0 审计

- **结构化漏斗**：327,688 总行 → 32,873 `is_replace=True` → 32,873 恰 1 `new` / 1 `obsolete` → **5,031** 具完整 Wikidata Object ID 且标签/ID 互异（其余 **27,842** 条缺失 Object ID，多为字面量客体）→ 5,031 提示与泛化有效 → 4,900 有效 `neighborhood` → 4,746 唯一主体。
- **零重叠划分**：W0 前按主体哈希 `mod 10` 切分并剔除历史全量重叠（Phase 7/16 及 raw CF/ZsRE 超集）：Bank 池 `438 − 14 = 424`（抽主 Bank 20 条 + 4 组敏感性 Bank 80 条）；评测候选池 `4,308 − 161 = 4,147`。
- **确定性前 1,500 候选的四模型 W0 统计**：

| Model | 筛选数 | 对齐 | `already_new` | `knows_old` | `factual` ($\ge 1$ 邻近答对) | `factual` 通过率 |
|---|---:|---:|---:|---:|---:|---:|
| `gpt-j-6b` | 1,500 | 1,500 | 12 (0.80%) | 26 (1.73%) | 97 | 6.47% |
| `llama3.1` | 1,500 | 1,500 | 39 (2.60%) | 89 (5.93%) | 299 | 19.93% |
| `qwen3-8B` | 1,500 | 1,500 | 13 (0.87%) | 21 (1.40%) | 94 | 6.27% |
| `deepseek-llm-7b-base` | 1,500 | 1,500 | 11 (0.73%) | 36 (2.40%) | 170 | 11.33% |
| **四模型联合（Tier-1）** | **1,500** | **1,500** | — | 见下 | **36** | **2.40%** |

- **旧知识知晓分布（Tier-2）与邻近重叠细节**：1,500 候选中 0/1/2/3/4 模型答出旧值的条数为 **1,392 / 69 / 19 / 15 / 5**（92.8% 无一模型答出旧值；5 条四模型共知旧值中仅 4 条通过联合 `factual`）；冻结的 20 条主样本中 0/1/2/3/4 模型知旧值为 **10 / 3 / 4 / 2 / 1**（仅 1 条四模型共知旧值）。此外，20 条样本中仅 17/20 至少存在 1 条四模型共同答对的相同邻近提示（联合有效不等于各模型邻近分母完全一致）。按恒定通过率 2.40% 线性外推，4,147 全池预计可产出约 **100 条**四模型共同主体（扣除本轮 20 条 Pilot 主体后余约 **80 条**新主体）。

### 3.3 Pilot D：`UniEdit` 漏斗与四模型联合 W0 审计

- **结构化漏斗**：25 个 `test` 领域 103,723 条 → 39,476 单跳前向改写 → 22,395 干净三元组一致改写 → 11,155 单跳前向 locality → 10,593 干净 locality → 7,779 严格互斥 `SS/RS` → 7,728 规范目标一致 → 7,719 提示互异 → 7,603 唯一主体 → 排除 14 条历史重叠剩 **7,589** 条候选（**2,466 SS + 5,123 RS**；客体数据类型：`quantity` 2,731、`time` 2,146、`wikibase-item` 1,017、`string` 1,004、`globe-coordinate` 498、`math` 176、`monolingualtext` 17）。`train` 侧 5 领域 41,763 条排除 3,764 条测试重叠与 115 条历史重叠并去重后剩 37,262 条 Bank 候选。
- **确定性交替前 3,000 候选（1,500 SS + 1,500 RS）的四模型 W0 统计**：

| Model | 筛选数 | `already_new` | `factual` (1/1 真实答对) | `SS` 真实答对 | `RS` 真实答对 | `preservation` (非空输出) |
|---|---:|---:|---:|---:|---:|---:|
| `gpt-j-6b` | 3,000 | 20 (0.67%) | **20 (0.67%)** | 15 (1.00%) | 5 (0.33%) | 2,979 (99.30%) |
| `llama3.1` | 3,000 | 52 (1.73%) | **85 (2.83%)** | 62 (4.13%) | 23 (1.53%) | 2,948 (98.27%) |
| `qwen3-8B` | 3,000 | 31 (1.03%) | **33 (1.10%)** | 21 (1.40%) | 12 (0.80%) | 2,969 (98.97%) |
| `deepseek-llm-7b-base` | 3,000 | 46 (1.53%) | **56 (1.87%)** | 35 (2.33%) | 21 (1.40%) | 2,954 (98.47%) |
| **四模型联合** | **3,000** | — | **2 (0.067%)** | **2 (0.13%)** | **0 (0.00%)** | **2,914 (97.13%)** |

- **双轨冻结清单**：保留 **主真实知识保持集 `test`**（`n=2`，均为 SS）+ 独立标注的 **原输出保持探索对照集 `preservation_fallback`**（`n=20`，精确 **10 SS + 10 RS**），二者绝不在同一 $H$ 中混算。

---

## 四、全部 Pilot 实验结果及详细分项指标（全部由 JSON 精确核验）

### 4.1 总结果汇总表（逐次编辑 $H$ 均值）

| Pilot | Model | Dataset (Cohort, $n$) | Editor | Random | Fixed | Static | Dynamic | Static − Fixed | Dynamic − Fixed | Static 层 (票数/20) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| A/B | `deepseek-7b` | `cf_sealed` ($n=20$) | ROME | 0.3294 | 0.5752 | **0.6272** | 0.5692 | **+0.0520** | −0.0060 | L2 (8/20) |
| A/B | `deepseek-7b` | `cf_sealed` ($n=20$) | AlphaEdit | 0.3675 | 0.5397 | **0.5731** | 0.4236 | **+0.0334** | −0.1161 | L7 (5/20) |
| A | `deepseek-7b` | `wiki_cf` ($n=20$) | ROME | 0.1171 | **0.1623** | 0.1126 | 0.1376 | −0.0498 | −0.0247 | L2 (9/20) |
| A | `deepseek-7b` | `wiki_cf` ($n=20$) | AlphaEdit | 0.0399 | 0.0979 | 0.0648 | **0.2043** | −0.0331 | **+0.1063** | L7 (6/20) |
| A | `deepseek-7b` | `wiki_recent` ($n=20$) | ROME | 0.3121 | **0.5623** | 0.4581 | 0.4733 | −0.1042 | −0.0889 | L2 (10/20) |
| A | `deepseek-7b` | `wiki_recent` ($n=20$) | AlphaEdit | 0.1493 | **0.5750** | 0.5211 | 0.4331 | −0.0539 | −0.1418 | L7 (6/20) |
| A | `deepseek-7b` | `zsre` ($n=20$) | ROME | **0.4086** | 0.3480 | 0.3085 | 0.2987 | −0.0395 | −0.0493 | L2 (7/20) |
| A | `deepseek-7b` | `zsre` ($n=20$) | AlphaEdit | 0.1890 | 0.3085 | 0.2593 | **0.3685** | −0.0492 | **+0.0600** | L22 (3/20 平局) |
| **A 宏均** | **`deepseek-7b`** | **4 既有数据集 (8 cells)** | **Mean** | **0.2391** | **0.3961** | **0.3656** | **0.3636** | **−0.0305** | **−0.0325** | — |
| C | `gpt-j-6b` | `wikifactdiff` ($n=20$) | ROME | 0.7082 | 0.8602 | 0.8340 | **0.8984** | −0.0261 | **+0.0382** | L0 (7/20) |
| C | `gpt-j-6b` | `wikifactdiff` ($n=20$) | AlphaEdit | 0.8155 | 0.8154 | 0.7451 | **0.8566** | −0.0703 | **+0.0412** | L0 (8/20) |
| C | `llama3.1` | `wikifactdiff` ($n=20$) | ROME | 0.6835 | 0.7468 | **0.7860** | 0.7622 | **+0.0392** | **+0.0153** | L1 (10/20) |
| C | `llama3.1` | `wikifactdiff` ($n=20$) | AlphaEdit | 0.6050 | **0.8329** | 0.7012 | 0.7956 | −0.1317 | −0.0372 | L22 (4/20) |
| C | `qwen3-8B` | `wikifactdiff` ($n=20$) | ROME | 0.6655 | 0.7992 | 0.7761 | **0.8185** | −0.0231 | **+0.0193** | L6 (6/20 平局) |
| C | `qwen3-8B` | `wikifactdiff` ($n=20$) | AlphaEdit | 0.6518 | 0.7359 | 0.7359 | **0.7493** | 0.0000 | **+0.0134** | L6 (6/20) |
| C | `deepseek-7b` | `wikifactdiff` ($n=20$) | ROME | 0.6324 | **0.8660** | 0.8655 | 0.8256 | −0.0005 | −0.0404 | L2 (7/20) |
| C | `deepseek-7b` | `wikifactdiff` ($n=20$) | AlphaEdit | 0.6766 | 0.8222 | 0.8291 | **0.8460** | **+0.0069** | **+0.0238** | L7 (7/20) |
| **C 宏均** | **4 模型** | **`wikifactdiff` (8 cells)** | **Mean** | **0.6798** | **0.8098** | **0.7841** | **0.8190** | **−0.0257** | **+0.0092** | — |
| D-主 | 4 模型 | `uniedit` Factual ($n=2$, 8 cells) | Mean | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 全零 |
| D-对照 | `gpt-j-6b` | `uniedit` Pres. ($n=20$) | ROME | 0.1488 | 0.1486 | **0.2473** | 0.0988 | +0.0987 | −0.0498 | L0 (10/20) |
| D-对照 | `gpt-j-6b` | `uniedit` Pres. ($n=20$) | AlphaEdit | **0.1987** | 0.0993 | 0.0000 | 0.1985 | −0.0993 | +0.0993 | L3 (6/20 平局) |
| D-对照 | `llama3.1` | `uniedit` Pres. ($n=20$) | ROME | **0.1998** | 0.0999 | 0.0499 | 0.0500 | −0.0500 | −0.0499 | L1 (9/20) |
| D-对照 | `llama3.1` | `uniedit` Pres. ($n=20$) | AlphaEdit | 0.0499 | 0.0000 | **0.0999** | **0.0999** | +0.0999 | +0.0999 | L23 (2/20 平局) |
| D-对照 | `qwen3-8B` | `uniedit` Pres. ($n=20$) | ROME | 0.0000 | 0.0000 | **0.0500** | 0.0000 | +0.0500 | 0.0000 | L6 (4/20 平局) |
| D-对照 | `qwen3-8B` | `uniedit` Pres. ($n=20$) | AlphaEdit | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | L5 (5/20) |
| D-对照 | `deepseek-7b` | `uniedit` Pres. ($n=20$) | ROME | 0.0000 | 0.0993 | **0.0996** | 0.0497 | +0.0003 | −0.0496 | L2 (6/20) |
| D-对照 | `deepseek-7b` | `uniedit` Pres. ($n=20$) | AlphaEdit | **0.0498** | 0.0000 | 0.0000 | **0.0498** | 0.0000 | +0.0498 | L7 (3/20) |
| **D-对照宏均** | **4 模型** | **`uniedit` Pres. (8 cells)** | **Mean** | **0.0809** | **0.0559** | **0.0683** | **0.0683** | **+0.0124** | **+0.0124** | — |

### 4.2 详细分项指标、`H=0%`、探索性 95% Bootstrap CI 与胜负计数

#### Pilot A（DeepSeek-LLM-7B-Base，4 个既有数据集）

| Dataset / Editor | Fixed (E/G/L/KR, H0%) | Static (E/G/L/KR, H0%) | Dynamic (E/G/L/KR, H0%) | `Static − Fixed` 95% CI (W/L/T) | `Dynamic − Fixed` 95% CI (W/L/T) |
|---|---|---|---|---|---|
| `cf_sealed` / ROME | 1.00/.525/.798/.975 (30%) | .950/.525/**1.00**/.979 (30%) | .950/.500/.853/.977 (35%) | **`[+0.0129, +0.1023]`** (11/1/8) | `[-0.0859, +0.0624]` (7/4/9) |
| `cf_sealed` / AE | 1.00/.525/.865/.983 (40%) | 1.00/**.550**/.837/.978 (35%) | 1.00/.400/.791/.982 (50%) | `[-0.0206, +0.1211]` (4/7/9) | `[-0.2888, +0.0423]` (4/8/8) |
| `wiki_cf` / ROME | 1.00/.550/.295/.978 (75%) | 1.00/.500/.262/.975 (85%) | 1.00/.550/.220/.978 (80%) | `[-0.1246, +0.0002]` (2/2/16) | `[-0.0747, +0.0004]` (4/1/15) |
| `wiki_cf` / AE | .850/.300/.396/.976 (85%) | .950/.350/.440/.981 (90%) | .900/.450/.465/.981 (75%) | `[-0.0996, +0.0003]` (2/1/17) | `[-0.0498, +0.2792]` (5/1/14) |
| `wiki_recent` / ROME | .950/**.850**/.654/.981 (40%) | .950/.650/.613/.978 (50%) | .950/.650/.638/.977 (50%) | `[-0.2972, +0.0886]` (3/7/10) | `[-0.2766, +0.0986]` (3/7/10) |
| `wiki_recent` / AE | .950/.650/.800/.979 (40%) | .950/.600/.788/.978 (45%) | .900/.500/.729/.985 (55%) | `[-0.2567, +0.1488]` (2/7/11) | `[-0.3521, +0.0579]` (4/7/9) |
| `zsre` / ROME | 1.00/.900/.300/.978 (60%) | 1.00/.700/.325/.980 (65%) | 1.00/.750/.275/.978 (65%) | `[-0.1978, +0.0999]` (6/3/11) | `[-0.2383, +0.1299]` (6/4/10) |
| `zsre` / AE | 1.00/.450/.575/.978 (65%) | .800/.400/.650/.988 (70%) | .800/.500/.725/.987 (60%) | `[-0.2690, +0.1701]` (5/5/10) | `[-0.1293, +0.2592]` (3/5/12) |

- **Pilot A 分项宏均（8 cells）**：`Fixed (E=0.969, G=0.594, L=0.586, KR=0.979)`；`Static (E=0.950, G=0.534, L=0.614, KR=0.980)`；`Dynamic (E=0.938, G=0.537, L=0.587, KR=0.981)`。8 单元聚合下 `Static − Fixed` 的 `Gen` 下降 `−0.060`（其中 `wiki_recent` ROME 单项 `Gen` 下降 **`−0.200`**，自 `0.850` 降至 `0.650`；`zsre` ROME 同样下降 **`−0.200`**）。

#### Pilot C（WikiFactDiff，4 模型 × 2 编辑器，全部精确 Bootstrap 95% CI 与 5-Bank 稳定性）

| Model / Editor | Fixed (E/G/L/KR, H0%) | Static 层 & (E/G/L/KR, H0%) | Dynamic (E/G/L/KR, H0%) | `Static − Fixed` 95% CI (W/L/T) | `Dynamic − Fixed` 95% CI (W/L/T) | 5-Bank 选层 |
|---|---|---|---|---|---|---|
| `gpt-j` / ROME | L5 (.95/.86/.88/.962, 5%) | L0 (.95/.81/.93/.955, 10%) | (.95/.88/.96/.958, 5%) | `[-0.1408, +0.0560]` (7/11/2) | **`[+0.0058, +0.0762]`** (9/7/4) | `[0,0,2,0,0]` |
| `gpt-j` / AE | L5 (.95/.75/.93/.961, 10%) | L0 (.85/.69/.98/.961, 20%) | (.95/.79/.98/.961, 5%) | `[-0.2254, +0.0445]` (9/9/2) | `[-0.0137, +0.1122]` (9/8/3) | `[0,0,0,0,0]` |
| `llama3.1` / ROME | L5 (.95/.74/.72/.995, 15%) | L1 (.90/.69/.97/.996, 15%) | (.90/.69/.91/.996, 15%) | `[-0.1036, +0.1731]` (10/5/5) | `[-0.1662, +0.1984]` (9/8/3) | `[1,1,1,1,1]` |
| `llama3.1` / AE | L6 (.95/.69/.95/.996, 5%) | L22 (.85/.64/.89/.996, 20%) | (.95/.72/.88/.996, 10%) | `[-0.3289, +0.0482]` (10/8/2) | `[-0.2021, +0.1108]` (11/7/2) | `[22,21,22,6,6]` |
| `qwen3` / ROME | L5 (.90/.70/.96/.999, 10%) | L6 (.95/.65/.94/.999, 10%) | (.90/.71/.99/1.00, 10%) | `[-0.1449, +0.1108]` (4/10/6) | `[-0.1032, +0.1492]` (7/4/9) | `[6,6,5,6,6]` |
| `qwen3` / AE | L6 (.90/.61/.99/1.00, 15%) | L6 (.90/.61/.99/1.00, 15%) | (.90/.65/.99/1.00, 15%) | `[+0.0000, +0.0000]` (0/0/20) | `[-0.0723, +0.0971]` (5/4/11) | `[6,6,6,5,6]` |
| `deepseek` / ROME | L5 (1.0/.82/.88/.977, 5%) | L2 (1.0/.79/.95/.977, 5%) | (.95/.75/.95/.977, 10%) | `[-0.0453, +0.0409]` (8/9/3) | `[-0.1315, +0.0208]` (8/7/5) | `[2,1,1,1,1]` |
| `deepseek` / AE | L6 (1.0/.74/.89/.982, 5%) | L7 (1.0/.76/.86/.980, 5%) | (1.0/.79/.87/.984, 5%) | `[-0.0336, +0.0513]` (7/8/5) | `[-0.0149, +0.0691]` (11/5/4) | `[7,7,7,7,7]` |

- **WikiFactDiff 跨主体联合探索性区间**（先在每个主体内平均 8 单元再重抽样，避免把共享 20 主体的 8 单元误当独立样本）：`Dynamic − Fixed = +0.0092`（95% CI `[-0.0300, +0.0459]`），`Static − Fixed = −0.0257`（95% CI `[-0.0589, +0.0036]`），`Dynamic − Static = +0.0349`（95% CI `[-0.0018, +0.0721]`）。可见 `Dynamic` 在 6/8 单元数值领先但统计上尚未与 `Fixed` 拉开显著差距；`Static` 在名义上略升 `Loc`（`0.901 → 0.939`），但受 `Llama AE` L22 双峰与 `GPT-J` L0 拖累，整体略负。

#### Pilot D（UniEdit 原输出保持对照集 `n=20`，含探索性 `SS` vs `RS` 分解）

- **跨全部方法与 8 单元的 `H=0%` 范围**：**75%–100%**（其中 `Fixed` 为 **85%–100%**，`OpRank-Static` 汇总零分率达 **93.125%**，`Random` 为 80%–100%）。

| 维度（8 单元宏均） | Random | Fixed | OpRank-Static | Dynamic OpRank |
|---|---:|---:|---:|---:|
| **总体 ($n=20$)**：`H` (`Eff / Gen / Loc / KR`) | **0.0809** (`.644/.125/.625/.985`) | 0.0559 (`.644/.094/.506/.984`) | 0.0683 (`.725/.100/.506/.983`) | 0.0683 (`.650/.113/.556/.984`) |
| **`SS` 同主体不同关系 ($n=10$)**：`H` (`Eff / Gen / Loc`) | **0.0621** (`.650/.125/.450`) | 0.0000 (`.675/.062/.200`) | 0.0249 (`.725/.062/.188`) | 0.0249 (`.613/.087/.275`) |
| **`RS` 不同主体同关系 ($n=10$)**：`H` (`Eff / Gen / Loc`) | 0.0996 (`.637/.125/.800`) | **0.1118** (`.613/.125/.812`) | **0.1118** (`.725/.138/.825`) | 0.1117 (`.688/.138/.838`) |

- **探索性 `SS` vs `RS` 差异**：`OpRank-Static` 的 `Loc` 在 `RS` 为 `0.8250`、在 `SS` 仅 `0.1875`（相差 **63.75 个百分点**；`Fixed` 相差 **61.25 个百分点**，`Dynamic` 相差 **56.25 个百分点**）。这为“主体键控秩一更新更易触发同主体跨关系干扰、而 OpRank 的无关主体 Spillover 主要约束跨主体干扰”提供了值得后续专门验证的探索线索——但因为 `SS` 与 `RS` 两组包含不同的主体、领域与目标类型，该观察**不能**单独证明因果机制（需对同一编辑事实同时构造配对的 `SS` 与 `RS` 探针才能严格证伪）。

---

## 五、DeepSeek 全层扫描结果与可视化（Pilot B）

完整可视化见独立结果目录：[fig_deepseek_full_scan.png](file:///data0/shuhanliu/code/localization_weakness/results/phase34_pilot/fig_deepseek_full_scan.png)（矢量版：[fig_deepseek_full_scan.pdf](file:///data0/shuhanliu/code/localization_weakness/results/phase34_pilot/fig_deepseek_full_scan.pdf)）。

![DeepSeek-LLM-7B CounterFact 全 30 层扫描曲线](/data0/shuhanliu/code/localization_weakness/results/phase34_pilot/fig_deepseek_full_scan.png)

| Editor | Fixed (`L5/L6`) | EAMET 参考层 | **Best Fixed (30 层)** | **OpRank-Static** | Dynamic OpRank | Per-Request Oracle | `Fixed→Best` | `Best→Oracle` | Static 第 1 名重抽样稳定性 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **ROME** | L5: 0.5752 | L3: 0.6168 | **L2: 0.6272** | **L2: 0.6272 (#1/30)** | 0.5692 | 0.6876 | +0.0520 | +0.0605 | **98.0%** (10k bootstrap) |
| **AlphaEdit** | L6: 0.5397 | L3: .4482 / L4: .5141 | **L7: 0.5731** | **L7: 0.5731 (#1/30)** | 0.4236 | 0.6284 | +0.0334 | +0.0554 | **46.6%**（仅高出 L5 `0.5696` 约 `+0.0035`） |

- **编辑器依赖分化**：跨 30 层两种编辑器均值相关性为中等（Pearson $r=0.5223$，Spearman $\rho=0.5842$）。在 L0 处 ROME 为 `0.5557` 而 AlphaEdit 跌至 `0.0401`；若互换两者所选层（ROME 用 L7、AlphaEdit 用 L2），ROME 平均 $H$ 下降 **`−0.1362`**（`0.6272 → 0.4910`），AlphaEdit 下降 **`−0.0949`**（`0.5731 → 0.4782`）。
- **不确定性诚实披露**：Pilot B 复用 Pilot A 的 20 个 CounterFact 主体，并非独立重复样本。ROME L2 对 Fixed L5 高度稳健（11 胜 1 负 8 平，LOO `[+0.034, +0.055]`，98.0% 重抽样居全层第 1）；而 AlphaEdit L7 对 Fixed L6 仅 4 胜 7 负 9 平、LOO `[-0.007, +0.043]`、仅 46.6% 重抽样居第 1（与 L5 `0.5696` 几乎并列），其精确净收益大小需更大独立样本验证。

---

## 六、优势、失败案例、真实性与稳定性核查

### 6.1 典型成功与失败案例
1. **DeepSeek CF ROME 成功（`cf_sealed_12089`：`Tampere` 语言 `Finnish → Swedish`）**：Fixed L5 `Loc=0.17, H=0.399`；Static L2 `Loc=1.00, H=0.798`（`+0.399`）。全 20 例最差仅 `−0.001`。
2. **DeepSeek CF AlphaEdit 成功（`cf_sealed_15165`：`Morocco` 大洲 `Africa → Antarctica`）**：Fixed L6 泛化归零（`H=0.000`）；Static L7 达 `Gen=0.50, Loc=1.00, H=0.798`（`+0.798`），但也是拉动 AlphaEdit 均值的最主要单主体。
3. **DeepSeek `wiki_recent` ROME 失败（`wiki_recent_220`：`Nóra Köves` 出生地 `Hungary`）**：Fixed L5 `H=1.000`；Static L2 `Eff=1, Gen=0.00, H=0.000`（`−1.000`）。极早层 L2 保护邻近知识极强，但在长尾新实体知识插入时可能牺牲泛化。
4. **WikiFactDiff Llama-3.1 编辑器反向案例（`wfd_41683`：`FC Arsenal Tula` 联赛更新）**：ROME 下 Fixed L5 `Loc=0.00 (H=0.000)` 而 Static L1 `Loc=1.00 (H=0.922)`；同一请求在 AlphaEdit 下 Fixed L6 `H=0.999` 而 Static L22 `Loc=0.00 (H=0.000)`——源于 Llama AE 在 WikiFactDiff 的 L6/L22 双峰（5-Bank `[22,21,22,6,6]`）。
5. **UniEdit 协议/编辑器双重失效案例（`ue_test_geoscience_14919`：`2015 East Providence earthquake`，目标 `-18.7 kilometre`）**：全部方法 `Gen=0.00, Loc=0.00, H=0.000`；此外 fallback 集合中含需 33–41 token 的化学式目标与超 12 token 的坐标目标，在现有 12-token 前缀评测协议下甚至不可达。

### 6.2 关键方法论与稳定性核查
- **既有基准与新基准的同主体 locality 差异**（Codex 独立审计重要补充）：主论文既有 KnowEdit（`WikiCF`/`WikiRec`/`ZsRE`）中 **100% 的主 locality 提示都包含被编辑主体**，而 `CounterFact` 在 **99.7%** 的主 locality 提示中不含被编辑主体（`WikiFactDiff` 同样为不同主体邻近提示）。这一结构差异直接解释了为何 OpRank 的无关主体 Spillover 项与 `CounterFact` / `WikiFactDiff` 高度契合，而在同主体 locality 任务上存在天然失配。
- **Fixed 公平性**：DeepSeek `Fixed`（L5/L6）在 Pilot A 宏均（`0.3961`）高于 OpRank（`0.3656`），在 Pilot B AlphaEdit 上高于 EAMET L3/L4，不存在通过弱化 Fixed 制造表面收益的问题。

---

## 七、与原有正式实验结果的比较

| Model | 原主实验 4 数据集宏均 (`Fixed` / `Static` / `Dyn`, `S−F`) | CounterFact (`S−F` ROME / AE) | Ten-Bank 独立确认 `S−F` (`CF-Conf` / `ZsRE-Conf`) |
|---|---|---|---|
| `gpt-j-6b`（已有） | `0.3449 / 0.2901 / 0.3287` (`−0.0548`) | `+0.078 / −0.032` | `+0.016 / −0.026` |
| `llama3.1`（已有） | `0.3466 / 0.4143 / 0.4060` (`+0.0677`) | `+0.045 / +0.075` | `+0.066 / +0.167` |
| `qwen3-8B`（已有） | `0.2975 / 0.3068 / 0.3017` (`+0.0093`) | `+0.041 / −0.015` | `−0.013 / −0.002` |
| *去 Llama 后既有均分* | — | — | *`+0.001 / −0.014`* |
| **`deepseek-7b`（本轮 Pilot）** | **`0.3961 / 0.3656 / 0.3636` (`−0.0305`)** | **`+0.052 / +0.033`**（**双 #1/30**） | *待独立确认（未触碰）* |

- **核心判断**：DeepSeek 为“编辑器依赖的可复用层发现”提供了极具说服力的第四模型家族独立探索证据（CF 双编辑器命中第 1 名、互换层大幅掉分、无 L0 塌缩）；但从 Pilot A 4 数据集宏均（`−0.0305`）来看，它**并未**解决“OpRank-Static 相对廉价预设层 `Fixed` 的聚合净收益高度集中于 Llama-3.1”这一核心审稿风险。恰恰相反，它进一步印证了最诚实、最站得住脚的论文主张：**算子感知的零标签选层能够稳定识别编辑器依赖的有效可复用层，其相对预设层的最大净收益出现在预设层与编辑器发生失配的场景，而非在所有模型与数据集上普遍超越已校准良好的预设层。**

---

## 八、Step 6：独立 Codex ACL 主会审稿意见（`p34-step6-acl-review` 原核汇总）

由全新独立只读 Codex（`gpt-6.3-astra · high`）完整阅读现行 `paper_ACL/` 稿件、`results/phase28_fixed/fixed_revision_report.json` 与本轮全部原始数据，逐项核查全部 8 个审稿问题并复算了 2,815 条端点日志（数据完整性 100% PASS；其指出的 5 处草稿数字/措辞瑕疵已全部在本终稿中按 JSON 程序化修正）：

1. **DeepSeek 文献与科研依据（YES）**：作为独立预训练第四模型家族且有 EAMET 先例，科研动机充分；但应准确表述为“独立预训练家族”而非“独立架构”，且需如实披露 AlphaEdit L7 重抽样第 1 率 46.6% 及 Pilot A 宏均 `−0.0305`。
2. **WikiFactDiff 与 UniEdit 价值（角色迥异）**：
   - `WikiFactDiff` 提供了真实历史 Wikidata 变更与不同主体邻近探测，但四模型联合筛选率仅 2.40%、92.8% 无一模型知旧值，属于“带真实邻近保持的现实更新/习得”，且 `Dynamic` 优势（`+0.0092`, 联合 CI `[-0.0300, +0.0459]`）在统计学上尚未确立。
   - `UniEdit` 当前适配版因 0.067% 联合真实知识保持率、75%–100% 零分率及长目标超 12-token 上限，**完全不适合作为主定位排行榜**；其 63.75 个百分点 `SS/RS` 差异值得作为探索性诊断归档，但不构成因果机制证明。
3. **模型与数据集代表性**：现有三模型四数据集已足够支撑英文 6–8B 单请求秩一编辑的范围化研究；最高价值的扩展是独立模型迁移（DeepSeek），单纯堆砌口径不一致的数据集收益甚微。
4. **值得进入大规模 Evaluation 的清单**：`DeepSeek-LLM-7B-Base` **YES**；`WikiFactDiff` **CONDITIONAL**（须先筛完 4,147 全池并按独立于胜负的样本量/精度门槛决定）；`UniEdit` **NO**。
5. **指标不匹配与实验设计缺陷（重大提醒）**：现行论文把三类本质不同的 locality 目标混装于同一个 $H$ 下——(i) 不同主体真实知识保持（CounterFact / WikiFactDiff）、(ii) 同主体真实事实干扰（WikiCF / WikiRec，100% 邻近提示含被编辑主体）、(iii) 原输出前缀保持（ZsRE，Random=0.326 显著胜过 Static=0.285, Holm $p=0.0068$；移除 locality 后 Dynamic 对 Static 优势从 `+0.0341` 骤降至 `+0.0040`）。应在主文清晰分拆汇报，避免跨异质任务的混合宏均分成为主标题数字。
6. **事后选择偏差与防线**：若在看到 Phase 34 结果后剔除 GPT-J、隐藏 ZsRE、仅展示 DeepSeek CF 或因 Dynamic 领先而选用 WikiFactDiff，将招致严厉拒稿。防线：先冻结扩展协议再跑实验、完整保留历史三模型与扩展四模型两套口径、把 Pilot A 复用与未来确认集隔离彻底分开、保留 L5/L6 主预设并补全 CT/WilKE/FiDAL/LGA。
7. **8 页主文与附录组织建议**：围绕核心研究问题组织——(1) 为什么需要可复用层（保留原 9,600 编辑扫描与 94.7% 置换分解）；(2) 为什么需要编辑器感知（Llama 反转 + 未来完整的 DeepSeek 复现 + 算子方向干预，保留四模型紧缩面板使 GPT-J/Qwen 可见）；(3) 零标签 Static 相对预设的表现（以 CounterFact 真实知识确认集与 10-Bank 为首，明示分模型与去 Llama 行）；(4) 失败边界与异质任务分拆（WikiCF/WikiRec 放同主体干扰小面板，ZsRE 放明确标注的前缀保持面板）。详表、多 Bank 票数、Pilot 全记录、可选 WikiFactDiff 与 UniEdit 探索诊断入附录。
8. **Llama-3.1 集中风险是否已解决（尚未解决）**：十套 Bank 确认集去 Llama 后 `CF-Conf` Static−Fixed 仅 `+0.001`、`ZsRE-Conf` 为 `−0.014`，本轮 DeepSeek Pilot A 宏均 `−0.0305` 再次证明不应宣称普遍超越预设层；应将主贡献稳固在“编辑器条件化的零标签可复用层发现，在预设层失配时获得显著收益，同时诚实界定其边界”。

### 8.1 方案 A / B / C / D 系统对比

| 方案 | 预期实验效果 | 科研合理性 | 额外计算成本（4×A100 估算） | 审稿风险 | 对 ACL 论文净影响 |
|---|---|---|---|---|---|
| **方案 A**：保留现有 3 模型 + 新增 `DeepSeek-LLM-7B-Base` | 显著强化编辑器交互/反转证据；聚合增益可能保持中性或略被稀释 | **强**（独立预训练第四家族冻结外部验证，科研含金量最高） | ~9,000 次编辑 + 外部定位器，预计 **~5.7–8.3 小时** | 中（若如实披露 Pilot A 复用、负向单元与全基线则可控） | **正向 — 推荐作为核心实验扩展** |
| **方案 B**：主文展示 DeepSeek / Llama-3.1 / Qwen3，将 GPT-J 移至附录 | 表面主均分可能变好看（隐藏开发集最弱模型） | **弱**（损失唯一非 Llama 并行注意力 `fc_out` 架构与关键 L0 失败边界） | 与方案 A 相同（~5.7–8.3 小时） | **极高**（明显的事后剔除负向模型嫌疑） | **负向 — 明确拒绝** |
| **方案 C**：保留现有 4 数据集 + 同时新增 `WikiFactDiff` 与 `UniEdit` | WikiFactDiff 有一定区分度但精度有限；UniEdit 几乎全零且 Random 领先 | **混合偏弱**（WikiFactDiff 有现实更新价值，UniEdit 当前评测口径严重失配） | WikiFactDiff 预计 **~4.0–6.0 小时**；UniEdit 重构成本未知 | **高**（异质指标堆叠、极高筛选淘汰率与地板效应） | **整体负向 — 必须拆分决策** |
| **方案 D**：按科研问题与指标一致性重划主文与附录 | 完整保留全部正负结果，同时清晰凸显真实知识保持、同主体干扰与前缀保持的差异 | **最强**（主张、任务与度量高度对齐，直接回应核心审稿质疑） | **近零**（现有结果即可执行；可与方案 A 无缝组合） | **低**（前提是所有历史结果均完整可查、对称迁移附录） | **即时收益最高 — 强烈建议采纳** |

---

## 九、推荐进入正式 Evaluation 的模型/数据集与推荐论文实验矩阵

**总体建议：立即采纳「方案 D（结构与指标分拆呈现）」+ 优先执行「方案 A（新增 DeepSeek-LLM-7B-Base 完整冻结外部验证）」；对 `WikiFactDiff` 采取先全池筛选再决定是否入附录的有条件策略；不将 `UniEdit` 纳入大规模正式评测。**

| 实验板块 | 模型集合 | 数据集集合 | 角色与定位 |
|---|---|---|---|
| **Empirical 全层扫描** | GPT-J、Llama-3.1、Qwen3 + **DeepSeek** | 原平衡 CF-50（原 3 模型不变）+ DeepSeek 独立合规 CF-50 全 30 层扫描 | 保留原 9,600 编辑基石，新增冻结外部第四家族 30 层全扫描复现 |
| **开发集多基线评测** | 全部 4 模型 | CF-150、WikiCF-100、WikiRec-100、ZsRE-100（如实披露 DeepSeek 实际合规数 147/98/95/100 及 Pilot A 复用） | ROME + Single-Layer AlphaEdit × 完整定位器（Random/Fixed/CT/WilKE/FiDAL/LGA/OpRank-Static/Dynamic） |
| **独立确认与 10-Bank 稳定性** | 全部 4 模型 | `CF-Conf`（200，真实知识保持）与 `ZsRE-Conf`（200，前缀保持，独立分栏） | 单独汇报原 3 模型历史数字与扩展 4 模型数字，配齐 10-Bank 与去 Llama 行 |
| **机理与稳健性验证** | 全部 4 模型 | 以 `CF-Conf` 为主 | 算子方向互换、尺度匹配对照、预设层敏感性（含 DeepSeek L3/L4 参考）、Bank 稳定性 |
| **现实更新补充（有条件）** | 全部 4 模型 | `WikiFactDiff`（先筛全 4,147 池，扣除 20 条 Pilot 后若新主体 $\ge 80$ 再入附录） | 附录补充评测，单独按旧值知晓分层汇报 |
| **探索性机理归档（不扩充）** | 全部 4 模型（仅保留本轮 Pilot） | `UniEdit`（Factual $n=2$ + Pres. $n=20$） | 仅作附录简短探索记录与 `SS/RS` 现象注记，不进入正式定位器排行榜 |

---

## 十、后续大规模实验补充清单、预计计算量与 GPU 时间

基于本轮实测单张 A100-80GB 单次编辑 + 评估平均耗时：`DeepSeek-7B` **2.55 s**、`GPT-J-6B` **2.80 s**、`Llama-3.1-8B` **3.91 s**、`Qwen3-8B` **5.09 s**（以下为规划估算，实际端到端耗时受外部定位器优化步数影响）：

| 扩展任务 | 需补充核心内容 | 预计唯一编辑量 | 4×A100 预计耗时 |
|---|---|---:|---:|
| **1. DeepSeek 完整 Empirical（方案 A 第一部分）** | CF-50 全 30 层 × 2 编辑器（3,000 编辑）+ CT / WilKE / FiDAL / LGA 定位 | ~3,000 编辑 + 200 定位 | **~1.2–1.8 小时** |
| **2. DeepSeek 完整 Evaluation + 确认（方案 A 第二部分）** | CF/WikiCF/WikiRec/ZsRE 开发集 + CF-Conf/ZsRE-Conf 确认集 + 10-Bank + 4 外部定位器 + 统一效率计时 | ~6,000 编辑 + 外部定位 | **~4.5–6.5 小时** |
| **3. WikiFactDiff 全池筛选 + 可选附录评测（条件触发）** | 先对 4,147 全池执行 4 模型 W0 筛选（~15 分钟）；若达标则对 ~80 新主体 × 4 模型 × 2 编辑器 × 全基线运行 | ~2,400–2,800 编辑 + 定位 | **~4.0–6.0 小时** |
| **4. UniEdit 大规模评测** | 不推荐投入 | 0 | **0 小时** |

---

## 十一、所有新增代码、配置、实验结果与报告文件路径

- **隔离代码目录**：[src/locweak/phase34_pilot/](file:///data0/shuhanliu/code/localization_weakness/src/locweak/phase34_pilot/)（`__init__.py`, `registry.py`, `editors.py`, `datasets.py`, `screening.py`, `prepare.py`, `run_locators.py`, `run_endpoints.py`, `analyze.py`）
- **单元测试**：[tests/test_phase34_pilot.py](file:///data0/shuhanliu/code/localization_weakness/tests/test_phase34_pilot.py)（41 项全通）
- **新增模型权重**：`/data0/shuhanliu/models/deepseek-llm-7b-base`
- **数据、协方差与清单目录**：[data/phase34_pilot/](file:///data0/shuhanliu/code/localization_weakness/data/phase34_pilot/)（含 `raw/wikifactdiff/`, `raw/uniedit/`, `cov_cache/deepseek-llm-7b-base/`, `screening/*.jsonl`, `prepared/pilot_{a,c,d}_*.json`, `prepared/pilot_{c,d}_*.audit.json`）
- **实验结果与可视化**：
  - 全量 JSON 汇总：[phase34_summary.json](file:///data0/shuhanliu/code/localization_weakness/results/phase34_pilot/phase34_summary.json)
  - 全量 Markdown 详表：[phase34_summary.md](file:///data0/shuhanliu/code/localization_weakness/results/phase34_pilot/phase34_summary.md)
  - DeepSeek 全 30 层扫描图：[fig_deepseek_full_scan.png](file:///data0/shuhanliu/code/localization_weakness/results/phase34_pilot/fig_deepseek_full_scan.png) / [fig_deepseek_full_scan.pdf](file:///data0/shuhanliu/code/localization_weakness/results/phase34_pilot/fig_deepseek_full_scan.pdf)
  - 定位与端点原始日志：`results/phase34_pilot/locators/*.json`、`results/phase34_pilot/endpoints/*.jsonl`
- **本中文科研报告**：[docs/phase34_model_dataset_pilot.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase34_model_dataset_pilot.md)

---

## 十二、最终科研决策建议总表

| Model / Dataset | Pilot 效果 | 科研价值 | 主要问题 | 是否推荐大规模实验 | 是否建议调整现有主实验 |
|---|---|---|---|---|---|
| **DeepSeek-LLM-7B-Base** | **CF 全层扫描双命中第 1 名**（ROME L2 `0.627` vs L5 `0.575`, `+0.052`；AE L7 `0.573` vs L6 `0.540`, `+0.033`；互换层掉 `0.095–0.136`）；但 Pilot A 4 数据集宏均 `0.366` 低于 `Fixed` `0.396`（`−0.031`），`WikiRec` ROME `Gen` 降 `0.20` | **高**：独立预训练第四模型家族、无 L0 塌缩，强力验证“编辑器依赖的可复用层发现”跨模型迁移能力 | Pilot A 跨 4 数据集宏均不胜预设层（未能消除增益集中于 Llama-3.1 的核心审稿风险）；AlphaEdit L7 重抽样第 1 率 46.6%、对单主体较敏感；仍属 Llama 架构谱系 | **推荐（YES）**：执行方案 A（CF-50 全层扫描 + 开发/确认集全基线 + 10-Bank，约 5.7–8.3 小时 4×A100） | **建议增补而非替换**：**保留 GPT-J**，将 DeepSeek 作为第四个冻结外部验证模型并入（拒绝方案 B）；同时采纳方案 D 分拆异质指标呈现 |
| **WikiFactDiff** | 4 模型 8 单元无地板效应（`Random 0.680` vs `Fixed 0.810`）；`Dynamic OpRank` 达 `0.819`（6/8 单元胜 Fixed，但联合 CI `[-0.030, +0.046]` 跨零）；`OpRank-Static` `0.784`（`−0.026`，受 Llama AE L22 双峰与 GPT-J L0 拖累） | **中高**：真实 2021–2023 Wikidata 变更 + 不同主体真实邻近保持，明显干净于 ZsRE 前缀保持 | 四模型联合真实知识通过率仅 **2.40%**（4,147 全池预计仅余 ~80 新主体，统计精度有限）；92.8% 无一模型知旧值，实为现实事实更新而非严格旧值覆盖 | **有条件推荐（CONDITIONAL）**：先低成本筛完 4,147 全池（~15 分钟），确认新共同主体数与精度达标后再作附录补充实验（约 4–6 小时） | **不替换现有主数据集**：即使扩充，也作为附录现实更新补充基准，不替代 CounterFact 或隐藏历史数据集 |
| **UniEdit** | 4 模型联合真实知识保持（`n=2`）**全部为 0**；原输出保持对照（`n=20`, 10 SS+10 RS）`H=0%` 高达 **75%–100%**（Static 汇总 93.1%），`Random (0.081)` 反而高于 `Fixed (0.056)` 与 `OpRank (0.068)` | **作为基准低；作为机理注记有启发**：探索性 `SS` (`Loc=0.188`) vs `RS` (`Loc=0.825`) 63.75 个百分点分化提示了主体键控编辑的同主体干扰局限 | 四模型联合 1/1 真实知识保持率仅 **0.067%**（2/3,000）；单条二值 `Eff/Gen/Loc` 致极端地板效应；存在需 33–41 token 超出 12-token 上限的长尾目标；原协议与官方 teacher-forced 评测差异大 | **不推荐（NO）**：在未专门重构评测口径与构造配对 SS/RS 探针前，不投入大规模实验 | **否（不进入主实验）**：仅归档本轮全部 Pilot 数据与探索性 `SS/RS` 诊断至附录 |
