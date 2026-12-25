# Phase 44：OpRank 论文精修——科研故事、Finding 2 关系内置换与 Table 3 机制分析记录

> 对应最终编译版本：`paper_ACL/main.pdf`（17 页总计，正文严格 ≤ 8.00 页，0 LaTeX Warnings，0 Overfull `\hbox`）。
> 冻结文件校验：`paper_ACL/acl.sty` 与 `src/locweak/phase21_oprank/oprank_frozen.py` 的 SHA-256 均保持原值不变；5 个汇报划分（Held-out: `CF-Conf`, `ZsRE-Conf`；Dev: `CF-150`, `WikiCF`, `ZsRE`）及原始 Holm–Bonferroni 检验家族完全保留，全文 0 处出现 `WikiRec`、`KE Avg.`、`gpt-j` 或 `ROS`。

---

## 一、参考论文写作逻辑总结与落地

综合阅读 `reference_paper/` 中 6 篇论文（BOUND、CREME、Less Is More / CleanTest、OSS Vulnerability、RACE-bench、LLM Vulnerability TOSEM），本轮将以下写作原则落地至全文：

1. **由实际矛盾推导方法（BOUND / CleanTest）**：由“预设层在部分模型已接近最优，但跨模型表现不稳”和“不同编辑器有效层存在显著差异”自然过渡至从秩一更新规则推导定位信号；由 Finding 1 的释义失败（191/600）与全层局部知识损伤（4,241/17,217）引出 Transfer 与 Spillover。
2. **单一具体案例贯穿全文（CREME）**：`Ferrari 333 SP is produced by` → `Honda`（反事实编辑 + 释义改写 + 保持其他车型）贯穿 Introduction、Method（Transfer 构造动机）与 Figure 3。
3. **先问科学问题再做实验分析（OSS / LLM Vulnerability）**：重排 Empirical Study（Finding 1 → 2 → 3 → Implications）与 Section 6.3 的论证顺序，删除实验审计报告式长句与防御性套话。
4. **严格区分局部代理信号与下游编辑结果（RACE-bench）**：明确 `g_l(q|x)`、Transfer 与 Spillover 衡量的是编辑前局部 MLP 响应，而非 1-to-1 预测 `Gen` 与 `Loc`；在 §6.3 明确消融实验衡量的是排序启发式改变所选层后的效果，而非直接隔离下游优化动力学。

---

## 二、Finding 2 关系内置换实验（Within-Relation Layer Swap）

### 2.1 实验设计与统计口径
- **复用缓存**：100 条 CounterFact 请求（10 个知识关系，3 模型 × 2 编辑器 × 3 动态定位器 CT/WilKE/FiDAL = 18 组设置，19,600 次独立全层编辑）。
- **精确分解恒等式**（按关系样本数 $n_g/n$ 精确加权，使全局平均一致）：
  $$H_{\mathrm{obs}} - H_{\mathrm{global}} = (H_{\mathrm{within}} - H_{\mathrm{global}}) + (H_{\mathrm{obs}} - H_{\mathrm{within}})$$
  其中第一项为**关系级成分（Rel.）**，第二项为**控制关系后的同关系内请求匹配收益（Within）**。
- **统计方法**：10,000 次配对共享请求 Bootstrap（在每次抽样中跨模型/编辑器/定位器保持相同请求 ID，并重新估计全局与关系内层频率），辅以固定个体差值的双侧符号翻转检验（sign-flip）以及原有的 9,999 次条件置换上尾 Holm 校正检验。离线分析脚本与结果保存于 `phase44_analyses.json`。

### 2.2 完整实验结果（Combined-100，Ordinary 定义）

| 分层 | Panels | Rnd | $H_{\mathrm{global}}$ | $H_{\mathrm{obs}}$ | Pref. | Glob. Match (95% CI) | Rel. ($H_{\mathrm{within}}-H_{\mathrm{global}}$) | Within Match (95% CI) | Split-Half Glob. (Init/New) | Split-Half Within (Init/New) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall (CT+WilKE+FiDAL)** | **18** | .437 | .472 | .475 | $+.035$ | **$+.003$** $[-.007, +.013]$ | $-.002$ | **$+.004$** $[-.003, +.012]$ | $+.012 / -.007$ | $+.015 / -.008$ |
| ROME | 9 | .485 | .554 | .541 | $+.069$ | $-.013$ $[-.024, -.002]$ | $-.009$ | $-.003$ $[-.011, +.005]$ | $-.011 / -.016$ | $+.001 / -.009$ |
| Single-layer AlphaEdit | 9 | .390 | .391 | .409 | $+.001$ | $+.018$ $[+.004, +.032]$ | $+.006$ | $+.012$ $[+.0002, +.022]$ | $+.035 / +.003$ | $+.029 / -.007$ |
| **AE − ROME（探索性对比）** | 9 vs 9 | — | — | — | — | $+.031$ $[+.015, +.046]$ ($p{=}.0016$) | $+.015$ $[+.006, +.028]$ ($p{=}.0003$) | $+.016$ $[+.002, +.027]$ ($p{=}.057$) | — | — |
| CT | 6 | .437 | .527 | .534 | $+.089$ | $+.008$ $[-.008, +.022]$ | $+.002$ | $+.006$ $[-.008, +.019]$ | — | — |
| WilKE | 6 | .437 | .530 | .525 | $+.092$ | $-.005$ $[-.022, +.011]$ | $-.003$ | $-.002$ $[-.016, +.012]$ | — | — |
| FiDAL (`down@1`) | 6 | .437 | .361 | .367 | $-.076$ | $+.006$ $[-.017, +.029]$ | $-.004$ | $+.010$ $[-.004, +.022]$ | — | — |
| CT+WilKE (both editors) | 12 | .437 | .528 | .529 | $+.091$ | $+.001$ $[-.009, +.012]$ | $-.001$ | $+.002$ $[-.007, +.011]$ | $+.008 / -.006$ | $+.015 / -.010$ |
| CT+WilKE (ROME) | 6 | .485 | .595 | .588 | $+.110$ | $-.007$ $[-.018, +.004]$ | $-.004$ | $-.003$ $[-.011, +.006]$ | $-.008 / -.008$ | $+.001 / -.007$ |
| CT+WilKE (AlphaEdit) | 6 | .390 | .461 | .471 | $+.072$ | $+.010$ $[-.008, +.026]$ | $+.003$ | $+.007$ $[-.008, +.021]$ | $+.025 / -.004$ | $+.028 / -.013$ |
| **CT+WilKE (AE − ROME)** | 6 vs 6 | — | — | — | — | $+.017$ $[-.003, +.036]$ | $+.007$ $[-.005, +.021]$ | $+.010$ $[-.007, +.025]$ | — | — |

### 2.3 科学结论
1. **总体与单个面板均无稳健请求匹配收益**：关系内置换均值仅 $+.004$（95% CI $[-.003, +.012]$），18 个面板中 **0/18** 通过 Holm 校正（范围 $-.021$ 至 $+.033$）。
2. **ROME 的负向匹配主要来自跨关系错配**：控制关系后，ROME 的匹配效应从 $-.013$ 收缩至 $-.003$（95% CI 跨越 0），其中 73%（$-.009$）来自跨关系成分。
3. **AlphaEdit 的正向匹配受 FiDAL 主导且在分半样本间不稳定**：AlphaEdit 的全局匹配（$+.018$）有约 65% 来自 FiDAL（本身整体分数极低）；剔除 FiDAL 后，`CT+WilKE` 的 `AE − ROME` 差异在全局（$+.017$ $[-.003, +.036]$）和关系内（$+.010$ $[-.007, +.025]$）均跨越零。同时，AlphaEdit 的关系内匹配在 Init-50 为 $+.029$，但在 New-50 翻转为 $-.007$。
4. **对论文定位的影响**：Finding 2 最终标题采用 *“Request matching provides limited average gains, with different effects across editors.”*，既诚实呈现平均收益有限与编辑器差异，又完整交代 FiDAL 集中度与分半不稳定性，并自然过渡至 Finding 3（跨编辑器层迁移）。

---

## 三、Table 3 机制验证实验（实验 A、B、C）

### 3.1 实验 A：全部 Control 的真实选层与分指标表现（同步写入 Appendix Table 12）

| Dataset / Editor | Control | 选层 (DS/LL/QW) | Eff | Gen | Loc | KR | $H$ | 说明 |
|---|---|---|---:|---:|---:|---:|---:|---|
| **CF-Conf / ROME** | Full OpRank-Static | 2 / 1 / 6 | 1.000 | .621 | .951 | .991 | **.714** | 基准完整方法 |
| | Fixed | 5 / 5 / 5 | .998 | .633 | .825 | .991 | .665 | 预设层 |
| | Swap vectors (=SharedAE) | 7 / 24 / 7 | .995 | .585 | .811 | .991 | .597* | 主要损失 Loc (`-.140`) |
| | Rescaled swap | 2 / 1 / 6 | 1.000 | .621 | .951 | .991 | **.714** | **3/3 完全恢复原选层** (`+.117` vs Swap, $p{=}.0001$) |
| | Rescaled key ($c_0{\approx}1$) | 2 / 1 / 5 | 1.000 | .617 | .945 | .991 | .710 | 仅 Qwen3 `L6→L5` ($p_{\text{H}}{=}1.00$ vs Full) |
| | Remove Transfer | 2 / 1 / 6 | 1.000 | .621 | .951 | .991 | **.714** | **3/3 选层完全不变** |
| | Remove Spillover | 2 / 0 / 1 | .943 | .556 | .934 | .990 | .637* | Qwen3 `L6→L1` (`.658→.453`)，主要降 Eff/Gen |
| **CF-Conf / AlphaEdit** | Full OpRank-Static | 7 / 24 / 7 | .997 | .551 | .924 | .992 | .639 | 基准完整方法 |
| | Fixed | 6 / 6 / 6 | .973 | .522 | .957 | .992 | .615 | 预设层 |
| | Swap vectors (=SharedROME) | 2 / 1 / 6 | .672 | .341 | .985 | .992 | .411* | 早层使 Llama `L1` (`.071`) Eff/Gen 崩塌 |
| | Rescaled swap | 7 / 24 / 6 | .997 | .547 | .929 | .992 | .641 | **2/3 恢复原选层** (`+.230` vs Swap, $p{=}.0001$) |
| | **Key w/ ROME scale ($c_0{\approx}1$)** | 2 / 1 / 5 | .668 | .345 | .983 | .992 | .409† | **实验 C 新增**：同 prompt-key 方向无 AE 尺度 |
| | Rescaled key (AE $c_0$) | 8 / 6 / 5 | .972 | .527 | .939 | .992 | .611 | **比 ROME 尺度高 `+.203` ($p{=}.0001$)**；Full 高 `+.028` ($p_{\text{H}}{=}.086$) |
| | Remove Transfer | 1 / 0 / 5 | .549 | .270 | .984 | .992 | .328* | 推向极早层 `L0–L1`，同时崩塌 Eff 和 Gen |
| | Remove Spillover | 7 / 18 / 6 | .998 | .562 | .918 | .992 | **.643** | Llama `L24→L18`，Loc 仅微降 |
| **ZsRE-Conf / ROME** | Full OpRank-Static | 2 / 23 / 7 | .947 | .702 | .365 | .991 | .320 | 基准完整方法 |
| | Fixed | 5 / 5 / 5 | .947 | .715 | .259 | .991 | .240 | 预设层 |
| | Swap vectors (=SharedAE) | 22 / 23 / 7 | .955 | .733 | .451 | .994 | **.398*** | **实验 B**：100% 来自 DeepSeek `L2→L22` |
| | Rescaled swap | 2 / 1 / 7 | .953 | .657 | .272 | .991 | .235* | DeepSeek 回 `L2`，且 **Llama `L23→L1`** |
| | Rescaled key ($c_0{\approx}1$) | 2 / 1 / 6 | .953 | .643 | .268 | .991 | .227* | Llama `L23→L1` 且 Qwen3 `L7→L6` (`-.093`, $p_{\text{H}}{=}.0005$) |
| | Remove Transfer | 1 / 1 / 0 | .825 | .547 | .294 | .990 | .208* | 推向 `L0–L1`，同时损伤 Eff/Gen/Loc |
| | Remove Spillover | 2 / 22 / 7 | .950 | .712 | .355 | .991 | .326 | Llama `L23→L22` |
| **ZsRE-Conf / AlphaEdit** | Full OpRank-Static | 22 / 23 / 7 | .842 | .492 | .575 | .994 | .317 | 基准完整方法 |
| | Fixed | 6 / 6 / 6 | .798 | .410 | .429 | .992 | .207 | 预设层 |
| | Swap vectors (=SharedROME) | 2 / 23 / 7 | .685 | .425 | .530 | .992 | .256* | 仅 DeepSeek `L22→L2` (`.217→.035`) |
| | Rescaled swap | 22 / 23 / 7 | .842 | .492 | .575 | .994 | .317 | **3/3 完全恢复原选层** (`+.061` vs Swap, $p{=}.0001$) |
| | **Key w/ ROME scale ($c_0{\approx}1$)** | 2 / 1 / 6 | .385 | .197 | .548 | .992 | .088† | **实验 C 新增**：同 prompt-key 方向无 AE 尺度 |
| | Rescaled key (AE $c_0$) | 22 / 22 / 7 | .848 | .500 | .568 | .994 | **.323** | **比 ROME 尺度高 `+.236` ($p{=}.0001$)** |
| | Remove Transfer | 1 / 1 / 0 | .072 | .033 | .659 | .992 | .014* | 极早层完全摧毁 Eff 与 Gen |
| | Remove Spillover | 22 / 31 / 7 | .532 | .258 | .598 | .995 | .145* | Llama `L23→L31` (`.519→.004`)，**崩塌 Eff/Gen 而非 Loc** |

### 3.2 实验 B & C 的核心科学发现
1. **ZsRE-Conf / ROME 反向提升完全归因（实验 B）**：
   - `Swap vectors` 相对 Full 的提升（`.320 → .398`）**100% 来自 DeepSeek `L2 → L22`**（DeepSeek 单模型 $H$ 从 `.197` 升至 `.430`，其中 `Loc` 从 `.242` 翻倍至 `.500`，`Gen` 从 `.655` 升至 `.750`，`Eff` `.965→.990`，`KR` `.978→.986`）；Llama-3.1（`L23`, `.487`）与 Qwen3（`L7`, `.277`）选层完全不变。
   - 恢复 ROME 响应尺度后（`Rescaled swap = .235`），一方面 DeepSeek 回到 `L2`（`.197`），另一方面 **Llama-3.1 从 `L23`（`.487`）掉到 `L1`（`.232`）**；因此相对 Full（`.320`），`Rescaled swap` 的全部损失来自 Llama-3.1（`L23→L1`），而 `Rescaled key`（`.227`）还额外将 Qwen3 从 `L7` 移至 `L6`（`.277→.252`）。
   - 该结果清晰证明：**向量方向同样发挥作用**——在 Llama-3.1 / ZsRE / ROME 上，Full、`Rescaled swap` 与 `Rescaled key` 共享 ROME 的近单位响应尺度，但仅 Full（协方差逆方向）能选出 `L23`。
2. **固定方向隔离响应尺度（实验 C，零新增 GPU 实验）**：
   - 全部 6 个 AlphaEdit 端点在 ROME 的 `Rescaled key` 层（`2/1/5` 与 `2/1/6`）已有完整缓存。
   - 保持 bare prompt key 方向完全不变，仅将逐层响应尺度从 ROME 的近单位尺度（$c_0{\approx}1$，不使用任何 AlphaEdit 因子）替换为 AlphaEdit 自身的响应尺度（`Rescaled key`），AlphaEdit 在 **CF-Conf 从 `.409` 跃升至 `.611`（`+.203`, $p{=}.0001$）**，在 **ZsRE-Conf 从 `.088` 跃升至 `.323`（`+.236`, $p{=}.0001$）**。
   - 同时我们在正文透明交代：`Full` 仅在 ZsRE-Conf/ROME 上经过 Holm 校正后显著优于 `Rescaled key`（$p_{\text{H}}{=}.0005$）；在 CF-Conf 上，Full 对 ROME（`+.004`, $p_{\text{H}}{=}1.00$）与 AlphaEdit（`+.028`, $p_{\text{H}}{=}.086$）的差值均未达 Holm 显著。
3. **Transfer 与 Spillover 非一对一指标映射**：
   - 分指标表（Appendix Table 12）直接证明，移除 Transfer 或移除 Spillover 均可能同时破坏 `Eff` 与 `Gen`（例如 ZsRE-Conf/AlphaEdit 移除 Spillover 将 Llama-3.1 推至最后一层 `L31`，使 `Eff` 从 `.842` 跌至 `.532`、`Gen` 从 `.492` 跌至 `.258`，而 `Loc` 反而由 `.575` 升至 `.598`），因此两者共同构成编辑前局部响应筛选准则，不能被解释为下游 `Gen` 和 `Loc` 的一对一预测器。

---

## 四、独立盲审（Codex `gpt-6.3-astra · high`）核查与采纳处理

独立盲审重建了全部 19,600 条实证编辑记录与 1,514 个文表数值，给出“borderline leaning weak accept（修正 3 处事实/统计表述后可明显提升）”，并识别出 **3 项 CRITICAL、7 项 MODERATE、3 项 MINOR** 问题。我们逐项在原始缓存中独立复核后，全部采纳并完成定向修正：

| 级别 | 盲审发现（已独立复核） | 修改处置 |
|---|---|---|
| **CRITICAL 1** | 正文与附录 C 中的 `4,239 / 17,217` 混用了 `KL<=0.02` 过滤分子（4,239 对应 17,207）与未过滤分母（17,217）；未过滤真实计数为 **`4,241 / 17,217`**（遗漏 DeepSeek/ROME L0 两条案例；百分比 32.9% 与 14.8% 舍入后不变）。 | 已同步修正 `empirical.tex` 与 `appendix.tex` 为 `4,241 of 17,217`。 |
| **CRITICAL 2** | 附录 C 将 Finding 1 的 Holm 校正家族错写为“4-method Holm family”，实际代码对每对模型–编辑器检验了 **6 个比较对象**（含 `Random` 与 `Dynamic Oracle`）。 | 已在 `appendix.tex` 修正为“Holm correction over six comparisons against Fixed per model--editor pair, including Random and the Dynamic Oracle”。 |
| **CRITICAL 3** | 附录 B 统计协议笼统将所有 sign-flip 检验描述为 `10,000`，实际实证检验为 `9,999 random signs + observed`，评测检验为 `10,000 random signs + plus-one correction`。 | 已在 `appendix.tex` 精确区分两种检验实现。 |
| **MODERATE 1–3** | ZsRE/ROME 的 `Rescaled swap` 与 `Rescaled key` 归因不够拆分；`Unit-scaled key` 命名需明确是复用 ROME 的 `Rescaled key` 选层且 `0.0016` 为 DeepSeek 24,810 项中位数；正文需显式交代 `Full` 仅在 ZsRE/ROME 上 Holm 显著优于 `Rescaled key`。 | 已在 Table 3、§6.3、App. A 与 Table 12 中重命名为 `Key w/ ROME scale (c_0≈1)`，拆分归因并补全 4 组 `Full vs. Rescaled key` 的精确差异与 $p_{\text{H}}$。 |
| **MODERATE 4–7** | Finding 2 需将全局对比（`+.031`）与关系内对比（`+.016, p=.057`）彻底拆句，并在附录解释 Bootstrap CI 与 sign-flip 估计差异；Related Work 需更明确区分 `Yan et al. (2025)`；补充 ZsRE Llama 10 组参考集翻转原因（主集 L23 仅 5/20 票，10 组附加集 L1 赢 9 次、L2 赢 1 次）；App. A 负缩放排查限定在 `Rescaled swap`。 | 已全部修改到位（`empirical.tex`, `related.tex`, `appendix.tex`）。 |
| **MINOR 1–3** | Cross-half `.573 vs .580` 明确为点估计；Table 4 说明 LORO 对 10 个关系等权平均；Method Eq. (10) 说明等权排名聚合免调权衡系数；删除 §6.3 空泛过渡句与 `response guards` 宣传式措辞。 | 已全部精修到位。 |

---

## 五、第十二节数值与舍入一致性核验

- **DeepSeek CF-Conf 提升**：未舍入差值 `((0.740589 + 0.689570)/2) - ((0.684411 + 0.667243)/2) = +0.039253` → 统一保留三位小数为 **`+0.039`**（此前 `+0.040` 系先对单个编辑器差值舍入后再平均所致）。
- **Fixed ZsRE-Conf Gen**：未舍入均值为精确 **`0.562500`** → 按半入（half-up）与同表 `.8725→.873`、`.2625→.263` 一致，统一为 **`.563`**。
- **排除 Llama-3.1（CF-Conf）**：未舍入差值 `+0.020928`（95% CI `[+.002, +.039]`，`p_raw = .0233`，**`p_H = .0466 → .047`**，7-comparator Holm family），已核验并写入 §6.2。
- 独立盲审脚本逐行核验了 1,514 处数值与全部 27 处交叉引用，修正上述 3 项 CRITICAL 问题后，全篇数值、星号与统计口径完全自洽。
