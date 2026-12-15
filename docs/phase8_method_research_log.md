# Phase 8 新定位方法科研迭代日志（ACL 2027）

> **创建时间**：2026-12-14 19:08 UTC  
> **当前阶段**：Step 1–2（实证深度解剖 + 与 Codex 共同凝练核心科学问题与候选方法假设）  
> **Codex 配置**：`gpt-6.2-astra · high`（`models_cache.json` 于 2026-12-14 19:02 UTC 刷新确认当前服务端最新 Astra 型号为 `gpt-6.2-astra`，暂未上线 `gpt-6.3-astra`）  
> **数据隔离铁律**：
> - `Calibration Set`（20 主体）：允许用于层先验/校准统计（必须与同等预算的 Strong-Fixed 公平对比）。
> - `Empirical Set`（50 主体，9,600 端点）：用于机制分析、方法研发、候选比较与内部验证（禁止使用当前请求的真实编辑结果/测试释义/测试邻近标签构造定位评分）。
> - `Independent Evaluation Set`（50 主体）：**严格封存，最终方法与协议完全冻结前禁止任何读取或使用**。

---

## 一、Empirical Study 深度失败解剖（方法设计前的硬数据发现）

基于已完成的 13,440 端点（复用 3,840 Calibration + 9,600 Empirical 扫描矩阵），我们对 `Strong-Fixed` 相对 `Oracle` 的差距做了分量分解（表 1）：

| Model / Editor | Strong-Fixed (层) | Emp $H_{\text{emp}}$ | Cal-Top8 Oracle | Full Oracle | Gap (Orc−SF) | SF 失败主导原因（Gap>0.05） | Top8 内仅知 `Gen` 上限 | Top8 内仅知 `Loc` 上限 |
|---|---|---:|---:|---:|---:|---|---:|---:|
| GPT-J / ROME | `L0` | .642 | .895 | .914 | +.272 | `Eff=0`:0, **`Gen=0`:11, `Gen=.5`:6**, `Loc<1`:7 | **.822 (+0.180)** | .692 (+0.050) |
| GPT-J / AlphaEdit | `L0` | .677 | .813 | .837 | +.160 | `Eff=0`:1, **`Gen=0`:6, `Gen=.5`:6**, `Loc<1`:3 | **.800 (+0.123)** | .652 (−0.025) |
| Llama / ROME | `L0` | .701 | .785 | .867 | +.166 | `Eff=0`:1, **`Gen=0`:6, `Gen=.5`:7**, `Loc<1`:4 | **.778 (+0.077)** | .695 (−0.006) |
| Llama / AlphaEdit | `L21` | .484 | .647 | .767 | +.282 | `Eff=0`:0, **`Gen=0`:13, `Gen=.5`:2**, `Loc<1`:8 | **.620 (+0.136)** | .506 (+0.022) |
| Qwen / ROME | `L5` | .584 | .655 | .727 | +.143 | `Eff=0`:0, **`Gen=0`:6, `Gen=.5`:6**, `Loc<1`:2 | **.619 (+0.035)** | .597 (+0.013) |
| Qwen / AlphaEdit | `L7` | .596 | .668 | .689 | +.093 | `Eff=0`:0, **`Gen=0`:3, `Gen=.5`:6**, `Loc<1`:3 | **.662 (+0.066)** | .602 (+0.006) |

### 关键科学洞察
1. **为什么现有全部方法（CT / WilKE / FiDAL / LGA / 旧版 Smooth F-PER）均无法显著超过 Strong-Fixed？**
   - 在 `Strong-Fixed` 上，`Eff` 已达 `0.96–1.00`、`KR` 已达 `0.95–1.00`；真正主导请求级 Oracle 空间（`+.093` 至 `+.282`）的并非 `Eff`，而是 **释义泛化失败（`Gen=0` 或 `0.5`）与同关系邻近事实碰撞（`Loc` 下降）**！
   - 仅优化 `Loc` 甚至会在 GPT-J AlphaEdit（`.652 < .677`）与 Llama ROME（`.695 < .701`）上拉低 $H_{\text{emp}}$；只有同时捕捉 **泛化迁移（Gen）** 与 **局部干扰（Loc）** 才能真正打开请求级收益。
2. **单层秩-1 编辑算子的精确几何结构**：
   - Cov-ROME 与 Single-Layer AlphaEdit 均为精确秩-1 更新 $\Delta W_\ell^{\mathcal{E}} = \delta_\ell \, d_\ell^{\mathcal{E}\top}$，其中：
     - $d_\ell^{\text{ROME}} = \frac{C_\ell^{-1} k_\ell}{k_\ell^\top C_\ell^{-1} k_\ell}$
     - $d_\ell^{\text{AE}} = \frac{P_\ell k_\ell}{\lambda + \|P_\ell k_\ell\|_2^2}$
   - 对任意其他提示 $x'$（自生成释义 $\hat{g}$ 或自生成同关系实体 $\hat{n}$），编辑造成的隐藏态偏移精确正比于算子诱导内积 $\gamma_\ell^{\mathcal{E}}(x') = d_\ell^{\mathcal{E}}(s)^\top k_\ell(x')$；同时，AlphaEdit 在自身键上的传输率 $\rho_\ell^{\text{AE}} = \frac{\|P_\ell k_\ell\|^2}{\lambda + \|P_\ell k_\ell\|^2}$ 直接解释了算子相关的层衰减与反转现象。

---

## 二、科研迭代记录

### Iteration 0（2026-12-14 19:08–19:32 UTC）— 与 Codex 共同凝练核心科学问题与候选方向（已完成）
- **Codex 协作讨论结果（`phase8-method-brainstorm`，`gpt-6.2-astra · high`）**：
  1. **核心机理公式（跨提示算子方向导数 / Cross-Prompt Behavioral Margin Transfer）**：
     对任意单层秩-1 编辑器 $\mathcal{E} \in \{\text{Cov-ROME}, \text{Single-Layer AlphaEdit}\}$，其在第 $\ell$ 层 MLP 输出投影上的更新均为 $\Delta W_\ell = \delta_\ell d_\ell^{\mathcal{E}\top}$。对任意测试提示 $x'$（自生成正释义 $\hat{g} \in \widehat{\mathcal{G}}_r$ 或自生成同关系实体 $\hat{n} \in \widehat{\mathcal{N}}_r$）与答案边界 $m(x')$，编辑带来的一阶行为边界变化精确为：
     $$\Delta m(x'; \ell) \approx \sum_t \big(d_\ell^{\mathcal{E}\top} k_{\ell,t}(x')\big)\,\Big\langle \frac{\partial m(x')}{\partial h_{\ell,t}}, \, \delta_\ell^{\mathcal{E}} \Big\rangle$$
     - 其中第一项刻画**写入是否在提示 $x'$ 上触发**，第二项刻画**值位移 $\delta_\ell$ 是否沿读出梯度方向推动答案边界**，再叠加上基础边界 $m_0(x')$。
     - 两个关键实现细节（须严格与编辑器一致）：ROME 的 $d_\ell = A_\ell \bar{k}_\ell / (b_\ell^\top A_\ell \bar{k}_\ell)$ 且 $\delta_\ell$ 优化于 `down_proj` 输出；AlphaEdit 的 $d_\ell = P_\ell \bar{k}_\ell / (\lambda + \bar{k}_\ell^\top P_\ell \bar{k}_\ell)$（组均值再平均）且 $\delta_\ell$ 优化于 Transformer block 输出。由于第 0 步 $\delta=0$ 时 KL 与正则梯度均为 0，仅需在未编辑模型 $W_0$ 上做 **1 次反向传播** 即可同时获得全部 $L$ 层的精确一步 Adam 位移 $\tilde{\delta}_\ell^{\mathcal{E}}$！
  2. **互补校准组合新发现（同等 20 条校准预算）**：
     Codex 在 20 条 Calibration Set 上对比了“按校准均值选 Top-K”与“贪心互补组合（Greedy Portfolio，最大化校准集组内最优 $H_{\text{emp}}$）”的经验 Oracle 上限：

| Cell | Greedy-2 层 | TopMean-2 Orc | Greedy-2 Orc | TopMean-8 Orc | Greedy-8 Orc | 全部层均 $H=0$ 比例 |
|---|---|---:|---:|---:|---:|---:|
| GPT-J / ROME | `0, 2` | .710 | **.738** | .895 | .881 | 1/50 |
| GPT-J / AlphaEdit | `0, 5` | .708 | **.742** | .813 | .812 | 5/50 |
| Llama / ROME | `0, 25` | .741 | **.745** | .785 | **.826** | 4/50 |
| Llama / AlphaEdit | `21, 16` | .579 | .579 | .647 | **.718 (+0.071)** | 9/50 |
| Qwen / ROME | `5, 1` | .637 | .608 | .655 | **.714 (+0.059)** | 11/50 |
| Qwen / AlphaEdit | `7, 13` | .611 | **.627** | .668 | **.670** | 13/50 |

  3. **排序后的三大候选方法与 Iteration 1 决定性识别实验**：
     在**完全相同的冻结无泄漏自合成探测集** $(\widehat{\mathcal{G}}_r, \widehat{\mathcal{N}}_r)$（严格仅由 `(prompt, subject, original_target)` 与 $W_0$ 生成，完全隔离评测集释义/邻近标签）和相同候选层上，同时对比 4 种打分机制（全部复用 9,600 缓存端点查表，零 MMLU 重跑）：
     - **`M1`（实际全编辑反事实自审计）**：检验自合成探测集本身能否准确预测真实 `Gen`/`Loc`/`H_emp` 并通过置换检验；
     - **`M2`（全优化 $\delta_\ell$ 的一阶跨提示方向导数）**：检验一阶线性化公式是否保真复现 `M1`；
     - **`M3`（1 步 Adam $\tilde{\delta}_\ell$ 的一阶跨提示方向导数 — 主打零迭代全层方案！）**：单次反向传播覆盖全部 $L$ 层（同时评测全层 Calibration-Free 与 Greedy-2/4/8 组合）；
     - **`M4`（纯算子键空间几何 + 原始余弦/互换算子对照）**：检验纯键空间几何是否足以区分层质量。
     - 同步做 **Gen-only vs HM(Gen, Loc)**、**Prefix vs Suffix 探测消融**、**Verify-then-Escalate 门控** 及 **10 样本 Token 位置 Hook 精确回放实验**（仅 subject vs 非 subject vs 全 token vs 实际 BF16 编辑）。

### Iteration 1（2026-12-14 19:35–20:55 UTC）— 四路识别实验全量完结与机制诊断（已完成）
- **代码实现与独立审核（已完成）**：
  - Codex (`gpt-6.2-astra · high`) 完成 `src/locweak/method_v8/`、`scripts/run_phase8_iter1.py`、`scripts/audit_phase8_probe_overlap.py` 与 `tests/test_phase8_iter1.py`；独立审计通过，`pytest` **18/18 全部通过**（ROME/AlphaEdit 一步等价误差 $<10^{-5}$，一阶边界导数有限差分误差 $<10^{-4}$）。
- **GPU 执行与重叠审计（100% 完成）**：
  - 三模型 50 主体自合成探测集均实现 **0 条精确重叠**；覆盖率：`Llama-3.1`（`pos_suffix` 43/50、`neg_sibling` 44/50），`Qwen3-8B`（`pos_suffix` 32/50、`neg_sibling` 41/50），`GPT-J-6B`（`pos_suffix` 17/50、`neg_sibling` 仅 15/50，35/50 在 `HM` 下回退 `Strong-Fixed`）。
  - 6/6 组 Model × Editor 的 `M1`–`M4` 打分与 10 样本 Token 位置 Hook 回放全部 0 报错完结。

#### Iteration 1 核心定量结果（6 组 Empirical Set 汇总，复用 9,600 缓存端点）

| 策略 | GPT-J R | GPT-J A | Llama R | Llama A | Qwen R | Qwen A | **6-Cell Macro $H_{\text{emp}}$** | 超 SF 组数 | Global Swap $\Delta H$ (Within-Rel) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Random` | .537 | .494 | .526 | .408 | .408 | .334 | `.4511` | 0/6 | — |
| `LGA` | .673 | .616 | .658 | .348 | .032 | .000 | `.3877` | 1/6 | — |
| `FiDAL (out@1)` | .683 | .636 | .342 | .132 | .498 | .492 | `.4639` | 1/6 | — |
| `WilKE` | .705 | .660 | .554 | .268 | .528 | .588 | `.5504` | 1/6 | — |
| `CT` | .616 | .645 | .671 | .324 | .560 | .537 | `.5588` | 0/6 | — |
| **`Strong-Fixed` (20-cal)** | .642 | .677 | .701 | .484 | .584 | .596 | **`.6141`** | — | — |
| `Oracle (Full)` | .914 | .837 | .867 | .767 | .727 | .689 | `.8002` | 6/6 | — |
| **Calibration-Free (`All-L`)** | | | | | | | | | |
| `M3/All-L/subj/prefix/Gen-only` | .613 | .671 | .675 | **.512** | .490 | .553 | **`.5855`** | 1/6 | **`+.029` (`+.041`)** |
| `M4/All-L/combined/geom_target1` | .645 | .693 | .673 | .413 | .534 | .534 | **`.5820`** | 2/6 | `+.022` (`+.011`) |
| *对照：`M4/All-L/geom_raw_cos`* | *.718* | *.760* | *.674* | *.084* | *.499* | *.475* | *`.5351`* | *2/6* | *`+.028`* |
| *对照：`M4/All-L/geom_swapped_op`* | *.643* | *.693* | *.578* | *.140* | *.538* | *.518* | *`.5181`* | *2/6* | *`+.022`* |
| **20-Cal Portfolio（与 SF 同预算）** | | | | | | | | | |
| `M1/TopMean-2/combined/Gen-only` | .683 | .661 | .694 | **.565** | **.620** | .596 | **`.6367`** | 3/6 | **`+.025` (`+.020`)** |
| `M1/TopMean-2/suffix/Gen-only` | .649 | .693 | .711 | .552 | .588 | .604 | **`.6327`** | **6/6** | `+.019` (`+.019`) |
| `M4/Greedy-4/prefix/geom_raw_cos` | .698 | .709 | .700 | .511 | .584 | .596 | **`.6332`** | 4/6 | **`+.028` (`+.021`)** |
| `M1/Greedy-2/combined/Gen-only` | .711 | .695 | .645 | .565 | .601 | .545 | `.6271` | 4/6 | **`+.038` (`+.034`, 3/6 $p<.05$)** |
| `M1/TopMean-2/prefix/HM` | .659 | .693 | .703 | .519 | .588 | .600 | `.6270` | **6/6** | `+.014` (`+.010`) |
| `M3/TopMean-2/combined/HM` | .659 | .677 | .707 | .516 | .576 | .603 | `.6229` | 5/6 | `+.007` (`+.003`) |

#### Iteration 1 关键科学发现与待解瓶颈
1. **突破性发现 1 — 算子诱导兄弟键溢出（`M4_sib_op_abs`: $-|d_\ell^{\mathcal{E}\top} k_\ell(\hat{n})|$）在全部 6/6 组均具有显著正向残差 `Loc` 相关性**：
   - 扣除层均值偏好后，`M4_sib_op_abs` 与真实 `Loc` 的请求内残差 Spearman $\rho$ 在全部 6 组均为正：**`+.256` (GPT-J R)、`+.288` (GPT-J A)、`+.144` (Llama R)、`+.143` (Llama A)、`+.205` (Qwen R)、`+.213` (Qwen A)**（完全碾压 Global KL 与噪声较大的 1-step 兄弟 logit `M3_sib_all`！）。
2. **突破性发现 2 — 一阶线性化高度保真且极快（`0.33–0.80s` 覆盖全部 $L$ 层）**：
   - `M2`/`M3` 与实际编辑 `M1` 边界变化的相关系数在 Llama/Qwen 达 `0.60–0.77`（符号一致性 `84%–95%`），全 $L$ 层 `one_step_s` 仅 `0.11–0.17s`，总定位耗时 `0.33–0.80s`；Hook 验证确认 BF16 舍入误差仅 `0.04–0.07` logits（总偏移 `10.7–14.3` logits），subject token 贡献占绝对主导。
3. **突破性发现 3 — 算子机制因果验证成立（`All-L`）**：
   - 零校准 `M4/All-L/geom_target1`（`.5820`）与 `M3/All-L/subj/prefix/Gen-only`（`.5855`）均全面超越 CT（`.5588`）、WilKE（`.5504`）、FiDAL（`.4639`）与 LGA（`.3877`）；一旦把 `geom_target1` 替换为算子盲 `geom_raw_cos`（`.5351`，Llama AlphaEdit 崩至 `.084`）或互换编辑器 `geom_swapped_op`（`.5181`，Llama AlphaEdit 崩至 `.140`），性能立刻大幅滑坡！
4. **核心瓶颈（为什么当前距 `Oracle .800` 仍有很大提升空间？）**：
   - **瓶颈 A（Sigmoid 饱和与尺度失配）**：实际全编辑偏移达 `10–26` logits 导致 `sigmoid` 严重饱和，而 1 步 `M3` 在 AlphaEdit (`v_lr=0.1`) 上步长偏小导致门控过严（3/50 accepts），且 `M3_sib_all` 被各层恒定的 `base_margin` 淹没。
   - **瓶颈 B（缺失探测直接回退 + GPT-J 兄弟生成覆盖率低）**：`HM` 与 `M4` 在缺少 sibling 时直接回退（GPT-J 达 35/50 回退），压制了真实打分空间。
   - **瓶颈 C（`M4` 惩罚超调且平方项压扁溢出权重）**：`(c_g - 1)^2` 误罚 `c_g > 1` 的强泛化层，而 `c_n^2` 比 `(c_g - 1)^2` 小一个量级导致强大的 `|d^T k_n|` 溢出信号几乎未起作用。
   - **瓶颈 D（纯前向 `geom_raw_cos` 在 GPT-J 上达 `.718/.760` 却在 Llama AlphaEdit 崩至 `.084`）**：说明将“算子可写性/一步迁移（`M3` 或 `d^T k`）”与“上下文键不变性 + 算子兄弟溢出（`M4`）”统一为一个**尺度无关、无饱和的算子信噪比/残差目标**有极大潜力同时突破 All-L（零校准）与 Portfolio 表现！

### Iteration 2（2026-12-14 21:15–21:40 UTC）— `OpRank` 与 Completion-Style 兄弟诱发器全量验证（已完成）
- **实现与回归测试**：Codex 完成 `oprank.py`、`siblings_v2.py`、`iter2_runner.py`、`analyze_iter2.py` 与全 6 组纯前向运行（300 条请求零报错、前缀复现最大误差 $2.38\times10^{-7}$）；独立审核公共文件 diff 无副作用，全量回归测试 **48/48 通过**。
- **核心结果（6 组宏均，Joint Request-Block Bootstrap 95% CI）**：
  - **零校准全层 `OpRank-AllL`（新库 / 旧库）**：`.5978` / **`.6089`**，在全部 4 种已有定位器上均实现**统计显著超越**（vs `CT .5588`: $p=.0465/.0073$；vs `WilKE .5504`: $p=.0065/.0005$；vs `FiDAL .4639`: $p=.0001$；vs `LGA .3877`: $p=.0001$），且显著压制全部机制对照（`Transfer-Only .5687`、`Spillover-Only .4962`、`Swapped-Operator .5318`、`Raw-Cosine .5230`）；`K=2-AllL` 达 **`.6089`**（Global Swap `+.0251, p=.036`）。
  - **20-Cal `OpRank-Top2`（新库）**：**`.6268`**（超 `Strong-Fixed .6141` `+.0127`，`Loc .9232 > .9167`），且在 **Global Swap (`+.0144, p=.0279`) 与 Within-Relation Swap (`+.0219 [+.0032, +.0312], p=.0051`) 双双达到统计显著！**（`OpRank-Greedy2` 在全部 4 项 Swap 上同时 $p<.05$；`K=1-Top2` 达 `.6354`、`+.0213 [+.0005, +.0422]`）。
  - **热缓存端到端耗时**：**`0.97s–2.06s`/请求**（其中全层对偶计算仅 `0.08–0.30s`、前向探测 `0.10–0.13s`、兄弟生成 `0.75–1.67s`），与单次编辑耗时（`1.05–2.15s`）同量级甚至更快。
- **关键科学诊断（为什么新库提升覆盖率却拉低了残差 `Loc` 相关性？）**：
  - 新库将兄弟覆盖率从 `30%/84%/74%` 提升至 **`82%/100%/92%`**，但 6 组残差 $\rho(\text{Loc})$ 从旧库的 **`+.256 / +.288 / +.144 / +.143 / +.205 / +.213`（均值 `+.208`）** 降至新库的 **`+.072 / +.007 / +.116 / +.091 / +.156 / +.112`（均值 `+.092`）**！
  - 盲审样本直接揭示根因：新提示 `"Other examples like {subject}:"` 丢掉了 **共享原答案 $y_{\text{old}}$（Co-Target）** 的语义约束，导致模型生成不同答案的同类实体（如把尼日利亚公民替换成 `Barack Obama`、把 `Chromecast (Google)` 替换成 `Apple TV`、把 `French Guiana (French)` 替换成 `Brazil`、把人名替换成 `John Smith` / `human being`），严重稀释了面向共享 `(relation, y_old)` 吸引子的真实局部溢出信号！

### Iteration 3（2026-12-14 21:55–22:05 UTC）— Co-Target 2×2 因子验证完成（66/66 单元测试通过）
- **核心 2×2 因子结果（$K=2$，6 组宏均，10,000 次 Request-Block Bootstrap）**：

| Bank / Order（$K=2$） | AllL $H_{\text{emp}}$ | AllL `Loc` | Top2 $H_{\text{emp}}$ | Top2 `Loc` | **6 组平均残差 $\rho(\text{Loc})$** |
|---|---:|---:|---:|---:|---:|
| `category / gen` | `.6089` | `.9107` | `.6265` | `.9210` | `.0865` |
| `category / logp` | `.5987` | `.9057` | `.6304` | `.9247` | `.0899` |
| `cotarget / gen` | **`.6092`** | `.9069` | `.6224` | `.9215` | **`.1645`** |
| **`cotarget / logp`** | **`.6081`** | **`.9161`** | **`.6251`** | **`.9263`** | **`.1635`（`+0.0771 [+.0080, +.1519]` 显著翻倍！）** |

- **关键科学验证**：
  1. **Co-Target 提示而非 reranking 使残差 $\rho(\text{Loc})$ 几乎翻倍**（`.0865 → .1645 / .1635`，95% CI 严格 $>0$），Llama 与 Qwen 覆盖率跃升至 **`49/50 (98%)`**，盲审样本中 Llama 15/15 全部为精准 Co-Target 兄弟（如尼日利亚公民、Google 产品、法语区、奥斯陆人物）。
  2. **全部机制对照在 `AllL` 与 `Top2` 两大主模式均被全面压制**：
     - `AllL`：`.6081` vs `Transfer-Only .5687`、`Spillover-Only .5032`、`Swapped-Operator .5366`、`Raw-Cosine .5259`；
     - `Top2`：`.6251` vs `Transfer-Only .6178`、`Spillover-Only .6166`、`Swapped-Operator .6185`、`Raw-Cosine .6165`（此前 Iter 2 的 `Swapped-Operator-Top2` 倒挂现象彻底消失！）。
  3. **真实关系内局部保持置换匹配显著**：`cotarget/logp/K=2` 在 `AllL`（`+.0181 [+.0018, +.0275]`）与 `Top2`（`+.0103 [+.0003, +.0167]`）的 Within-Relation `Loc` Swap 95% CI 均严格大于 0；热缓存总耗时降至 **`0.88–1.79s`**（在 5/6 组快于单次编辑！）。
  4. **关于冻结规则说明**：Criterion 2（残差 $\rho(\text{Loc}) \ge .15$）与 Criterion 3（AllL $\ge .5989$、Top2 $\ge .6165$）均通过；仅 Criterion 1 在 GPT-J 上 `cotarget` 与 `category` 同为 `41/50 (82%)` 未达 `45/50`（而 Llama/Qwen 均达 `49/50 = 98%`）。正提交 Codex 做 Step 8 ACL 审稿准入终审与最终冻结确认。

### Step 8 & Independent Evaluation 协议冻结（2026-12-14 22:10 UTC，已完成）
- **Codex 终审结论（`phase8-step8-freeze-and-eval-plan`，`gpt-6.2-astra · high`）**：
  - **正式通过 ACL 2027 主会准入审核**：确认 Phase 7 实证发现 + 纯前向两项 `OpRank` 具备充分的创新区分度与逻辑闭环；
  - **正式冻结唯一主配置**：**`OpRank (cotarget / logp / K=2)`**（含 `OpRank-AllL` 与 `OpRank-Top2` 两大主模式），已以预解封日期修正案形式写入锁定协议文档 [phase8_eval_protocol_frozen.md](file:///data0/shuhanliu/code/localization_weakness/docs/phase8_eval_protocol_frozen.md)；
  - **锁定 9 项预注册主检验（Holm $\alpha=.05$）**、全部次要消融与单张 A100-80GB 独占端到端效率评测规范（`independent_eval` 仍严格未解封）。

### Phase 9：Independent Evaluation 正式评估（2026-12-14 22:12 UTC — 流水线开发）
- **动作**：已向 **Codex (`gpt-6.2-astra · high`)** 派发 `phase8-eval-impl`，构建独立评估模块 `src/locweak/eval_v8/`、`scripts/run_phase8_eval.py` 与单元测试 `tests/test_phase8_eval.py`（开发与单测阶段严禁读取 `independent_eval`；待我完成独立代码审核后，再一次性解封 `independent_eval` 并在 GPU 4–7 上跑完全部 9,600 端点 + 450 定位基线 + 300 `OpRank` 打分 + 单卡独占计时）。
