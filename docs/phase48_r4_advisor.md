# Phase 48 Round 4 资深博士生导师综合审核与 Round 5 冲击 ≥ 4.0 施工蓝图 (`phase48-r4-advisor`)
- **模型配置**: `gpt-6.3-astra` · `high` (`read_only`)
- **审核对象**: `paper_ACL/snapshots/phase48_round4_main.pdf`（SHA-256 前缀 `d24c497a1263`）、Round 4 三位独立盲审报告及全部底层缓存

---

## 总结裁决

Round 5 **只采纳两项零 GPU 缓存分析**（① LOMO-Depth 无因子跨模型单调层深尺度迁移；② 匹配候选域消融 + 深度残差探针/跨编辑器诊断 + 双向交叉重采样），拒绝第三项独立指标排序立项。论文应将**频率保持置换诊断、跨编辑器定向迁移风险、无标签代理稳定失效**确立为三项核心科学贡献，主动把“简化方向与可迁移尺度追平完整方法”发展为第一性科学发现，并大幅降低正文第 6–8 页的审计报告式密度，同时保持正文**精确等于 8.00 页整**。

---

## 一、核心瓶颈诊断（为什么 Soundness 全员 4.0 仍停在 3.83）

1. **Reviewer A（3.5，S=4.0 / E=3.5 / P=4.0）**：越认真验证简化方案，越说明完整协方差/零空间方向的独立增量有限。继续强调完整 OpRank 的算法创新反而引发反问；必须主动将该反直觉结果转化为科学发现，并用无目标模型因子的 LOMO-Depth 对照直接回答“需要多少编辑器信息”。
2. **Reviewer C（4.0，S=4.0 / E=4.0 / P=3.5）**：第 6–8 页（尤其 400–421、439–468、477–495、509–547 行）数字堆叠过多，审计报告痕迹重；Table 2 偏小且缺 Static-CT/ROS，Table 3 名称抽象且双向显著性星号易误读。
3. **Reviewer B（4.0，S=4.0 / E=4.0 / P=4.0）**：需保护其 4.0，把最强深度控制证据与反例同时放到正文，明确区分条件性统计推断与交叉重采样不确定性，并修正微小数值措辞。

---

## 二、Round 4 数值与措辞审计要点

1. Table 5、6b、7c、16a、16b 新增结果全部与缓存复算完全一致。
2. 附录 A `at most .0023` 实为 `.002304553` → 改为 `less than .0024`（区分并列检查的 $10^{-12}$ 容差与正式冻结严格最大值）。
3. Table 5 下三行表头避免将 Global CI 与 Within CI 混淆，统一改为 `95% CI (matching)` 并在行内标明 Global/Within，且注明 WilKE 层偏好包含前半层搜索域限制。
4. Table 7c 删除 `confirms double dissociation`，改为准确表述 `Spearman correlation of depth-residualized layer means`。
5. Table 16a 将 `matches or slightly exceeds Full on both splits` 改为准确方向（CF 十组简化版略高，ZsRE 十组略低且跨零），并在附录明确区分 Table 3 实测 $c_0{\approx}1$ 与 Table 16a 解析单位尺度（`.227` vs `.228`）。
6. 历史缓存 5,170 缺失供体（权重 `25,493/2,400,000`）对应频率项占比 `63.88%–104.43%` → 写 `approximately 64% or more under the historical-cache bounds`，并说明缺失源于历史按需缓存未覆盖全部额外供体组合。

---

## 三、Round 5 两项零 GPU 正式分析与预演结果

### 分析 1：LOMO-Depth（无目标模型因子跨模型单调层深尺度迁移）
- **协议**：对每个留出模型、数据集与参考集，取另外两个模型的 AlphaEdit 正且有限逐层 $c_0$ 均值，各除以自身层均值后按 $t=\ell/(L-1)$ 线性插值至目标网格、等权平均并做非降 PAVA 单调拟合；用该曲线乘目标模型 `unit_key_ts` 两列，再调用冻结排序与投票（目标模型零 $c_0$/协方差/投影因子参与选层）；对比 `Full`、`MeanSc`、`Constant`（解析单位尺度）、`LOMO`。
- **预演结果（主集与 Scan-100 零缺口）**：
  - CF-Conf 主集 AE：Full `.639` / MeanSc `.620` / Constant `.409` / **LOMO `.637`**（L5/L24/L7，`LOMO − Full = -.0017 [-.0112, +.0077]`）
  - ZsRE-Conf 主集 AE：Full `.317` / MeanSc `.287` / Constant `.081` / **LOMO `.328`**（L22/L22/L8，`LOMO − Full = +.0110 [-.0126, +.0340]`）
  - CF-Scan 十组 AE：Full `.568` / MeanSc `.572` / Constant `.356` / **LOMO `.561`**
  - 十组留出集（缺 579 个去重端点，零 GPU 给 `[0,1]` 保守界）：AE CF `[.586, .666]`、ZsRE `[.263, .324]`，均严格高于 Constant，正文只放零缺口主集与 Scan-100，附录披露保守界。

### 分析 2：匹配候选消融 + 深度残差探针/跨编辑器诊断 + 双向交叉重采样
1. **统一候选域消融**（$\mathcal{C}_{-\text{last}} = \{0,\dots,L-2\}$，AE 另加 $\mathcal{C}_2 = \{4,\dots,L-2\}$，共享有效交集重新排名投票）：
   - 关键反例：ZsRE 主集 AE `Remove Spillover` 排末层后由 `.145` 恢复至 **`.281`**（Full `.317`，损失由 `.172` 缩至 `.036`；十组排末层损失仅 `.0118 [-.0101, +.0340]`）；CF AE 在 $\mathcal{C}_2$ 上移除 Transfer 仍损 `.0461 [.0237, .0688]`，移除 Spillover 仅损 `.0015 [-.0066, +.0097]`；彻底删除“两准则普遍必要”的主张。
2. **深度去趋势 + 探针特异性对比 + `Eff=1` 条件验证（$\mathcal{C}_2$，10,000 次共享请求 bootstrap）**：
   - `S ↔ H`：原始 `.788` / 线性 `.161` / **二次 `.182 [.051, .264]`**
   - 跨编辑器相对优势：原始 `.528` / 线性 `.553` / **二次 `.286 [.142, .412]`**（DS `.135`、LL `.182`、QW `.541`，前两者跨零）
   - `T` 目标相关差（`Gen − Loc`）：原始 `.675` / 线性 `1.231` / **二次 `.244 [.050, .442]`**
   - `-B` 目标相关差（`Loc − Gen`）：原始 `.358` / 线性 `.824` / **二次 `.013 [-.227, .190]`**（如实披露二次控制下 Spillover 指标特异性减弱！）
   - `Eff=1` 条件下 `T ↔ Gen`：原始 `.625` / 线性 `.675` / **二次 `.254 [.110, .347]`**
3. **十组参考集 × 200 请求双向交叉重采样（10,000 次，探索性区间）**：
   - CF `Static − Fixed = +.0282 [+.0137, +.0437]`、`Static − Dynamic = +.0377 [+.0223, +.0537]`、`Simplified − Full = +.0067 [-.0031, +.0166]`（跨零！）
   - ZsRE `Static − Dynamic = -.0262 [-.0469, -.0059]`

---

## 四、正文减负、Table 2/3 重构与精确 8.00 页施工

- **标题副标题**：`Where to Edit Depends on How You Edit: Diagnosing Layer Reuse in Rank-One Knowledge Editing`（也可微调保持简洁）。
- **Abstract & Intro**：精简为清晰故事线（100 requests / 19,600 edits；两项实证发现 → OpRank → CounterFact 规避零分提升 → ZsRE 稳定坏层失效 → 核心启示），彻底删除堆砌和“beyond full vector directions”。
- **Table 2**：删除开发集三列（留在 Table 11），放大字号，新增 **Static-CT**（主集 `.630 / .171`）与 **ROS**（`.666 / .225`）两行！
- **Table 3**：重构为单栏两 Panel 紧凑机制表（`Direction | Scale | CF | ZsRE`）：Panel A 为六格 Full vs Simplified（主集 + 十组）；Panel B 为 AE `Constant / LOMO / MeanSc / Full`（零缺口主集与 Scan-100）。原 5 项 Holm 控制完整保留在附录 Table 13–14 并同步更新全部交叉引用。
- **§6.2 & §6.3**：先给核心科学结论再给 2–3 个支撑数字；§6.3 重组为三问（*Why does a shared layer help?* / *How much editor information is needed?* / *What survives depth adjustment?*），删除 `Crucially / decisive / essential / confirms double dissociation / gains arise from`。
- **精确 8.00 页验收**：`0 warnings / 0 overfull`，正文第 8 页右栏末行自然填满至底部，第 9 页首行起 `Limitations`，严禁负间距/缩字体/改 `acl.sty`。
