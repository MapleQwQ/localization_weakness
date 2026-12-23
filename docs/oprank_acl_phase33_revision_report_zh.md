# OpRank 论文 Phase 33 针对性精修、请求级定位潜力提炼与版面字体优化日志（ACL 2027）

> **实时维护日志**（Phase 33）：在 Phase 32 成熟稿件基础上开展局部针对性精修，保持 `oprank_frozen.py`（`6a9e9e04...`）、`acl.sty`（`19dfeddc...`）、实验配置与核心故事不变，不开展新大规模实验。

---

## 一、核心科研发现提炼与精确缓存复算（Step 1）

通过直接重放全部 9,600 次实证编辑（`fixed_revision_report.json` + 实证扫描）与十组提示集确认结果，核验了本轮新增的核心对比数字（均由原始未舍入数据计算）：

| Model | Editor | Fixed | Best Fixed | Oracle | Best Fixed − Fixed | Oracle − Best Fixed |
|---|---|---:|---:|---:|---:|---:|
| GPT-J | ROME | .714 | .715 (L2) | .914 | +.0011 | +.1995 |
| GPT-J | AlphaEdit | .664 | .680 (L6) | .837 | +.0159 | +.1573 |
| Llama-3.1 | ROME | .588 | .701 (L0) | .867 | +.1120 | +.1661 |
| Llama-3.1 | AlphaEdit | .501 | .603 (L15) | .767 | +.1016 | +.1640 |
| Qwen3 | ROME | .584 | .601 (L7) | .727 | +.0168 | +.1264 |
| Qwen3 | AlphaEdit | .599 | .599 (L6) | .689 | +.0000 | +.0903 |
| **Average** | | **.608** | **.650** | **.800** | **+.0412 (.041)** | **+.1506 (.151)** |

**核心科学区分（严格不混用参照基准、不计算“利用率”）**：
- **请求级层选择本身仍具显著事后潜力**：六组平均上，逐请求 Oracle 达到 **0.800**，显著高于事后最优固定层 Best Fixed 的 **0.650**（未舍入差距 **+0.151**，远大于 Fixed 到 Best Fixed 的 **+0.041**）。
- **现有动态定位器几乎未利用这一请求级差异**：打乱三种动态定位器的请求–层对应关系后，仍保留相对 Random 总体收益的 **94.7%**，平均匹配收益仅 **+0.0039**，且在全部 18 个设置中均落后于事后 Best Fixed。
- **因此**：离线发现一个适配模型与编辑器的可复用层（`OpRank-Static`）是当前高性价比的实用起点，同时 Best Fixed 与 Oracle 之间的巨大差距也说明更有效的请求级定位方法仍是值得探索的未来方向。

同时核验了 ZsRE-Conf 十组提示集均值中 **Llama-3.1 / single-layer AlphaEdit** 的精确提升：`Fixed 0.192` → `OpRank-Static 0.530`（`+0.338`；原始提示集为 `0.519`）。

---

## 二、本轮针对性局部修改清单（Step 2）

1. **Abstract（`abstract.tex`）**：
   - 拆分第二句，消除同一句内两次重复 `single-layer` 并用 `competitive with` 替换易被误解为等效检验的 `perform comparably`；
   - 简化 94.7% 表述，并将 `(0--1)` 放至报告 `OpRank-Static` 收益处；
   - 重写最后一句，消除 `depending on output-prefix retention where...` 的模糊从句，清晰表达动态选层增益有限及 ZsRE 上均未可靠超过 Random。
2. **Introduction（`intro.tex`）**：
   - 保留已成熟的第 1–4 段与 Fixed → OpRank-Static 动机过渡；
   - 精修方法直觉段（先说明希望更新强影响目标主体、弱影响无关主体，再说明输入相关局部响应可在目标优化前估计）；
   - 将结尾段精简为不含重复数字和未定义指标的两句科研贡献总结。
3. **Problem Formulation（`formulation.tex`）**：
   - 保持结构不变，仅将 `before editing` 精确为 `before applying the final edit`（兼容 `WilKE` 试更新机制）。
4. **Empirical Study（`empirical.tex`）与 Table 1**：
   - **Table 1 升级为双栏全宽表 `table*`**：展开全部方法与模型全称，双层分组头改为 `Selection Methods | Hindsight References`，并新增精确未舍入计算的 **`Average`** 行（`.451 / .608 / .559 / .550 / .464 / .388 | .650 / .800`）；
   - **Finding 1 结尾**：清晰区分 `Best Fixed − Fixed` 与 `Oracle − Best Fixed` 两种不同提升空间，消除指代不明的 `this opportunity`；
   - **Finding 2 结尾**：新增 `Oracle 0.800 vs. Best Fixed 0.650`（未舍入差距 `0.151` vs. `0.041`）的科学提炼；
   - **过渡段 `What should a layer selector measure?`**：删除不恰当的 `conversely`，精准表述 `edits that succeed on the original prompt and cause little global drift`（`Eff=1` 且低 KL）。
5. **Method（`method.tex`）**：
   - 保留全部公式与结构，强化 **ROME $\mathbf{d}_\ell^\top \mathbf{k}_\ell(x)=1$ 归一化观察**（解释为何相同原始响应无法区分层，而跨语境与无关主体响应差异提供了排序信号）；
   - 简化投票说明句，去除重复的输入列表。
6. **Evaluation（`evaluation.tex`）及 Tables 2–4**：
   - **§5.1**：拆分两处残留长句，简化统计检验句并指向 Appendix C；
   - **§5.2**：移除正文中的 `Uniform L5/L6` 与 `LGA filtering` 辅助敏感性（保留在 Appendix D）；修正 CF 局部保持表述避免暗示线性分解；**修正科学边界**——明确 CounterFact 的 Best Fixed 解释仅针对 CounterFact，并独立以 **Llama-3.1/AlphaEdit (`0.192 → 0.530`)** 解释 ZsRE-Conf 增益集中来源；简化 WikiRec 假设表述；
   - **§5.3**：压缩重复开篇与审计式细节（将 `0.866 vs. 0.867` 等明细保留在 Appendix Table 18），聚焦 `33.0% → 36.8%`、输出前缀依赖、Random 参照与置换边界；
   - **§5.4**：拆分第一句清晰说明替换评分向量而固定执行更新的编辑器，缓和响应尺度句的因果口气；
   - **§5.5**：全面去审计化重写，正文仅保留 **`4.20 s`** 与 **`0.21 s/req`** 两个核心耗时、按需加载权衡与共享因子预计算前提，其余明细交给 Figure 5 与 Appendix E；
   - **Table 2/3/4 caption**：Table 2 首句明示使用原始提示集并指向 Table 3；Table 3 改用自然行标签（`CF, Original` / `CF, 10 Sets`）并精简统计审计式图注；Table 4 精简图注。
7. **Conclusion（`conclusion.tex`）**：
   - 改写结尾句为更自然的实用建议，并新增一句点明 Best Fixed 与 Oracle 差距对未来请求级定位研究的启示。

---

## 三、图表统一字号字重优化与表格排版升级（Steps 3–4）

- **绘图脚本**：`scripts/make_acl_oprank_figures.py`（SHA-256 `a7500ed045636ac36cf6f5ad970fc805a69e809233c0362b2b3abfdec21cacc6`，已同步至 `docs/REPRODUCE_OPRANK.md`）
- **Figures 1–5 统一 ACL 印刷排版规范**（全部通过 0 光栅图、0 重叠、0 裁切、最小字号 `>= 7.5 pt` 核验；Figures 6–7 保持逐字节不变）：
  - 统一层级：子图标题 `9.0 pt` bold、坐标轴与步骤标题 `8.5 pt` regular、仅核心焦点数字（如 `94.7%`、`13`、`1.94`）使用 `8.5 pt` bold、图例/标注/常规数字均为 `8.0 pt` regular、刻度与下标 `7.5 pt` regular。
  - **Figure 1**：将 Llama-3.1 面板内 `ROME favors early layers` 与 `AlphaEdit favors middle layers` 降为 `8.0 pt` regular，300-dpi 核验零曲线/误差带遮挡（≥5 px 净空）。
  - **Figure 2**：去除 `Layer frequencies preserved`、`5.3% Request matching`、`Total ΔH` 与列标题的 PPT 式重加粗，仅突出 `94.7%`。
  - **Figure 3**：收敛 `9.5–10.5 pt` 大标题与次级框字重，保留 5 步框架与 `cf_sealed_4628` 真实记录值（`L1=13` 票，`L4=1.94`）。
  - **Figure 4**：去除右列计数（`10/10` 等）重加粗，并修正图注为 `evaluated on the same test subjects within each split`（准确涵盖 `CF-150` 150 条、`ZsRE` 100 条与确认集 200 条）。
  - **Figure 5**：常规耗时数字改用 `8.0 pt` regular，以颜色柔和突出 `4.20` 与 `0.21`。
- **Tables 1–4**：
  - **Table 1**：升级为双栏全宽 `table*`，展开全部完整名称，分组头设为 `Selection Methods | Hindsight References`，并新增精确未舍入宏平均行 **`Average`**（`.451 .608 .559 .550 .464 .388 | .650 .800`）。
  - **Table 2**：图注首句直指原始 20 条提示集并指向 Table 3 十库均值。
  - **Table 3**：行标签改为自然易读的 `CF, Orig.` / `CF, 10 Sets` / `ZsRE, Orig.` / `ZsRE, 10 Sets`，并大幅精简统计审计式图注。
  - **Table 4**：双栏方法头精简为 `Static | Dynamic`（消除拥挤），图注首句明示 `Loss in H after each intervention (full minus control)`。

---

## 四、因 8 页正文篇幅进行的低优先级删减与附录迁移记录（Step 4）

为容纳双栏 Table 1 与新增的 `Oracle` vs. `Best Fixed` 科学提炼，严格遵循预设删减优先级（**未通过复杂长句、缩小字体或负间距压缩篇幅**）：

1. **删除正文与图表重复信息（第一优先级）**：精简 §5.5 重复 Figure 5 的全部次级耗时与显存明细（正文仅留 `4.20 s` 与 `0.21 s/req`）；删除 Finding 2 正文重复 Figure 2 的 `.5244/.5205`；删去 Introduction 结尾与 Abstract 重复的具体数字；精简 Figure 2/4/5 与 Table 2/3/4 冗余图注；删除 §5 开头与 §5.3 重复的过渡套话。
2. **移动次级统计分析至附录（第二优先级）**：`Uniform L5/L6` 预设敏感性、`LGA` 去过滤敏感性、leave-one-model/pair-out 数值、条件非零均分 `0.866 vs. 0.867`、详细检验家族与随机种子均保留在 Appendix C/D/E 表格中，正文只保留核心结论与清晰索引。
3. **精简重复数学与背景（第三、四优先级）**：删除 Method 开头与 §3.2 结尾紧邻重复的一句动机、删除 §4.1 重复 §2.1 的公式复述与 §4.2 次级三层排名算例、精简 Related Work 中与主线联系较弱的下游任务列举句。

---

## 五、双独立审稿与九项零容忍审计结果（Steps 5–7）

1. **盲审独立评审（`p33-blind-review`，零历史上下文）**：
   - **评分**：**Presentation / Readability 4/5 · Soundness 4/5 · Excitement 4/5 · Overall 4/5**；
   - **审稿结论**：**Accept, ACL Main Track**（明确肯定三项实证发现、OpRank-Static 动机、`Oracle 0.800 vs. Best Fixed 0.650` 与 `94.7%` 置换分解的清晰区分，以及 Figures 1–5 的印刷协调性）；
   - **局部精修落地**：同步采纳其 5 处局部建议（修正 Figure 4 图注主体数量表述、Table 4 `Static | Dynamic` 表头与图注、精简 `What should a layer selector measure?` 句式、删去 Method 首句重复、简化 Limitations 缓存措辞）。
2. **另一名独立审稿人九项科学准确性与合规审计（`p33-final-audit`）**：
   - **最终结论**：**PASS（9/9 项全票通过，零阻断、零误差）**！
   - 独立复现 9,600 次实证编辑、91,284 条主评测端点、7,650 条动态评分向量、293 项原库 + 20 项十库配对统计检验，核对全部 19 张表共 **1,760 项数值 0 误差**，7 张矢量图零光栅/零重叠/零裁切且与 `main.pdf` 流一致，29 篇参考文献全部解析，`CLEAN_LOG` / `CLEAN_BIB`。

---

## 六、最终交付核验与仍存的真实科研局限（Step 8）

- **最终 PDF**：`paper_ACL/main.pdf`（SHA-256 `9a666a23f157b0de2827c53b9a43eedd2beaf07420902b45974a1ea5a357219d`）
- **硬性合规**：`CLEAN_LOG` / `CLEAN_BIB`；正文严格止于**第 8 页第 513 行**，`Limitations` 从**第 9 页首行第 514 行**开始（总计 21 页）；摘要 **173 渲染词**；`oprank_frozen.py`（`6a9e9e04...`）与 `acl.sty`（`19dfeddc...`）100% 未改动。
- **仍存的真实科研局限（已在文中与 Limitations 诚实披露）**：
  1. 范围限定于单层单请求秩一编辑（ROME、r-ROME、单层 AlphaEdit），向多层批量或梯度编辑器推广需进一步泛化输入侧向量 $\mathbf{d}_\ell$；
  2. 相对预设的增益高度集中于 Llama-3.1（CounterFact 反映较大预设–最优固定层空间，ZsRE 集中于 Llama-3.1/AlphaEdit `0.192 → 0.530`），GPT-J 与 Qwen3 上增益较小或无提升；
  3. ZsRE 局部保持因基座极少输出逐字别名而度量输出前缀保留，且两种模式在 ZsRE-Conf 上均未可靠超过 Random（`0.326`）；WikiRec 上 Fixed 仍保持数值领先（`0.327 vs. 0.284`, $p_{\text{H}}=.065$）；
  4. 十组提示集动态选层未能完成全量置换检验（缓存端点不全），且响应匹配对照表明编辑器条件化响应尺度是更稳定的机制来源；
  5. 计时不含共享编辑器因子的初始构建时间，高速在线 Dynamic OpRank 需 GPU 驻留全层因子（30–48 GiB 主编辑器，r-ROME 至 49.2 GiB）。
- **匿名打包提示**：上传匿名压缩包时请务必排除 `main.log`、`main.aux`、`main.blg`、历史旧图及 `FREEZE_MANIFEST.json`。

