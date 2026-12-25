# 历史版本审稿评分与过度修改复盘（Phase 38 – Phase 46）

## 一、历史独立审稿评分轨迹

| 阶段 / 任务 ID | Soundness | Excitement | Overall | 审稿定位 | 核心亮点与扣分主因 |
|---|---:|---:|---:|---|---|
| Phase 38 (`phase38-acl-independent-review`) | 3.0 | 3.5 | **3.0** | Borderline / Findings | 问题清晰、Ferrari 案例生动；扣分因 92.7% 汇总表述与缺少编辑器向量消融。 |
| Phase 39 (`phase39-acl-independent-review`) | 3.5 | 3.5 | **3.5** | Borderline Main / Strong Findings | F1→F2→F3 递进自然、语言流畅克制；扣分因参考集敏感性与跨模型不均。 |
| Phase 40 (`phase40-acl-blind-review`) | — | — | **Strong Findings / Borderline Main** | Findings 偏 Main | 叙事和写作被明确评为“已强于实验证据”；扣分因缺乏简单替代方案对比。 |
| Phase 44 (`phase44-blind-acl-review`) | — | — | **Borderline / Weak Accept** | 倾向录用（前提修 3 处数字） | 实证递进与 CF-Conf 有说服力，文章可读性高；指出需补机理归因与与 Yan et al. 区分。 |
| Phase 45 (`phase45-acl-independent-review`) | 3.5 | 3.5 | **3.0** | Findings / Borderline Main | 新增 ROME ZsRE 10 集稳定性提升可信度，但 §6.3 曾误写比较关系，且缺少 AlphaEdit 尺度稳定性。 |
| Phase 46 (`phase46-acl-blind-review`) | 3.0 | 3.0 | **3.0** | ACL Findings | 实验 A & B 均独立复现无误；但正文与附录在反复回应假想审稿人过程中过度收缩、堆砌审计细节与负面免责句，削弱了 Excitement（3.5→3.0）；同时明确指出最大科学缺口是缺少单层预测验证。 |

---

## 二、评分从 3.5 降至 3.0 的四个根因

1. **防御性自我削弱（削弱了 Excitement）**：
   - 在 Phase 46 审稿后修订中，我们在正文关键段落结尾连续写下 `"Re-selection intervals ... both include zero"`、`"leaving the added value of Full's direction unresolved"`、`"neither criterion improves every setting"`、`"per-layer prediction remains open"`、`"every set below the main Random estimate of 0.295"`。
   - 事实诚实是必须的，但把负面限定集中放在每个核心段落的“结论位（punchline position）”，会让读者的心理印象变成“作者自己都不相信自己的方法与机制有效”。
2. **实验审计报告化（拉低了可读性与成熟度）**：
   - 附录与正文充斥大量内部研发痕迹：提及 GPT-J 被替换、10/200 提前筛选未编辑、archived parametric score variant、archived summaries、4/7,840 负缩放、716/720 候选槽位、以及将 15 行统计检验堆进 Table 4/Table 13 紧凑表注。
3. **压缩句子换篇幅导致英文生硬**：
   - 为了把新增的实验 A/B 塞进 8 页，Phase 46 末轮在 §4.2 和 §6.3 采用了压缩式括号串（如 `($-0.339$; efficacy $0.990{\to}0.396$, generalization $0.501{\to}0.193$)`），破坏了此前 Phase 39/44 更加自然流畅的句式节奏。
4. **核心科学缺口尚未在实证层面闭环**：
   - Phase 44、45、46 三位独立审稿人不约而同指出：我们虽有 19,600 次全层扫描缓存，却在 Limitations 里写“尚未检验 Transfer/Spillover/$S_\ell$ 在单层上对真实编辑质量的预测力”。（本轮按 Section 9 节奏：Round 1 先彻底重构故事、精修写作并清理审计冗余；若 Round 1 盲审 + 导师评估确认需要，再在 Round 2 使用唯一额外低成本实验预算补齐该核心机制验证！）

---

## 三、值得从历史版本（Phase 39 / 44）恢复的优点

- **Phase 44 的流畅开篇与段落节奏**：Introduction 段落舒展、问题过渡自然、不用连珠炮式反问句；
- **Phase 39/44 的正面机制叙事位置**：把最重要的正面发现（编辑器依赖性、无目标答案/无试编辑的离线层选择、以及**AlphaEdit 响应尺度跨 10 组参考集稳定有效**）放在段落核心位置，将边界与条件自然陈述而非写成免责声明；
- **干净简洁的附录**：只保留直接支撑正文结论和复现的表格与协议，删除历史研发考古。
