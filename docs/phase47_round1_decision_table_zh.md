# Round 1 综合决策清单（独立盲审 + 资深导师）

> Round 1 独立盲审评分：Soundness `4.0/5`，Excitement `3.5/5`，Presentation `4.5/5`，**Overall `3.5/5`（Borderline Accept）**。未达到 4.0 停止线，进入 **Round 2**。

| 问题 | 来源 | 是否实质性 | 处理方式 | 是否补实验 | 采纳/不采纳理由 |
|---|---|---|---|---|---|
| 极早层 `L0–L3` 对跨编辑器迁移损失与 Figure 1 解释的影响 | Reviewer 4.1 + Advisor P0 | **是** | 更新 Finding 3、Figure 1（标出 `L0–3` 区域）与 Table 4 Panel (b) | **是（使用本轮唯一 1 项低成本预算，纯 CPU 复用 19,600 缓存）** | 排除 `L0–L3` 后 AlphaEdit 借层损失从 `.154` 骤降至 `.046`（配对降幅 `.108 [+.027, +.212]`），彻底澄清了深度偏好机制而非泛泛宣称早/中层分工。 |
| 区分“固定方向+编辑器尺度（仍含探针与投票）”与“直接按裸响应选层” | Reviewer 4.2 + Advisor P0 | **是** | 重写 §6.3 核心段落 + 在 Appendix D 恢复已有 `bare_ae` 动态对照（`.126` vs `.605` / `.163` vs `.293`） | 否（复用已有缓存） | 既避免夸大完整方向贡献，又直接证明仅靠裸响应大小而不做语境探针会严重崩塌。 |
| 将 10 组参考集结果提升至主表 Table 2，合并 §6.2 与 §6.4 去重 | Reviewer 4.3 + Advisor P0 | **是** | Table 2 新增 held-out 10 组均值与范围列；合并 §6.2 与 §6.4 为 `§6.2 Editing Quality and Reference-Set Sensitivity` | 否（复用已有缓存） | 让读者首次看表即同时看到 CF-Conf 10/10 稳定领先（`.668 [.651,.682]`）与 ZsRE-Conf 参考集反转（`.268 [.242,.286]` vs `.294`），并消除跨节重复。 |
| 收窄分别选层与双向不对称性主张，优先呈现重选区间 | Reviewer 4.4 + Advisor P0 | **是** | Finding 3 标题改为 `Transferring a selected layer across editors can be costly.`，明确说明重选区间含零 | 否 | 严格匹配实验证据（Spec−Joint `+.030 [-.028,+.061]`、Spec−ShAE `+.008 [-.016,+.048]`）。 |
| 澄清参考提示集筛选流程（是否接触目标答案/旧事实正确性）与模型选型时点 | Reviewer Minor + Advisor P0 | **是** | Appendix B 新增 `Reference prompt construction` + 2 句模型组合选型时点披露 + 统一 `WikiCF (KnowEdit)` 命名 | 否（代码核查） | 直接捍卫 target-free 核心主张与 held-out 透明度，无冗长历史叙述。 |
| 提升 Eq. (5) 保频置换诊断在 Abstract / Intro / Conclusion 的贡献地位 | Advisor §一 & §十 | **是** | 采用更聚焦的摘要与结论写法，将 19,600 次配对扫描、Eq. (5) 置换诊断与 OpRank-Static 并列为三大清晰贡献 | 否 | 放大论文最不可替代、最具长期价值的科学贡献（Excitement 3.5→4.0 关键抓手）。 |
| 修正附录 `L-1` 全零机理表述、删去 Table 6 重复 CF 列、精简图注与 Appendix 统计段落 | Reviewer Minor + Advisor §九/十 | 中 | 逐项落实至 `appendix.tex` | 否 | 提高专业度与审稿可读性。 |
| 是否移走正文 Figure 4 至附录 | Advisor §九 | 否（视版面而定） | 若合并 §6.2/6.4 后 8 页空间充裕则保留，否则移至附录 | 否 | 保证正文严格 ≤8 页且有足够空间充分展开机制解释。 |
| 静态裸响应对照 / 逐层相关性验证 / ZsRE 零分全交集 / 多层或连续编辑 | Reviewer 4.2, 4.5, Minor | 否（超出单次实验预算或未来工作） | **本轮不执行**（Advisor §七明确同意留作未来工作） | 否 | 已用完本轮唯一 1 项额外预算（L0–L3 LORO），且现有动态 `bare_ae` 与三指标无 Loc 对比已能给出清晰科学回答。 |
