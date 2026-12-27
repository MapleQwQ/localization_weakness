# Phase 52 参考论文英文写作与科研表达风格指南

本指南基于对以下 9 篇参考论文的全文摘录与段落级分析凝练而成，服务于 Phase 52 三轮英文写作精修（仅作为风格与表达标尺，**禁止**将其当成僵化模板或机械照搬原句）：

- **ACL 论文（3 篇）**：`AdaEdit` (ACL 2025)、`DECODE` (ACL 2026)、`FiDAL` (Xu et al., 2026)。
- **软件工程顶会论文（6 篇）**：`CleanTest / Less Is More` (FSE 2025, `3715778.pdf`)、`OSS Vulnerability Disclosure`、`CREME` (ICSE 2026)、`LLM Dependency Supply Chain` (TOSEM)、`BOUND` (`Package_Hallucination.pdf`)、`RACE-bench`。

---

## 一、英文语言与句式习惯（Round 1 核心参照）

1. **清晰直接的主谓宾骨架，保持自然的长短句节奏**
   - 参考论文（尤以 `RACE-bench`、`BOUND`、`CREME`、`CleanTest`、`FiDAL` 为代表）几乎全部以清晰的主谓宾句式推进，每句聚焦一个主干动作，通常在 15–26 词之间自然起伏，而不是机械拆成生硬的短句，也不把三四层从句与括号塞进同一长句。
   - **实例参照**：`RACE-bench` 写实验现象时采用 *"AutoCodeRover resolves 28.79% (152/528) of the instances while achieving a very high Patch Apply Rate of 96.21% (508/528). This suggests that AutoCodeRover is generally reliable at producing syntactically valid patches, but it often fails to..."* —— 前句给关键事实，后句用 `This suggests that...` 自然提炼含义，读感平顺有力。
2. **地道学术搭配，消除直译腔、统计日志腔与 AI 腔**
   - 优先采用自然、克制的动词与搭配（如 `examine`、`investigate`、`reveal`、`demonstrate`、`indicate`、`separate`、`narrow`、`preserve`、`remain`），避免连续名词前置堆叠（如 4–5 个名词连排修饰一个中心词）与生硬抽象名词化。
   - 减少不必要的破折号（`---`）、分号链、嵌套双括号、冗长插入语与过度加粗；能用简洁定语或独立短句表达的，不硬塞进括号。
3. **术语一致且上下文自明**
   - ACL 知识编辑论文（`AdaEdit`、`DECODE`、`FiDAL`）在正文中保持术语前后完全统一，不在正文行文里频繁使用未经展开的内部简写（如将模型/策略名压缩成 `DS/LL/QW` 串），仅在空间紧张的表格列头或附注中使用约定缩写。

---

## 二、科研叙事与段落逻辑（Round 2 核心参照）

1. **从具体现象自然推演到下一步，避免刻意过渡与机械设问**
   - 成熟实证+方法论文（`CleanTest`、`DECODE`、`CREME`、`BOUND`）的推进方式是“上下文概念承接”：上一段的发现直接构成下一段展开的原因，通过 `Building on these insights`、`As a result`、`In contrast`、`More importantly` 或主语延续完成自然衔接，而不必在每节末尾强行抛一个设问句，也不必给每个段落都套上“研究动机—实验目的—结果总结—科研意义”四段式外壳。
2. **Abstract 与 Introduction 的成熟节奏**
   - **Abstract**：开篇直击核心问题，紧接着一句话说明研究对象与核心做法，随后按逻辑顺序给出 2–3 个最具分量的关键发现与数字，最后以一句干净、有力的科学启示收尾。参考 `CleanTest`、`CREME`、`RACE-bench`、`DECODE`：摘要流畅连贯，不堆砌过多置信区间、样本筛选细节或内部实现术语。
   - **Introduction**：从具体任务与真实痛点切入，自然展开问题为何重要，随后顺理成章引出本文研究问题与核心发现；结尾清晰勾勒全文主线，保持简洁克制，避免与摘要机械重复。
3. **第 4、5、6 节的递进关系与克制分析**
   - 参考 `CleanTest` 与 `RACE-bench` 的结果分析风格：**表格承担完整明细，正文提炼核心规律、关键对比与机制解释**，只引用锚定论点的核心数字，不把表格每一行抄成散文。
   - 保持实证发现 → 机制剖析 → 预编辑诊断与指标审视的自然叙事弧线，不把方法/评估章节写成逐项打卡的实验审计报告。
4. **图表标题与表注风格**
   - 参考 `FiDAL` Table 1、`DECODE` Fig. 1、`BOUND` Table II、`RACE-bench` Fig. 1：图注/表注首句直接交代图表展示的核心内容或规律，次句简明交代阅读约定（方向箭头、粗体含义、关键分组），行文简洁清晰，不塞入大段次要统计说明。
5. **Conclusion 的凝练收尾**
   - 参考 `AdaEdit`、`DECODE`、`CREME`、`RACE-bench`：用紧凑而笃定的语气回顾全文主线、关键实证与机制发现及其方法学启示，既准确克制，又保持成熟的学术自信，不把 Conclusion 写成第二份 Limitations。

---

## 三、表达分寸与反防御性写作红线（贯穿三轮）

1. **保持原有结论强度，不主动弱化贡献**：严禁主动引入 `modest`、`uneven`、`preliminary`、`limited` 等削弱论文自身贡献的评价词；也绝不夸大结论或改变原稿科学边界。
2. **严禁审稿防御式写作**：不预设审稿人会质疑什么而主动添加免责声明、补充解释或 rebuttal 式辩护；仅在原文确实存在语义歧义、指代不清或必要逻辑缺口且无法通过改写解决时，才做最小量补足。
3. **必要限定只说一次，不跨章重复**：保留 Phase 50 Round 4 原稿已有的准确科学限定与关键数字，但不在 Abstract、正文各节和 Conclusion 中反复念叨同一局限性。
4. **尊重成熟原文，宁缺毋滥**：已经自然、准确、有力的句子直接保留；两种表达相当时优先保留 Phase 50 Round 4 原文；凡会让句子更冗长、更绕或更保守的改动一律放弃。
