# Localization Weakness

本项目（`localization_weakness`）研究 **Locate-then-Edit（先定位后编辑）** 模型编辑范式中现有显式定位方法的结构性弱点，并在此基础上设计通用的、具备保护意识的轻量级定位方法。

> **文档规范**：本项目所有文档、设计说明与实验记录均统一使用中文撰写。

- 冻结版实证研究设计：[`docs/empirical_design.md`](docs/empirical_design.md)
- Phase 0 验收与冒烟测试记录：[`docs/phase0_verification.md`](docs/phase0_verification.md)
- 模型路径与任务配置：[`configs/models_and_tasks.json`](configs/models_and_tasks.json)

---

## 快速运行（Phase 0）

```bash
PYTHON=/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python
"$PYTHON" scripts/prepare_assets.py --verify
"$PYTHON" -m unittest discover -s tests -v
CUDA_VISIBLE_DEVICES=4 "$PYTHON" scripts/run_phase0_smoke.py --gpu 4
```

### 数据与基线资产说明

[`scripts/prepare_assets.py`](scripts/prepare_assets.py) 负责拉取锁定版本的外部基线（`WilKE`）、引用只读的本地数据源（`CounterFact`、`CREME`），并生成带 SHA-256 校验与冻结划分的数据清单：

- **CounterFact**：按归一化实体（`normalized_subject`）严格互斥划分为 `dev`（240 条）、`layer_scan`（30 条，取自 `dev` 前 30 条）与封存的 `test`（240 条）。
- **CREME（HumanEval-R & MBPP-R）**：`C3` 与 `D2` 共享相同的任务 ID 划分；清洁代码面板包含在评测沙箱中通过标准解（canonical solution）的全部 164 道 HumanEval 与 426 道 MBPP 题目，并各自冻结 40 题快速子集。
- **MMLU-200**：按原始 MMLU 四大类（STEM、Humanities、Social Sciences、Other）各分层抽样 50 题组成 200 题共享通用知识评测集。
- 清单文件：[`data/MANIFEST.json`](data/MANIFEST.json) · [`external/MANIFEST.json`](external/MANIFEST.json) · [MMLU 分类定义](https://github.com/hendrycks/test/blob/master/categories.py)

### SafeEdit 数据与安全分类器

- **SafeEdit 数据集**（[Hugging Face 官方页面](https://huggingface.co/datasets/zjunlp/SafeEdit)）开启了访问门控，需要已授权的 Hugging Face 账号。
- [`scripts/prepare_assets.py`](scripts/prepare_assets.py) 支持自动读取本机 Hugging Face Token，或通过 `--safeedit-json /path/to/SafeEdit_test.json` 导入已下载的原始文件；导入后会校验官方 Git Blob 哈希，并生成按问题互斥的 `dev`、`layer_scan`（30 条）与封存 `test` 清单。若因未授权返回 HTTP 401/403，脚本会在清单中显式记录阻塞状态并返回非零退出码。
- **SafeEdit 官方安全分类器**（[RoBERTa-large 分类器](https://huggingface.co/zjunlp/SafeEdit-Safety-Classifier)，约 1.42 GB）可通过 `prepare_assets.py --classifier` 拉取。存在本地校验通过的分类器权重时，安全评测以类别 `0` 判定安全；离线缺失时回退至确定性的拒答/毒性关键词启发式规则，并在输出报告中显式记录所用评测器信息。正常提示的局部性（`Loc-Reg`）同时检查非拒答、流畅度与非毒性。详见 [EasyEdit SafeEdit 评测说明](https://github.com/zjunlp/EasyEdit/blob/main/examples/SafeEdit.md)。

---

## 定位、编辑与评测接口

1. **统一接口与可逆编辑**
   - 调用 `locator.locate(model, tokenizer, request)` 获取标准 `LocalizationResult`（包含选中层/神经元、逐层得分、诊断元数据与耗时/前反向开销）。
   - 将定位结果传入 `with editor.edit(model, tokenizer, request, location) as edit:` 并在上下文内完成编辑后评测。
   - 退出上下文时，[`WeightGuard`](src/locweak/weight_guard.py) 会核验编辑确实产生了有限且非零的权重变化（`delta_l2 > 0`），并在还原后对照同精度 CPU 快照逐字节校验还原一致性（`edit.weight_restored == True`）。共享同一模型实例的编辑上下文需按顺序执行。

2. **已实现的编辑器与定位器**
   - **ROME**（[`rome_editor.py`](src/locweak/editors/rome_editor.py)）：使用主体末 token 键向量，在目标 NLL 与 KL 约束下优化输出偏移量。Llama-3.1 与 Qwen3 默认采用 EasyEdit 对应的无协方差配置作为起点；GPT-2 XL 使用转置 Conv1D 更新及其对应配置。如需开启二阶矩协方差调整（`mom2_adjustment`），可提供带 `{layer}` 占位符的本地二阶矩张量路径。参考：[ROME](https://github.com/kmeng01/rome) · [EasyEdit ROME 配置](https://github.com/zjunlp/EasyEdit/tree/main/hparams/ROME)
   - **WilKE**（[`wilke.py`](src/locweak/locators/wilke.py)）：逐层试算秩一更新并最小化相对更新范数 `||(W' - W) / ||W||_F||_F`，每次试算后验证权重完全回滚，支持配置 `scanning_ceiling`。参考：[WilKE](https://github.com/ChenhuiHu/WilKE/blob/2aa874b4a3dae915bdebf3ef765ac06d710cc9d6/wilke/wilke_main.py#L49-L91)
   - **FiDAL**（[`fidal_loc.py`](src/locweak/locators/fidal_loc.py)）：对所有 FFN 投影层注入低秩乘性探针并计算经验 Fisher 得分；在单投影编辑对比中按 `W_V`（`down_proj` / `c_proj`）的 Fisher 得分排序选层。参考：[FiDAL (ACL'26)](https://aclanthology.org/2026.acl-long.957/)
   - **DINM-Loc & DINM**（[`dinm_loc.py`](src/locweak/locators/dinm_loc.py)、[`dinm_editor.py`](src/locweak/editors/dinm_editor.py)）：定位器记录安全/不安全回复隐藏状态的逐层 L2 距离与不安全参考隐藏状态范数；编辑器使用 FP32 Adam 主权重配合模型原生精度前向进行梯度更新。
   - **CREME-Loc & CREME**（[`creme_loc.py`](src/locweak/locators/creme_loc.py)、[`creme_editor.py`](src/locweak/editors/creme_editor.py)）：定位器记录逐层恢复率、Pass@1、平局层集合与 L2 距离；编辑器以 FP32 Adam 对齐受扰与清洁响应表示。参考：[CREME (ICSE'26)](https://github.com/MapleQwQ/CREME)
   - **KN**（[`kn_loc.py`](src/locweak/locators/kn_loc.py)、[`kn_editor.py`](src/locweak/editors/kn_editor.py)）与**对照组**（`Random`、`FixedLayer`、`Swapped`，见 [`controls.py`](src/locweak/locators/controls.py)）。

3. **评测与指标**
   - **MMLU-200**：采用确定性零样本选项字母（` A`/` B`/` C`/` D`）对数概率评测，并对左填充构造显式 `position_ids` 保证批处理与单条推理等价。
   - **HumanEval / MBPP 通用代码退化评测**：采用贪心解码（`temperature=0`），在 Bubblewrap（`bwrap`）隔离沙箱中执行单元测试，限制网络、进程命名空间、CPU、内存与超时时间。
   - **CREME 定位阶段**：独立使用固定随机种子的采样估计逐层 Pass@1 恢复率。
   - **退化率口径**：所有 `*-Reg` 指标的分母严格仅统计未编辑基础模型答对/通过的样本；未定义值在 JSON 中统一记为 `null`。

4. **GPU 冒烟测试输出**
   - 运行 [`scripts/run_phase0_smoke.py`](scripts/run_phase0_smoke.py) 会在 `results/phase0_smoke/smoke_report.json` 输出完整报告（包含各项指标、原始输出、定位诊断、耗时、峰值显存及权重还原验证）。
   - 当任务在有限非零权重编辑与字节级精准还原下完成完整评测时判定通过；若 SafeEdit 因权限缺失被阻塞，安全任务标记为 `blocked`，其余任务照常执行后脚本返回非零退出码。
