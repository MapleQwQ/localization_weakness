# Reproduction Guide: Frozen ROS-Unit Formal Evaluation & ACL 2027 Manuscript

This guide summarizes the exact frozen artifacts, SHA-256 verification hashes, test suite, evaluation pipeline, figure generation, and LaTeX build instructions for reproducing all results reported in `paper_ACL/main.pdf`.

## 1. Environment & Hardware
- **Python environment**: `/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python` (PyTorch BF16 + Transformers + HuggingFace local caches)
- **Models**: `gpt-j-6b` (28 layers), `llama3.1` (`Llama-3.1-8B-Instruct`, 32 layers), `qwen3-8B` (`Qwen3-8B`, 36 layers)
- **GPUs used**: 4 × NVIDIA A100-SXM4-80GB (matched-request latency/VRAM measured on dedicated A100-SXM4-80GB)
- **LaTeX**: `pdflatex` + `bibtex` with unmodified official `acl.sty` (`\usepackage[review]{acl}`)

## 2. Verify Frozen Integrity & Unit Tests (CPU, <10s)
All 6 core source/test modules, 5 raw KnowEdit downloads (`zjunlp/KnowEdit`), and 4 split files are hashed in `results/phase16_formal/FREEZE_MANIFEST.json`.

```bash
cd /data0/shuhanliu/code/localization_weakness

# 1. Verify all 14 unit tests (data isolation, FP64 zero-variance filtering,
#    row-order invariance, claim-withdrawal gates, 6-decimal Dev-100 replay)
/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python -m pytest \
    tests/test_phase16_freeze.py tests/test_phase15_ros.py -v

# 2. Verify all 15 SHA-256 hashes in FREEZE_MANIFEST.json
/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python -B -c "
import hashlib, json, pathlib
root = pathlib.Path('.')
M = json.loads((root / 'results/phase16_formal/FREEZE_MANIFEST.json').read_text())
for rel, expected in M['code_sha256'].items():
    got = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    assert got == expected, f'Code hash mismatch: {rel}'
for name, expected in M['raw_data_sha256'].items():
    got = hashlib.sha256((root / 'data/phase16_formal/raw' / name).read_bytes()).hexdigest()
    assert got == expected, f'Raw data hash mismatch: {name}'
for ds, info in M['splits'].items():
    got = hashlib.sha256((root / f'data/phase16_formal/prepared/{ds}.json').read_bytes()).hexdigest()
    assert got == info['file_sha256'], f'Split hash mismatch: {ds}'
print('ALL 15 SHA-256 HASHES VERIFIED OK')
"
```

## 3. Formal Evaluation Pipeline (Resumable Multi-GPU)
All scripts live under `src/locweak/phase16_eval/` and support checkpointed resumption without overwriting completed shards:

1. **Base-only $W_0$ Screening & Manifest Freeze**:
   - `python -m locweak.phase16_eval.screen_knowedit`
   - Produces `data/phase16_formal/prepared/{wiki_cf,wiki_recent,zsre,cf_sealed}.json` and `results/phase16_formal/FREEZE_MANIFEST.json`.
2. **Stage A — Unlabeled 20-Bank + LGA + Frozen ROS/Ablations/OpRank**:
   - `python -m locweak.phase16_eval.run_lga_bank`
   - `python -m locweak.phase16_eval.run_locators --mode ros_oprank`
3. **Stage B — 20-Subject All-Layer Calibration Scans (`Strong-Fixed` / `SF-FiniteSigma`)**:
   - `python -m locweak.phase16_eval.run_cal`
   - Outputs `results/phase16_formal/cal/static_picks.json`.
4. **Stage C — External Locators (`DSV`, `WilKE`, `CT`, `FiDAL-down@1`, `FiDAL-all@1`)**:
   - `python -m locweak.phase16_eval.run_locators --mode dsv`
   - `python -m locweak.phase16_eval.run_locators --mode external`
5. **Stage D — Exact Paired Endpoints (47,041 Executed Endpoints, Weight-Guard Verified)**:
   - `python -m locweak.phase16_eval.run_endpoints`
   - `python -m locweak.phase16_eval.analyze_formal`
   - Generates `results/phase16_formal/formal_report.{json,md}`.
6. **Stage E — Matched-Request Latency & Peak VRAM (20 `wiki_cf` Requests)**:
   - `python -m locweak.phase16_eval.run_efficiency --model <gpt-j-6b|llama3.1|qwen3-8B>`
   - Generates `results/phase16_formal/efficiency/matched_efficiency_*.json`.

## 4. Rebuilding Figures & Compiling the ACL 2027 PDF
```bash
cd /data0/shuhanliu/code/localization_weakness

# Regenerate vector PDFs Figures 2-4 directly from full-precision JSON artifacts
# (Figure 1 fig1_empirical_curves.pdf is preserved from Phase 7 full-layer scans)
/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python -B scripts/make_acl_figures.py

# Compile anonymous ACL review PDF (14 pages total; 8.0 pages main text; 0 warnings)
cd paper_ACL
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```

## 5. Key Output Artifacts
- **Manuscript PDF**: `paper_ACL/main.pdf`
- **LaTeX Source**: `paper_ACL/main.tex`, `paper_ACL/sections/*.tex`, `paper_ACL/references.bib`
- **Formal Statistical Reports**: `results/phase16_formal/formal_report.md`, `results/phase16_formal/formal_report.json`, `results/phase16_formal/cf_sealed_paired.json`
- **Frozen Manifest**: `results/phase16_formal/FREEZE_MANIFEST.json`
- **Chinese Research Log**: `docs/method_research_log_zh.md`
