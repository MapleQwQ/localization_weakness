# Reproducibility Guide: OpRank-AllL & OpRank-Static (ACL 2027)

This guide documents the frozen implementation, data splits, verification checksums, evaluation commands, figure generation, and LaTeX build pipeline for the ACL 2027 manuscript *"Can Rank-One Update Geometry Guide Layer Selection Before Editing?"*.

## 1. Environment & Hardware

- **Python**: `/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python`
- **GPUs**: NVIDIA A100-SXM4-80GB (4 GPUs used in parallel for full endpoint execution; 1 dedicated GPU per model for unified efficiency timing)
- **Models**: `gpt-j-6b` (28 layers), `llama3.1` (`Llama-3.1-8B-Instruct`, 32 layers), `qwen3-8B` (36 layers)
- **Editors**: `rome`, `alphaedit` (single-layer independent), and `r_rome` (upstream-aligned replacement check)

## 2. Frozen Artifact Checksums (SHA-256)

| File | SHA-256 |
|---|---|
| `src/locweak/phase21_oprank/oprank_frozen.py` | `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5` |
| `src/locweak/phase21_oprank/prepare_m2_splits.py` | `eb45c870fe6db2b648507d8903ee70600bb474dc6e12d1ff2a7343569da00be8` |
| `src/locweak/phase21_oprank/run_m1_m2_locators.py` | `0c30fada7f571bc07b15f548bed9f0daa1e0591a2d5eb504bb5f931c2606a37f` |
| `src/locweak/phase21_oprank/analyze_oprank.py` | `46051835b4fdd6c1fadeb762cc9e4ab0ca908d90805c661691b72658248dd7e8` |
| `data/phase21_oprank/prepared/cf_confirm.json` | `fe9eb458a4ef680a4a7b1930de28fdc9d2edd2a84a8622781fd64d8cc7992cae` |
| `data/phase21_oprank/prepared/zsre_confirm.json` | `4208d455859e12dae0e2211fd3ff9093b5bd16f9eb093c771b1563f9b5a9a6a5` |

## 3. Unit Tests & Data Preparation

```bash
cd /data0/shuhanliu/code/localization_weakness

# Run frozen OpRank + Phase 16 regression tests (13/13 pass)
PYTHONPATH=src /home/shuhanliu/miniconda3/envs/EasyEdit/bin/pytest -q \
  tests/test_phase21_oprank.py tests/test_phase16_freeze.py

# Prepare confirmation splits (CF-Conf n=200, ZsRE-Conf n=200) and FREEZE_MANIFEST.json
PYTHONPATH=src /home/shuhanliu/miniconda3/envs/EasyEdit/bin/python \
  -m locweak.phase21_oprank.prepare_m2_splits
```

## 4. Full Evaluation Pipeline (M1 Complement + Confirmation + Unified Efficiency)

All 96 GPU jobs support per-`(case_id, layer)` JSONL checkpointing and atomic resume:

```bash
# Run Stage 1 (OpRank-AllL + 5 ablations + OpRank-Static + ROS + parity check)
# + Stage 1b (Unified 20-request WikiCF efficiency & E2E benchmark with 1-req warmup)
# + Stage 2 (M1 diff endpoints + Confirmation external localizers CT/FiDAL/WilKE)
# + Stage 3 (Confirmation full endpoint execution)
/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python scripts/run_phase21_pipeline.py --gpus 4,5,6,7

# Compute all summary tables, 10k bootstrap CIs, sign-flip p-values, Holm corrections,
# ordinary permutations, strict derangements, and source-of-gain decompositions:
PYTHONPATH=src /home/shuhanliu/miniconda3/envs/EasyEdit/bin/python \
  -m locweak.phase21_oprank.analyze_oprank
```

Outputs are written to:
- `results/phase21_oprank/oprank_complete_report.json`
- `results/phase21_oprank/oprank_complete_report.md`
- `results/phase21_oprank/efficiency/unified_efficiency_{gpt-j-6b,llama3.1,qwen3-8B}.json`

## 5. Regenerating Figures & Compiling the ACL 2027 PDF

```bash
# Regenerate Figures 2-4 dynamically from JSON/JSONL artifacts (Figure 1 from Phase 7 empirical scan)
/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python scripts/make_acl_oprank_figures.py

# Compile anonymous ACL 2027 review PDF (main text strictly <= 8.0 pages, 0 warnings/overfulls)
cd paper_ACL
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
