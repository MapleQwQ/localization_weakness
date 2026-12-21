# Reproducibility Guide: OpRank-AllL & OpRank-Static (ACL 2027)

This guide documents the frozen implementation, data splits, verification checksums, evaluation commands, supplementary experiments, figure generation, and LaTeX build pipeline for the ACL 2027 manuscript *"Where Should We Edit a Fact? Operator-Aware Layer Selection for Rank-One Knowledge Editing"*.

## 1. Environment & Hardware

- **Python**: `/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python`
- **GPUs**: NVIDIA A100-SXM4-80GB (4 GPUs used in parallel for endpoint execution; 1 dedicated GPU per model for unified efficiency & peak allocated-tensor timing)
- **Models**: `gpt-j-6b` (28 layers), `llama3.1` (`Llama-3.1-8B-Instruct`, 32 layers), `qwen3-8B` (36 layers)
- **Editors**: `rome`, `alphaedit` (independent single-layer), and `r_rome` (upstream-aligned replacement check)
- **Note on public artifact release**: Update checkpoint/data root paths in `src/locweak/empirical/config.py` (or configure via environment variables) before publishing external release bundles.

## 2. Frozen Artifact Checksums (SHA-256)

| File | SHA-256 |
|---|---|
| `src/locweak/phase21_oprank/oprank_frozen.py` | `6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5` |
| `src/locweak/phase21_oprank/prepare_m2_splits.py` | `eb45c870fe6db2b648507d8903ee70600bb474dc6e12d1ff2a7343569da00be8` |
| `src/locweak/phase21_oprank/run_m1_m2_locators.py` | `0c30fada7f571bc07b15f548bed9f0daa1e0591a2d5eb504bb5f931c2606a37f` |
| `src/locweak/phase21_oprank/analyze_oprank.py` | `46051835b4fdd6c1fadeb762cc9e4ab0ca908d90805c661691b72658248dd7e8` |
| `src/locweak/phase21_oprank/run_multibank_stability.py` | `2b9d6567e103357c782f76b081c6371b8b20ffcc269e82a7acac8a1f7f5c7f9e` |
| `src/locweak/phase21_oprank/run_fixed_efficiency.py` | `63e42f03d64e1749071a0abb5d240270d53767d150371f4ac59c1bd1426acf9f` |
| `src/locweak/phase21_oprank/run_targeted_controls.py` | `9581a21f8cc124fdeae40e60b2e2261579e55730c773680b1dd2eee4c8bb47b2` |
| `src/locweak/phase21_oprank/run_polish_analyses.py` | `b70d74fba505951e2206060ca329c0d8cbc862c5da39296c4cd19f75e605de82` |
| `scripts/make_acl_oprank_figures.py` | `6392bc17798edc58acac3f591c2199458a848186942b5f30839ac92e62828cfc` |
| `data/phase21_oprank/prepared/cf_confirm.json` | `fe9eb458a4ef680a4a7b1930de28fdc9d2edd2a84a8622781fd64d8cc7992cae` |
| `data/phase21_oprank/prepared/zsre_confirm.json` | `4208d455859e12dae0e2211fd3ff9093b5bd16f9eb093c771b1563f9b5a9a6a5` |
| `data/phase21_oprank/multibank_manifest.json` | `f306e2a31ad45f5fe82fd5911f0aa918469f2304b2770b4776054e5d3a36d19a` |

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

## 4. Primary Evaluation, Confirmation, 10-Bank Stability & Fixed Efficiency

```bash
# 1. Full M1 + Confirmation endpoint pipeline (supports atomic resume)
/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python scripts/run_phase21_pipeline.py --gpus 4,5,6,7

# 2. Primary statistical report (Table 2, paired 10k bootstrap, Holm-Bonferroni, swaps)
PYTHONPATH=src /home/shuhanliu/miniconda3/envs/EasyEdit/bin/python \
  -m locweak.phase21_oprank.analyze_oprank

# 3. 10-bank disjoint unlabeled OpRank-Static stability study (200 CF + 200 ZsRE subjects)
PYTHONPATH=src /home/shuhanliu/miniconda3/envs/EasyEdit/bin/python \
  -m locweak.phase21_oprank.run_multibank_stability --stage prepare
for m in gpt-j-6b llama3.1 qwen3-8B; do
  PYTHONPATH=src /home/shuhanliu/miniconda3/envs/EasyEdit/bin/python \
    -m locweak.phase21_oprank.run_multibank_stability --stage locate --model $m --device cuda:0
done
# Execute any missing (case_id, layer) endpoints for the 10 banks (224 endpoints total), then run deep analysis:
PYTHONPATH=src /home/shuhanliu/miniconda3/envs/EasyEdit/bin/python \
  -m locweak.phase21_oprank.analyze_oprank_deep

# 4. Canonical unified efficiency & nested peak allocated-tensor memory benchmark (20 WikiCF requests)
for m in gpt-j-6b llama3.1 qwen3-8B; do
  PYTHONPATH=src /home/shuhanliu/miniconda3/envs/EasyEdit/bin/python \
    -m locweak.phase21_oprank.run_fixed_efficiency --model $m --device cuda:0
done
# 5. Targeted supplementary controls (Control A: Exact-parity Same-Bank 10-Bank Dynamic vs. Static; Control B: Bare-Delivery-Only)
for m in gpt-j-6b llama3.1 qwen3-8B; do
  PYTHONPATH=src /home/shuhanliu/miniconda3/envs/EasyEdit/bin/python \
    -m locweak.phase21_oprank.run_targeted_controls --stage locate --model $m --device cuda:0
done
PYTHONPATH=src /home/shuhanliu/miniconda3/envs/EasyEdit/bin/python \
  -m locweak.phase21_oprank.run_targeted_controls --stage count_missing
# Run `--stage endpoints --model <M> --editor <E> --dataset <D> --device cuda:0` for any missing endpoints, then:
PYTHONPATH=src /home/shuhanliu/miniconda3/envs/EasyEdit/bin/python \
  -m locweak.phase21_oprank.run_targeted_controls --stage analyze
# 6. Pre-submission polish & AC P0/P1 cache-only verification suite (shared geometry, LOMO, ZsRE submetrics/prefixes, calibration resampling, tie & cluster audits)
PYTHONPATH=src /home/shuhanliu/miniconda3/envs/EasyEdit/bin/python \
  -m locweak.phase21_oprank.run_polish_analyses
```

Canonical outputs:
- `results/phase21_oprank/oprank_complete_report.json`
- `results/phase21_oprank/deep_analysis_report.json`
- `results/phase21_oprank/polish_analyses_report.json`
- `results/phase21_oprank/SCREENING_OVERLAP_AUDIT.json`
- `results/phase21_oprank/efficiency/fixed_efficiency_{gpt-j-6b,llama3.1,qwen3-8B}.json` (authoritative corrected timing measurements)
- `results/phase21_oprank/controls/targeted_controls_report.json`
- `results/phase21_oprank/multibank/static_banks_{gpt-j-6b,llama3.1,qwen3-8B}.json` (aggregated in `deep_analysis_report.json`)

## 5. Regenerating Figures & Compiling the ACL 2027 PDF

> **Anonymity note**: Exclude `paper_ACL/main.log` and `paper_ACL/main.aux` when bundling anonymous LaTeX source archives, as TeX build logs record local environment paths.

```bash
# Regenerate all 4 ACL vector figures dynamically from JSON/JSONL artifacts (relative repo paths only)
/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python scripts/make_acl_oprank_figures.py

# Compile anonymous ACL 2027 review PDF (Abstract <= 200 words, main text <= 8.0 pages, 0 warnings/overfulls)
cd paper_ACL
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
```
