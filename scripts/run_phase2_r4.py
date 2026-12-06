#!/usr/bin/env python3
"""第四轮配对主体独立确认与旧样本回归校验。"""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("regress_r3", "screen_r4", "pair_r4", "confirm_r4", "report"), required=True)
    parser.add_argument("--gpu", type=int, choices=(4, 5))
    parser.add_argument("--model", choices=("llama3.1", "qwen3-8B"))
    parser.add_argument("--n-subjects", type=int, default=30)
    parser.add_argument("--max-scan", type=int, default=180)
    parser.add_argument("--min-free-gib", type=float, default=22)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/phase2_r4")
    args = parser.parse_args(argv)
    cpu = args.mode in ("pair_r4", "report")
    if not cpu and (args.gpu is None or not args.model):
        parser.error("模型阶段须指定模型和物理显卡编号")
    if min(args.min_free_gib, args.max_scan, args.n_subjects) <= 0:
        parser.error("样本数、筛查上限和显存下限须为正")
    root = args.output_dir.resolve()
    history = (ROOT / "results/phase2_r3").resolve()
    if root.is_relative_to(history) or history.is_relative_to(root):
        parser.error("输出目录须独立于第三轮存档")
    if not cpu:
        os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

    from locweak import assets
    from locweak.phase2_r4 import build_paired_manifest, run_confirm_model, run_regress_r3, screen_dev_r4
    from run_phase2_feasibility import lock_group

    with assets.development_only(), lock_group(root if cpu else root / f"factual_{args.model}"):
        if args.mode == "pair_r4":
            build_paired_manifest(root, args.n_subjects)
        elif args.mode == "report":
            from locweak.phase2_r4_report import report
            report(root)
        else:
            from locweak.model_utils import gpu_memory_guard
            from locweak.phase1 import StudyOptions
            from locweak.phase2_r2 import R2FeasibilityRunner
            from locweak.phase2_r3 import reference_banks
            from run_phase0_smoke import load_model

            gpu_memory_guard(args.min_free_gib)
            cfg = assets.config()
            model, tok = load_model(cfg["models"][args.model])
            options = StudyOptions("phase2_r4", "factual", args.model, args.n_subjects, dataset="mbpp",
                                   safety_max_tokens=600)
            runner = R2FeasibilityRunner(model, tok, options, cfg)
            if args.mode == "screen_r4":
                screen_dev_r4(runner, root, args.model, args.max_scan)
            elif args.mode == "regress_r3":
                run_regress_r3(runner, args.model, root, reference_banks())
            else:
                run_confirm_model(runner, args.model, root, reference_banks())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
