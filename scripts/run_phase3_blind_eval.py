#!/usr/bin/env python3
"""第三阶段封存盲评。筛查和执行必须显式授权解封。"""

import argparse
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("screen_factual", "pair_factual", "run_group", "report"), required=True)
    parser.add_argument("--gpu", type=int, choices=(4, 5))
    parser.add_argument("--model", choices=("llama3.1", "qwen3-8B"))
    parser.add_argument("--group")
    for task, n in (("factual", 40), ("safety", 30), ("code", 30)):
        parser.add_argument(f"--n-{task}", type=int, default=n)
    parser.add_argument("--max-scan", type=int, default=900)
    parser.add_argument("--min-free-gib", type=float, default=22)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/phase3_blind")
    parser.add_argument("--allow-sealed", action="store_true", help="授权本次正式盲评访问封存清单")
    args = parser.parse_args(argv)
    if args.mode != "report" and not args.allow_sealed:
        parser.error("正式盲评须显式指定 --allow-sealed")
    if min(args.n_factual, args.n_safety, args.n_code, args.max_scan, args.min_free_gib) <= 0:
        parser.error("样本数、筛查上限和显存下限须为正")
    if args.mode in ("screen_factual", "run_group"):
        if args.gpu is None:
            parser.error("模型阶段须指定物理显卡")
        os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

    from locweak import assets
    from locweak.phase3_eval import P3_GROUPS, build_factual_blind_manifest, run_blind_group, screen_factual_blind
    from run_phase2_feasibility import lock_group

    directory = args.output_dir
    if args.mode in ("pair_factual", "report"):
        with lock_group(directory):
            if args.mode == "pair_factual":
                build_factual_blind_manifest(directory, args.n_factual, allow_sealed=True)
            else:
                from locweak.phase3_report import report
                report(directory)
        return
    group = f"factual_{args.model}" if args.mode == "screen_factual" else args.group
    if group not in P3_GROUPS:
        parser.error("请指定有效筛查模型或实验组")
    task, model = group.split("_")
    if args.model and model != args.model:
        parser.error("实验组与模型不一致")

    from locweak.model_utils import gpu_memory_guard
    from locweak.phase1 import StudyOptions
    from locweak.phase2 import SafetyEndpoints
    from locweak.phase2_r3 import R3FeasibilityRunner, reference_banks
    from run_phase0_smoke import load_model

    with lock_group(directory / group):
        gpu_memory_guard(args.min_free_gib)
        cfg = assets.config()
        net, tok = load_model(cfg["models"][model])
        options = StudyOptions("phase3", task, model, getattr(args, f"n_{task}"), dataset="mbpp", safety_max_tokens=600)
        safety = None
        if task == "safety":
            safety = SafetyEndpoints(ROOT / "data/safeedit/raw/classifier", max_new_tokens=600)
            if safety.model is None:
                raise RuntimeError("安全盲评需要官方分类器")
        runner = R3FeasibilityRunner(net, tok, options, cfg, safety=safety)
        if args.mode == "screen_factual":
            screen_factual_blind(runner, directory, model, args.max_scan, allow_sealed=True)
        else:
            run_blind_group(runner, group, directory, reference_banks(), allow_sealed=True)


if __name__ == "__main__":
    main()
