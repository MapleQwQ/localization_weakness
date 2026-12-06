#!/usr/bin/env python3
"""Run one Phase 1 development job on physical GPU 4 or 5."""

import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def main(argv=None):
    # Parse the GPU selection before importing anything that imports PyTorch.
    cfg = json.loads((ROOT / "configs/models_and_tasks.json").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True,
                        choices=("layer_scan", "controlled", "sequential", "stability_cross"))
    parser.add_argument("--task", required=True, choices=cfg["tasks"])
    parser.add_argument("--model", choices=cfg["models"], help="defaults to the task's primary model")
    parser.add_argument("--gpu", type=int, choices=(4, 5), required=True)
    parser.add_argument("--min-free-gib", type=positive_int, default=22)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/phase1")
    parser.add_argument("--perturbation", choices=("C3", "D2"), default="C3")
    parser.add_argument("--dataset", choices=("humaneval", "mbpp"), default="humaneval")
    parser.add_argument("--max-cases", type=positive_int)
    parser.add_argument("--code-eval-n", type=positive_int, default=16)
    parser.add_argument("--seq-code-eval-n", type=positive_int, default=164)
    parser.add_argument("--safety-max-tokens", type=positive_int, default=192)
    parser.add_argument("--code-max-tokens", type=positive_int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--include-kn", action="store_true")
    parser.add_argument("--kn-n", type=positive_int, default=15)
    parser.add_argument("--methods", help="comma-separated sequential locator names")
    parser.add_argument("--checkpoints", default="10,25,50", help="comma-separated sequential checkpoints")
    args = parser.parse_args(argv)

    if args.stage == "sequential" and args.task == "code":
        parser.error("sequential editing supports factual and safety")
    if args.methods is not None and args.stage != "sequential":
        parser.error("--methods requires the sequential stage")
    if args.include_kn and (args.stage, args.task) != ("controlled", "factual"):
        parser.error("--include-kn requires controlled factual editing")
    try:
        checkpoints = tuple(positive_int(item) for item in args.checkpoints.split(","))
    except (ValueError, argparse.ArgumentTypeError) as exc:
        parser.error(f"invalid --checkpoints: {exc}")
    methods = tuple(item.strip() for item in args.methods.split(",")) if args.methods else None
    gpu = str(args.gpu)
    if os.environ.get("CUDA_VISIBLE_DEVICES", gpu) != gpu:
        parser.error(f"CUDA_VISIBLE_DEVICES must expose only physical GPU {gpu}")
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    from locweak.model_utils import gpu_memory_guard
    from locweak.phase1 import DEFAULT_CASES, SEQUENTIAL, TASKS, Phase1Runner, StudyOptions
    from run_phase0_smoke import load_model

    model_key = args.model or cfg["tasks"][args.task]["model"]
    max_cases = args.max_cases or DEFAULT_CASES[args.stage][TASKS.index(args.task)]
    if args.stage == "sequential":
        if max(checkpoints) > max_cases:
            parser.error("largest checkpoint exceeds --max-cases")
        if methods and not set(methods) <= set(SEQUENTIAL[args.task]):
            parser.error(f"choose --methods from {', '.join(SEQUENTIAL[args.task])}")
    options = StudyOptions(args.stage, args.task, model_key, max_cases, args.dataset,
                           args.perturbation, args.code_eval_n, args.seq_code_eval_n,
                           args.safety_max_tokens, args.code_max_tokens, args.seed)
    gpu_memory_guard(min_free_gib=args.min_free_gib)
    print(f"Phase 1 {args.stage}/{args.task}/{model_key} on GPU {gpu}", flush=True)
    model, tokenizer = load_model(cfg["models"][model_key])
    runner = Phase1Runner(model, tokenizer, options, cfg)
    directory = runner.run(args.output_dir, resume=args.resume, include_kn=args.include_kn,
                           kn_n=args.kn_n, methods=methods, checkpoints=checkpoints)
    print(directory, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
