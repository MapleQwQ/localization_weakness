"""Phase 7 launchers parse device binding before importing any ML dependency."""

import argparse
import os
import sys
from pathlib import Path

TAGS = ("gpt-j-6b", "llama3.1", "qwen3-8B")


def main(task):
    parser = argparse.ArgumentParser(description=f"Phase 7 {task.replace('_', ' ')}")
    if task != "analyze":
        parser.add_argument("--gpu", type=int)
        if task in ("pilot", "prepare_splits"):
            parser.add_argument("--models", nargs="+", choices=TAGS, default=TAGS)
        else:
            parser.add_argument("--model", choices=TAGS, required=True)
    if task == "prepare_splits":
        parser.add_argument("--max-scan-candidates", type=int)
        parser.add_argument("--batch-size", type=int, default=32)
    if task == "build_cov":
        parser.add_argument("--ridge", type=float, default=0.01)
        parser.add_argument("--nullspace-threshold", type=float, default=0.02)
        parser.add_argument("--batch-size", type=int, default=16)
        parser.add_argument("--chunk-layers", type=int, default=4)
    if task == "pilot":
        parser.add_argument("--layers", nargs="+", type=int, default=[0, 5, 10, 15, -1])
        parser.add_argument("--n-cases", type=int, default=3)
    if task in ("scan", "locators"):
        parser.add_argument("--split", choices=("calibration", "empirical"), required=True)
        parser.add_argument("--shard-id", type=int, default=0)
        parser.add_argument("--num-shards", type=int, default=1)
    if task in ("scan", "short_probe"):
        parser.add_argument("--editor", choices=("rome", "alphaedit"), required=True)
        parser.add_argument("--config-json", type=Path, help="JSON object of frozen editor dataclass fields")
    if task == "scan":
        parser.add_argument("--case-start", type=int, default=0)
        parser.add_argument("--case-end", type=int, default=-1)
        parser.add_argument("--layer-mod", type=int, default=1)
        parser.add_argument("--layer-rem", type=int, default=0)
        parser.add_argument("--batch-size", type=int, default=64)
    if task == "locators":
        choices = ("ct", "wilke", "fidal", "lga")
        parser.add_argument("--locators", nargs="+", choices=choices, default=choices)
    if task == "short_probe":
        parser.add_argument("--n-cases", type=int, default=10)
        parser.add_argument("--probe-steps", type=int, default=7)
    args = vars(parser.parse_args())
    gpu = args.pop("gpu", None)
    if gpu is not None:
        if gpu < 0:
            parser.error("--gpu must be a nonnegative device index")
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    if task == "analyze":
        from locweak.empirical.analysis import analyze

        return analyze()
    if task == "prepare_splits":
        from locweak.empirical.splits import prepare

        return prepare(**args)
    if task == "pilot":
        from locweak.empirical.runner import pilot

        return pilot(args.pop("models"), **args)
    from locweak.empirical.config import RESULTS_DIR, load_model_bf16

    tag = args.pop("model")
    model, tok, meta = load_model_bf16(tag)
    if task == "build_cov":
        from locweak.empirical.covariance import build_or_load_cov_and_nullspace

        return build_or_load_cov_and_nullspace(model, tok, tag, RESULTS_DIR / "cov_cache", **args)
    from locweak.empirical.runner import locators, scan

    if task == "locators":
        return locators(model, tok, meta, methods=args.pop("locators"), **args)
    return scan(model, tok, meta, args.pop("editor"), args.pop("split", "empirical"), **args)
