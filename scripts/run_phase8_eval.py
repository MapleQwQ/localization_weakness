"""Run an official Phase 8 task after independent review of the frozen implementation."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="task", required=True)
    for task in (
        "audit-split",
        "scan",
        "baselines",
        "siblings",
        "oprank",
        "efficiency",
        "analyze",
    ):
        sub = subs.add_parser(task)
        if task in ("audit-split", "analyze"):
            continue
        sub.add_argument("--gpu", required=True, type=int)
        sub.add_argument(
            "--model", required=True, choices=("gpt-j-6b", "llama3.1", "qwen3-8B")
        )
        if task in ("scan", "oprank", "efficiency"):
            sub.add_argument("--editor", required=True, choices=("rome", "alphaedit"))
        if task in ("scan", "baselines"):
            sub.add_argument("--shard-idx", type=int, default=0)
            sub.add_argument("--num-shards", type=int, default=1)
    args = parser.parse_args(argv)
    if args.task == "audit-split":
        from locweak.eval_v8.protocol import audit_holdout_split

        return audit_holdout_split()
    if args.task == "analyze":
        from locweak.eval_v8.analyze_eval import analyze_eval

        return analyze_eval()
    if args.gpu < 0:
        parser.error("Expected a nonnegative physical GPU index")
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    if args.task in ("scan", "baselines"):
        if not 0 <= args.shard_idx < args.num_shards:
            parser.error("Invalid shard index or count")
        from locweak.eval_v8.scan_runner import scan, baselines

        if args.task == "scan":
            return scan(args.model, args.editor, args.shard_idx, args.num_shards)
        return baselines(args.model, args.shard_idx, args.num_shards)
    if args.task == "efficiency":
        from locweak.eval_v8.efficiency import benchmark

        return benchmark(args.model, args.editor, args.gpu)
    from locweak.eval_v8.oprank_runner import siblings, score

    if args.task == "siblings":
        return siblings(args.model)
    return score(args.model, args.editor)


if __name__ == "__main__":
    main()
