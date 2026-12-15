"""Run the frozen Phase 8 Iteration 2 development-panel experiment."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["siblings", "score", "analyze", "overlap-audit"])
    p.add_argument("--gpu", default="0", help="CUDA device or comma-separated devices")
    p.add_argument("--model", choices=["gpt-j-6b", "llama3.1", "qwen3-8B"])
    p.add_argument("--editor", choices=["rome", "alphaedit"])
    p.add_argument("--split", default="empirical")
    a = p.parse_args(argv)
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    from locweak.method_v8.data import guard

    guard(a.split)
    if a.task in ("analyze", "score") and a.split != "empirical":
        p.error("Scoring and analysis require empirical caches")
    if a.task == "analyze":
        from locweak.method_v8.analyze_iter2 import analyze

        return analyze()
    if not a.model or (a.task == "score" and not a.editor):
        p.error("Specify --model and, for scoring, --editor")
    if a.task == "overlap-audit":
        from locweak.method_v8.analyze_iter2 import overlap

        return overlap(a.model, a.split)
    from locweak.method_v8 import iter2_runner

    return (
        iter2_runner.siblings(a.model, a.split)
        if a.task == "siblings"
        else iter2_runner.score(a.model, a.editor)
    )


if __name__ == "__main__":
    main()
