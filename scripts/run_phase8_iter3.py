"""Run the frozen third iteration on empirical requests."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=["siblings", "score", "analyze", "overlap-audit"])
    p.add_argument("--split", default="empirical")
    p.add_argument("--gpu", default="4", choices=list("4567"))
    p.add_argument("--model", choices=["gpt-j-6b", "llama3.1", "qwen3-8B"])
    p.add_argument("--editor", choices=["rome", "alphaedit"])
    a = p.parse_args(argv)
    if a.split != "empirical":
        raise ValueError(f"Forbidden split {a.split!r}")
    os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu
    if a.task == "analyze":
        from locweak.method_v8.analyze_iter3 import analyze

        return analyze()
    if not a.model or (a.task == "score" and not a.editor):
        p.error("Specify model and, for scoring, editor")
    if a.task == "overlap-audit":
        from locweak.method_v8.analyze_iter3 import overlap

        return overlap(a.model)
    from locweak.method_v8 import iter3_runner as runner

    return (
        runner.siblings(a.model)
        if a.task == "siblings"
        else runner.score(a.model, a.editor)
    )


if __name__ == "__main__":
    main()
