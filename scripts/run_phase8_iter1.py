"""Phase 8 development-panel experiment."""

import argparse
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("task", choices=("probes", "score", "hook-verify", "analyze"))
    p.add_argument("--model", choices=("gpt-j-6b", "llama3.1", "qwen3-8B"))
    p.add_argument("--editor", choices=("rome", "alphaedit"))
    p.add_argument("--gpu", type=int)
    p.add_argument("--split", default="empirical")
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    a = p.parse_args(argv)
    if a.split not in ("calibration", "empirical"):
        raise ValueError("Forbidden Iteration 1 split")
    if a.task == "analyze":
        if a.split != "empirical" or (a.shard_idx, a.num_shards) != (0, 1):
            p.error("Analysis requires the complete empirical panel")
        from locweak.method_v8.analyze_iter1 import analyze

        return analyze(a.model, a.editor)
    if a.gpu is None or a.gpu < 0 or not a.model or (a.task != "probes" and not a.editor):
        p.error("Specify --gpu and --model, plus --editor for scoring or verification")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(a.gpu)
    from locweak.method_v8.runner import run

    return run(a.task, a.model, a.editor, a.split, a.shard_idx, a.num_shards)


if __name__ == "__main__":
    main()
