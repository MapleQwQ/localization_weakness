"""One locked writer per physical shard, processing either the core or bonus plan."""

import argparse
import gc
import time
from collections import defaultdict
from pathlib import Path

import torch

from ..phase4_utils import lock
from ..phase28_fixed.run_missing_endpoints import checkpoint
from .plan_and_load import (
    DIRECTORIES,
    MODELS,
    check_device,
    checked_plan,
    r2,
    records,
    require,
    task_keys,
    validate_endpoint,
    verify_frozen_oprank_hash,
    yield_and_acquire_gpu,
)
from .run_parity_gate import Evaluator, compare, require_gate


def pending(tasks, folder, cache):
    batches = defaultdict(list)
    for task in tasks:
        keys = task_keys(task)
        ds, m, e, _, l = keys[0]
        path = folder / f"{ds}_{m}_{e}_L{l}_s{task['shard_id']}.jsonl"
        done = [validate_endpoint(r) for r in records(path)]
        require(
            len(done) == len(set(done)) and set(done) <= set(keys),
            f"Invalid resume {path}",
        )
        require(all(k not in cache for k in keys), f"Historical overlap {path}")
        todo = [k for k in keys if k not in done]
        if todo:
            batches[m].append((l, ds, e, path, todo))
    return batches


def run_model(m, batches, device, cache):
    ev = Evaluator(m, device)
    total = sum(len(t[-1]) for t in batches)
    start = time.monotonic()
    count = 0
    for layer, ds, e, path, todo in sorted(batches):
        refs = sorted(k for k in cache if k[:3] == (ds, m, e) and k[-1] == layer)[:2]
        for k in refs:
            compare(ev.evaluate(k), cache[k])
        for key in todo:
            rec = ev.evaluate(key)
            checkpoint(path, rec)
            count += 1
            if count % 50 == 0 or key == todo[-1]:
                eta = (time.monotonic() - start) * (total - count) / count / 60
                print(
                    f"{m}/{ds}/{e}/L{layer} {count}/{total} ETA {eta:.1f} min",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-id", type=int, choices=range(4), required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    shard = args.shard_id
    check_device(args.device, shard)
    verify_frozen_oprank_hash()
    path = args.plan.resolve()
    folder = args.out_dir.resolve()
    require(
        DIRECTORIES.get(path) == folder,
        "Use the matching isolated Exp 1 output directory",
    )
    plan = checked_plan(path)
    cache = r2.load_all_endpoints()
    require_gate(cache)
    with lock(folder / f"shard_{shard}.lock"):
        batches = pending(
            [t for t in plan["tasks"] if t["shard_id"] == shard], folder, cache
        )
        if not batches:
            return
        yield_and_acquire_gpu(args.device, min_free_gb=35.0)
        for m in MODELS:
            if m in batches:
                run_model(m, batches[m], args.device, cache)
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
