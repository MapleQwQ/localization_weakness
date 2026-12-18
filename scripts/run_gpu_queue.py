#!/usr/bin/env python3
"""Simple 4-GPU work-stealing queue runner with per-job logs and fail-fast reporting."""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="4,5,6,7")
    ap.add_argument("--jobs", required=True, help="JSON file containing list of {name, cmd} dicts")
    ap.add_argument("--log-dir", required=True)
    args = ap.parse_args()

    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    jobs = deque(json.loads(Path(args.jobs).read_text()))
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    total = len(jobs)

    base_env = os.environ.copy()
    base_env.update(
        {
            "PYTHONPATH": "src",
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
    )

    running: dict[str, tuple[dict, subprocess.Popen, object, float]] = {}
    failed: list[tuple[str, int]] = []
    done = 0
    t_start = time.time()

    try:
        while jobs or running:
            # Launch on any free GPU
            for g in gpus:
                if g not in running and jobs:
                    job = jobs.popleft()
                    env = dict(base_env)
                    env["CUDA_VISIBLE_DEVICES"] = g
                    log_path = log_dir / f"{job['name']}.log"
                    fh = log_path.open("w", encoding="utf-8")
                    proc = subprocess.Popen(job["cmd"], env=env, stdout=fh, stderr=subprocess.STDOUT)
                    running[g] = (job, proc, fh, time.time())
                    print(f"[gpu{g}] START {job['name']} ({done}/{total} done, {len(jobs)} queued)", flush=True)

            time.sleep(2.0)
            finished_gpus = []
            for g, (job, proc, fh, jt0) in running.items():
                rc = proc.poll()
                if rc is not None:
                    fh.close()
                    dt = time.time() - jt0
                    done += 1
                    status = "OK" if rc == 0 else f"FAIL(rc={rc})"
                    print(
                        f"[gpu{g}] {status} {job['name']} in {dt:.1f}s ({done}/{total} done, elapsed {(time.time()-t_start)/60:.1f}m)",
                        flush=True,
                    )
                    if rc != 0:
                        failed.append((job["name"], rc))
                    finished_gpus.append(g)
            for g in finished_gpus:
                del running[g]
    except KeyboardInterrupt:
        for _, (_, proc, fh, _) in running.items():
            proc.terminate()
            fh.close()
        raise

    if failed:
        print(f"[queue] FAILED {len(failed)}/{total} jobs: {failed}", flush=True)
        sys.exit(1)
    print(f"[queue] ALL {total} jobs completed in {(time.time()-t_start)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
