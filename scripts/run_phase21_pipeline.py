#!/usr/bin/env python3
"""Multi-GPU orchestrator (GPUs 4, 5, 6, 7) for Phase 21 OpRank M1 + M2 + Unified Efficiency."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import os
from pathlib import Path
import queue
import subprocess
import sys
from time import perf_counter

ROOT = Path("/data0/shuhanliu/code/localization_weakness")
PY = "/home/shuhanliu/miniconda3/envs/EasyEdit/bin/python"
LOG_DIR = ROOT / "results/phase21_oprank/logs"
MODELS = ("gpt-j-6b", "llama3.1", "qwen3-8B")
M1_DATASETS = ("wiki_cf", "wiki_recent", "zsre", "cf_sealed")
M2_DATASETS = ("cf_confirm", "zsre_confirm")


def run_job_queue(jobs: list[tuple[str, list[str]]], gpus: list[int]) -> list[tuple[str, int, float]]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    gpu_q: queue.Queue[int] = queue.Queue()
    for g in gpus:
        gpu_q.put(g)

    def _worker(name: str, cmd: list[str]) -> tuple[str, int, float]:
        gpu = gpu_q.get()
        t0 = perf_counter()
        log_path = LOG_DIR / f"{name}.log"
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        env["PYTHONPATH"] = str(ROOT / "src")
        env["PYTHONUNBUFFERED"] = "1"
        try:
            with log_path.open("w") as fh:
                proc = subprocess.run(cmd, cwd=str(ROOT), env=env, stdout=fh, stderr=subprocess.STDOUT)
            dt = perf_counter() - t0
            print(f"[gpu{gpu}] {name}: rc={proc.returncode} ({dt/60:.1f}m)", flush=True)
            return (name, proc.returncode, dt)
        finally:
            gpu_q.put(gpu)

    results = []
    with ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = [ex.submit(_worker, n, c) for n, c in jobs]
        for f in as_completed(futs):
            results.append(f.result())
    return results


def build_stage_jobs(stage: str) -> list[tuple[str, list[str]]]:
    jobs: list[tuple[str, list[str]]] = []
    if stage == "stage1_loc_eff":
        # First run oprank_all for all 3 models (all 6 datasets)
        for m in MODELS:
            jobs.append((f"oprank_all_{m}", [PY, "-B", "-m", "locweak.phase21_oprank.run_m1_m2_locators", "--mode", "oprank_all", "--model", m, "--device", "cuda:0"]))
    elif stage == "stage1_eff":
        # Dedicated 1-model-per-GPU unified efficiency benchmark (exact same 20 WikiCF requests)
        for m in MODELS:
            jobs.append((f"unified_eff_{m}", [PY, "-B", "-m", "locweak.phase21_oprank.run_unified_efficiency", "--model", m, "--device", "cuda:0"]))
    elif stage == "stage2_m1_and_m2ext":
        # M1 diff endpoints (reuses all 47,041 Phase 17 endpoints!)
        for ds in M1_DATASETS:
            for m in MODELS:
                for ed in ("rome", "alphaedit", "r_rome"):
                    jobs.append((f"m1ep_{ds}_{m}_{ed}", [PY, "-B", "-m", "locweak.phase21_oprank.run_m1_m2_endpoints", "--model", m, "--dataset", ds, "--editor", ed, "--device", "cuda:0"]))
        # M2 external locators (sharded for load balance across 4 GPUs)
        for ds in M2_DATASETS:
            for m in MODELS:
                for loc, nsh in (("ct", 1), ("fidal", 2), ("wilke", 2)):
                    for s in range(nsh):
                        jobs.append((
                            f"m2ext_{ds}_{m}_{loc}_s{s}of{nsh}",
                            [PY, "-B", "-m", "locweak.phase21_oprank.run_m1_m2_locators", "--mode", "m2_external", "--model", m, "--dataset", ds, "--locator", loc, "--device", "cuda:0", "--shard-idx", str(s), "--num-shards", str(nsh)],
                        ))
    elif stage == "stage3_m2_ep":
        # M2 endpoints (2 shards per job across 4 GPUs -> 36 balanced jobs)
        for ds in M2_DATASETS:
            for m in MODELS:
                for ed in ("rome", "alphaedit", "r_rome"):
                    nsh = 2 if ed in ("rome", "alphaedit") else 1
                    for s in range(nsh):
                        jobs.append((
                            f"m2ep_{ds}_{m}_{ed}_s{s}of{nsh}",
                            [PY, "-B", "-m", "locweak.phase21_oprank.run_m1_m2_endpoints", "--model", m, "--dataset", ds, "--editor", ed, "--device", "cuda:0", "--shard", str(s), "--shards", str(nsh)],
                        ))
    else:
        raise ValueError(f"Unknown stage {stage}")
    return jobs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=("stage1_loc_eff", "stage1_eff", "stage2_m1_and_m2ext", "stage3_m2_ep"))
    ap.add_argument("--gpus", default="4,5,6,7")
    args = ap.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()]
    jobs = build_stage_jobs(args.stage)
    print(f"=== Phase 21 {args.stage}: {len(jobs)} jobs on GPUs {gpus} ===", flush=True)
    t0 = perf_counter()
    res = run_job_queue(jobs, gpus)
    failed = [(n, rc) for n, rc, _ in res if rc != 0]
    print(f"=== Done {args.stage} in {(perf_counter()-t0)/60:.1f}m | ok={len(res)-len(failed)}/{len(res)} | failed={failed} ===", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
