"""Build reproducible, disjoint plans without initializing CUDA."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from collections import Counter, defaultdict
from statistics import median

import numpy as np
import torch

from scripts.run_phase49_r3_analyses import _fit_quad_log
from scripts.run_phase49_r5_analyses import TEN_BANKS, load_eval_ids

from ..assets import ROOT, read_json
from ..empirical.metrics_v7 import compute_empirical_h
from ..phase4_utils import file_sha, fingerprint, save
from ..phase28_fixed.common import EDITORS, verify_frozen_oprank_hash
from ..phase36_deepseek_paper.analyze_evaluation import complete
from ..phase37_empirical_expansion import config as scan
from ..phase46_experiments.run_exp_b_locate import acquire_gpu
from ..phase48_experiments import analyze_phase48_round2 as r2

OUT = ROOT / "results/phase50_gpu/r1"
EXP1 = OUT / "exp1"
CORE = EXP1 / "missing_plan.json"
BONUS = EXP1 / "p2_bonus_plan.json"
MANIFEST = OUT / "manifest.json"
DIRECTORIES = {CORE: EXP1 / "missing_edits", BONUS: EXP1 / "p2_missing_edits"}
CORE_SHA = "68e416d3bc3af0b59a9b71a19fae4643c88dc5d4132cf3560428411570b369ac"
DS, LL, QW = MODELS = scan.MODELS
CF, ZS = DATASETS = ("cf_confirm", "zsre_confirm")
R, AE = EDITORS
LOCALIZERS = ("CT", "WilKE", "FiDAL-down@1")
PARITY = [
    (ds, m, e, f"{ds}_{cid}", 5 if e == R else 6)
    for ds, m, e, cid in (
        (CF, DS, R, 10019),
        (ZS, DS, R, 1056),
        (CF, DS, AE, 10019),
        (CF, LL, R, 10019),
        (ZS, LL, R, 100),
        (CF, LL, AE, 10133),
        (ZS, LL, AE, 100),
        (ZS, QW, R, 1018),
        (CF, QW, AE, 10133),
        (ZS, QW, AE, 1118),
    )
]
PINS = {
    **scan.p36.PINS,
    ROOT
    / "paper_ACL/acl.sty": "19dfeddc2c0e448f3926a0bef048a9db3f3611b46265b760caabd7ada4f361de",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_device(device, shard=None):
    visible = os.getenv("CUDA_VISIBLE_DEVICES", "").split(",")
    if (
        len(visible) != 1
        or visible[0] not in {"0", "1", "2", "3"}
        or device != "cuda:0"
    ):
        raise RuntimeError(
            "Expose exactly one physical GPU 0..3 and use --device cuda:0"
        )
    if shard is not None and visible != [str(shard)]:
        raise RuntimeError("Physical GPU must match --shard-id")


def yield_and_acquire_gpu(
    device: str = "cuda:0", min_free_gb: float = 35.0, wait_s: float = 12.0
):
    check_device(device)
    dummy = torch.zeros((1024,), device=device)
    del dummy
    torch.cuda.empty_cache()
    deadline = time.monotonic() + wait_s
    while torch.cuda.mem_get_info(device)[0] < min_free_gb * 1024**3:
        left = deadline - time.monotonic()
        if left <= 0:
            break
        time.sleep(min(2.0, left))
    acquire_gpu(device, min_free_gb=min_free_gb)


def provenance():
    verify_frozen_oprank_hash()
    for path, expected in PINS.items():
        require(file_sha(path) == expected, f"Frozen input changed: {path}")
    return {
        "frozen_hashes": {str(p.relative_to(ROOT)): h for p, h in PINS.items()},
        "emp100_sha256": file_sha(scan.MANIFEST),
        "sources": {
            str(p.relative_to(ROOT)): file_sha(p)
            for p in [
                scan.p36.empirical.DATA_DIR / "split_audit.json",
                *(scan.cov_dir(m) / "metadata.json" for m in MODELS),
                *(r2.OUT_DIR / f"exp1_raw_{m}.npz" for m in MODELS),
                ROOT / "data/phase16_formal/raw/zsre_test.json",
                ROOT / "data/phase16_formal/screening/screen_llama3.1.json",
                *(ROOT / f"data/phase21_oprank/prepared/{ds}.json" for ds in DATASETS),
                *(
                    ROOT / "src/locweak" / s
                    for s in (
                        "empirical/config.py",
                        "phase34_pilot/editors.py",
                        "editors/rome_editor.py",
                        "empirical/alphaedit_editor.py",
                        "phase16_eval/datasets.py",
                    )
                ),
            ]
        },
    }


def endpoint_key(r):
    return r["dataset"], r["model"], r["editor"], str(r["case_id"]), int(r["layer"])


def validate_endpoint(r):
    key = endpoint_key(r)
    vals = [r[k] for k in ("eff", "gen", "loc", "kr")]
    require(
        r["weight_restored"] is True
        and all(math.isfinite(x) and 0 <= x <= 1 for x in vals),
        key,
    )
    h = compute_empirical_h(*vals)
    require(
        h is not None and math.isfinite(r["h_score"]) and abs(h - r["h_score"]) <= 1e-9,
        key,
    )
    json.dumps(r, allow_nan=False)
    return key


def records(path):
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                yield json.loads(line)


def load_phase50_endpoints(include_p2: bool = True) -> dict:
    cache = r2.load_all_endpoints()
    for plan, folder in DIRECTORIES.items():
        if plan == BONUS and not include_p2:
            continue
        for path in sorted(folder.glob("*.jsonl")):
            for r in records(path):
                key = validate_endpoint(r)
                require(
                    key not in cache, f"Historical overlap or duplicate {path}: {key}"
                )
                cache[key] = r
    return cache


def controls():
    """Ten frozen banks. Quad uses the five-way mask, sqrt uses only the bare unit probe."""
    out = {}
    for m in MODELS:
        depth = scan.DEPTHS[m]
        mask = r2.cand_mask(depth, "C0_full")
        with np.load(r2.OUT_DIR / f"exp1_raw_{m}.npz") as data:
            for ds in DATASETS:
                for bid in TEN_BANKS:
                    prefix = f"{ds}__{bid}"
                    unit = data[f"{prefix}__unit_key_ts"].astype(float)
                    a = r2.build_control_arrays(data, prefix)
                    valid = np.logical_and.reduce(
                        [
                            np.isfinite(x).all(axis=2)
                            for x in (
                                unit,
                                a["ae_key_rome"],
                                a["ae_key_ae"],
                                a["ae_mean_scale"],
                                a["ae_full"],
                            )
                        ]
                    )
                    c = a["ae_c0"].astype(float)
                    mean = np.nanmean(
                        np.where(np.isfinite(c) & (c > 0), c, np.nan), axis=0
                    )
                    quad = unit * _fit_quad_log(mean, mask)[None, :, None]
                    quad[~valid] = np.nan
                    sqrt = unit * np.sqrt((np.arange(depth) + 1) / depth)[None, :, None]
                    for name, ts in (
                        ("quad", quad),
                        ("sqrt", sqrt),
                        (AE, a["ae_full"]),
                        (R, a["r_full"]),
                    ):
                        out[ds, m, bid, name] = r2.static_pick_from_ts(ts, mask)[
                            "selected_layer"
                        ]
    return out


def missing_sets(cache, choices, picks):
    _, eligible = load_eval_ids()
    gaps = defaultdict(set)
    for ds in DATASETS:
        for m in MODELS:
            ids = eligible[ds][m]
            for ed in EDITORS:
                ch = choices[m][ds][ed]
                supports = {
                    "O": {int(ch[i][method]) for i in ids for method in LOCALIZERS}
                }
                if ds == ZS:
                    supports["D"] = {
                        int(ch[i][f"OpRank/{b}"]) for i in ids for b in TEN_BANKS
                    }
                    supports["all"] = range(scan.DEPTHS[m])
                if ed == AE:
                    for name in ("quad", "sqrt"):
                        supports[name] = {picks[ds, m, b, name] for b in TEN_BANKS}
                for name, layers in supports.items():
                    keys = {(ds, m, ed, i, int(l)) for l in layers for i in ids}
                    gaps[ds, name].update(k for k in keys if k not in cache)
    core = (
        gaps[CF, "O"]
        | gaps[ZS, "O"]
        | gaps[CF, "quad"]
        | gaps[ZS, "quad"]
        | gaps[ZS, "D"]
    )
    zs = gaps[ZS, "all"] - core
    cf = gaps[CF, "sqrt"] - core
    require(
        (len(zs), len(cf)) == (555, 343) and not gaps[ZS, "sqrt"] - core,
        "Unexpected P2 gaps",
    )
    return core, zs | cf


def digest(keys):
    h = hashlib.sha256()
    for key in sorted(keys):
        h.update((json.dumps(list(key), separators=(",", ":")) + "\n").encode())
    return h.hexdigest()


def task_keys(task):
    return [
        (task["dataset"], task["model"], task["editor"], i, task["layer"])
        for i in task["case_ids"]
    ]


def plan_keys(plan):
    keys = [k for t in plan["tasks"] for k in task_keys(t)]
    require(
        len(set(keys)) == len(keys) == plan["total_endpoints"]
        and digest(keys) == plan["sha256"],
        "Invalid plan",
    )
    return set(keys)


def make_plan(keys, times, bonus=False):
    groups = defaultdict(list)
    for ds, m, e, i, l in sorted(keys):
        groups[ds, m, e, l].append(i)
    require(len(groups) == (5 if bonus else 111), "Task count changed")
    costs = {g: median(times[g]) for g in groups}
    loads = [0.0] * 4
    counts = [0] * 4
    tasks = []
    for g in sorted(groups, key=lambda g: (-costs[g] * len(groups[g]), g)):
        ds, m, e, l = g
        parts = defaultdict(list)
        if bonus:
            for i in groups[g]:
                shard = min(range(4), key=loads.__getitem__)
                parts[shard].append(i)
                loads[shard] += costs[g]
        else:
            shard = min((2, 3) if m == QW else (0, 1), key=loads.__getitem__)
            parts[shard] = groups[g]
            loads[shard] += len(groups[g]) * costs[g]
        for s, ids in sorted(parts.items()):
            tasks.append(
                {
                    "dataset": ds,
                    "model": m,
                    "editor": e,
                    "layer": l,
                    "case_ids": ids,
                    "shard_id": s,
                    "median_seconds": costs[g],
                }
            )
            counts[s] += len(ids)
    return {
        "total_endpoints": len(keys),
        "sha256": digest(keys),
        "shard_totals": counts,
        "estimated_minutes": [round(v / 60, 2) for v in loads],
        "datasets": dict(Counter(k[0] for k in sorted(keys))),
        "tasks": tasks,
    }


def checked_plan(path):
    manifest = read_json(MANIFEST)
    require(manifest["provenance"] == provenance(), "Input provenance changed")
    plan = read_json(path)
    require(
        fingerprint(plan) == manifest["plans"][path.name]["fingerprint"],
        "Plan or sharding changed",
    )
    plan_keys(plan)
    if path == CORE:
        require(plan["sha256"] == CORE_SHA, "Unexpected core digest")
    return plan


def parity_targets(cache):
    fields = (
        "h_score",
        "eff",
        "gen",
        "loc",
        "kr",
        "n_loc_base_correct",
        "n_loc_retained",
        "n_mmlu_base_correct",
        "n_mmlu_retained",
    )
    return [{"key": list(k), **{f: cache[k][f] for f in fields}} for k in PARITY]


def build_plans():
    pins = provenance()
    cache = r2.load_all_endpoints()
    require(len(cache) == 126217, "Historical cache changed")
    core, bonus = missing_sets(cache, complete()[0], controls())
    if len(core) != 17676 or digest(core) != CORE_SHA:
        raise AssertionError((len(core), digest(core)))
    times = defaultdict(list)
    for (ds, m, e, _, l), r in cache.items():
        if (
            ds in DATASETS
            and e in EDITORS
            and "edit_time_s" in r
            and "eval_time_s" in r
        ):
            times[ds, m, e, l].append(r["edit_time_s"] + r["eval_time_s"])
    require(
        sum(map(len, times.values())) == 49718, "Historical timing coverage changed"
    )
    plans = {CORE: make_plan(core, times), BONUS: make_plan(bonus, times, True)}
    summary = {}
    for path, plan in plans.items():
        plan_keys(plan)
        summary[path.name] = {k: v for k, v in plan.items() if k != "tasks"}
        summary[path.name]["fingerprint"] = fingerprint(plan)
        save(path, plan)
    save(
        MANIFEST,
        {
            "provenance": pins,
            "plans": summary,
            "historical_count": len(cache),
            "parity": parity_targets(cache),
        },
    )
    print(
        f"core_total={len(core)} plan_sha256={digest(core)} p2_total={len(bonus)} (555 ZsRE + 343 CF)"
    )
    for p, v in plans.items():
        print(p.name, v["shard_totals"], v["estimated_minutes"], "minutes")


if __name__ == "__main__":
    build_plans()
