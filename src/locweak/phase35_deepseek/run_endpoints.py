"""Freeze the complete policy-to-layer join, then evaluate its deduplicated union."""

import argparse
import fcntl
import json
import math
from collections import Counter, defaultdict
from time import perf_counter

from ..assets import read_json
from ..empirical.fast_eval import PreparedMMLUPanel
from ..empirical.metrics_v7 import compute_empirical_h
from ..phase4_utils import fingerprint, freeze, lock, save
from ..phase16_eval.datasets import evaluate_post_edit_unified, to_edit_request
from ..phase28_fixed.analyze_fixed_revision import DYNAMIC_KEYS, LGA_ALT
from ..phase28_fixed.common import CONTROLS, DYNAMIC, STATIC, family, opposite, rows
from ..phase28_fixed.run_missing_endpoints import checkpoint
from ..types import LocalizationResult
from .config import (
    ALL_DATASETS,
    BANK_IDS,
    DEPTH,
    EDITORS,
    FIXED_LAYERS,
    LGA,
    LOC,
    MODEL,
    MULTIBANK,
    MULTIBANK_DATASETS,
    P35_RESULTS_DIR,
    WILKE_CEILING,
    check_shard,
    checked_output,
    deterministic_random_layer,
    load_manifest,
    load_model,
    make_editors,
    valid_rows,
    verify_frozen_oprank,
)
from .run_external_locators import FIELDS

PLAN = P35_RESULTS_DIR / "endpoint_plan.json"
EP = P35_RESULTS_DIR / "endpoints"
SCHEDULE = EP / "assignment.json"


def external(ds, ids, digest):
    output = {cid: {} for cid in ids}
    for name, fields in FIELDS.items():
        seen = set()
        for path in sorted(LOC.glob(f"ext_{ds}_{name}_s*of*.jsonl")):
            marker = checked_output(path.with_suffix(".done"), digest)
            records = list(rows(path))
            if marker["n"] != len(records):
                raise ValueError(f"Truncated shard {path}")
            for r in records:
                cid = r["case_id"]
                if (
                    cid in seen
                    or r["manifest_hash"] != digest
                    or r["dataset"] != ds
                    or r["model"] != MODEL
                    or cid not in output
                ):
                    raise ValueError(f"Invalid external locator {path}/{cid}")
                seen.add(cid)
                output[cid].update({k: r[k] for k in fields})
        if seen != set(ids):
            raise ValueError(f"Incomplete {ds}/{name} coverage")
    return output


def policies(ds, ed, cid, ext, lga, op, mb):
    dynamic = op["picks"][ed][cid]
    static = op["original"]["mechanism"][ed]
    picks = {
        **ext,
        "Random": deterministic_random_layer(ds, ed, cid),
        "Fixed": FIXED_LAYERS[ed],
        "Uniform L5": 5,
        "Uniform L6": 6,
        "LGA": lga["lga_layer"],
        "ROS": dynamic["ROS-Unit-AllL"],
        STATIC: static[STATIC]["selected_layer"],
        DYNAMIC: dynamic["OpRank-AllL"],
    }
    if family(ds) == "cf_sealed":
        picks.update({LGA_ALT: lga["unfiltered_layer"], "L2": 2, "L7": 7})
    for suffix in CONTROLS:
        key = "Static-" + suffix
        picks[key] = static[key]["selected_layer"]
        picks["Dynamic-" + suffix] = dynamic[DYNAMIC_KEYS[suffix]]
    other = opposite(ed)
    if (
        picks["Static-SwappedRaw"] != op["original"]["editors"][other]["selected_layer"]
        or picks[STATIC] != op["original"]["editors"][ed]["selected_layer"]
        or picks["Dynamic-SwappedRaw"] != op["picks"][other][cid]["OpRank-AllL"]
    ):
        raise ValueError(f"Editor swap mismatch {ds}/{ed}/{cid}")
    if ds in MULTIBANK_DATASETS:
        for bid in BANK_IDS:
            picks[f"{STATIC}/{bid}"] = mb["banks"][bid]["editors"][ed]["selected_layer"]
            picks[f"{DYNAMIC}/{bid}"] = mb["same_bank_alll"][ed][bid][cid]
    if (
        any(type(v) is not int or not 0 <= v < DEPTH for v in picks.values())
        or picks["WilKE"] >= WILKE_CEILING
    ):
        raise ValueError(f"Invalid layer {ds}/{ed}/{cid}")
    return picks


def union_jobs(choices):
    return sorted(
        {
            (ds, ed, cid, layer)
            for ds, editors in choices.items()
            for ed, cases in editors.items()
            for cid, picks in cases.items()
            for layer in picks.values()
        }
    )


def build_plan(manifest):
    digest = fingerprint(manifest)
    lga = checked_output(LGA, digest)["datasets"]
    multi = checked_output(MULTIBANK, digest)["datasets"]
    choices = {}
    for ds in ALL_DATASETS:
        ids = manifest["datasets"][ds]["valid"]
        ext = external(ds, ids, digest)
        op = checked_output(LOC / f"oprank_ros_{ds}.json", digest)
        mb = multi.get(ds, {})
        if op["dataset"] != ds or any(
            set(op["picks"][ed]) != set(ids) for ed in EDITORS
        ):
            raise ValueError(f"Invalid locator coverage {ds}")
        if ds in MULTIBANK_DATASETS and (
            mb["bank0_parity_checked"] != 2 * len(ids)
            or mb["bank0_parity_mismatches"]
            or set(mb["banks"]) != set(BANK_IDS)
        ):
            raise ValueError(f"Incomplete multibank replay {ds}")
        choices[ds] = {
            ed: {cid: policies(ds, ed, cid, ext[cid], lga[ds], op, mb) for cid in ids}
            for ed in EDITORS
        }
    jobs = union_jobs(choices)
    counts = Counter(f"{ds}/{ed}" for ds, ed, _, _ in jobs)
    return {
        "manifest_hash": digest,
        "choices": choices,
        "jobs": [list(j) for j in jobs],
        "counts": dict(counts),
        "total": len(jobs),
    }


def balanced_shards(jobs, count, done=()):
    """Longest pending request first. Ties use the request key and shard index."""
    check_shard(0, count)
    groups = defaultdict(list)
    for job in sorted(set(map(tuple, jobs)) - set(done)):
        groups[job[:3]].append(job)
    shards = [[] for _ in range(count)]
    for key in sorted(groups, key=lambda k: (-len(groups[k]), k)):
        min(shards, key=len).extend(groups[key])
    return shards


def pins(manifest, plan):
    shared = {
        k: manifest[k]
        for k in ("model", "checkpoint_identity", "cov_sha256", "oprank_sha256")
    }
    return {
        ed: dict(
            **shared,
            hp_sha256=manifest["hp_sha256"][ed],
            manifest_hash=plan["manifest_hash"],
            plan_hash=fingerprint(plan),
        )
        for ed in EDITORS
    }


def validate_record(r, expected):
    if (
        any(r[k] != v for k, v in expected.items())
        or r["weight_restored"] is not True
        or not math.isfinite(r["delta_l2"])
        or not math.isfinite(r["h_score"])
        or r["n_mmlu_base_correct"] != 204
        or compute_empirical_h(r["eff"], r["gen"], r["loc"], r["kr"]) != r["h_score"]
    ):
        raise ValueError(f"Invalid or stale endpoint {r['case_id']}")


def read_done(plan, expected):
    allowed = set(map(tuple, plan["jobs"]))
    done = {}
    for path in EP.glob("ep_s*of*.jsonl"):
        for r in rows(path):
            key = (r["dataset"], r["editor"], r["case_id"], r["layer"])
            if key in done or key not in allowed:
                raise ValueError(f"Unexpected or duplicate endpoint {key}")
            validate_record(r, expected[key[1]])
            done[key] = r
    return done


def evaluate_one(job, row, model, tok, editor, panel, req, expected):
    ds, ed, cid, layer = job
    eval_row = dict(row, dataset="zsre") if ds == "zsre_confirm" else row
    with editor.edit(
        model,
        tok,
        req,
        LocalizationResult(ed, (layer,)),
        allow_zero=True,
        device_snapshot=True,
    ) as edit:
        start = perf_counter()
        vals = evaluate_post_edit_unified(
            model,
            tok,
            eval_row,
            row["base_correct_loc_indices"],
            base_loc_outputs=row["base_loc_outputs"],
        )
        kr, base_n, ret_n = panel.evaluate_kr(model, edited_layer=layer)
        h = compute_empirical_h(vals["eff"], vals["gen"], vals["loc"], kr)
        elapsed = perf_counter() - start
    if h is None:
        raise ValueError(f"Missing H {job}")
    result = dict(
        **expected,
        dataset=ds,
        editor=ed,
        case_id=cid,
        layer=layer,
        **vals,
        kr=kr,
        h_score=h,
        n_mmlu_base_correct=base_n,
        n_mmlu_retained=ret_n,
        delta_l2=edit.delta_l2,
        weight_restored=edit.weight_restored,
        edit_time_s=edit.cost.time_s,
        eval_time_s=elapsed,
    )
    validate_record(result, expected)
    return result


def execute(path, todo, manifest, expected, device):
    if not todo:
        return
    model, tok = load_model(device)
    panel = PreparedMMLUPanel(model, tok)
    if len(panel.base_correct_indices) != 204:
        raise ValueError("MMLU-Unseen-500 baseline changed")
    editors = make_editors()
    data = {
        (ds, r["case_id"]): r for ds in ALL_DATASETS for r in valid_rows(manifest, ds)
    }
    grouped, needed = defaultdict(list), defaultdict(list)
    for job in sorted(todo):
        grouped[job[-1]].append(job)
        needed[job[:3]].append(job[-1])
    requests = {}
    for (ds, ed, cid), layers in needed.items():
        req = to_edit_request(data[ds, cid])
        req.metadata[f"_w0_{ed}_cache"] = editors[ed].w0_cache(model, tok, req, layers)
        requests[ds, ed, cid] = req
    for layer in sorted(grouped):
        panel.prepare_layer(model, layer)
        for job in grouped[layer]:
            ds, ed, cid, _ = job
            record = evaluate_one(
                job,
                data[ds, cid],
                model,
                tok,
                editors[ed],
                panel,
                requests[job[:3]],
                expected[ed],
            )
            checkpoint(path, record)
        print(path.name, layer, len(grouped[layer]), flush=True)
    verify_frozen_oprank()


def run(plan_only, idx, count, device):
    check_shard(idx, count)
    manifest = load_manifest()
    plan = build_plan(manifest)
    freeze(PLAN, plan)
    expected = pins(manifest, plan)
    print(json.dumps(dict(**plan["counts"], total=plan["total"])), flush=True)
    # A planning pass may rebalance unfinished work between launches. Keep that
    # snapshot stable even if workers start sequentially or restart mid-run.
    path = EP / f"ep_s{idx}of{count}.jsonl"
    with lock(path.with_suffix(".lock")), (EP / "running.lock").open("a") as lease:
        with lock(SCHEDULE.with_suffix(".lock")):
            done = read_done(plan, expected)
            schedule = read_json(SCHEDULE) if SCHEDULE.exists() else None
            if plan_only or not schedule or schedule["count"] != count:
                fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
                schedule = {
                    "count": count,
                    "plan_hash": fingerprint(plan),
                    "shards": balanced_shards(plan["jobs"], count, done),
                }
                save(SCHEDULE, schedule)
            if schedule["plan_hash"] != fingerprint(plan):
                raise ValueError("Stale endpoint assignment")
            if plan_only:
                print("Pending by shard", list(map(len, schedule["shards"])))
                return
            fcntl.flock(lease, fcntl.LOCK_SH)
        todo = set(map(tuple, schedule["shards"][idx])) - done.keys()
        execute(path, todo, manifest, expected, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    run(args.plan_only, args.shard_idx, args.num_shards, args.device)
