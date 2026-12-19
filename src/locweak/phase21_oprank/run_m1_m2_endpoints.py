"""Phase 21 M1 diff endpoints (reusing all 47,041 Phase 17 endpoints) + M2 independent confirmatory endpoints.

Outer loop = layer so PreparedMMLUPanel.prepare_layer(model, layer) runs ONCE per layer.
Strictly verifies WeightGuard restoration after every single edit; resumable & load-balanced.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from ..dsv_prod.registry import ROOT
from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..empirical.fast_eval import PreparedMMLUPanel
from ..empirical.metrics_v7 import compute_empirical_h
from ..phase16_eval.datasets import ALL_DATASETS as M1_DATASETS, evaluate_post_edit_unified, to_edit_request
from ..phase16_eval.run_cal import CAL_OUT_DIR, _make_editor
from ..phase16_eval.run_endpoints import EP_OUT_DIR as P16_EP_DIR
from ..phase16_eval.screen_knowedit import ensure_gpu_ready
from ..types import LocalizationResult
from .prepare_m2_splits import P21_OUT_DIR
from .run_m1_m2_locators import ALL_P21_DATASETS, LOC_DIR, M2_DATASETS, load_dataset_payload

P21_EP_DIR = P21_OUT_DIR / "endpoints"


def deterministic_random_layer(dataset: str, tag: str, editor: str, case_id: str, depth: int) -> int:
    h = hashlib.sha256(f"Phase21-Random-v1|{dataset}|{tag}|{editor}|{case_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") % depth


def _cal_source_dataset(dataset: str) -> str:
    if dataset == "cf_confirm":
        return "cf_sealed"
    if dataset == "zsre_confirm":
        return "zsre"
    return dataset


def load_p21_plans(dataset: str, tag: str, editor: str) -> tuple[dict[str, dict[str, int | None]], dict[str, set[int]]]:
    """Build complete locator plans and exact required (case_id, layer) union for M1 or M2."""
    depth = PHASE7_MODELS[tag].depth
    payload = load_dataset_payload(dataset)
    test_rows = payload["test"]

    cal_ds = _cal_source_dataset(dataset)
    static = json.loads((CAL_OUT_DIR / "static_picks.json").read_text())["models"][tag][cal_ds]
    ed_static = static["editors"][editor]
    sf_l = int(ed_static["strong_fixed_layer"])
    nat_l = int(ed_static["native_layer"])
    lga_l = int(static["lga_layer"])

    # Load frozen OpRank + 5 ablations + OpRank-Static + ROS
    op_by_id: dict[str, dict] = {}
    with (LOC_DIR / f"oprank_{dataset}_{tag}.jsonl").open() as fh:
        for ln in fh:
            if ln.strip():
                r = json.loads(ln)
                op_by_id[str(r["case_id"])] = r["editors"][editor]["picks"]

    # Post-hoc test-set modal layer (diagnostic only)
    op_picks_all = [int(op_by_id[str(r["case_id"])]["OpRank-AllL"]) for r in test_rows if op_by_id[str(r["case_id"])]["OpRank-AllL"] is not None]
    op_modal_l = min(Counter(op_picks_all), key=lambda l: (-Counter(op_picks_all)[l], l)) if op_picks_all else nat_l

    ros_picks_all = [int(op_by_id[str(r["case_id"])]["ROS-Unit-AllL"]) for r in test_rows if op_by_id[str(r["case_id"])]["ROS-Unit-AllL"] is not None]
    ros_modal_l = min(Counter(ros_picks_all), key=lambda l: (-Counter(ros_picks_all)[l], l)) if ros_picks_all else nat_l

    # Load M2 external locators if M2 dataset
    ext_ct: dict[str, int] = {}
    ext_fid: dict[str, dict[str, int]] = {}
    ext_wil: dict[str, int] = {}
    if dataset in M2_DATASETS:
        for p in sorted(LOC_DIR.glob(f"ext_{dataset}_{tag}_ct_s*.jsonl")):
            for ln in p.read_text().splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    ext_ct[str(d["case_id"])] = int(d["CT"])
        for p in sorted(LOC_DIR.glob(f"ext_{dataset}_{tag}_fidal_s*.jsonl")):
            for ln in p.read_text().splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    ext_fid[str(d["case_id"])] = {"FiDAL-down@1": int(d["FiDAL-down@1"]), "FiDAL-all@1": int(d["FiDAL-all@1"])}
        for p in sorted(LOC_DIR.glob(f"ext_{dataset}_{tag}_wilke_s*.jsonl")):
            for ln in p.read_text().splitlines():
                if ln.strip():
                    d = json.loads(ln)
                    ext_wil[str(d["case_id"])] = int(d["WilKE"])

    # Collect full stratum support for exact Conditional Layer Swap & ordinary within-stratum permutation
    stratum_op_layers: dict[str, set[int]] = defaultdict(set)
    stratum_ros_layers: dict[str, set[int]] = defaultdict(set)
    stratum_counts: Counter = Counter()
    for row in test_rows:
        cid = str(row["case_id"])
        st = str(row.get("relation_id", dataset))
        stratum_counts[st] += 1
        ol = op_by_id[cid]["OpRank-AllL"]
        rl = op_by_id[cid]["ROS-Unit-AllL"]
        if ol is not None:
            stratum_op_layers[st].add(int(ol))
        if rl is not None:
            stratum_ros_layers[st].add(int(rl))

    plans: dict[str, dict[str, int | None]] = {}
    required: dict[str, set[int]] = {}
    for row in test_rows:
        cid = str(row["case_id"])
        st = str(row.get("relation_id", dataset))
        p: dict[str, int | None] = {
            "Strong-Fixed": sf_l,
            "Native": nat_l,
            "LGA": lga_l,
            "Random": deterministic_random_layer(dataset, tag, editor, cid, depth),
            "OpRank-Modal-Static": op_modal_l,
            "ROS-Modal-Static": ros_modal_l,
        }
        for mname, lval in op_by_id[cid].items():
            p[mname] = int(lval) if lval is not None else None
        if dataset in M2_DATASETS:
            if cid in ext_ct:
                p["CT"] = ext_ct[cid]
            if cid in ext_fid:
                p["FiDAL-down@1"] = ext_fid[cid]["FiDAL-down@1"]
                p["FiDAL-all@1"] = ext_fid[cid]["FiDAL-all@1"]
            if cid in ext_wil:
                p["WilKE"] = ext_wil[cid]

        plans[cid] = p
        req_layers = {int(v) for v in p.values() if v is not None}
        if any(v is None for v in p.values()):
            req_layers.add(nat_l)

        # Exact permutation & conditional-swap support on primary editors (ROME, AlphaEdit)
        if editor in ("rome", "alphaedit") and stratum_counts[st] >= 2:
            req_layers.update(stratum_op_layers[st])
            if dataset in M2_DATASETS:
                req_layers.update(stratum_ros_layers[st])
        required[cid] = req_layers

    return plans, required


def _load_done_endpoints(dataset: str, tag: str, editor: str) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    # Reuse 100% of existing Phase 17 endpoints for M1 datasets!
    if dataset in M1_DATASETS and P16_EP_DIR.exists():
        for p in sorted(P16_EP_DIR.glob(f"ep_{dataset}_{tag}_{editor}_s*.jsonl")):
            for ln in p.read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    done.add((str(r["case_id"]), int(r["layer"])))
    # Also load any Phase 21 endpoints already written
    if P21_EP_DIR.exists():
        for p in sorted(P21_EP_DIR.glob(f"ep_{dataset}_{tag}_{editor}_s*.jsonl")):
            for ln in p.read_text().splitlines():
                if ln.strip():
                    r = json.loads(ln)
                    done.add((str(r["case_id"]), int(r["layer"])))
    return done


def run_endpoints(
    tag: str,
    dataset: str,
    editor_name: str,
    device: str,
    shard: int = 0,
    shards: int = 1,
) -> None:
    P21_EP_DIR.mkdir(parents=True, exist_ok=True)
    out_path = P21_EP_DIR / f"ep_{dataset}_{tag}_{editor_name}_s{shard}of{shards}.jsonl"

    payload = load_dataset_payload(dataset)
    test_rows = {str(r["case_id"]): r for r in payload["test"]}
    _, required = load_p21_plans(dataset, tag, editor_name)

    all_done = _load_done_endpoints(dataset, tag, editor_name)
    ordered_cids = sorted(test_rows)
    my_cids = {cid for idx, cid in enumerate(ordered_cids) if idx % shards == shard}

    by_layer: dict[int, list[str]] = defaultdict(list)
    total_todo = 0
    for cid in sorted(my_cids):
        for l in sorted(required[cid]):
            if (cid, l) not in all_done:
                by_layer[l].append(cid)
                total_todo += 1

    if total_todo == 0:
        print(f"[skip] p21 ep {dataset}/{tag}/{editor_name} s{shard}/{shards} already complete", flush=True)
        return

    ensure_gpu_ready(device, min_free_gb=25.0)
    t0 = perf_counter()
    model, tok, _ = load_model_bf16(tag, device_map={"": device})
    editor = _make_editor(tag, editor_name)
    panel = PreparedMMLUPanel(model, tok)

    reqs: dict[str, object] = {}
    cache_key = "_w0_alphaedit_cache" if editor_name == "alphaedit" else "_w0_rome_cache"
    for cid in sorted(my_cids):
        needed = sorted(l for l in required[cid] if (cid, l) not in all_done)
        if not needed:
            continue
        req = to_edit_request(test_rows[cid])
        req.metadata[cache_key] = editor.w0_cache(model, tok, req, needed)
        reqs[cid] = req

    completed = 0
    with out_path.open("a", encoding="utf-8") as fh:
        for layer in sorted(by_layer):
            cids = by_layer[layer]
            panel.prepare_layer(model, layer)
            for cid in cids:
                row = test_rows[cid]
                eval_row = {**row, "dataset": "zsre"} if dataset == "zsre_confirm" else row
                req = reqs[cid]
                loc_idx = row["base_correct_loc_indices"][tag]
                location = LocalizationResult(editor_name, (layer,))
                with editor.edit(model, tok, req, location, allow_zero=True, device_snapshot=True) as edit:
                    ev_t0 = perf_counter()
                    vals = evaluate_post_edit_unified(
                        model, tok, eval_row, loc_idx,
                        base_loc_outputs=(row.get("base_loc_outputs") or {}).get(tag),
                    )
                    kr, base_n, ret_n = panel.evaluate_kr(model, edited_layer=layer)
                    h_score = compute_empirical_h(vals["eff"], vals["gen"], vals["loc"], kr)
                    ev_s = perf_counter() - ev_t0
                if not edit.weight_restored:
                    raise AssertionError(f"Weight restoration failed on {dataset}/{tag}/{editor_name}/{cid}/L{layer}")
                rec = {
                    "dataset": dataset,
                    "model": tag,
                    "editor": editor_name,
                    "case_id": cid,
                    "layer": layer,
                    "h_score": h_score,
                    "kr": kr,
                    "n_mmlu_base_correct": base_n,
                    "n_mmlu_retained": ret_n,
                    "edit_time_s": edit.cost.time_s,
                    "eval_time_s": ev_s,
                    "param_update_norm": edit.delta_l2,
                    **vals,
                }
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                completed += 1
            print(
                f"[p21 ep] {dataset}/{tag}/{editor_name} s{shard}/{shards} L{layer} done ({completed}/{total_todo}, {perf_counter()-t0:.1f}s)",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(PHASE7_MODELS.keys()), required=True)
    ap.add_argument("--dataset", choices=ALL_P21_DATASETS, required=True)
    ap.add_argument("--editor", choices=("rome", "alphaedit", "r_rome"), required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    run_endpoints(args.model, args.dataset, args.editor, args.device, args.shard, args.shards)


if __name__ == "__main__":
    main()
