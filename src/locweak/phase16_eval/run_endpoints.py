"""Phase 17 Stage 3: Exact paired endpoint execution on the union of selected layers
+ ROS-Modal-Static + exact ordinary-permutation support.

Outer loop = layer so PreparedMMLUPanel.prepare_layer(model, layer) runs ONCE per layer.
Strictly verifies WeightGuard restoration after every single edit, supports per-(case_id, layer)
checkpoint/resume, and load-balanced multi-GPU sharding.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch

from ..dsv_prod.registry import ROOT
from ..empirical.config import PHASE7_MODELS, load_model_bf16
from ..empirical.fast_eval import PreparedMMLUPanel, compute_target_nll
from ..empirical.metrics_v7 import compute_empirical_h
from ..phase4_utils import atomic_write
from ..types import LocalizationResult
from .datasets import ALL_DATASETS, PREP_DIR, evaluate_post_edit_unified, to_edit_request
from .run_cal import CAL_OUT_DIR, NATIVE_LAYER, _make_editor
from .run_locators import LOC_OUT_DIR
from .screen_knowedit import ensure_gpu_ready

EP_OUT_DIR = ROOT / "results/phase16_formal/endpoints"


def deterministic_random_layer(dataset: str, tag: str, editor: str, case_id: str, depth: int) -> int:
    h = hashlib.sha256(f"Phase16-Random-v1|{dataset}|{tag}|{editor}|{case_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") % depth


def load_all_locator_plans(dataset: str, tag: str, editor: str) -> tuple[dict[str, dict[str, int | None]], dict[str, set[int]]]:
    """Assemble every comparator + ablation layer pick per case_id, plus exact required layer union."""
    depth = PHASE7_MODELS[tag].depth
    payload = json.loads((PREP_DIR / f"{dataset}.json").read_text())
    test_rows = payload["test"]
    static = json.loads((CAL_OUT_DIR / "static_picks.json").read_text())["models"][tag][dataset]
    ed_static = static["editors"][editor]

    sf_l = int(ed_static["strong_fixed_layer"])
    sf_fin_l = int(ed_static["sf_finite_sigma_layer"])
    nat_l = int(ed_static["native_layer"])
    lga_l = int(static["lga_layer"])

    # Load ROS + OpRank + ablations
    ros_by_id: dict[str, dict] = {}
    with (LOC_OUT_DIR / f"ros_{dataset}_{tag}.jsonl").open() as fh:
        for line in fh:
            r = json.loads(line)
            ros_by_id[str(r["case_id"])] = r["editors"][editor]

    # Load external locators (CT, FiDAL, WilKE, DSV) if present
    ext_ct_fd: dict[str, dict] = {}
    for p in sorted(LOC_OUT_DIR.glob(f"ext_ct_fidal_{dataset}_{tag}_s*.jsonl")):
        with p.open() as fh:
            for line in fh:
                r = json.loads(line)
                ext_ct_fd[str(r["case_id"])] = r

    ext_wilke: dict[str, dict] = {}
    for p in sorted(LOC_OUT_DIR.glob(f"ext_wilke_{dataset}_{tag}_s*.jsonl")):
        with p.open() as fh:
            for line in fh:
                r = json.loads(line)
                ext_wilke[str(r["case_id"])] = r

    ext_dsv: dict[str, dict] = {}
    for p in sorted(LOC_OUT_DIR.glob(f"ext_dsv_{dataset}_{tag}_s*.jsonl")):
        with p.open() as fh:
            for line in fh:
                r = json.loads(line)
                ext_dsv[str(r["case_id"])] = r

    # ROS-Modal-Static layer (most common valid ROS-Unit-AllL layer in this cell)
    ros_valid_picks = [
        int(ros_by_id[str(r["case_id"])]["picks"]["ROS-Unit-AllL"])
        for r in test_rows
        if ros_by_id[str(r["case_id"])]["picks"]["ROS-Unit-AllL"] is not None
    ]
    if ros_valid_picks:
        counts = Counter(ros_valid_picks)
        ros_modal_l = min(counts, key=lambda l: (-counts[l], l))
    else:
        ros_modal_l = nat_l

    plans: dict[str, dict[str, int | None]] = {}
    required: dict[str, set[int]] = {}

    dsv_key = "alphaedit" if editor == "alphaedit" else "rome"  # r_rome uses ROME-dual DSV transfer

    # Collect ROS support per stratum for exact ordinary assignment permutation!
    stratum_ros_layers: dict[str, set[int]] = defaultdict(set)
    stratum_counts: Counter = Counter()
    for row in test_rows:
        cid = str(row["case_id"])
        st = str(row.get("relation_id", dataset))
        stratum_counts[st] += 1
        rp = ros_by_id[cid]["picks"]["ROS-Unit-AllL"]
        if rp is not None:
            stratum_ros_layers[st].add(int(rp))

    R_ROME_KEEP = {
        "Strong-Fixed", "SF-FiniteSigma", "Native", "LGA", "Random", "ROS-Modal-Static",
        "ROS-Unit-AllL", "ROS-Unit+Smooth", "ROS-Unit-NoNeg", "ROS-Mid", "ROS-IsoRaw",
        "ROS-Wiki48", "PlainKey", "OpRank-AllL", "CT", "WilKE", "FiDAL-down@1", "FiDAL-all@1",
        "DSV-Raw", "DSV-Smoothed",
    }

    for row in test_rows:
        cid = str(row["case_id"])
        st = str(row.get("relation_id", dataset))
        p: dict[str, int | None] = {
            "Strong-Fixed": sf_l,
            "SF-FiniteSigma": sf_fin_l,
            "Native": nat_l,
            "LGA": lga_l,
            "Random": deterministic_random_layer(dataset, tag, editor, cid, depth),
            "ROS-Modal-Static": ros_modal_l,
        }
        # All ROS primary + ablations + scale-matched controls + OpRank
        for mname, layer in ros_by_id[cid]["picks"].items():
            if editor == "r_rome" and mname not in R_ROME_KEEP:
                continue
            if mname.endswith("-s1") or mname.endswith("-s2"):
                continue
            p[mname] = int(layer) if layer is not None else None

        if cid in ext_ct_fd:
            p["CT"] = int(ext_ct_fd[cid]["CT"])
            p["FiDAL-down@1"] = int(ext_ct_fd[cid]["FiDAL-down@1"])
            p["FiDAL-all@1"] = int(ext_ct_fd[cid]["FiDAL-all@1"])
        if cid in ext_wilke:
            p["WilKE"] = int(ext_wilke[cid]["WilKE"])
        if cid in ext_dsv:
            v_sm = ext_dsv[cid].get(f"DSV-Smoothed_{dsv_key}")
            v_rw = ext_dsv[cid].get(f"DSV-Raw_{dsv_key}")
            p["DSV-Smoothed"] = int(v_sm) if v_sm is not None else None
            p["DSV-Raw"] = int(v_rw) if v_rw is not None else None

        plans[cid] = p
        req_layers = {int(v) for v in p.values() if v is not None}
        # Include native fallback layer if any method was infeasible
        if any(v is None for v in p.values()):
            req_layers.add(nat_l)
        # Include full ROS stratum support for exact ordinary assignment permutation on primary editors!
        if editor in ("rome", "alphaedit") and stratum_counts[st] >= 2:
            req_layers.update(stratum_ros_layers[st])
        required[cid] = req_layers

    return plans, required


def _load_done_endpoints(dataset: str, tag: str, editor: str) -> set[tuple[str, int]]:
    done: set[tuple[str, int]] = set()
    for p in sorted(EP_OUT_DIR.glob(f"ep_{dataset}_{tag}_{editor}_s*.jsonl")):
        with p.open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    r = json.loads(line)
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
    EP_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = EP_OUT_DIR / f"ep_{dataset}_{tag}_{editor_name}_s{shard}of{shards}.jsonl"

    payload = json.loads((PREP_DIR / f"{dataset}.json").read_text())
    test_rows = {str(r["case_id"]): r for r in payload["test"]}
    _, required = load_all_locator_plans(dataset, tag, editor_name)

    # Group all required (case_id, layer) pairs by layer, then shard by subject index within each layer
    # so every shard processes all layers evenly (balanced load across GPUs!)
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
        print(f"[skip] ep {dataset}/{tag}/{editor_name} s{shard}/{shards} already complete", flush=True)
        return

    ensure_gpu_ready(device, min_free_gb=25.0)
    t0 = perf_counter()
    model, tok, _ = load_model_bf16(tag, device_map={"": device})
    editor = _make_editor(tag, editor_name)
    panel = PreparedMMLUPanel(model, tok)

    # Precompute W0 caches only for my_cids across their needed layers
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
                req = reqs[cid]
                loc_idx = row["base_correct_loc_indices"][tag]
                location = LocalizationResult(editor_name, (layer,))
                with editor.edit(model, tok, req, location, allow_zero=True, device_snapshot=True) as edit:
                    ev_t0 = perf_counter()
                    vals = evaluate_post_edit_unified(
                        model, tok, row, loc_idx,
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
                f"[ep] {dataset}/{tag}/{editor_name} s{shard}/{shards} L{layer} done ({completed}/{total_todo}, {perf_counter()-t0:.1f}s)",
                flush=True,
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=tuple(PHASE7_MODELS.keys()), required=True)
    ap.add_argument("--dataset", choices=ALL_DATASETS, required=True)
    ap.add_argument("--editor", choices=("rome", "alphaedit", "r_rome"), required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    run_endpoints(args.model, args.dataset, args.editor, args.device, args.shard, args.shards)


if __name__ == "__main__":
    main()
