"""Run ONLY the sparse missing held-out endpoints listed in exp1_missing_plan.json,
sharded by (model, dataset) across GPUs.
Verifies exact parity (<1e-4 on all metrics) against cached endpoints before running.
"""

from __future__ import annotations

import argparse
import json
import time

import torch

from ..assets import ROOT, read_json
from ..empirical.config import load_model_bf16
from ..empirical.fast_eval import PreparedMMLUPanel
from ..empirical.metrics_v7 import compute_empirical_h
from ..phase16_eval.datasets import evaluate_post_edit_unified, to_edit_request
from ..phase16_eval.run_cal import _make_editor
from ..phase21_oprank.run_m1_m2_locators import load_dataset_payload
from ..phase28_fixed.common import verify_frozen_oprank_hash
from ..phase28_fixed.run_missing_endpoints import checkpoint, evaluate_one, prepare_request
from ..phase35_deepseek import config as p35c
from ..phase36_deepseek_paper import analyze_evaluation as p36_ae
from ..phase46_experiments.run_exp_b_locate import ALL_MODELS, acquire_gpu
from ..types import LocalizationResult

OUT_DIR = ROOT / "results/phase48_experiments"
MISSING_DIR = OUT_DIR / "missing_edits"


def _eval_deepseek_one(ds: str, ed: str, cid: str, layer: int, row: dict, model, tok, editor, panel) -> dict:
    eval_row = dict(row, dataset="zsre") if ds == "zsre_confirm" else row
    req = to_edit_request(row)
    req.metadata[f"_w0_{ed}_cache"] = editor.w0_cache(model, tok, req, [layer])
    with editor.edit(
        model,
        tok,
        req,
        LocalizationResult(ed, (layer,)),
        allow_zero=True,
        device_snapshot=True,
    ) as edit:
        vals = evaluate_post_edit_unified(
            model,
            tok,
            eval_row,
            row["base_correct_loc_indices"],
            base_loc_outputs=row["base_loc_outputs"],
        )
        kr, base_n, ret_n = panel.evaluate_kr(model, edited_layer=layer)
        h = compute_empirical_h(vals["eff"], vals["gen"], vals["loc"], kr)
    if h is None or not edit.weight_restored:
        raise ValueError(f"Invalid DeepSeek edit {ds}/{ed}/{cid}/L{layer}")
    return {
        "model": "deepseek-llm-7b-base",
        "dataset": ds,
        "editor": ed,
        "case_id": str(cid),
        "layer": int(layer),
        **vals,
        "kr": float(kr),
        "h_score": float(h),
        "n_mmlu_base_correct": int(base_n),
        "n_mmlu_retained": int(ret_n),
        "delta_l2": float(edit.delta_l2),
        "weight_restored": bool(edit.weight_restored),
    }


def run_for_model(
    tag: str,
    device: str,
    editors_filter: set[str],
    datasets_filter: set[str],
    layers_filter: set[int] | None = None,
    plan_name: str = "exp1_missing_plan.json",
) -> None:
    verify_frozen_oprank_hash()
    plan = read_json(OUT_DIR / plan_name)
    tasks = [
        t for t in plan["tasks"]
        if t["model"] == tag
        and t["editor"] in editors_filter
        and t["dataset"] in datasets_filter
        and (layers_filter is None or int(t["layer"]) in layers_filter)
    ]
    if not tasks:
        print(f"[missing][{tag}] Nothing to run.", flush=True)
        return

    _, cache, _ = p36_ae.complete()
    MISSING_DIR.mkdir(parents=True, exist_ok=True)
    acquire_gpu(device, min_free_gb=35.0)
    t0 = time.monotonic()

    if tag == "deepseek-llm-7b-base":
        model, tok = p35c.load_model(device)
        panel = PreparedMMLUPanel(model, tok)
        if len(panel.base_correct_indices) != 204:
            raise ValueError(f"Expected 204 MMLU base-correct for DeepSeek, got {len(panel.base_correct_indices)}")
        editors = p35c.make_editors()
        p35_manifest = p35c.load_manifest()
    else:
        model, tok, _ = load_model_bf16(tag, device_map={"": device})
        panel = PreparedMMLUPanel(model, tok)
        editors = {ed: _make_editor(tag, ed) for ed in ("rome", "alphaedit")}
        p35_manifest = None

    ds_rows: dict[str, dict[str, dict]] = {}
    for task in tasks:
        ds = task["dataset"]
        ed = task["editor"]
        layer = int(task["layer"])
        out_path = MISSING_DIR / (
            f"{ds}_{tag}_{ed}_L{layer}.jsonl" if layers_filter is not None else f"{ds}_{tag}_{ed}.jsonl"
        )
        already = set()
        for existing_p in sorted(MISSING_DIR.glob(f"{ds}_{tag}_{ed}*.jsonl")):
            for line in existing_p.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    already.add((str(r["case_id"]), int(r["layer"])))
        todo = [cid for cid in task["case_ids"] if (cid, layer) not in already]
        print(f"[missing][{tag}] {ds}/{ed}/L{layer}: {len(todo)} remaining (of {len(task['case_ids'])})", flush=True)
        if not todo:
            continue

        if ds not in ds_rows:
            if tag == "deepseek-llm-7b-base":
                ds_rows[ds] = {str(r["case_id"]): r for r in p35c.valid_rows(p35_manifest, ds)}
            else:
                ds_rows[ds] = {str(r["case_id"]): r for r in load_dataset_payload(ds)["test"]}
        rows_by_id = ds_rows[ds]
        editor = editors[ed]
        panel.prepare_layer(model, layer)

        # Parity check against 2 cached endpoints on same (ds, tag, ed, layer) if available
        cached_cids = sorted(cid for (d, m, e, cid, l) in cache if d == ds and m == tag and e == ed and l == layer)[:2]
        for cid in cached_cids:
            ref_r = cache[(ds, tag, ed, cid, layer)]
            if tag == "deepseek-llm-7b-base":
                got_r = _eval_deepseek_one(ds, ed, cid, layer, rows_by_id[cid], model, tok, editor, panel)
            else:
                req = prepare_request(rows_by_id[cid], model, tok, editor, ed, [layer])
                got_r = evaluate_one((ds, tag, ed, cid, layer), rows_by_id[cid], model, tok, editor, panel, req)
            for k in ("eff", "gen", "loc", "kr", "h_score"):
                if abs(float(got_r[k]) - float(ref_r[k])) > 1e-4:
                    raise AssertionError(f"Parity failed {ds}/{tag}/{ed}/L{layer}/{cid}/{k}: got={got_r[k]} ref={ref_r[k]}")
        if cached_cids:
            print(f"  [parity] Verified {len(cached_cids)} cached endpoints on {ds}/{tag}/{ed}/L{layer}!", flush=True)

        for idx, cid in enumerate(todo, 1):
            if tag == "deepseek-llm-7b-base":
                rec = _eval_deepseek_one(ds, ed, cid, layer, rows_by_id[cid], model, tok, editor, panel)
            else:
                req = prepare_request(rows_by_id[cid], model, tok, editor, ed, [layer])
                rec = evaluate_one((ds, tag, ed, cid, layer), rows_by_id[cid], model, tok, editor, panel, req)
            checkpoint(out_path, rec)
            if idx % 25 == 0 or idx == len(todo):
                print(f"  [{idx}/{len(todo)}] {ds}/{ed}/L{layer} {cid} H={rec['h_score']:.3f} ({time.monotonic()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=ALL_MODELS, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--editors", default="alphaedit,rome")
    ap.add_argument("--datasets", default="cf_confirm,zsre_confirm")
    ap.add_argument("--layers", default="", help="Optional comma-separated layer indices")
    ap.add_argument("--plan", default="exp1_missing_plan.json", help="Missing plan filename in OUT_DIR")
    args = ap.parse_args()
    ed_set = {x.strip() for x in args.editors.split(",") if x.strip()}
    ds_set = {x.strip() for x in args.datasets.split(",") if x.strip()}
    l_set = {int(x.strip()) for x in args.layers.split(",") if x.strip()} or None
    with torch.cuda.device(args.device):
        run_for_model(args.model, args.device, ed_set, ds_set, l_set, args.plan)


if __name__ == "__main__":
    main()
