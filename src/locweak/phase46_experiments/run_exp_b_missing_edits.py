"""Run ONLY the missing AlphaEdit edit endpoints listed in exp_b_missing_plan.json
(51 requests for zsre_confirm / llama3.1 / L0) using the exact frozen Phase 28 evaluator.
Verifies exact parity against 2 already-cached L0 records first before running the 51 missing ones.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import torch

from ..assets import ROOT, read_json
from ..empirical.config import load_model_bf16
from ..empirical.fast_eval import PreparedMMLUPanel
from ..phase16_eval.run_cal import _make_editor
from ..phase21_oprank.run_m1_m2_locators import load_dataset_payload
from ..phase28_fixed.common import verify_frozen_oprank_hash
from ..phase28_fixed.run_missing_endpoints import checkpoint, evaluate_one, prepare_request
from ..phase36_deepseek_paper import analyze_evaluation as p36_ae
from .run_exp_b_locate import acquire_gpu

OUT_DIR = ROOT / "results/phase46_experiments"
MISSING_DIR = OUT_DIR / "missing_edits"


def run_missing(device: str) -> None:
    verify_frozen_oprank_hash()
    plan = read_json(OUT_DIR / "exp_b_missing_plan.json")
    _, cache, _ = p36_ae.complete()
    MISSING_DIR.mkdir(parents=True, exist_ok=True)

    for task in plan["tasks"]:
        ds = task["dataset"]
        tag = task["model"]
        ed = task["editor"]
        layer = int(task["layer"])
        out_path = MISSING_DIR / f"{ds}_{tag}_{ed}.jsonl"
        already = set()
        if out_path.exists():
            for line in out_path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    already.add((str(r["case_id"]), int(r["layer"])))
        todo = [cid for cid in task["case_ids"] if (cid, layer) not in already]
        print(f"[missing] {ds}/{tag}/{ed}/L{layer}: {len(todo)} remaining (of {len(task['case_ids'])})", flush=True)
        if not todo:
            continue

        rows_by_id = {str(r["case_id"]): r for r in load_dataset_payload(ds)["test"]}
        acquire_gpu(device, min_free_gb=30.0)
        t0 = time.monotonic()
        model, tok, _ = load_model_bf16(tag, device_map={"": device})
        panel = PreparedMMLUPanel(model, tok)
        panel.prepare_layer(model, layer)
        editor = _make_editor(tag, ed)

        # Parity check against 2 already-cached endpoints on this exact (ds, tag, ed, layer)
        cached_cids = sorted(cid for (d, m, e, cid, l) in cache if d == ds and m == tag and e == ed and l == layer)[:2]
        for cid in cached_cids:
            ref_r = cache[(ds, tag, ed, cid, layer)]
            req = prepare_request(rows_by_id[cid], model, tok, editor, ed, [layer])
            got_r = evaluate_one((ds, tag, ed, cid, layer), rows_by_id[cid], model, tok, editor, panel, req)
            for k in ("eff", "gen", "loc", "kr", "h_score"):
                if abs(float(got_r[k]) - float(ref_r[k])) > 1e-4:
                    raise AssertionError(f"Parity check failed on {cid}/{k}: got={got_r[k]} ref={ref_r[k]}")
        print(f"[parity] Verified 2 cached {ds}/{tag}/{ed}/L{layer} endpoints within 1e-4!", flush=True)

        for idx, cid in enumerate(todo, 1):
            req = prepare_request(rows_by_id[cid], model, tok, editor, ed, [layer])
            rec = evaluate_one((ds, tag, ed, cid, layer), rows_by_id[cid], model, tok, editor, panel, req)
            checkpoint(out_path, rec)
            if idx % 10 == 0 or idx == len(todo):
                print(f"  [{idx}/{len(todo)}] {cid} H={rec['h_score']:.3f} ({time.monotonic() - t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    with torch.cuda.device(args.device):
        run_missing(args.device)


if __name__ == "__main__":
    main()
