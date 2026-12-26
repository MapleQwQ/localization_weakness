"""Phase 50 Round 3 — Mechanism Closure & Held-Out CF-Conf Recovery (585 edits total).

Part A (379 scan edits): Native Single-Layer AlphaEdit (lambda=1) on all missing
  AE_own LORO endpoints (270) + Scan-best 2-candidate completion (109):
  - DS: L2x31, L5x100, L7x10 (141)
  - LL: L3x28, L16x100 (128)
  - QW: L6x80, L7x30 (110)
Part B (192 CF-Conf edits): Native Single-Layer AlphaEdit (lambda=1) on the frozen
  64 common held-out CF-Conf subjects (SHA-256 52b7e039...cf82125) at frozen
  ROME Scan-best layers: DS L2x64, LL L3x64, QW L7x64.
Gate (14 points): 7 scan lambda=10 + 3 CF lambda=10 + 3 R2 lambda=1 + 1 GPU2 QW post-switch.

Strictly isolated in results/phase50_gpu/r3/ on physical GPUs 0-3 only.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import time
from dataclasses import replace

import torch

from ..assets import ROOT
from ..empirical.alphaedit_editor import SingleLayerAlphaEditEditor
from ..empirical.fast_eval import compute_target_nll, reference_cache
from ..empirical.runner import _endpoint
from ..model_utils import get_mlp_down_proj_name
from ..phase4_utils import lock
from ..phase21_oprank.run_m1_m2_locators import load_dataset_payload
from ..phase28_fixed.run_missing_endpoints import checkpoint, evaluate_one, prepare_request
from ..phase35_deepseek import config as p35c
from ..phase36_deepseek_paper.emp50_prepare import request as scan_request
from ..phase37_empirical_expansion.analyze_emp100 import METRICS, read_subset_panel
from ..phase48_experiments.run_exp1_missing_edits import _eval_deepseek_one
from .plan_and_load import (
    AE,
    DS,
    LL,
    QW,
    check_device,
    r2,
    records,
    require,
    scan,
    validate_endpoint,
    yield_and_acquire_gpu,
)
from .run_r2_native_loro import LORO_DIR as R2_LORO_DIR
from .run_r2_native_loro import build_loro_plan

R3_OUT = ROOT / "results/phase50_gpu/r3"
GATE_DIR = R3_OUT / "parity"
SCAN_DIR = R3_OUT / "scan_lam1"
CF_DIR = R3_OUT / "cf_lam1"

CF64_EXPECTED_SHA = "52b7e039fc8954529a6708b60d749068ca66cd0c52fa597ba20a5e857cf82125"
SCAN_BEST_PAIR = {DS: (2, 5), LL: (3, 16), QW: (7, 6)}  # (rome_layer, ae_layer)
HARD_DEADLINE_S = 1200.0


def load_r2_lam1_keys():
    """Return dict[(model, case_id, layer)] -> record for existing R2 native_lam1 endpoints."""
    out = {}
    for p in sorted(R2_LORO_DIR.glob("r2_loro_*.jsonl")):
        for r in records(p):
            if r.get("cond") == "native_lam1":
                out[(r["model"], str(r["case_id"]), int(r["layer"]))] = r
    require(len(out) == 300, f"Expected 300 R2 native_lam1 records, got {len(out)}")
    return out


def frozen_cf64_ids():
    """Return the exact 64 common CF-Conf case_ids matching Advisor §2.2 SHA-256."""
    manifest = p35c.load_manifest()
    ds_ids = sorted({str(r["case_id"]) for r in p35c.valid_rows(manifest, "cf_confirm")})
    require(len(ds_ids) == 187, f"Expected 187 eligible DS CF-Conf IDs, got {len(ds_ids)}")
    ranked = sorted(
        ds_ids,
        key=lambda cid: hashlib.sha256(("phase50-r3|cf_confirm|" + cid).encode("utf-8")).hexdigest(),
    )
    chosen = ranked[:64]
    digest = hashlib.sha256(("".join(cid + "\n" for cid in chosen)).encode("utf-8")).hexdigest()
    require(digest == CF64_EXPECTED_SHA, f"CF64 SHA mismatch: {digest} != {CF64_EXPECTED_SHA}")
    return chosen


def build_r3_plan():
    """Construct exact 379 Part-A scan tasks + 192 Part-B CF-Conf tasks + 4-GPU shard assignment."""
    panel, loro_tasks, _, _ = build_loro_plan()
    rows = panel["combined_100"]
    r2_lam1 = load_r2_lam1_keys()

    # Part A targets per model: union of (AE own LORO layer per request) + (2-candidate Scan-best pair for all 100 requests),
    # minus keys already computed in R2 native_lam1.
    scan_targets = {DS: [], LL: [], QW: []}
    for tag in (DS, LL, QW):
        needed = set()
        for t in loro_tasks:
            if t["model"] == tag:
                needed.add((int(t["ae_layer"]), int(t["request_index"]), str(t["case_id"])))
        l_r, l_a = SCAN_BEST_PAIR[tag]
        for idx, row in enumerate(rows):
            for l in (l_r, l_a):
                needed.add((l, idx, str(row["id"])))
        for l, idx, cid in sorted(needed):
            if (tag, cid, l) not in r2_lam1:
                scan_targets[tag].append({"model": tag, "layer": l, "request_index": idx, "case_id": cid})

    require(len(scan_targets[DS]) == 141, f"DS scan count {len(scan_targets[DS])}")
    require(len(scan_targets[LL]) == 128, f"LL scan count {len(scan_targets[LL])}")
    require(len(scan_targets[QW]) == 110, f"QW scan count {len(scan_targets[QW])}")

    cf64 = frozen_cf64_ids()
    cf_targets = {
        tag: [{"model": tag, "layer": SCAN_BEST_PAIR[tag][0], "case_id": cid} for cid in cf64]
        for tag in (DS, LL, QW)
    }

    # Exact 4-GPU shards matching Advisor §2.3
    qw_l6 = [t for t in scan_targets[QW] if t["layer"] == 6]
    qw_l7 = [t for t in scan_targets[QW] if t["layer"] == 7]
    require(len(qw_l6) == 80 and len(qw_l7) == 30, (len(qw_l6), len(qw_l7)))
    shards = {
        0: {
            "scan": {DS: scan_targets[DS]},
            "cf": {DS: cf_targets[DS]},
        },
        1: {
            "scan": {LL: [t for t in scan_targets[LL] if t["layer"] == 16]},
            "cf": {LL: cf_targets[LL]},
        },
        2: {
            "scan": {
                LL: [t for t in scan_targets[LL] if t["layer"] == 3],
                QW: qw_l6[:28] + qw_l7,
            },
            "cf": {},
        },
        3: {
            "scan": {QW: qw_l6[28:]},
            "cf": {QW: cf_targets[QW]},
        },
    }
    counts = {
        s: sum(len(v) for v in sh["scan"].values()) + sum(len(v) for v in sh["cf"].values())
        for s, sh in shards.items()
    }
    require(counts == {0: 205, 1: 164, 2: 86, 3: 116}, f"Unexpected shard counts: {counts}")
    return panel, rows, r2_lam1, cf64, shards


def make_ae_editor(base_ae, l2_val):
    return SingleLayerAlphaEditEditor(replace(base_ae.hparams, l2=float(l2_val)))


def eval_scan_one(model, tok, bank, mmlu, editor, tag, row, layer):
    req = scan_request(row)
    mmlu.prepare_layer(model, layer)
    down = model.get_submodule(get_mlp_down_proj_name(model, layer))
    w_snap = down.weight.detach().clone()
    before = compute_target_nll(model, tok, req.prompt, req.target)
    vals = _endpoint(
        model,
        tok,
        req,
        row["base_correct_loc_indices"][tag],
        editor,
        layer,
        before,
        bank,
        mmlu,
        probe_steps=None,
        verify_parity=False,
    )
    restored = bool(torch.equal(down.weight, w_snap))
    require(restored, f"Scan weight restore failed {tag} L{layer} {req.id}")
    return vals, restored, before


def eval_cf_one(model, tok, mmlu, editor, tag, row, cid, layer):
    mmlu.prepare_layer(model, layer)
    down = model.get_submodule(get_mlp_down_proj_name(model, layer))
    w_snap = down.weight.detach().clone()
    key = ("cf_confirm", tag, AE, cid, layer)
    if tag == DS:
        rec = _eval_deepseek_one("cf_confirm", AE, cid, layer, row, model, tok, editor, mmlu)
    else:
        req = prepare_request(row, model, tok, editor, AE, [layer])
        rec = evaluate_one(key, row, model, tok, editor, mmlu, req)
    restored = bool(torch.equal(down.weight, w_snap))
    require(restored, f"CF weight restore failed {tag} L{layer} {cid}")
    require(rec["n_mmlu_base_correct"] == scan.MMLU[tag], f"MMLU denom mismatch {tag}")
    rec["weight_restored"] = restored
    return rec


def load_cf_rows(tag):
    if tag == DS:
        rows = p35c.valid_rows(p35c.load_manifest(), "cf_confirm")
    else:
        rows = load_dataset_payload("cf_confirm")["test"]
    return {str(r["case_id"]): r for r in rows}


def run_gate_shard(shard_id, device):
    """Run exact 14-point zero-error gate partitioned across GPUs 0-3 (3+4+3+4 = 14)."""
    panel, rows, r2_lam1, cf64, _ = build_r3_plan()
    idx_by_id = {str(r["id"]): i for i, r in enumerate(rows)}
    cache = r2.load_all_endpoints()
    GATE_DIR.mkdir(parents=True, exist_ok=True)
    checks = []

    def check_scan_ref(tag, layer, cid, l2_val, ref_arr, label):
        vals, restored, _ = eval_scan_one(model, tok, bank, mmlu, make_ae_editor(base_ae, l2_val), tag, rows[idx_by_id[cid]], layer)
        diffs = {f: abs(float(vals[f]) - float(ref_arr[j])) for j, f in enumerate(METRICS)}
        for f, err in diffs.items():
            require(err < 1e-6, f"Gate FAIL {label} {tag} L{layer} {cid} {f}: {vals[f]} vs {ref_arr}")
        checks.append({"label": label, "model": tag, "layer": layer, "case_id": cid, "h": vals["h_score"], "max_diff": max(diffs.values()), "weight_restored": restored})
        print(f"[R3 GATE PASS] {label} {tag} L{layer} {cid}: H={vals['h_score']:.6f} diff={max(diffs.values()):.2e}", flush=True)

    def check_cf_ref(tag, layer, cid, label):
        rec = eval_cf_one(model, tok, mmlu, make_ae_editor(base_ae, 10.0), tag, cf_rows[cid], cid, layer)
        ref = cache[("cf_confirm", tag, AE, cid, layer)]
        diffs = {f: abs(float(rec[f]) - float(ref[f])) for f in ("eff", "gen", "loc", "kr", "h_score")}
        for f, err in diffs.items():
            require(err < 1e-6, f"CF Gate FAIL {tag} L{layer} {cid} {f}: {rec[f]} vs {ref[f]}")
        for cnt in ("n_mmlu_base_correct", "n_mmlu_retained", "n_loc_base_correct", "n_loc_retained"):
            require(rec[cnt] == ref[cnt], f"CF count mismatch {cnt}")
        checks.append({"label": label, "model": tag, "layer": layer, "case_id": cid, "h": rec["h_score"], "max_diff": max(diffs.values()), "weight_restored": rec["weight_restored"]})
        print(f"[R3 GATE PASS] {label} {tag} L{layer} {cid}: H={rec['h_score']:.6f} diff={max(diffs.values()):.2e}", flush=True)

    if shard_id == 0:
        tag = DS
        model, tok = scan.load_model(tag, device)
        bank, mmlu, base_ae = reference_cache(model, tok), scan.panel_for(tag, model, tok), scan.make_editors(tag)[AE]
        cf_rows = load_cf_rows(tag)
        nat = read_subset_panel(panel, tag, "combined_100")[0][AE]
        for l, cid in ((2, "13923"), (5, "13923"), (7, "13923")):
            check_scan_ref(tag, l, cid, 10.0, nat[idx_by_id[cid], l], "scan_lam10")
        r2ref = r2_lam1[(tag, "13923", 2)]
        check_scan_ref(tag, 2, "13923", 1.0, [r2ref[f] for f in METRICS], "r2_lam1")
        check_cf_ref(tag, 2, cf64[0], "cf_lam10")
    elif shard_id == 1:
        tag = LL
        model, tok = scan.load_model(tag, device)
        bank, mmlu, base_ae = reference_cache(model, tok), scan.panel_for(tag, model, tok), scan.make_editors(tag)[AE]
        cf_rows = load_cf_rows(tag)
        nat = read_subset_panel(panel, tag, "combined_100")[0][AE]
        for l, cid in ((3, "13923"), (16, "13923")):
            check_scan_ref(tag, l, cid, 10.0, nat[idx_by_id[cid], l], "scan_lam10")
        r2ref = r2_lam1[(tag, "13923", 3)]
        check_scan_ref(tag, 3, "13923", 1.0, [r2ref[f] for f in METRICS], "r2_lam1")
        check_cf_ref(tag, 3, cf64[0], "cf_lam10")
    elif shard_id == 2:
        # GPU 2 post-switch Qwen3 cached check (14th gate point)
        tag = QW
        model, tok = scan.load_model(tag, device)
        bank, mmlu, base_ae = reference_cache(model, tok), scan.panel_for(tag, model, tok), scan.make_editors(tag)[AE]
        nat = read_subset_panel(panel, tag, "combined_100")[0][AE]
        check_scan_ref(tag, 6, "677", 10.0, nat[idx_by_id["677"], 6], "gpu2_switch_qw_lam10")
    elif shard_id == 3:
        tag = QW
        model, tok = scan.load_model(tag, device)
        bank, mmlu, base_ae = reference_cache(model, tok), scan.panel_for(tag, model, tok), scan.make_editors(tag)[AE]
        cf_rows = load_cf_rows(tag)
        nat = read_subset_panel(panel, tag, "combined_100")[0][AE]
        for l, cid in ((6, "13923"), (7, "13923")):
            check_scan_ref(tag, l, cid, 10.0, nat[idx_by_id[cid], l], "scan_lam10")
        r2ref = r2_lam1[(tag, "13923", 7)]
        check_scan_ref(tag, 7, "13923", 1.0, [r2ref[f] for f in METRICS], "r2_lam1")
        check_cf_ref(tag, 7, cf64[0], "cf_lam10")

    (GATE_DIR / f"gate_shard_{shard_id}.json").write_text(
        json.dumps({"passed": True, "checks": checks}, indent=2), encoding="utf-8"
    )


def require_all_gates():
    total = 0
    for s in range(4):
        f = GATE_DIR / f"gate_shard_{s}.json"
        require(f.exists(), f"Missing R3 gate file {f}")
        d = json.loads(f.read_text(encoding="utf-8"))
        require(d.get("passed") is True, f"R3 gate shard {s} failed")
        total += len(d.get("checks", []))
    require(total == 14, f"Expected 14 R3 gate checks, got {total}")


def run_shard(shard_id, device):
    require_all_gates()
    t0 = time.monotonic()
    panel, rows, _, _, shards = build_r3_plan()
    sh = shards[shard_id]
    SCAN_DIR.mkdir(parents=True, exist_ok=True)
    CF_DIR.mkdir(parents=True, exist_ok=True)
    scan_out = SCAN_DIR / f"r3_scan_lam1_s{shard_id}.jsonl"
    cf_out = CF_DIR / f"r3_cf_lam1_s{shard_id}.jsonl"

    done_scan = {(r["model"], str(r["case_id"]), int(r["layer"])) for r in records(scan_out)}
    done_cf = {(r["model"], str(r["case_id"]), int(r["layer"])) for r in records(cf_out)}

    models_in_shard = list(dict.fromkeys(list(sh["scan"].keys()) + list(sh["cf"].keys())))
    for tag in models_in_shard:
        s_todo = [t for t in sh["scan"].get(tag, []) if (tag, t["case_id"], t["layer"]) not in done_scan]
        c_todo = [t for t in sh["cf"].get(tag, []) if (tag, t["case_id"], t["layer"]) not in done_cf]
        if not s_todo and not c_todo:
            continue
        model, tok = scan.load_model(tag, device)
        mmlu = scan.panel_for(tag, model, tok)
        ae_lam1 = make_ae_editor(scan.make_editors(tag)[AE], 1.0)
        if s_todo:
            bank = reference_cache(model, tok)
            for idx_k, t in enumerate(s_todo, 1):
                require(time.monotonic() - t0 < HARD_DEADLINE_S, f"Hard 1200s deadline reached on shard {shard_id}")
                row = rows[t["request_index"]]
                vals, restored, before = eval_scan_one(model, tok, bank, mmlu, ae_lam1, tag, row, t["layer"])
                rec = dict(
                    model=tag,
                    dataset="combined_100",
                    editor="native_lam1",
                    cond="native_lam1",
                    case_id=t["case_id"],
                    request_index=t["request_index"],
                    relation_id=row["metadata"]["relation_id"],
                    layer=t["layer"],
                    weight_restored=restored,
                    **vals,
                    target_nll_delta=vals["nll_after"] - before,
                )
                validate_endpoint(rec)
                checkpoint(scan_out, rec)
                if idx_k % 20 == 0 or idx_k == len(s_todo):
                    print(f"[R3 SCAN] s{shard_id} {tag} L{t['layer']} {idx_k}/{len(s_todo)} ({time.monotonic()-t0:.0f}s)", flush=True)
        if c_todo:
            cf_rows = load_cf_rows(tag)
            for idx_k, t in enumerate(c_todo, 1):
                require(time.monotonic() - t0 < HARD_DEADLINE_S, f"Hard 1200s deadline reached on shard {shard_id}")
                cid, layer = t["case_id"], t["layer"]
                rec = eval_cf_one(model, tok, mmlu, ae_lam1, tag, cf_rows[cid], cid, layer)
                rec["cond"] = "native_lam1"
                validate_endpoint(rec)
                checkpoint(cf_out, rec)
                if idx_k % 16 == 0 or idx_k == len(c_todo):
                    print(f"[R3 CF64] s{shard_id} {tag} L{layer} {idx_k}/{len(c_todo)} ({time.monotonic()-t0:.0f}s)", flush=True)
        del model, tok, mmlu, ae_lam1
        gc.collect()
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("plan", "gate", "run"), required=True)
    parser.add_argument("--shard-id", type=int, choices=range(4))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.mode == "plan":
        _, _, _, cf64, shards = build_r3_plan()
        counts = {
            s: {"scan": {k: len(v) for k, v in sh["scan"].items()}, "cf": {k: len(v) for k, v in sh["cf"].items()}}
            for s, sh in shards.items()
        }
        print("R3 PLAN VERIFIED:", {"cf64_len": len(cf64), "cf64_sha256": CF64_EXPECTED_SHA, "shards": counts})
        return
    require(args.shard_id is not None, "--shard-id required")
    check_device(args.device, args.shard_id)
    R3_OUT.mkdir(parents=True, exist_ok=True)
    with lock(R3_OUT / f"shard_{args.shard_id}.lock"):
        yield_and_acquire_gpu(args.device)
        if args.mode == "gate":
            run_gate_shard(args.shard_id, args.device)
        else:
            run_shard(args.shard_id, args.device)
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
