"""Phase 50 Round 4 — Held-Out CF-64 AlphaEdit Own-Layer lambda=1 Closure (195 edits total).

Runs strictly on physical GPUs 0, 1, 3 (GPU 2 idle; GPUs 4-7 forbidden), isolated in
results/phase50_gpu/r4/:
  - Shard 0 (GPU 0): DeepSeek-LLM-7B-Base, own Scan-best layer L5 (1 gate + 64 A1 edits)
  - Shard 1 (GPU 1): Llama-3.1-8B-Instruct, own Scan-best layer L16 (1 gate + 64 A1 edits)
  - Shard 3 (GPU 3): Qwen3-8B, own Scan-best layer L6 (1 gate + 64 A1 edits)

Each shard loads its model once, runs its zero-error parity gate on cf_confirm_5286 (lam=10),
waits for all 3 gate files to pass, then executes its 64 frozen CF-64 subjects at lam=1 under
a unified 480-second hard wall-clock deadline from GPU init.
"""

from __future__ import annotations

import argparse
import json
import math
import time

from ..assets import ROOT
from ..phase4_utils import lock
from ..phase28_fixed.run_missing_endpoints import checkpoint
from .plan_and_load import AE, DS, LL, QW, check_device, r2, records, require, scan, yield_and_acquire_gpu
from .run_r3_closure import (
    SCAN_BEST_PAIR,
    eval_cf_one,
    frozen_cf64_ids,
    load_cf_rows,
    make_ae_editor,
)

R4_OUT = ROOT / "results/phase50_gpu/r4"
GATE_DIR = R4_OUT / "parity"
CF_A1_DIR = R4_OUT / "cf_a1_lam1"

SHARD_SPEC = {
    0: (DS, SCAN_BEST_PAIR[DS][1], 0.797619047619),   # DS L5
    1: (LL, SCAN_BEST_PAIR[LL][1], 0.799078871618),   # LL L16
    3: (QW, SCAN_BEST_PAIR[QW][1], 0.799573560768),   # QW L6
}
GATE_CID = "cf_confirm_5286"
HARD_DEADLINE_S = 480.0
BARRIER_TIMEOUT_S = 90.0


def recompute_h(eff: float, gen: float, loc: float, kr: float) -> float:
    vals = (eff, gen, loc, kr)
    if any(not math.isfinite(v) or v <= 0.0 for v in vals):
        return 0.0
    return 4.0 / sum(1.0 / v for v in vals)


def run_shard(shard_id: int, device: str):
    require(shard_id in SHARD_SPEC, f"Invalid R4 shard_id {shard_id}; allowed: {sorted(SHARD_SPEC)}")
    tag, layer, expected_h = SHARD_SPEC[shard_id]
    cf64 = frozen_cf64_ids()
    require(len(cf64) == 64, f"Expected 64 CF64 IDs, got {len(cf64)}")

    GATE_DIR.mkdir(parents=True, exist_ok=True)
    CF_A1_DIR.mkdir(parents=True, exist_ok=True)
    gate_file = GATE_DIR / f"gate_shard_{shard_id}.json"
    out_file = CF_A1_DIR / f"r4_cf_a1_s{shard_id}.jsonl"

    t0 = time.monotonic()
    yield_and_acquire_gpu(device)
    model, tok = scan.load_model(tag, device)
    mmlu = scan.panel_for(tag, model, tok)
    base_ae = scan.make_editors(tag)[AE]
    cf_rows = load_cf_rows(tag)
    cache = r2.load_all_endpoints()

    # Step 1: Zero-error parity gate at lambda=10 on cf_confirm_5286
    try:
        rec = eval_cf_one(model, tok, mmlu, make_ae_editor(base_ae, 10.0), tag, cf_rows[GATE_CID], GATE_CID, layer)
        ref = cache[("cf_confirm", tag, AE, GATE_CID, layer)]
        diffs = {f: abs(float(rec[f]) - float(ref[f])) for f in ("eff", "gen", "loc", "kr", "h_score")}
        max_diff = max(diffs.values())
        require(max_diff == 0.0, f"Gate nonzero diff {tag} L{layer} {GATE_CID}: {diffs}")
        require(abs(float(rec["h_score"]) - expected_h) < 1e-9, f"Expected ref H {expected_h}, got {rec['h_score']}")
        for cnt in ("n_mmlu_base_correct", "n_mmlu_retained", "n_loc_base_correct", "n_loc_retained"):
            require(rec[cnt] == ref[cnt], f"Gate count mismatch {cnt}: {rec[cnt]} != {ref[cnt]}")
        require(rec["weight_restored"] is True, "Gate weight_restored False")
        gate_payload = {
            "passed": True,
            "shard_id": shard_id,
            "model": tag,
            "layer": layer,
            "case_id": GATE_CID,
            "h_score": float(rec["h_score"]),
            "max_diff": float(max_diff),
            "weight_restored": True,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        gate_file.write_text(json.dumps(gate_payload, indent=2), encoding="utf-8")
        print(
            f"[R4 GATE PASS] s{shard_id} {tag} L{layer} {GATE_CID}: "
            f"H={rec['h_score']:.12f} max_diff={max_diff:.2e} ({time.monotonic() - t0:.1f}s)",
            flush=True,
        )
    except Exception as exc:
        gate_file.write_text(json.dumps({"passed": False, "error": repr(exc)}, indent=2), encoding="utf-8")
        raise

    # Step 2: Barrier — wait until all 3 shards (0, 1, 3) have passed gate
    t_wait = time.monotonic()
    while True:
        statuses = {}
        for sid in sorted(SHARD_SPEC):
            gf = GATE_DIR / f"gate_shard_{sid}.json"
            if gf.exists():
                statuses[sid] = json.loads(gf.read_text(encoding="utf-8")).get("passed")
        if any(v is False for v in statuses.values()):
            raise RuntimeError(f"Aborting s{shard_id}: another shard failed gate ({statuses})")
        if len(statuses) == len(SHARD_SPEC) and all(v is True for v in statuses.values()):
            break
        require(time.monotonic() - t_wait < BARRIER_TIMEOUT_S, f"Gate barrier timeout: {statuses}")
        require(time.monotonic() - t0 < HARD_DEADLINE_S, "Hard 480s deadline reached during barrier")
        time.sleep(0.25)

    # Step 3: Execute 64 frozen CF-64 subjects on own Scan-best layer with lambda=1
    done = {(r["model"], str(r["case_id"]), int(r["layer"])) for r in records(out_file)}
    ae_lam1 = make_ae_editor(base_ae, 1.0)
    for idx_k, cid in enumerate(cf64, 1):
        if (tag, cid, layer) in done:
            continue
        elapsed = time.monotonic() - t0
        require(elapsed < HARD_DEADLINE_S, f"Hard 480s deadline reached on s{shard_id} before item {idx_k}/64 ({elapsed:.1f}s)")
        rec = eval_cf_one(model, tok, mmlu, ae_lam1, tag, cf_rows[cid], cid, layer)
        h_chk = recompute_h(float(rec["eff"]), float(rec["gen"]), float(rec["loc"]), float(rec["kr"]))
        require(abs(float(rec["h_score"]) - h_chk) <= 1e-9, f"H recompute mismatch {rec['h_score']} vs {h_chk}")
        for f in ("eff", "gen", "loc", "kr", "h_score"):
            require(math.isfinite(float(rec[f])), f"Non-finite {f} on {tag} {cid}")
        rec["cond"] = "cf64_a1_lam1"
        rec["l2"] = 1.0
        rec["shard_id"] = shard_id
        checkpoint(out_file, rec)
        done.add((tag, cid, layer))
        if idx_k % 16 == 0 or idx_k == len(cf64):
            print(f"[R4 CF64-A1] s{shard_id} {tag} L{layer} {idx_k}/64 ({time.monotonic() - t0:.1f}s)", flush=True)

    final_elapsed = time.monotonic() - t0
    require(final_elapsed <= HARD_DEADLINE_S, f"Exceeded 480s deadline on s{shard_id}: {final_elapsed:.1f}s")
    print(f"[R4 DONE] s{shard_id} {tag} L{layer} 64/64 complete in {final_elapsed:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-id", type=int, required=True, choices=[0, 1, 3])
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()
    check_device(args.device)
    with lock(R4_OUT / f"shard_{args.shard_id}.lock"):
        run_shard(args.shard_id, args.device)


if __name__ == "__main__":
    main()
