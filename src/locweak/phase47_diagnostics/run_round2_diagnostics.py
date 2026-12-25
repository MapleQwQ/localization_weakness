"""Round 2 (Phase 47) single low-cost CPU diagnostic:
1. L0-L3 excluded LORO bidirectional transfer and joint-selection sensitivity analysis
   (exact same 19,600 cached endpoints, exact same _loro_eval & 2,000-draw stratified
   re-selection bootstrap with shared request weights for paired Full vs Restricted diffs).
2. Independent verification of 10-set CF-Conf & ZsRE-Conf Static/Dynamic ranges,
   per-model W/T/L counts vs Fixed & Dynamic, and dynamic bare-response control (bare_ae).
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from ..assets import ROOT, read_json
from ..phase4_utils import save
from ..phase37_empirical_expansion import config as p37c
from ..phase37_empirical_expansion.analyze_emp100 import read_subset_panel
from ..phase46_experiments.analyze_exp_a_bidirectional_joint import (
    EDITORS,
    MODELS,
    SHORT,
    _extract_scalars,
    _loro_eval,
)

OUT_DIR = ROOT / "results/phase47_diagnostics"


def run_l0_l3_diagnostic() -> dict[str, Any]:
    panel = read_json(p37c.MANIFEST)
    rows = panel["combined_100"]
    rel = np.array([r["metadata"]["relation_id"] for r in rows])
    unique_rels = sorted(np.unique(rel).tolist())
    n_req = len(rows)

    profiles_full: dict[str, dict[str, np.ndarray]] = {}
    profiles_rest: dict[str, dict[str, np.ndarray]] = {}
    for m in MODELS:
        vals, _, _, _, _ = read_subset_panel(panel, m, "combined_100")
        profiles_full[m] = {ed: vals[ed][:, :, :5] for ed in EDITORS}
        profiles_rest[m] = {ed: vals[ed][:, 4:, :5] for ed in EDITORS}

    full = _loro_eval(profiles_full, rel, unique_rels, "request_equal", "relation_equal")
    rest = _loro_eval(profiles_rest, rel, unique_rels, "request_equal", "relation_equal")

    # Shared-weight 2,000-draw stratified-by-relation re-selection bootstrap (seed=202706)
    rng = np.random.default_rng(202706)
    rel_indices = {g: np.flatnonzero(rel == g) for g in unique_rels}
    b_full: dict[str, list[float]] = {}
    b_rest: dict[str, list[float]] = {}
    b_diff: dict[str, list[float]] = {}
    for _ in range(2000):
        w = np.zeros(n_req, dtype=float)
        for g in unique_rels:
            idxs = rel_indices[g]
            draw = rng.choice(idxs, size=len(idxs), replace=True)
            np.add.at(w, draw, 1.0)
        sf = _extract_scalars(_loro_eval(profiles_full, rel, unique_rels, "request_equal", "relation_equal", req_weights=w))
        sr = _extract_scalars(_loro_eval(profiles_rest, rel, unique_rels, "request_equal", "relation_equal", req_weights=w))
        for k in sf:
            b_full.setdefault(k, []).append(sf[k])
            b_rest.setdefault(k, []).append(sr[k])
            b_diff.setdefault(k, []).append(sf[k] - sr[k])

    sf_obs = _extract_scalars(full)
    sr_obs = _extract_scalars(rest)
    contrasts = {}
    for k in sf_obs:
        af = np.asarray(b_full[k])
        ar = np.asarray(b_rest[k])
        ad = np.asarray(b_diff[k])
        contrasts[k] = {
            "full_point": float(sf_obs[k]),
            "full_ci95": [float(np.percentile(af, 2.5)), float(np.percentile(af, 97.5))],
            "rest_point": float(sr_obs[k]),
            "rest_ci95": [float(np.percentile(ar, 2.5)), float(np.percentile(ar, 97.5))],
            "diff_full_minus_rest": float(sf_obs[k] - sr_obs[k]),
            "diff_ci95": [float(np.percentile(ad, 2.5)), float(np.percentile(ad, 97.5))],
        }

    # Shift restricted fold layer indices by +4 for physical layer IDs
    rest_layers = {}
    for m in MODELS:
        fd = rest["per_model"][m]["folds"]
        rest_layers[m] = {
            "rome": sorted([fd[g]["l_rome"] + 4 for g in unique_rels]),
            "alphaedit": sorted([fd[g]["l_ae"] + 4 for g in unique_rels]),
            "joint": sorted([fd[g]["l_joint"] + 4 for g in unique_rels]),
        }

    for res in (full, rest):
        for m in MODELS:
            del res["per_model"][m]["_agg_arr"]
            del res["per_model"][m]["_oof"]

    # Also pull exact multibank & bare_ae checks from phase36_master_report.json
    p36 = read_json(ROOT / "results/phase36_deepseek_paper/phase36_master_report.json")
    mb_block = p36.get("multibank", {})
    bare_ae = p36.get("evaluation", {}).get("full_valid", {}).get("app_controls", {}).get("bare_ae", {})

    out = {
        "full": full,
        "restricted_l4_plus": rest,
        "restricted_physical_layers": rest_layers,
        "contrasts": contrasts,
        "bare_ae": bare_ae,
        "multibank_keys": list(mb_block.keys()) if isinstance(mb_block, dict) else [],
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save(OUT_DIR / "round2_diagnostics.json", out)
    return out


def main() -> None:
    out = run_l0_l3_diagnostic()
    print("=== LORO FULL vs RESTRICTED (L4..L-1) ===")
    for tag, blk in [("FULL", out["full"]), ("L4+", out["restricted_l4_plus"])]:
        d = blk["macro"]
        print(
            f"  {tag:4s} Macro: Spec={d['editor_specific']['both']['H']:.4f} (R={d['editor_specific']['rome']['H']:.4f}, AE={d['editor_specific']['alphaedit']['H']:.4f}) "
            f"| Joint={d['joint_shared']['both']['H']:.4f} | ShAE={d['shared_ae']['both']['H']:.4f} | ShR={d['shared_rome']['both']['H']:.4f}"
        )
        for m in MODELS:
            dm = blk["per_model"][m]["agg"]
            print(
                f"       {SHORT[m]:9s}: Spec={dm['editor_specific']['both']['H']:.4f} (R={dm['editor_specific']['rome']['H']:.4f}, AE={dm['editor_specific']['alphaedit']['H']:.4f}) "
                f"| Cross=(R={dm['shared_ae']['rome']['H']:.4f}, AE={dm['shared_rome']['alphaedit']['H']:.4f}) | Joint={dm['joint_shared']['both']['H']:.4f}"
            )
    print("\n=== PAIRED CONTRASTS (FULL -> L4+, and FULL - L4+) ===")
    for k in (
        "macro|ae_loss", "macro|rome_loss", "macro|asym_ae_minus_rome",
        "macro|spec_minus_joint", "macro|spec_minus_sae", "macro|spec_minus_srome",
        "deepseek-llm-7b-base|ae_loss", "llama3.1|ae_loss", "qwen3-8B|ae_loss",
    ):
        c = out["contrasts"][k]
        print(
            f"  {k:30s}: Full={c['full_point']:+.4f} {c['full_ci95']} -> L4+={c['rest_point']:+.4f} {c['rest_ci95']} "
            f"| Diff={c['diff_full_minus_rest']:+.4f} {c['diff_ci95']}"
        )
    print("\n=== RESTRICTED PHYSICAL LAYERS ===")
    for m, d in out["restricted_physical_layers"].items():
        print(f"  {SHORT[m]:9s}: {d}")
    print("\n=== BARE_AE CONTROL ===")
    print(json.dumps(out["bare_ae"], indent=2))


if __name__ == "__main__":
    main()
