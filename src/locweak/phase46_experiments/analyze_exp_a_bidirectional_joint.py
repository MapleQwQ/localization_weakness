"""Experiment A (Phase 46):
1. Re-analyze bidirectional LORO layer transfer on all 19,600 empirical edit endpoints
   (unrounded, Eff/Gen/Loc/KR breakdowns, per-relation consistency, and paired uncertainty
   that re-runs LORO training selection inside each resample).
2. New Jointly Selected Shared Layer control under the exact same LORO protocol:
   - Strategy 1: Editor-Specific Selection
   - Strategy 2: Shared ROME Layer
   - Strategy 3: Shared AlphaEdit Layer
   - Strategy 4: Jointly Selected Shared Layer
   Checks both primary weighting (request-equal train, relation-equal eval, matching Table 4)
   and sensitivity weightings (relation-equal train & eval; request-equal train & eval).
3. Auxiliary verification of Evaluation tables (CF-Conf, ZsRE-Conf) from raw unrounded caches.
4. Audits Finding 2 within-relation p=.052-.057 discrepancy and Split-Half Within-Relation
   numbers for Appendix Table 5.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from ..assets import ROOT, read_json
from ..phase4_utils import save
from ..phase28_fixed.common import STATIC, read_replay
from ..phase36_deepseek_paper import analyze_evaluation as p36_ae
from ..phase36_deepseek_paper import config as p36
from ..phase37_empirical_expansion import config as p37c
from ..phase37_empirical_expansion.analyze_emp100 import METHODS, read_subset_panel

OUT_DIR = ROOT / "results/phase46_experiments"
MODELS = p37c.MODELS
SHORT = {"deepseek-llm-7b-base": "DeepSeek", "llama3.1": "Llama-3.1", "qwen3-8B": "Qwen3"}
EDITORS = ("rome", "alphaedit")
METRIC_NAMES = ("Eff", "Gen", "Loc", "KR", "H")


def _loro_eval(
    profiles: dict[str, dict[str, np.ndarray]],
    rel: np.ndarray,
    unique_rels: list[str],
    train_weight: str = "request_equal",
    eval_weight: str = "relation_equal",
    req_weights: np.ndarray | None = None,
) -> dict[str, Any]:
    """Run all 4 LORO strategies across all 3 models & 2 editors.

    profiles[model][editor]: shape (n_req, depth, 5) with columns (Eff, Gen, Loc, KR, H).
    If req_weights (shape (n_req,)) is provided (from bootstrap), we weight requests within
    each training fold and held-out relation accordingly (maintaining strict disjointness
    between training relations and held-out relation!).
    """
    n_req = len(rel)
    if req_weights is None:
        w = np.ones(n_req, dtype=float)
    else:
        w = np.asarray(req_weights, dtype=float)

    rel_masks = {g: (rel == g) for g in unique_rels}
    per_model: dict[str, Any] = {}

    for m in MODELS:
        r_all = profiles[m]["rome"]       # (n, L, 5)
        a_all = profiles[m]["alphaedit"]  # (n, L, 5)
        r_h = r_all[:, :, 4]
        a_h = a_all[:, :, 4]

        folds: dict[str, Any] = {}
        # Store per-request OOF vectors (n, 5) for each strategy and editor
        oof = {
            s: {e: np.zeros((n_req, 5), dtype=float) for e in EDITORS}
            for s in ("editor_specific", "shared_rome", "shared_ae", "joint_shared")
        }

        for g in unique_rels:
            held = rel_masks[g]
            train = ~held

            # Compute training mean H(l) per editor
            if train_weight == "request_equal":
                tw = w[train]
                tw_sum = tw.sum()
                r_tr = (tw[:, None] * r_h[train]).sum(axis=0) / tw_sum
                a_tr = (tw[:, None] * a_h[train]).sum(axis=0) / tw_sum
            elif train_weight == "relation_equal":
                r_tr_list, a_tr_list = [], []
                for g2 in unique_rels:
                    if g2 == g:
                        continue
                    mk = rel_masks[g2]
                    wg = w[mk]
                    if wg.sum() > 0:
                        r_tr_list.append((wg[:, None] * r_h[mk]).sum(axis=0) / wg.sum())
                        a_tr_list.append((wg[:, None] * a_h[mk]).sum(axis=0) / wg.sum())
                r_tr = np.mean(r_tr_list, axis=0)
                a_tr = np.mean(a_tr_list, axis=0)
            else:
                raise ValueError(train_weight)

            l_rome = int(np.argmax(r_tr))
            l_ae = int(np.argmax(a_tr))
            l_joint = int(np.argmax(0.5 * (r_tr + a_tr)))

            # Fill OOF metrics on held-out relation
            oof["editor_specific"]["rome"][held] = r_all[held, l_rome]
            oof["editor_specific"]["alphaedit"][held] = a_all[held, l_ae]
            oof["shared_rome"]["rome"][held] = r_all[held, l_rome]
            oof["shared_rome"]["alphaedit"][held] = a_all[held, l_rome]
            oof["shared_ae"]["rome"][held] = r_all[held, l_ae]
            oof["shared_ae"]["alphaedit"][held] = a_all[held, l_ae]
            oof["joint_shared"]["rome"][held] = r_all[held, l_joint]
            oof["joint_shared"]["alphaedit"][held] = a_all[held, l_joint]

            hw = w[held]
            hw_sum = hw.sum()
            folds[g] = {
                "n_held": int(held.sum()),
                "l_rome": l_rome,
                "l_ae": l_ae,
                "l_joint": l_joint,
                "same_rome_ae": l_rome == l_ae,
                "joint_eq_rome": l_joint == l_rome,
                "joint_eq_ae": l_joint == l_ae,
                "metrics": {
                    s: {
                        e: (
                            (hw[:, None] * oof[s][e][held]).sum(axis=0) / hw_sum
                        ).tolist()
                        for e in EDITORS
                    }
                    for s in oof
                },
            }

        # Aggregate metrics across held-out folds
        agg: dict[str, dict[str, np.ndarray]] = {}
        for s in oof:
            agg[s] = {}
            for e in EDITORS:
                if eval_weight == "relation_equal":
                    agg[s][e] = np.mean([folds[g]["metrics"][s][e] for g in unique_rels], axis=0)
                elif eval_weight == "request_equal":
                    agg[s][e] = (w[:, None] * oof[s][e]).sum(axis=0) / w.sum()
                else:
                    raise ValueError(eval_weight)
            agg[s]["both"] = 0.5 * (agg[s]["rome"] + agg[s]["alphaedit"])

        per_model[m] = {
            "folds": folds,
            "agg": {s: {k: {METRIC_NAMES[i]: float(v[i]) for i in range(5)} for k, v in d.items()} for s, d in agg.items()},
            "_agg_arr": agg,
            "_oof": oof,
        }

    # Macro average across 3 models
    macro: dict[str, dict[str, Any]] = {}
    for s in ("editor_specific", "shared_rome", "shared_ae", "joint_shared"):
        macro[s] = {}
        for k in ("rome", "alphaedit", "both"):
            arr = np.mean([per_model[m]["_agg_arr"][s][k] for m in MODELS], axis=0)
            macro[s][k] = {METRIC_NAMES[i]: float(arr[i]) for i in range(5)}

    return {"per_model": per_model, "macro": macro}


def _extract_scalars(res: dict[str, Any]) -> dict[str, float]:
    """Extract scalar contrasts of interest from a _loro_eval result."""
    out: dict[str, float] = {}
    for scope in ("macro",) + MODELS:
        d = res["macro"] if scope == "macro" else res["per_model"][scope]["agg"]
        r_own = d["editor_specific"]["rome"]["H"]
        r_cross = d["shared_ae"]["rome"]["H"]
        a_own = d["editor_specific"]["alphaedit"]["H"]
        a_cross = d["shared_rome"]["alphaedit"]["H"]
        r_loss = r_own - r_cross
        a_loss = a_own - a_cross
        asym = a_loss - r_loss
        ed_spec = d["editor_specific"]["both"]["H"]
        joint = d["joint_shared"]["both"]["H"]
        s_rome = d["shared_rome"]["both"]["H"]
        s_ae = d["shared_ae"]["both"]["H"]
        out[f"{scope}|rome_loss"] = r_loss
        out[f"{scope}|ae_loss"] = a_loss
        out[f"{scope}|asym_ae_minus_rome"] = asym
        out[f"{scope}|spec_minus_joint"] = ed_spec - joint
        out[f"{scope}|spec_minus_joint_rome"] = r_own - d["joint_shared"]["rome"]["H"]
        out[f"{scope}|spec_minus_joint_ae"] = a_own - d["joint_shared"]["alphaedit"]["H"]
        out[f"{scope}|spec_minus_srome"] = ed_spec - s_rome
        out[f"{scope}|spec_minus_sae"] = ed_spec - s_ae
        out[f"{scope}|joint_minus_srome"] = joint - s_rome
        out[f"{scope}|joint_minus_sae"] = joint - s_ae
    return out


def run_exp_a() -> dict[str, Any]:
    panel = read_json(p37c.MANIFEST)
    rows = panel["combined_100"]
    rel = np.array([r["metadata"]["relation_id"] for r in rows])
    unique_rels = sorted(np.unique(rel).tolist())
    n_req = len(rows)

    profiles: dict[str, dict[str, np.ndarray]] = {}
    for m in MODELS:
        vals, _, _, _, _ = read_subset_panel(panel, m, "combined_100")
        profiles[m] = {ed: vals[ed][:, :, :5] for ed in EDITORS}

    # Primary weighting: exact match to Table 4 (relation_transfer)
    primary = _loro_eval(profiles, rel, unique_rels, "request_equal", "relation_equal")
    # Verify exact parity with phase37_emp100_report.json
    p37_rep = read_json(ROOT / "results/phase37_empirical_expansion/phase37_emp100_report.json")
    for m in MODELS:
        ref_t = p37_rep["cohorts"]["combined_100"]["finding3"]["depth"][m]["transfer"]
        for ed in EDITORS:
            got_own = primary["per_model"][m]["agg"]["editor_specific"][ed]["H"]
            got_cross = primary["per_model"][m]["agg"]["shared_ae" if ed == "rome" else "shared_rome"][ed]["H"]
            assert abs(got_own - ref_t[ed]["own"]) < 1e-12, (m, ed, got_own, ref_t[ed]["own"])
            assert abs(got_cross - ref_t[ed]["transferred"]) < 1e-12, (m, ed, got_cross, ref_t[ed]["transferred"])

    # Weighting sensitivities
    sens_rel_rel = _loro_eval(profiles, rel, unique_rels, "relation_equal", "relation_equal")
    sens_req_req = _loro_eval(profiles, rel, unique_rels, "request_equal", "request_equal")

    # Resampling uncertainty for LORO:
    # Method 1 (Primary): Stratified-by-relation shared-request bootstrap WITH full re-selection
    # inside each training fold! Preserves exact relation counts and strict disjointness between
    # train and held-out relations, while propagating BOTH training-selection variability AND
    # held-out evaluation variability across identical resampled requests for all models/editors.
    n_boot = 2000
    rng = np.random.default_rng(202706)
    rel_indices = {g: np.flatnonzero(rel == g) for g in unique_rels}
    boot_reselect: dict[str, list[float]] = {}
    for b in range(n_boot):
        w = np.zeros(n_req, dtype=float)
        for g in unique_rels:
            idxs = rel_indices[g]
            draw = rng.choice(idxs, size=len(idxs), replace=True)
            np.add.at(w, draw, 1.0)
        res_b = _loro_eval(profiles, rel, unique_rels, "request_equal", "relation_equal", req_weights=w)
        sc = _extract_scalars(res_b)
        for k, v in sc.items():
            boot_reselect.setdefault(k, []).append(v)

    # Method 2 (Fixed-OOF sensitivity): Paired request bootstrap & sign-flip over realized OOF
    # predictions (fixing the 10-fold selected layers, evaluating request-level uncertainty).
    # Relation-equal weighting assigns each request i in relation g weight w_i = 1/(10 * n_g).
    req_rel_w = np.array([1.0 / (len(unique_rels) * np.sum(rel == r)) for r in rel], dtype=float)
    rng2 = np.random.default_rng(202707)
    n_draws_oof = 10000
    boot_fixed_oof: dict[str, Any] = {}
    for scope in ("macro",) + MODELS:
        ms = MODELS if scope == "macro" else (scope,)
        def _oof_h(strat: str, ed: str) -> np.ndarray:
            if ed == "both":
                return np.mean([0.5 * (primary["per_model"][m]["_oof"][strat]["rome"][:, 4] + primary["per_model"][m]["_oof"][strat]["alphaedit"][:, 4]) for m in ms], axis=0)
            return np.mean([primary["per_model"][m]["_oof"][strat][ed][:, 4] for m in ms], axis=0)

        pairs = {
            "rome_loss": _oof_h("editor_specific", "rome") - _oof_h("shared_ae", "rome"),
            "ae_loss": _oof_h("editor_specific", "alphaedit") - _oof_h("shared_rome", "alphaedit"),
            "asym_ae_minus_rome": (_oof_h("editor_specific", "alphaedit") - _oof_h("shared_rome", "alphaedit"))
                                  - (_oof_h("editor_specific", "rome") - _oof_h("shared_ae", "rome")),
            "spec_minus_joint": _oof_h("editor_specific", "both") - _oof_h("joint_shared", "both"),
            "spec_minus_joint_rome": _oof_h("editor_specific", "rome") - _oof_h("joint_shared", "rome"),
            "spec_minus_joint_ae": _oof_h("editor_specific", "alphaedit") - _oof_h("joint_shared", "alphaedit"),
            "spec_minus_srome": _oof_h("editor_specific", "both") - _oof_h("shared_rome", "both"),
            "spec_minus_sae": _oof_h("editor_specific", "both") - _oof_h("shared_ae", "both"),
        }
        # Stratified-by-relation bootstrap for fixed OOF
        for cname, diff in pairs.items():
            obs = float(np.sum(req_rel_w * diff))
            # Draw stratified within each relation
            b_vals = np.zeros(n_draws_oof, dtype=float)
            for g in unique_rels:
                idxs = rel_indices[g]
                d_g = diff[idxs]
                draw_idx = rng2.integers(0, len(idxs), size=(n_draws_oof, len(idxs)))
                b_vals += d_g[draw_idx].mean(axis=1) / len(unique_rels)
            signs = rng2.choice((-1.0, 1.0), size=(n_draws_oof, n_req))
            perm = (signs * (req_rel_w * diff)[None, :]).sum(axis=1)
            p_sf = float((np.sum(np.abs(perm) >= abs(obs) - 1e-15) + 1) / (n_draws_oof + 1))
            boot_fixed_oof[f"{scope}|{cname}"] = {
                "mean": obs,
                "ci95_fixed_oof": [float(np.percentile(b_vals, 2.5)), float(np.percentile(b_vals, 97.5))],
                "p_signflip_fixed_oof": p_sf,
            }

    obs_scalars = _extract_scalars(primary)
    contrasts: dict[str, Any] = {}
    for k, obs in obs_scalars.items():
        arr = np.asarray(boot_reselect[k])
        entry = {
            "point": float(obs),
            "ci95_reselect": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "p_boot_gt0": float(np.mean(arr > 0)),
            "p_boot_lt0": float(np.mean(arr < 0)),
        }
        if k in boot_fixed_oof:
            entry.update(boot_fixed_oof[k])
        contrasts[k] = entry

    # Per-relation fold summary (consistency across 10 relations)
    fold_stats: dict[str, Any] = {}
    for m in MODELS:
        fdict = primary["per_model"][m]["folds"]
        same_ra = sum(1 for g in unique_rels if fdict[g]["same_rome_ae"])
        j_eq_r = sum(1 for g in unique_rels if fdict[g]["joint_eq_rome"])
        j_eq_a = sum(1 for g in unique_rels if fdict[g]["joint_eq_ae"])
        r_losses = [fdict[g]["metrics"]["editor_specific"]["rome"][4] - fdict[g]["metrics"]["shared_ae"]["rome"][4] for g in unique_rels]
        a_losses = [fdict[g]["metrics"]["editor_specific"]["alphaedit"][4] - fdict[g]["metrics"]["shared_rome"]["alphaedit"][4] for g in unique_rels]
        sj_diffs = [
            0.5 * (fdict[g]["metrics"]["editor_specific"]["rome"][4] + fdict[g]["metrics"]["editor_specific"]["alphaedit"][4])
            - 0.5 * (fdict[g]["metrics"]["joint_shared"]["rome"][4] + fdict[g]["metrics"]["joint_shared"]["alphaedit"][4])
            for g in unique_rels
        ]
        asym_diffs = [a - r for a, r in zip(a_losses, r_losses)]
        fold_stats[m] = {
            "same_rome_ae_folds": same_ra,
            "joint_eq_rome_folds": j_eq_r,
            "joint_eq_ae_folds": j_eq_a,
            "rome_layers": dict(sorted(Counter(fdict[g]["l_rome"] for g in unique_rels).items())),
            "ae_layers": dict(sorted(Counter(fdict[g]["l_ae"] for g in unique_rels).items())),
            "joint_layers": dict(sorted(Counter(fdict[g]["l_joint"] for g in unique_rels).items())),
            "rome_loss_wtl": [sum(x > 1e-12 for x in r_losses), sum(abs(x) <= 1e-12 for x in r_losses), sum(x < -1e-12 for x in r_losses)],
            "ae_loss_wtl": [sum(x > 1e-12 for x in a_losses), sum(abs(x) <= 1e-12 for x in a_losses), sum(x < -1e-12 for x in a_losses)],
            "asym_ae_gt_rome_wtl": [sum(x > 1e-12 for x in asym_diffs), sum(abs(x) <= 1e-12 for x in asym_diffs), sum(x < -1e-12 for x in asym_diffs)],
            "spec_gt_joint_wtl": [sum(x > 1e-12 for x in sj_diffs), sum(abs(x) <= 1e-12 for x in sj_diffs), sum(x < -1e-12 for x in sj_diffs)],
        }

    # Strip non-serializable arrays
    for res in (primary, sens_rel_rel, sens_req_req):
        for m in MODELS:
            del res["per_model"][m]["_agg_arr"]
            del res["per_model"][m]["_oof"]

    # Section 3.3: Auxiliary verification from raw unrounded CF-Conf and ZsRE-Conf caches
    _, cache, _ = p36_ae.complete()
    eval_aux: dict[str, Any] = {}
    for ds_name, replay_key in (("cf_confirm", "cf_sealed"), ("zsre_confirm", "zsre")):
        per_m_aux: dict[str, Any] = {}
        for m in MODELS:
            if m == "deepseek-llm-7b-base":
                loc = read_json(p36.ds.LOC / f"oprank_ros_{replay_key}.json")["original"]["editors"]
                l_r = int(loc["rome"]["selected_layer"])
                l_a = int(loc["alphaedit"]["selected_layer"])
            else:
                rep = read_replay(m)[replay_key]
                l_r = int(rep["rome"][STATIC]["selected_layer"])
                l_a = int(rep["alphaedit"][STATIC]["selected_layer"])
            cids_r = sorted({cid for (d, mo, ed, cid, l) in cache if d == ds_name and mo == m and ed == "rome" and l == l_r})
            cids_a = sorted({cid for (d, mo, ed, cid, l) in cache if d == ds_name and mo == m and ed == "alphaedit" and l == l_a})
            assert cids_r == cids_a
            def mean_h(ed: str, layer: int) -> float:
                return float(np.mean([float(cache[(ds_name, m, ed, cid, layer)]["h_score"]) for cid in cids_r]))
            r_own, r_ae = mean_h("rome", l_r), mean_h("rome", l_a)
            a_own, a_r = mean_h("alphaedit", l_a), mean_h("alphaedit", l_r)
            per_m_aux[m] = {
                "n_requests": len(cids_r),
                "l_rome": l_r,
                "l_ae": l_a,
                "same_layer": l_r == l_a,
                "rome_at_rome": r_own,
                "rome_at_ae": r_ae,
                "ae_at_ae": a_own,
                "ae_at_rome": a_r,
                "editor_specific": 0.5 * (r_own + a_own),
                "shared_rome": 0.5 * (r_own + a_r),
                "shared_ae": 0.5 * (r_ae + a_own),
            }
        eval_aux[ds_name] = {
            "per_model": per_m_aux,
            "macro": {
                k: float(np.mean([per_m_aux[m][k] for m in MODELS]))
                for k in ("rome_at_rome", "rome_at_ae", "ae_at_ae", "ae_at_rome", "editor_specific", "shared_rome", "shared_ae")
            },
        }

    # Audit Finding 2 within-relation p=.052 vs .057 & Split-Half Within-Relation numbers for Table 5
    f2_audit: dict[str, Any] = {}
    for sub in ("original_50", "new_50", "combined_100"):
        sub_rows = panel[sub]
        sub_rel = np.array([r["metadata"]["relation_id"] for r in sub_rows])
        sub_u = sorted(np.unique(sub_rel).tolist())
        sub_n = len(sub_rows)
        # Collect per-request within-relation matching for all 18 panels
        panel_wr_diffs = {}
        for m in MODELS:
            vals, picks, _, _, _ = read_subset_panel(panel, m, sub)
            for ed in EDITORS:
                h = vals[ed][:, :, 4]
                for loc in METHODS:
                    p = picks[loc]
                    obs_vec = h[np.arange(sub_n), p]
                    shuf_vec = np.zeros(sub_n, dtype=float)
                    for g in sub_u:
                        idx = np.flatnonzero(sub_rel == g)
                        # donor frequencies within relation g
                        dmat = h[np.ix_(idx, p[idx])]  # (n_g, n_g)
                        shuf_vec[idx] = dmat.mean(axis=1)
                    panel_wr_diffs[(m, ed, loc)] = obs_vec - shuf_vec
        def mean_diff(pred):
            arrs = [v for k, v in panel_wr_diffs.items() if pred(*k)]
            return np.mean(arrs, axis=0)
        d_all = mean_diff(lambda m, e, l: True)
        d_rome = mean_diff(lambda m, e, l: e == "rome")
        d_ae = mean_diff(lambda m, e, l: e == "alphaedit")
        d_cw = mean_diff(lambda m, e, l: l in ("CT", "WilKE"))
        d_cw_r = mean_diff(lambda m, e, l: e == "rome" and l in ("CT", "WilKE"))
        d_cw_a = mean_diff(lambda m, e, l: e == "alphaedit" and l in ("CT", "WilKE"))
        f2_audit[sub] = {
            "overall_wr": float(d_all.mean()),
            "rome_wr": float(d_rome.mean()),
            "ae_wr": float(d_ae.mean()),
            "ae_minus_rome_wr": float((d_ae - d_rome).mean()),
            "ct_wilke_wr": float(d_cw.mean()),
            "ct_wilke_rome_wr": float(d_cw_r.mean()),
            "ct_wilke_ae_wr": float(d_cw_a.mean()),
        }
        if sub == "combined_100":
            # Exact check of sign-flip p-value across seeds and draw counts!
            diff_ar = d_ae - d_rome
            sf_checks = {}
            for seed, n_dr in ((0, 10000), (42, 10000), (2027, 10000), (202705, 10000), (42, 100000)):
                r_sf = np.random.default_rng(seed)
                s = r_sf.choice((-1.0, 1.0), size=(n_dr, sub_n))
                perm = (s * diff_ar[None, :]).mean(axis=1)
                p_val = float((np.sum(np.abs(perm) >= abs(diff_ar.mean()) - 1e-15) + 1) / (n_dr + 1))
                sf_checks[f"seed_{seed}_{n_dr}"] = p_val
            # Also check phase37_emp100_report.json's own stored value!
            ec = p37_rep["cohorts"]["combined_100"]["finding2"]["editor_contrast"]
            f2_audit["combined_100_p_audit"] = {
                "stored_in_p37_report": ec,
                "signflip_checks": sf_checks,
            }

    out = {
        "primary_weighting": "request_equal_train__relation_equal_eval",
        "primary": primary,
        "sensitivity_rel_rel": sens_rel_rel,
        "sensitivity_req_req": sens_req_req,
        "contrasts": contrasts,
        "fold_stats": fold_stats,
        "eval_aux": eval_aux,
        "f2_audit": f2_audit,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    save(OUT_DIR / "exp_a_bidirectional_joint.json", out)
    return out


def main() -> None:
    out = run_exp_a()
    print("\n================ EXP A: BIDIRECTIONAL TRANSFER & JOINT SHARED LAYER (LORO, n=100) ================")
    for label, block in [
        ("PRIMARY (req-eq train, rel-eq eval)", out["primary"]),
        ("SENS 1 (rel-eq train, rel-eq eval)", out["sensitivity_rel_rel"]),
        ("SENS 2 (req-eq train, req-eq eval)", out["sensitivity_req_req"]),
    ]:
        print(f"\n--- {label} ---")
        for scope in ("macro",) + MODELS:
            d = block["macro"] if scope == "macro" else block["per_model"][scope]["agg"]
            nm = "3-Model Avg" if scope == "macro" else SHORT[scope]
            print(
                f"  {nm:11s} | Spec={d['editor_specific']['both']['H']:.4f} (R={d['editor_specific']['rome']['H']:.4f}, AE={d['editor_specific']['alphaedit']['H']:.4f}) "
                f"| Joint={d['joint_shared']['both']['H']:.4f} (R={d['joint_shared']['rome']['H']:.4f}, AE={d['joint_shared']['alphaedit']['H']:.4f}) "
                f"| ShR={d['shared_rome']['both']['H']:.4f} (AE={d['shared_rome']['alphaedit']['H']:.4f}) "
                f"| ShAE={d['shared_ae']['both']['H']:.4f} (R={d['shared_ae']['rome']['H']:.4f})"
            )

    print("\n--- KEY PAIRED CONTRASTS (PRIMARY) ---")
    for k in (
        "macro|rome_loss", "macro|ae_loss", "macro|asym_ae_minus_rome",
        "macro|spec_minus_joint", "macro|spec_minus_joint_rome", "macro|spec_minus_joint_ae",
        "macro|spec_minus_srome", "macro|spec_minus_sae",
        "deepseek-llm-7b-base|rome_loss", "deepseek-llm-7b-base|ae_loss", "deepseek-llm-7b-base|asym_ae_minus_rome", "deepseek-llm-7b-base|spec_minus_joint",
        "llama3.1|rome_loss", "llama3.1|ae_loss", "llama3.1|asym_ae_minus_rome", "llama3.1|spec_minus_joint",
        "qwen3-8B|rome_loss", "qwen3-8B|ae_loss", "qwen3-8B|asym_ae_minus_rome", "qwen3-8B|spec_minus_joint",
    ):
        c = out["contrasts"][k]
        print(
            f"  {k:44s}: {c['point']:+.4f} | reselect 95% CI [{c['ci95_reselect'][0]:+.4f}, {c['ci95_reselect'][1]:+.4f}] "
            f"| fixed-OOF 95% CI [{c['ci95_fixed_oof'][0]:+.4f}, {c['ci95_fixed_oof'][1]:+.4f}] p_sf={c['p_signflip_fixed_oof']:.4f}"
        )

    print("\n--- FOLD CONSISTENCY & LAYER DISTRIBUTIONS ---")
    for m in MODELS:
        fs = out["fold_stats"][m]
        print(f"  {SHORT[m]:9s}: same(R,AE)={fs['same_rome_ae_folds']}/10 | J==R:{fs['joint_eq_rome_folds']}/10 J==AE:{fs['joint_eq_ae_folds']}/10 | R_layers={fs['rome_layers']} AE_layers={fs['ae_layers']} J_layers={fs['joint_layers']}")
        print(f"             W/T/L: R_loss={fs['rome_loss_wtl']} AE_loss={fs['ae_loss_wtl']} Asym(AE>R)={fs['asym_ae_gt_rome_wtl']} Spec>Joint={fs['spec_gt_joint_wtl']}")

    print("\n--- SUB-METRIC BREAKDOWNS (PRIMARY, 3-Model Avg) ---")
    for s in ("editor_specific", "joint_shared", "shared_rome", "shared_ae"):
        for ed in ("rome", "alphaedit"):
            mm = out["primary"]["macro"][s][ed]
            print(f"  {s:15s} / {ed:9s}: Eff={mm['Eff']:.3f} Gen={mm['Gen']:.3f} Loc={mm['Loc']:.3f} KR={mm['KR']:.3f} H={mm['H']:.4f}")

    print("\n--- PER-MODEL SUB-METRIC BREAKDOWNS (PRIMARY, Own vs Cross vs Joint) ---")
    for m in MODELS:
        print(f"  [{SHORT[m]}]")
        for ed, cross_s in (("rome", "shared_ae"), ("alphaedit", "shared_rome")):
            for lbl, st in (("Own", "editor_specific"), ("Cross", cross_s), ("Joint", "joint_shared")):
                mm = out["primary"]["per_model"][m]["agg"][st][ed]
                print(f"    {ed:9s} {lbl:5s}: Eff={mm['Eff']:.3f} Gen={mm['Gen']:.3f} Loc={mm['Loc']:.3f} KR={mm['KR']:.3f} H={mm['H']:.4f}")

    print("\n--- SECTION 3.3: EVALUATION AUXILIARY VERIFICATION (RAW UNROUNDED) ---")
    for ds in ("cf_confirm", "zsre_confirm"):
        mk = out["eval_aux"][ds]["macro"]
        print(f"  {ds:12s} Macro: Spec={mk['editor_specific']:.4f} | ShR={mk['shared_rome']:.4f} | ShAE={mk['shared_ae']:.4f} | R@R={mk['rome_at_rome']:.4f} R@AE={mk['rome_at_ae']:.4f} AE@AE={mk['ae_at_ae']:.4f} AE@R={mk['ae_at_rome']:.4f}")
        for m in MODELS:
            pm = out["eval_aux"][ds]["per_model"][m]
            print(f"    {SHORT[m]:9s} (n={pm['n_requests']}, L_R={pm['l_rome']}, L_AE={pm['l_ae']}): R@R={pm['rome_at_rome']:.4f} R@AE={pm['rome_at_ae']:.4f} | AE@AE={pm['ae_at_ae']:.4f} AE@R={pm['ae_at_rome']:.4f}")

    print("\n--- FINDING 2 WITHIN-RELATION SPLIT-HALF & P-VALUE AUDIT ---")
    for sub in ("original_50", "new_50", "combined_100"):
        print(f"  {sub:12s}: {out['f2_audit'][sub]}")
    print("  p_audit:", out["f2_audit"]["combined_100_p_audit"]["signflip_checks"])
    print("  p37_report stored within_relation:", out["f2_audit"]["combined_100_p_audit"]["stored_in_p37_report"]["within_relation"])


if __name__ == "__main__":
    main()
