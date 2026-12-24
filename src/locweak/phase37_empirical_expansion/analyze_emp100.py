"""Comprehensive statistical analysis for Phase 37: Original-50, New-50, Combined-100."""

from collections import Counter, defaultdict
from itertools import product

import numpy as np
from scipy.stats import spearmanr

from ..assets import read_json
from ..empirical import statistics as stats
from ..empirical.journal import merged
from ..empirical.metrics_v7 import compute_empirical_h
from ..empirical.studies import METRICS
from ..phase4_utils import save as save_json
from ..phase28_fixed import analyze_fixed_revision as ref
from ..phase28_fixed.common import STATIC, read_replay
from ..phase36_deepseek_paper import analyze_empirical as p36_emp
from ..phase36_deepseek_paper import config as p36
from . import config as c

METHODS = p36_emp.METHODS
DRAWS = p36_emp.DRAWS


def read_subset_panel(panel, tag, subset_name):
    """Load exact scans, locators, and W0 norms for original_50 / new_50 / combined_100."""
    rows = panel[subset_name]
    ids = [r["id"] for r in rows]
    n_req = len(ids)
    depth = c.DEPTHS[tag]

    emp50_manifest = p36.load_emp50()
    emp50_new = {r["id"] for r in p36.selected(emp50_manifest, tag)}
    emp50_digest = emp50_manifest["manifest_hash"]
    emp100_digest = panel["manifest_hash"]
    new50_ids = set(panel["new_50_ids"])

    p36_scans = (
        p36.collect(p36.EMP, f"scan_{tag}", emp50_digest)
        if subset_name != "new_50"
        else {}
    )
    p37_scans = (
        c.collect(c.EMP100, f"scan_{tag}", emp100_digest)
        if subset_name != "original_50"
        else {}
    )

    all_values = {}
    for ed in c.PRIMARY:
        old = (
            merged(ref.EMP / "scans", f"{tag}_{ed}_empirical", ("case_id", "layer"))
            if (tag != c.DEEP and subset_name != "new_50")
            else {}
        )
        recs = []
        for cid, l in product(ids, range(depth)):
            key = f"{ed}/{cid}/{l}"
            if cid in new50_ids:
                r = p37_scans[key]
            elif cid in emp50_new:
                r = p36_scans[key]
            else:
                r = old[cid, l]
            if (
                (r["model"], r["editor"], r["case_id"], r["layer"]) != (tag, ed, cid, l)
                or not r["weight_restored"]
                or r["n_mmlu_base_correct"] != c.MMLU[tag]
                or abs(compute_empirical_h(*(r[k] for k in METRICS[:4])) - r["h_score"])
                > 1e-12
            ):
                raise ValueError(f"Invalid scan {subset_name}/{tag}/{ed}/{cid}/{l}")
            recs.append([r[k] for k in (*METRICS, "kl_global", "param_update_norm")])
        a = np.array(recs, float).reshape(n_req, depth, -1)
        if not np.isfinite(a).all():
            raise ValueError(f"Nonfinite scan in {subset_name}/{tag}/{ed}")
        all_values[ed] = a

    picks, scores = {}, {}
    modules = Counter()
    for name in METHODS:
        stem = ref.LOCATORS[name]
        old = (
            merged(ref.EMP / "locators", f"{tag}_empirical_{stem}", ("case_id",))
            if (tag != c.DEEP and subset_name != "new_50")
            else {}
        )
        p36_loc = (
            p36.collect(p36.EMP, f"loc_{tag}_{stem}", emp50_digest)
            if subset_name != "new_50"
            else {}
        )
        p37_loc = (
            c.collect(c.EMP100, f"loc_{tag}_{stem}", emp100_digest)
            if subset_name != "original_50"
            else {}
        )
        locs = []
        for cid in ids:
            if cid in new50_ids:
                r = p37_loc[cid]
            elif cid in emp50_new:
                r = p36_loc[cid]
            else:
                r = old[cid,]
            if r["model"] != tag or r["case_id"] != cid or r["method"] != stem:
                raise ValueError(f"Misaligned locator {subset_name}/{tag}/{stem}/{cid}")
            locs.append(r)
        picks[name] = np.array([r["layer"] for r in locs])
        if name != "WilKE":
            scores[name] = np.array(
                [[r["scores"][str(l)] for l in range(depth)] for r in locs]
            )
        if stem == "fidal":
            picks["FiDAL-all@1"] = np.array(
                [r["metadata"]["eq4_picks"]["all@1"] for r in locs]
            )
            modules = Counter(r["metadata"]["eq4_all_at_1"]["module"] for r in locs)

    norm = read_json(p36.EMP / f"w0_down_proj_norms_{tag}.json")
    w = np.asarray(norm["norms"], float)
    if len(w) != depth or not (np.isfinite(w) & (w > 0)).all():
        raise ValueError(f"Invalid W0 norms for {tag}")
    picks["WilKE25"] = (all_values["rome"][:, :, 6] / w)[:, : depth // 2].argmin(1)

    if tag == c.DEEP:
        cal = read_json(p36.ds.LGA)["datasets"]["cf_sealed"]
        lga = {"LGA": cal["lga_layer"], ref.LGA_ALT: cal["unfiltered_layer"]}
        static = read_json(p36.ds.LOC / "oprank_ros_cf_sealed.json")["original"][
            "editors"
        ]
    else:
        lga = ref.lga_layers(tag)
        static = {
            ed: v[STATIC]
            for ed, v in read_replay(tag)["cf_sealed"].items()
            if ed in c.PRIMARY
        }
    picks.update({k: np.full(n_req, l) for k, l in lga.items()})
    return all_values, picks, scores, modules, static


def pooled_bootstrap_decomposition(panel_specs, subset_idx=None, draws=DRAWS, seed=42):
    """Exact paired shared-request plugin bootstrap for pooled swap decomposition.

    panel_specs: list of (H_matrix [n, L], picks [n]) for each included (model, editor, locator) panel.
    subset_idx: optional array of request indices (e.g., for leave-one-relation-out).

    In EVERY bootstrap draw, we resample the n requests once across all panels,
    recompute donor layer frequencies p_l and E_pi[H_pi] = sum_l p_l H_bar_l,
    and compute Random, Permuted, Observed, Total, Preference, Matching, and R = Pref/Total.
    """
    if not panel_specs:
        return None
    mats = []
    for h_full, picks in panel_specs:
        if subset_idx is not None:
            h_sub = h_full[subset_idx]
            p_sub = picks[subset_idx]
        else:
            h_sub = h_full
            p_sub = picks
        mats.append((h_sub, p_sub))

    n = mats[0][0].shape[0]
    k_panels = len(mats)

    # Point estimates
    rand_vals, perm_vals, obs_vals, perm_lso_vals = [], [], [], []
    # Precompute per-request arrays for fast exact bootstrap
    rand_req = np.zeros((k_panels, n))
    obs_req = np.zeros((k_panels, n))
    donor_mats = np.empty((k_panels, n, n))
    for p_idx, (h_sub, p_sub) in enumerate(mats):
        r_vec = h_sub.mean(1)
        d_mat = h_sub[:, p_sub]  # [n, n]: row i = recipient, col j = donor's layer
        o_vec = d_mat.diagonal()
        rand_req[p_idx] = r_vec
        obs_req[p_idx] = o_vec
        donor_mats[p_idx] = d_mat

        rand_vals.append(r_vec.mean())
        obs_vals.append(o_vec.mean())
        perm_vals.append(d_mat.mean())
        lso_mat_sum = d_mat.sum() - o_vec.sum()
        perm_lso_vals.append(lso_mat_sum / (n * (n - 1)))

    rand_m = float(np.mean(rand_vals))
    obs_m = float(np.mean(obs_vals))
    perm_m = float(np.mean(perm_vals))
    perm_lso_m = float(np.mean(perm_lso_vals))
    tot_m = obs_m - rand_m
    pref_m = perm_m - rand_m
    match_m = obs_m - perm_m
    pref_lso_m = perm_lso_m - rand_m
    match_lso_m = obs_m - perm_lso_m
    ret_pct = float(100.0 * pref_m / tot_m) if abs(tot_m) > 1e-12 else None
    ret_lso_pct = float(100.0 * pref_lso_m / tot_m) if abs(tot_m) > 1e-12 else None

    # Shared-request bootstrap (recomputing donor frequencies in every draw!)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(draws, n))
    counts = np.zeros((draws, n), dtype=float)
    np.add.at(counts, (np.arange(draws)[:, None], idx), 1.0)
    w = counts / n  # [draws, n]

    # Average across panels first since all panels share the same request resampling weights w!
    mean_rand_req = rand_req.mean(0)  # [n]
    mean_obs_req = obs_req.mean(0)  # [n]
    mean_donor = donor_mats.mean(0)  # [n, n]

    b_rand = w @ mean_rand_req
    b_obs = w @ mean_obs_req
    # E_pi[H_pi] in draw b = (1/n^2) sum_{i,j} c_i c_j D_{i,j} = w_b^T D w_b
    b_perm = np.einsum("bi,ij,bj->b", w, mean_donor, w)

    b_tot = b_obs - b_rand
    b_pref = b_perm - b_rand
    b_match = b_obs - b_perm
    valid_den = np.abs(b_tot) > 1e-12
    b_ret = np.where(valid_den, 100.0 * b_pref / np.where(valid_den, b_tot, 1.0), np.nan)

    return {
        "n_requests": n,
        "n_panels": k_panels,
        "random": rand_m,
        "permuted": perm_m,
        "permuted_lso": perm_lso_m,
        "observed": obs_m,
        "total": tot_m,
        "preference": pref_m,
        "matching": match_m,
        "preference_lso": pref_lso_m,
        "matching_lso": match_lso_m,
        "retained_pct": ret_pct,
        "retained_lso_pct": ret_lso_pct,
        "ci95": {
            "total": np.percentile(b_tot, [2.5, 97.5]).tolist(),
            "preference": np.percentile(b_pref, [2.5, 97.5]).tolist(),
            "matching": np.percentile(b_match, [2.5, 97.5]).tolist(),
            "retained_pct": np.nanpercentile(b_ret, [2.5, 97.5]).tolist(),
        },
        "bootstrap_diagnostics": {
            "small_total_lt_001": int((np.abs(b_tot) < 0.01).sum()),
            "negative_total": int((b_tot <= 0).sum()),
        },
    }


def analyze_cohort(panel, subset_name):
    rows = panel[subset_name]
    rel = np.array([r["metadata"]["relation_id"] for r in rows])
    unique_rels = sorted(np.unique(rel).tolist())

    panels, matching, profiles, choices, curves, depth, signals = (
        {},
        {},
        {},
        {},
        {},
        {},
        {},
    )
    groups = defaultdict(list)

    for tag in c.MODELS:
        values, picks, scores, modules, static = read_subset_panel(
            panel, tag, subset_name
        )
        profiles[tag] = {}
        choices[tag] = picks
        signals[tag] = {
            "picks": {m: v.tolist() for m, v in picks.items()},
            "fidal_modules": dict(modules),
            "boundary": stats.distribution(picks[ref.FIDAL], c.DEPTHS[tag]),
        }
        for ed, v in values.items():
            key = f"{tag}/{ed}"
            a = v[:, :, :5]
            h = profiles[tag][ed] = a[:, :, 4]
            layer = static[ed]["selected_layer"]
            panels[key] = p36_emp.effectiveness(a, picks, ed, layer)
            matching[key] = p36_emp.swaps(a, picks, rel)
            curves[key] = {
                "mean": a.mean(0).tolist(),
                "se": (a.std(0, ddof=1) / np.sqrt(len(a))).tolist(),
                "static": p36_emp.rank_stability(h, layer),
                "centered_rho": {
                    m: stats.summary(
                        stats.row_rho(p36_emp.centered(x), p36_emp.centered(h)), DRAWS
                    )
                    for m, x in scores.items()
                },
            }
            for group in ("overall", tag, ed, key):
                groups[group].append((v.reshape(-1, 7), a[:, c.FIXED_LAYERS[ed]]))

        r, b = profiles[tag]["rome"], profiles[tag]["alphaedit"]
        shared = int((r + b).mean(0).argmax())
        depth[tag] = {
            "spearman": {
                str(start): float(
                    spearmanr(r.mean(0)[start:], b.mean(0)[start:]).statistic
                )
                for start in (0, 4)
            },
            "transfer": ref.relation_transfer(profiles[tag], rel),
            "shared_layer": shared,
            "shared_H": float((r + b)[:, shared].mean() / 2),
            "separate_H": float((r.mean(0).max() + b.mean(0).max()) / 2),
        }
    depth[c.DEEP]["interaction_L2_L7"] = stats.paired_test(
        p36_emp.direct_interaction(
            profiles[c.DEEP]["rome"], profiles[c.DEEP]["alphaedit"]
        ),
        DRAWS,
    )

    checks = {
        k: p36_emp.diagnostics(np.concatenate(x), np.concatenate(f))
        for k, items in groups.items()
        for x, f in [zip(*items)]
    }
    expected_edits = len(rows) * 2 * sum(c.DEPTHS.values())
    if checks["overall"]["n"] != expected_edits:
        raise ValueError(
            f"Incomplete {subset_name}: got {checks['overall']['n']} != {expected_edits}"
        )

    counts = {
        base: ref.counts(
            [p["tests"][base][m] for p in panels.values() for m in ref.PUBLISHED]
        )
        for base in ("Random", "Fixed", "Uniform L5", "Uniform L6")
    }
    alternative = {tag: {**p, "WilKE": p["WilKE25"]} for tag, p in choices.items()}

    # Build exhaustive Section 4.4 Finding 2 sensitivity breakdowns
    all_specs = [
        (tag, ed, loc_name, profiles[tag][ed], choices[tag][loc_name])
        for tag in c.MODELS
        for ed in c.PRIMARY
        for loc_name in METHODS
    ]

    def specs_filter(fn):
        return [(h, p) for tag, ed, loc_name, h, p in all_specs if fn(tag, ed, loc_name)]

    f2_breakdowns = {
        "overall": pooled_bootstrap_decomposition(specs_filter(lambda *_: True)),
        "by_editor": {
            ed: pooled_bootstrap_decomposition(specs_filter(lambda t, e, l, ed=ed: e == ed))
            for ed in c.PRIMARY
        },
        "by_locator": {
            loc: pooled_bootstrap_decomposition(specs_filter(lambda t, e, l, loc=loc: l == loc))
            for loc in METHODS
        },
        "by_editor_locator": {
            f"{ed}/{loc}": pooled_bootstrap_decomposition(
                specs_filter(lambda t, e, l, ed=ed, loc=loc: e == ed and l == loc)
            )
            for ed in c.PRIMARY
            for loc in METHODS
        },
        "by_model": {
            m: pooled_bootstrap_decomposition(specs_filter(lambda t, e, l, m=m: t == m))
            for m in c.MODELS
        },
        "by_panel": {
            f"{t}/{e}/{l}": pooled_bootstrap_decomposition([(h, p)])
            for t, e, l, h, p in all_specs
        },
        "locator_subsets": {
            "CT+WilKE+FiDAL": pooled_bootstrap_decomposition(specs_filter(lambda *_: True)),
            "CT+WilKE": pooled_bootstrap_decomposition(
                specs_filter(lambda t, e, l: l in ("CT", "WilKE"))
            ),
            "CT+FiDAL": pooled_bootstrap_decomposition(
                specs_filter(lambda t, e, l: l in ("CT", ref.FIDAL))
            ),
            "WilKE+FiDAL": pooled_bootstrap_decomposition(
                specs_filter(lambda t, e, l: l in ("WilKE", ref.FIDAL))
            ),
            "CT+WilKE_ROME": pooled_bootstrap_decomposition(
                specs_filter(lambda t, e, l: e == "rome" and l in ("CT", "WilKE"))
            ),
            "CT+WilKE_AlphaEdit": pooled_bootstrap_decomposition(
                specs_filter(lambda t, e, l: e == "alphaedit" and l in ("CT", "WilKE"))
            ),
        },
        "leave_one_model_out": {
            f"drop_{m}": pooled_bootstrap_decomposition(
                specs_filter(lambda t, e, l, m=m: t != m)
            )
            for m in c.MODELS
        },
        "leave_one_relation_out": {
            f"drop_{r_id}": pooled_bootstrap_decomposition(
                specs_filter(lambda *_: True),
                subset_idx=np.flatnonzero(rel != r_id),
            )
            for r_id in unique_rels
        },
    }

    return {
        "subset": subset_name,
        "n_requests": len(rows),
        "n_edits": expected_edits,
        "relation_counts": dict(sorted(Counter(rel.tolist()).items())),
        "finding1": {
            "panels": panels,
            "counts": counts,
            "macro_H": {
                m: float(np.mean([p["means"][m]["H"] for p in panels.values()]))
                for m in next(iter(panels.values()))["means"]
            },
        },
        "finding2": {
            "panels": matching,
            "summary": p36_emp.swap_summary(matching),
            "breakdowns": f2_breakdowns,
            "editor_contrast": p36_emp.editor_contrast(profiles, choices),
            "wilke25_contrast": p36_emp.editor_contrast(profiles, alternative),
        },
        "finding3": {
            "metrics": ref.LABELS,
            "curves": curves,
            "depth": depth,
            "quarters": ref.band_analysis(profiles, rel, False),
            "thirds": ref.band_analysis(profiles, rel, True),
        },
        "diagnostics": checks,
        "locators": signals,
    }


def section61_static_vs_dynamic_swap():
    """Exact Section 6.1 swap decomposition on original prompt set using Phase 36 caches.

    Identity on exact identical active within-stratum requests matching Phase 36 app_swaps:
      H_S - H_D = (H_S - E_pi[H_{pi(D)}]) - (H_D - E_pi[H_{pi(D)}])
    """
    from ..phase28_fixed import analyze_fixed_revision as ref28
    from ..phase28_fixed.common import DYNAMIC, STATIC
    from ..phase36_deepseek_paper import analyze_evaluation as p36_ev
    from ..phase36_deepseek_paper.run_missing_endpoints import strata

    p36_master = read_json(p36.OUT / "phase36_master_report.json")
    choices, cache, _ = p36_ev.complete()

    # Build per-dataset per-stratum (S_vec, D_mat) per (model, editor) cell
    ds_blocks = {}
    for ds in p36.ds.ALL_DATASETS:
        groups = strata(ds, choices[c.DEEP][ds]["rome"])
        blocks = {}
        for g, ids in sorted(groups.items()):
            cell_s = {}
            cell_d = {}
            for tag, ed in p36_ev.CELLS:
                s_vec = np.array(
                    [
                        cache[ds, tag, ed, cid, choices[tag][ds][ed][cid][STATIC]]["h_score"]
                        for cid in ids
                    ],
                    dtype=float,
                )
                d_layers = [choices[tag][ds][ed][cid][DYNAMIC] for cid in ids]
                d_mat = np.array(
                    [
                        [cache[ds, tag, ed, cid, l]["h_score"] for l in d_layers]
                        for cid in ids
                    ],
                    dtype=float,
                )
                cell_s[(tag, ed)] = s_vec
                cell_d[(tag, ed)] = d_mat
            blocks[g] = (cell_s, cell_d)
        ds_blocks[ds] = blocks

    def _agg(datasets, cell_subset):
        n_total = 0
        sum_s = 0.0
        sum_d = 0.0
        sum_ord = 0.0
        sum_lso = 0.0
        k_cells = len(cell_subset)
        for ds in datasets:
            for _, (cell_s, cell_d) in ds_blocks[ds].items():
                s_mean = sum(cell_s[key] for key in cell_subset) / k_cells
                d_mean = sum(cell_d[key] for key in cell_subset) / k_cells
                m = len(s_mean)
                n_total += m
                sum_s += float(s_mean.sum())
                tr = float(np.trace(d_mean))
                tot = float(d_mean.sum())
                sum_d += tr
                sum_ord += tot / m
                sum_lso += (tot - tr) / (m - 1)
        hs = sum_s / n_total
        hd = sum_d / n_total
        eo = sum_ord / n_total
        el = sum_lso / n_total
        assert abs((hs - hd) - ((hs - eo) - (hd - eo))) < 1e-12
        assert abs((hs - hd) - ((hs - el) - (hd - el))) < 1e-12
        return {
            "n_active": n_total,
            "H_S": hs,
            "H_D": hd,
            "E_ord": eo,
            "E_lso": el,
            "S_minus_D": hs - hd,
            "static_dist_adv_ord": hs - eo,
            "dynamic_match_ord": hd - eo,
            "static_dist_adv_lso": hs - el,
            "dynamic_match_lso": hd - el,
        }

    out = {}
    for sp_label, ds_list in ref28.COLUMNS.items():
        overall = _agg(ds_list, p36_ev.CELLS)
        ref_swap = p36_master["evaluation"]["app_swaps"][sp_label]
        assert overall["n_active"] == ref_swap["n_active"], (
            f"{sp_label}: {overall['n_active']} vs {ref_swap['n_active']}"
        )
        assert abs(overall["H_D"] - ref_swap["observed"]) < 1e-12, (
            f"{sp_label}: H_D {overall['H_D']} vs {ref_swap['observed']}"
        )
        assert abs(overall["E_lso"] - ref_swap["exact_leave_self_out"]) < 1e-12, (
            f"{sp_label}: E_lso {overall['E_lso']} vs {ref_swap['exact_leave_self_out']}"
        )
        out[sp_label] = {
            **overall,
            "by_editor": {
                ed: _agg(ds_list, [(m, ed) for m in c.MODELS])
                for ed in c.PRIMARY
            },
            "by_model": {
                m: _agg(ds_list, [(m, ed) for ed in c.PRIMARY])
                for m in c.MODELS
            },
            "app_swaps_ref_n_active": ref_swap["n_active"],
            "app_swaps_p_two_sided_ordinary": ref_swap["ordinary"]["p_two_sided"],
            "app_swaps_p_holm_ordinary": ref_swap["ordinary"].get("p_holm"),
        }
    return out


def render_markdown(report):
    lines = ["# Phase 37 Empirical Study Expansion Summary (Original-50 / New-50 / Combined-100)", ""]
    lines.append("## 1. Finding 2 Overview Across Cohorts")
    lines.append("| Cohort | n | Random | Permuted | Observed | Total ΔH | Preference | Matching | Retained % | 95% CI (Retained %) | Holm Sig (of 18) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|")
    for k in ("original_50", "new_50", "combined_100"):
        b = report["cohorts"][k]["finding2"]["breakdowns"]["overall"]
        s = report["cohorts"][k]["finding2"]["summary"]["global/H"]
        ci = b["ci95"]["retained_pct"]
        lines.append(
            f"| {k} | {b['n_requests']} | {b['random']:.4f} | {b['permuted']:.4f} | {b['observed']:.4f} | "
            f"{b['total']:+.4f} | {b['preference']:+.4f} | {b['matching']:+.4f} | {b['retained_pct']:.1f}% | "
            f"[{ci[0]:.1f}%, {ci[1]:.1f}%] | {s['significant_positive']}/18 |"
        )

    c100 = report["cohorts"]["combined_100"]
    lines.append("\n## 2. Combined-100 Finding 2 Stratifications")
    lines.append("| Stratum | Panels | Random | Permuted | Observed | Total ΔH | Preference | Matching | Retained % | 95% CI (Match) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    bd = c100["finding2"]["breakdowns"]
    rows_to_show = [
        ("Overall (CT+WilKE+FiDAL)", bd["overall"]),
        *[(f"Editor: {k}", v) for k, v in bd["by_editor"].items()],
        *[(f"Locator: {k}", v) for k, v in bd["by_locator"].items()],
        *[(f"Model: {k}", v) for k, v in bd["by_model"].items()],
        *[(f"Subset: {k}", v) for k, v in bd["locator_subsets"].items()],
        *[(f"LOMO: {k}", v) for k, v in bd["leave_one_model_out"].items()],
    ]
    for label, v in rows_to_show:
        mci = v["ci95"]["matching"]
        ret = f"{v['retained_pct']:.1f}%" if v["retained_pct"] is not None else "—"
        lines.append(
            f"| {label} | {v['n_panels']} | {v['random']:.4f} | {v['permuted']:.4f} | {v['observed']:.4f} | "
            f"{v['total']:+.4f} | {v['preference']:+.4f} | {v['matching']:+.4f} | {ret} | [{mci[0]:+.4f}, {mci[1]:+.4f}] |"
        )

    lines.append("\n## 3. Combined-100 Finding 1 Macro H")
    lines.append("| Method | Original-50 | New-50 | Combined-100 |")
    lines.append("|---|---:|---:|---:|")
    for m in ("Random", "Fixed", "CT", "WilKE", "FiDAL-down@1", "LGA", "Best Fixed", "Oracle", "OpRank-Static"):
        lines.append(
            f"| {m} | {report['cohorts']['original_50']['finding1']['macro_H'][m]:.4f} | "
            f"{report['cohorts']['new_50']['finding1']['macro_H'][m]:.4f} | "
            f"{report['cohorts']['combined_100']['finding1']['macro_H'][m]:.4f} |"
        )

    lines.append("\n## 4. Section 6.1 OpRank-Static vs Dynamic OpRank Swap Decomposition (Original Bank)")
    lines.append("| Split | n_active | H_S | H_D | E_ord[π(D)] | S − D | Static Dist. Adv. (S − E) | Dynamic Match (D − E) |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for sp, v in report["section61_static_vs_dynamic_swap"].items():
        lines.append(
            f"| {sp} | {v['n_active']} | {v['H_S']:.4f} | {v['H_D']:.4f} | {v['E_ord']:.4f} | "
            f"{v['S_minus_D']:+.4f} | {v['static_dist_adv_ord']:+.4f} | {v['dynamic_match_ord']:+.4f} |"
        )
    return "\n".join(lines) + "\n"


def _to_builtin(obj):
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


def main():
    panel = c.load_emp100()
    cohorts = {
        name: analyze_cohort(panel, name)
        for name in ("original_50", "new_50", "combined_100")
    }
    # Verify exact parity of Original-50 against Phase 36 master report!
    p36_master = read_json(p36.OUT / "phase36_master_report.json")
    o50_ret = cohorts["original_50"]["finding2"]["summary"]["global/H"]["ordinary"]["retained_pct"]
    p36_ret = p36_master["empirical"]["finding2"]["summary"]["global/H"]["ordinary"]["retained_pct"]
    if abs(o50_ret - p36_ret) > 1e-10:
        raise ValueError(f"Original-50 parity mismatch: {o50_ret} vs {p36_ret}")

    report = _to_builtin(
        {
            "provenance": {
                "frozen": c.verify_frozen(),
                "emp100_manifest_hash": panel["manifest_hash"],
                "relation_counts": panel["relation_counts"],
                "shortfall_supplements": panel["shortfall_supplements"],
            },
            "cohorts": cohorts,
            "section61_static_vs_dynamic_swap": section61_static_vs_dynamic_swap(),
        }
    )
    save_json(c.OUT / "phase37_emp100_report.json", report)
    (c.OUT / "phase37_emp100_summary.md").write_text(
        render_markdown(report), encoding="utf-8"
    )
    print("Saved Phase 37 report & summary cleanly!")


if __name__ == "__main__":
    main()
