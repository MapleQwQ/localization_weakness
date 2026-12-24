"""Two exploratory analyses on the cached 100-request CounterFact full-layer scans.

1. Finding 2 stability across the two disjoint 50-request cohorts
   (Initial-50 = original Phase 36 scan, New-50 = Phase 37 expansion).
   For each cohort we compute layer preference, request matching and
   D = preference - matching, overall and by editor, with a shared-request
   bootstrap that resamples request IDs (shared across models, editors and
   locators), recomputes donor layer frequencies and the permutation
   expectation in every draw, and resamples the two cohorts independently.

2. Cross-cohort fixed-layer transfer. For each model-editor pair, select the
   layer with the highest mean H on one cohort and evaluate it on the other
   cohort (both directions). Layer selection is repeated inside every
   bootstrap draw so the intervals include selection uncertainty.

No new edits are run; no method, sample or evaluation split is changed.
"""

import numpy as np

from ..phase4_utils import save as save_json
from ..phase28_fixed import analyze_fixed_revision as ref
from ..phase37_empirical_expansion import config as c
from ..phase37_empirical_expansion.analyze_emp100 import METHODS, read_subset_panel
from ..assets import ROOT, read_json

OUT = ROOT / "results/phase38_paper_refinement"
P37_REPORT = ROOT / "results/phase37_empirical_expansion/phase37_emp100_report.json"
DRAWS = 10000
SEED = 38
COHORTS = ("initial", "new", "combined")
GROUPS = {
    "overall": lambda s: True,
    "rome": lambda s: s[1] == "rome",
    "alphaedit": lambda s: s[1] == "alphaedit",
    "ct_wilke": lambda s: s[2] in ("CT", "WilKE"),
    "ct_wilke/rome": lambda s: s[1] == "rome" and s[2] in ("CT", "WilKE"),
    "ct_wilke/alphaedit": lambda s: s[1] == "alphaedit" and s[2] in ("CT", "WilKE"),
    "fidal/rome": lambda s: s[1] == "rome" and s[2] == ref.FIDAL,
    "fidal/alphaedit": lambda s: s[1] == "alphaedit" and s[2] == ref.FIDAL,
}


def load():
    panel = c.load_emp100()
    rows = panel["combined_100"]
    new_ids = set(panel["new_50_ids"])
    is_new = np.array([r["id"] in new_ids for r in rows])
    if is_new.sum() != 50 or (~is_new).sum() != 50:
        raise ValueError("Cohort split is not 50/50")
    data = {}
    for tag in c.MODELS:
        values, picks, _, _, static = read_subset_panel(panel, tag, "combined_100")
        data[tag] = {
            "H": {ed: values[ed][:, :, 4] for ed in c.PRIMARY},
            "picks": picks,
            "static": {ed: int(static[ed]["selected_layer"]) for ed in c.PRIMARY},
        }
    return data, np.flatnonzero(~is_new), np.flatnonzero(is_new)


def cohort_weights(rng, idx_init, idx_new, n):
    """Return per-draw weights over the 100 requests for each cohort."""
    w = {}
    for name, idx in (("initial", idx_init), ("new", idx_new)):
        m = len(idx)
        draw = rng.integers(0, m, size=(DRAWS, m))
        counts = np.zeros((DRAWS, m))
        np.add.at(counts, (np.arange(DRAWS)[:, None], draw), 1.0)
        full = np.zeros((DRAWS, n))
        full[:, idx] = counts / m
        w[name] = full
    w["combined"] = 0.5 * (w["initial"] + w["new"])
    return w


def point_weights(idx_init, idx_new, n):
    w = {}
    for name, idx in (("initial", idx_init), ("new", idx_new)):
        v = np.zeros(n)
        v[idx] = 1.0 / len(idx)
        w[name] = v
    w["combined"] = np.full(n, 1.0 / n)
    return w


def panel_terms(h, picks, w):
    """Random, observed and permuted means for weights w ([n] or [B, n]).

    Donors are drawn from the same weighted cohort as recipients, so the
    permutation expectation is w^T D w with D[i, j] = H[i, pick_j].
    """
    donor = h[:, picks]
    rand = w @ h.mean(1)
    obs = w @ donor.diagonal()
    if w.ndim == 1:
        perm = w @ donor @ w
    else:
        perm = np.einsum("bi,ij,bj->b", w, donor, w)
    return rand, obs, perm


def ci(x):
    return np.percentile(x, [2.5, 97.5]).tolist()


def finding2_stability(data, idx_init, idx_new):
    n = len(idx_init) + len(idx_new)
    pw = point_weights(idx_init, idx_new, n)
    bw = cohort_weights(np.random.default_rng(SEED), idx_init, idx_new, n)
    specs = [
        (tag, ed, loc)
        for tag in c.MODELS
        for ed in c.PRIMARY
        for loc in METHODS
    ]
    point, boot = {}, {}
    for coh in COHORTS:
        point[coh] = {s: panel_terms(data[s[0]]["H"][s[1]], data[s[0]]["picks"][s[2]], pw[coh]) for s in specs}
        boot[coh] = {s: panel_terms(data[s[0]]["H"][s[1]], data[s[0]]["picks"][s[2]], bw[coh]) for s in specs}

    def aggregate(terms, keep):
        sel = [terms[s] for s in specs if keep(s)]
        rand = np.mean([t[0] for t in sel], 0)
        obs = np.mean([t[1] for t in sel], 0)
        perm = np.mean([t[2] for t in sel], 0)
        return {
            "random": rand,
            "observed": obs,
            "permuted": perm,
            "total": obs - rand,
            "preference": perm - rand,
            "matching": obs - perm,
            "D": (perm - rand) - (obs - perm),
        }

    keys = ("total", "preference", "matching", "D")
    groups = {}
    for gname, keep in GROUPS.items():
        res = {}
        bres = {}
        for coh in COHORTS:
            p = aggregate(point[coh], keep)
            b = aggregate(boot[coh], keep)
            bres[coh] = b
            res[coh] = {
                **{k: float(p[k]) for k in ("random", "permuted", "observed")},
                **{k: float(p[k]) for k in keys},
                "retained_pct": float(100 * p["preference"] / p["total"]),
                "ci95": {k: ci(b[k]) for k in keys},
                "P(D>0)": float(np.mean(b["D"] > 0)),
            }
        res["new_minus_initial"] = {
            k: {
                "delta": res["new"][k] - res["initial"][k],
                "ci95": ci(bres["new"][k] - bres["initial"][k]),
            }
            for k in keys
        }
        groups[gname] = res

    # Editor contrast (AlphaEdit - ROME) in matching, per cohort, and its cohort shift
    contrast = {}
    bcon = {}
    for coh in COHORTS:
        pa = aggregate(point[coh], lambda s: s[1] == "alphaedit")["matching"]
        pr = aggregate(point[coh], lambda s: s[1] == "rome")["matching"]
        ba = aggregate(boot[coh], lambda s: s[1] == "alphaedit")["matching"]
        br = aggregate(boot[coh], lambda s: s[1] == "rome")["matching"]
        bcon[coh] = ba - br
        contrast[coh] = {
            "alphaedit_minus_rome": float(pa - pr),
            "ci95": ci(ba - br),
            "P(>0)": float(np.mean(ba - br > 0)),
        }
    contrast["new_minus_initial"] = {
        "delta": contrast["new"]["alphaedit_minus_rome"] - contrast["initial"]["alphaedit_minus_rome"],
        "ci95": ci(bcon["new"] - bcon["initial"]),
    }

    # Per-panel matching in each cohort and cancellation accounting
    report = read_json(P37_REPORT)["cohorts"]
    rep_key = {"initial": "original_50", "new": "new_50", "combined": "combined_100"}
    panels = {}
    cancellation = {}
    for coh in COHORTS:
        rows = {}
        for s in specs:
            rand, obs, perm = point[coh][s]
            _, bobs, bperm = boot[coh][s]
            tag, ed, loc = s
            g = report[rep_key[coh]]["finding2"]["panels"][f"{tag}/{ed}"][loc]["global"]["H"]
            if abs(g["ordinary"]["matching"] - (obs - perm)) > 1e-10:
                raise ValueError(f"Panel mismatch {coh}/{s}")
            rows["/".join(s)] = {
                "preference": float(perm - rand),
                "matching": float(obs - perm),
                "matching_ci95": ci(bobs - bperm),
                "p_upper_lso": g["p"],
                "p_holm_18": g["p_holm"],
            }
        panels[coh] = rows
        m = np.array([v["matching"] for v in rows.values()])
        pos, neg = m[m > 0].sum(), m[m < 0].sum()
        cancellation[coh] = {
            "mean_matching": float(m.mean()),
            "mean_abs_matching": float(np.abs(m).mean()),
            "n_positive": int((m > 0).sum()),
            "n_negative": int((m < 0).sum()),
            "sum_positive": float(pos),
            "sum_negative": float(neg),
            "share_cancelled": float(1 - abs(m.sum()) / np.abs(m).sum()),
            "editor_means": {
                ed: float(np.mean([v["matching"] for k, v in rows.items() if f"/{ed}/" in k]))
                for ed in c.PRIMARY
            },
        }
    focal = "llama3.1/alphaedit/" + ref.FIDAL
    return {
        "groups": groups,
        "editor_contrast": contrast,
        "panels": panels,
        "cancellation": cancellation,
        "llama_alphaedit_fidal": {coh: panels[coh][focal] for coh in COHORTS},
    }


def transfer(data, idx_init, idx_new):
    """Cross-cohort fixed-layer transfer with selection inside each bootstrap draw."""
    n = len(idx_init) + len(idx_new)
    rng = np.random.default_rng(SEED + 1)
    bw = cohort_weights(rng, idx_init, idx_new, n)
    pw = point_weights(idx_init, idx_new, n)
    other = {"initial": "new", "new": "initial"}
    methods = ["Fixed", "Cross-cohort layer", "OpRank-Static", "CT", "WilKE", ref.FIDAL, "LGA", "Static Oracle"]
    pairs = {}
    agg_point = {m: [] for m in methods}
    agg_boot = {m: [] for m in methods}
    for tag in c.MODELS:
        for ed in c.PRIMARY:
            h = data[tag]["H"][ed]
            picks = data[tag]["picks"]
            means = {coh: pw[coh] @ h for coh in ("initial", "new")}
            bmeans = {coh: bw[coh] @ h for coh in ("initial", "new")}  # [B, L]
            sel = {coh: int(means[coh].argmax()) for coh in ("initial", "new")}
            bsel = {coh: bmeans[coh].argmax(1) for coh in ("initial", "new")}
            per_req = {
                "Fixed": h[:, c.FIXED_LAYERS[ed]],
                "OpRank-Static": h[:, data[tag]["static"][ed]],
                "CT": h[np.arange(n), picks["CT"]],
                "WilKE": h[np.arange(n), picks["WilKE"]],
                ref.FIDAL: h[np.arange(n), picks[ref.FIDAL]],
                "LGA": h[np.arange(n), picks["LGA"]],
            }
            point, boot = {}, {}
            for m, v in per_req.items():
                # Average of the two evaluation directions (each cohort evaluated once)
                point[m] = 0.5 * (pw["initial"] @ v + pw["new"] @ v)
                boot[m] = 0.5 * (bw["initial"] @ v + bw["new"] @ v)
            # Cross-cohort: evaluate layer chosen on the other cohort
            point["Cross-cohort layer"] = 0.5 * sum(means[e][sel[other[e]]] for e in ("initial", "new"))
            boot["Cross-cohort layer"] = 0.5 * sum(
                bmeans[e][np.arange(DRAWS), bsel[other[e]]] for e in ("initial", "new")
            )
            # In-sample static oracle on the evaluated cohort (hindsight reference)
            point["Static Oracle"] = 0.5 * sum(means[e].max() for e in ("initial", "new"))
            boot["Static Oracle"] = 0.5 * sum(bmeans[e].max(1) for e in ("initial", "new"))
            key = f"{tag}/{ed}"
            pairs[key] = {
                "layer_initial": sel["initial"],
                "layer_new": sel["new"],
                "fixed_layer": c.FIXED_LAYERS[ed],
                "oprank_static_layer": data[tag]["static"][ed],
                "H_on_new_of_initial_layer": float(means["new"][sel["initial"]]),
                "H_on_new_of_own_layer": float(means["new"][sel["new"]]),
                "H_on_initial_of_new_layer": float(means["initial"][sel["new"]]),
                "H_on_initial_of_own_layer": float(means["initial"][sel["initial"]]),
                "selection_agreement_bootstrap": float(np.mean(bsel["initial"] == bsel["new"])),
                "means": {m: float(point[m]) for m in methods},
            }
            for m in methods:
                agg_point[m].append(point[m])
                agg_boot[m].append(boot[m])
    macro = {m: float(np.mean(agg_point[m])) for m in methods}
    bmacro = {m: np.mean(agg_boot[m], 0) for m in methods}
    contrasts = {}
    for a, b in [
        ("Cross-cohort layer", "Fixed"),
        ("Cross-cohort layer", "OpRank-Static"),
        ("OpRank-Static", "Fixed"),
        ("Cross-cohort layer", "CT"),
        ("Cross-cohort layer", "WilKE"),
        ("OpRank-Static", "CT"),
        ("Static Oracle", "Cross-cohort layer"),
    ]:
        d = bmacro[a] - bmacro[b]
        contrasts[f"{a} - {b}"] = {
            "delta": macro[a] - macro[b],
            "ci95": ci(d),
            "p_two_sided": float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0)))),
        }
    # Exclude Llama-3.1 as a sensitivity (gains concentrate there in the evaluation)
    no_llama = {
        m: float(np.mean([p["means"][m] for k, p in pairs.items() if not k.startswith("llama")]))
        for m in methods
    }
    return {"pairs": pairs, "macro": macro, "contrasts": contrasts, "macro_without_llama": no_llama}


def render(res):
    L = ["# Phase 38 cached analyses", "", "## Finding 2 stability (D = preference - matching)", ""]
    L.append("| Group | Cohort | Total | Preference | Matching | D [95% CI] | Retained |")
    L.append("|---|---|---:|---:|---:|---|---:|")
    for g, v in res["finding2"]["groups"].items():
        for coh in COHORTS:
            x = v[coh]
            L.append(
                f"| {g} | {coh} | {x['total']:+.4f} | {x['preference']:+.4f} | {x['matching']:+.4f} | "
                f"{x['D']:+.4f} [{x['ci95']['D'][0]:+.4f}, {x['ci95']['D'][1]:+.4f}] | {x['retained_pct']:.1f}% |"
            )
        d = v["new_minus_initial"]
        L.append(
            f"| {g} | new-initial | {d['total']['delta']:+.4f} | {d['preference']['delta']:+.4f} | "
            f"{d['matching']['delta']:+.4f} | {d['D']['delta']:+.4f} [{d['D']['ci95'][0]:+.4f}, {d['D']['ci95'][1]:+.4f}] | |"
        )
    L += ["", "## Editor contrast in matching (AlphaEdit - ROME)", ""]
    for coh, v in res["finding2"]["editor_contrast"].items():
        L.append(f"- {coh}: {v}")
    L += ["", "## Cancellation", ""]
    for coh, v in res["finding2"]["cancellation"].items():
        L.append(f"- {coh}: {v}")
    L += ["", "## Llama/AlphaEdit/FiDAL", ""]
    for coh, v in res["finding2"]["llama_alphaedit_fidal"].items():
        L.append(f"- {coh}: {v}")
    L += ["", "## Cross-cohort fixed-layer transfer", "", "| Pair | L_init | L_new | Fixed | Cross | OpRank-S | CT | WilKE | FiDAL | LGA | Oracle |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for k, p in res["transfer"]["pairs"].items():
        m = p["means"]
        L.append(
            f"| {k} | {p['layer_initial']} | {p['layer_new']} | {m['Fixed']:.3f} | {m['Cross-cohort layer']:.3f} | "
            f"{m['OpRank-Static']:.3f} | {m['CT']:.3f} | {m['WilKE']:.3f} | {m[ref.FIDAL]:.3f} | {m['LGA']:.3f} | {m['Static Oracle']:.3f} |"
        )
    m = res["transfer"]["macro"]
    L.append(
        f"| Macro | | | {m['Fixed']:.3f} | {m['Cross-cohort layer']:.3f} | {m['OpRank-Static']:.3f} | {m['CT']:.3f} | "
        f"{m['WilKE']:.3f} | {m[ref.FIDAL]:.3f} | {m['LGA']:.3f} | {m['Static Oracle']:.3f} |"
    )
    L += ["", "### Contrasts", ""]
    for k, v in res["transfer"]["contrasts"].items():
        L.append(f"- {k}: {v['delta']:+.4f} [{v['ci95'][0]:+.4f}, {v['ci95'][1]:+.4f}], p={v['p_two_sided']:.4f}")
    L.append(f"- Without Llama: {res['transfer']['macro_without_llama']}")
    return "\n".join(L) + "\n"


def to_builtin(o):
    if isinstance(o, dict):
        return {str(k): to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_builtin(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def main():
    data, idx_init, idx_new = load()
    res = to_builtin(
        {
            "protocol": {
                "draws": DRAWS,
                "seed": SEED,
                "bootstrap": "request IDs resampled independently within each cohort, shared across models/editors/locators; donor frequencies and permutation expectations recomputed per draw; transfer layers reselected per draw",
                "exploratory": True,
            },
            "finding2": finding2_stability(data, idx_init, idx_new),
            "transfer": transfer(data, idx_init, idx_new),
        }
    )
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / "phase38_cached_analyses.json", res)
    (OUT / "phase38_cached_analyses.md").write_text(render(res), encoding="utf-8")
    print(render(res))


if __name__ == "__main__":
    main()
