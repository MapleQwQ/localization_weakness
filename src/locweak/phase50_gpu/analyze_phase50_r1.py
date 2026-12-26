"""Offline estimates and paired percentile intervals. Row zero is always the point estimate."""

import argparse
import os
from collections import Counter
from itertools import product

import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

from scripts.run_phase49_r3_analyses import _freq_constrained_opt

from ..phase4_utils import save
from . import run_exp2_interventions as exp2
from . import run_exp3_zsre as exp3
from .plan_and_load import (
    AE,
    BONUS,
    CF,
    CORE,
    DATASETS,
    DIRECTORIES,
    DS,
    EDITORS,
    LL,
    LOCALIZERS,
    MODELS,
    OUT,
    ROOT,
    TEN_BANKS,
    ZS,
    R,
    checked_plan,
    complete,
    controls,
    load_eval_ids,
    load_phase50_endpoints,
    plan_keys,
    read_json,
    records,
    require,
    scan,
    validate_endpoint,
)

N = 10000
PAIRS = list(product(MODELS, EDITORS))


def ci(x):
    return {"estimate": float(x[0]), "ci95": np.percentile(x[1:], [2.5, 97.5]).tolist()}


def summarize(series):
    return {k: ci(v) for k, v in series.items()}


def weights(rng, n):
    idx = rng.integers(n, size=(N, n))
    out = np.zeros((N + 1, n))
    out[0] = 1
    np.add.at(out[1:], (np.arange(N)[:, None], idx), 1.0)
    return out / n


def two_way(n=10):
    rng = np.random.default_rng(202761)
    return weights(rng, n), weights(rng, 200)


def paired_dot(x, y):
    return np.einsum("ij,ij->i", x, y)


def bank_mean(values, bw, rw):
    return paired_dot(rw @ values.T, bw)


def masked(rw, mask):
    w = rw[:, mask]
    return w / w.sum(axis=1, keepdims=True)


def macro(rows):
    return {k: np.mean([r[k] for r in rows], axis=0) for k in rows[0]}


def hvec(cache, ds, m, e, ids, layer):
    return np.array([cache[ds, m, e, i, int(layer)]["h_score"] for i in ids], float)


def matrix(cache, ds, m, e, ids):
    return np.array(
        [
            [
                cache.get((ds, m, e, i, l), {}).get("h_score", np.nan)
                for l in range(scan.DEPTHS[m])
            ]
            for i in ids
        ],
        float,
    )


def shuffled(h, p, w):
    # Compress repeated donor columns. Re-estimate frequencies AND layer means on every draw.
    layers, inv = np.unique(p, return_inverse=True)
    hm = h[:, layers]
    require(np.isfinite(hm).all(), "Incomplete donor support")
    d = w @ hm[np.arange(len(p)), inv]
    q = paired_dot(w @ hm, w @ np.eye(len(layers))[inv])
    return d, q


def within(h, p, rels, mask):
    groups = Counter(rels[mask])
    rng = np.random.default_rng(4904)
    w = np.zeros(N + 1)
    size = sum(v for v in groups.values() if v > 1)
    for rel, n in sorted(groups.items()):
        if n > 1:
            sel = mask & (rels == rel)
            d, q = shuffled(h[sel], p[sel], weights(rng, n))
            w += (d - q) * n / size
    return size, w


def bootstrap_optimum(h, p, stream):
    """Each copy of a sampled request contributes a recipient and a donor slot."""
    support = h[:, p]
    indices = np.arange(len(p))
    scores = np.empty(len(stream))
    for b, counts in enumerate(np.rint(stream * 200).astype(int)):
        sampled = np.repeat(indices, counts)
        a = support[np.ix_(sampled, sampled)]
        ri, ci = linear_sum_assignment(a, maximize=True)
        scores[b] = a[ri, ci].mean()
    return scores


def permutation(h, p, q, m):
    rng = np.random.default_rng(42)
    idx = np.stack([rng.permutation(p) for _ in range(9999)])
    null = h[np.arange(len(p)), idx].mean(axis=1) - q
    return (1 + int(np.sum(abs(null) >= abs(m) - 1e-15))) / 10000


def holm(rows, name):
    best = 0.0
    for i, r in enumerate(sorted(rows, key=lambda x: x["p_two_sided"])):
        best = max(best, min(1.0, (len(rows) - i) * r["p_two_sided"]))
        r[name] = best


def originals(cache, canon, elig, choices):
    out = {}
    all_rows = []
    old = read_json(ROOT / "results/phase49_r4/phase49_r4_summary.json")[
        "heldout_complete_panels"
    ]
    checks = {
        (CF, "FiDAL-down@1"): "cf_fidal_ds_ae",
        (ZS, "WilKE"): "zsre_wilke_ds_ae",
        (ZS, "FiDAL-down@1"): "zsre_fidal_ds_ae",
    }
    for ds in DATASETS:
        ids = sorted(canon[ds])
        stream = weights(np.random.default_rng(4904), 200)
        relmap = {
            x["case_id"]: x["relation_id"]
            for x in read_json(ROOT / f"data/phase21_oprank/prepared/{ds}.json")["test"]
        }
        panels = {}
        traces = {}
        for m, e in PAIRS:
            mask = np.array([i in elig[ds][m] for i in ids])
            w = masked(stream, mask)
            valid = [i for i in ids if i in elig[ds][m]]
            rels = np.array([relmap[i] for i in valid])
            h = matrix(cache, ds, m, e, valid)
            ch = choices[m][ds][e]
            random = h[np.arange(len(valid)), [int(ch[i]["Random"]) for i in valid]]
            # Unobserved all-layer outcomes are bounded in [0,1], never imputed.
            low = np.nan_to_num(h, nan=0.0).mean(1)
            high = np.nan_to_num(h, nan=1.0).mean(1)
            for method in LOCALIZERS:
                key = (m, e, method)
                p = np.array([int(ch[i][method]) for i in valid])
                d, q = shuffled(h, p, w)
                opt = _freq_constrained_opt(h, p, rels)
                u = opt["U_glob"]
                optimum = bootstrap_optimum(h, p, stream[:, mask])
                require(abs(optimum[0] - q[0] - u) < 1e-12, key)
                trace = {
                    "D": d,
                    "Q": q,
                    "M": d - q,
                    "abs_M": abs(d - q),
                    "U": optimum - q,
                    "Q_plus_U": optimum,
                    "Pref": q - w @ random,
                    "uniform_Pref_lower": q - w @ high,
                    "uniform_Pref_upper": q - w @ low,
                }
                row = {
                    "n": len(p),
                    "p_two_sided": permutation(h, p, q[0], d[0] - q[0]),
                    "uniform_missing": int(np.isnan(h).sum()),
                }
                if ds == CF:
                    row["n_W"], trace["W"] = within(h, p, rels, np.ones(len(p), bool))
                    common = np.array([i in elig[ds][DS] for i in valid])
                    row["n_common"], trace["W_common"] = within(h, p, rels, common)
                    require(
                        row["n_W"] == (185 if m == DS else 198)
                        and row["n_common"] == 185,
                        row,
                    )
                if (m, e) == (DS, AE) and (ds, method) in checks:
                    ref = old[checks[ds, method]]
                    require(
                        max(
                            abs(ref[k] - x)
                            for k, x in zip(("obs", "shuf", "U"), (d[0], q[0], u))
                        )
                        < 1e-12,
                        key,
                    )
                    row["historical_point_check"] = True
                traces[key] = trace
                panels["/".join(key)] = {**row, **summarize(trace)}
        holm(list(panels.values()), "holm18")
        all_rows.extend(panels.values())

        def group(keys, traces=traces):
            return summarize(macro([traces[k] for k in keys]))

        groups = {"all": group(list(traces))}
        for label in (*MODELS, *EDITORS, *LOCALIZERS):
            groups[label] = group([k for k in traces if label in k])
        gaps = {}
        for label in (
            "all",
            *LOCALIZERS,
            *MODELS,
            *(f"{m}/{a}" for m, a in product(MODELS, LOCALIZERS)),
        ):
            pairs = [
                (m, a)
                for m, a in product(MODELS, LOCALIZERS)
                if label in ("all", m, a, f"{m}/{a}")
            ]
            ae = macro([traces[m, AE, a] for m, a in pairs])
            r = macro([traces[m, R, a] for m, a in pairs])
            gaps[label] = summarize(
                {k: ae[k] - r[k] for k in ae if not k.startswith("uniform_")}
            )
            gaps[label]["uniform_Pref_lower"] = ci(
                ae["uniform_Pref_lower"] - r["uniform_Pref_upper"]
            )
            gaps[label]["uniform_Pref_upper"] = ci(
                ae["uniform_Pref_upper"] - r["uniform_Pref_lower"]
            )
        if all(not row["uniform_missing"] for row in panels.values()):
            for row in (*panels.values(), *groups.values(), *gaps.values()):
                row["uniform_Pref"] = row["uniform_Pref_lower"]
        out[ds] = {"panels": panels, "groups": groups, "AE_minus_R": gaps}
    require(len(all_rows) == 36, "Expected 36 panels")
    holm(all_rows, "holm36")
    out["Pref_definition"] = (
        "Q minus frozen per-request Random. Uniform preference lies between the reported bounds, equal with full coverage."
    )
    return out


def zero_transitions(cache, canon, elig, picks):
    bw, rw = two_way()
    series = []
    counts = Counter()
    sums = Counter()
    for m, e in PAIRS:
        ids = [i for i in canon[CF] if i in elig[CF][m]]
        w = masked(rw, [i in elig[CF][m] for i in canon[CF]])
        f = hvec(cache, CF, m, e, ids, scan.FIXED_LAYERS[e])
        s = np.stack(
            [hvec(cache, CF, m, e, ids, picks[CF, m, b, e]) for b in TEN_BANKS]
        )
        diff = s - f
        vals = {}
        for name, mask in (
            ("0_to_pos", (f == 0) & (s > 0)),
            ("pos_to_0", (f > 0) & (s == 0)),
            ("pos_to_pos", (f > 0) & (s > 0)),
            ("0_to_0", (f == 0) & (s == 0)),
        ):
            counts[name] += int(mask.sum())
            sums[name] += float(diff[mask].sum())
            vals[name] = bank_mean(mask * diff, bw, w)
            if name == "pos_to_pos":
                vals["conditional_positive"] = vals[name] / bank_mean(mask, bw, w)
        vals["NZ"] = bank_mean((s > 0).astype(float) - (f > 0), bw, w)
        vals["net_zero"] = vals["0_to_pos"] + vals["pos_to_0"]
        vals["total"] = bank_mean(diff, bw, w)
        vals["zero_minus_positive"] = vals["net_zero"] - vals["pos_to_pos"]
        series.append(vals)
    result = macro(series)
    share = 100 * result["net_zero"][0] / result["total"][0]
    require(
        list(counts.values()) == [732, 450, 8150, 2408]
        and abs(share - 74.0017) < 0.0001,
        (counts, share),
    )
    return dict(
        counts=dict(counts),
        pooled_sums=dict(sums),
        zero_share_pct=share,
        **summarize(result),
    )


def dynamic(cache, canon, choices, picks):
    ids = canon[ZS]
    bw, rw = two_way()
    pairs = {}
    banks = {}
    for m, e in PAIRS:
        h = matrix(cache, ZS, m, e, ids)
        values = []
        for bid in TEN_BANKS:
            p = np.array([int(choices[m][ZS][e][i][f"OpRank/{bid}"]) for i in ids])
            d, q = shuffled(h, p, rw)
            v = rw @ h[:, picks[ZS, m, bid, e]]
            row = {
                "D": d,
                "Q": q,
                "V": v,
                "D-V": d - v,
                "F": q - v,
                "M": d - q,
                "F-M": 2 * q - v - d,
            }
            values.append(row)
            banks[f"{m}/{e}/{bid}"] = {k: float(x[0]) for k, x in row.items()}
        pairs[m, e] = {
            k: paired_dot(bw, np.column_stack([x[k] for x in values])) for k in row
        }
    return {
        "n": len(banks),
        "banks": banks,
        "per_pair": {"/".join(k): summarize(v) for k, v in pairs.items()},
        "all": summarize(macro(list(pairs.values()))),
        "without_LL_R": summarize(macro([v for k, v in pairs.items() if k != (LL, R)])),
    }


def scales(cache, canon, elig, picks, bonus):
    bw, rw = two_way()
    out = {}
    for ds in DATASETS:
        models = {}
        values = []
        for m in MODELS:
            ids = [i for i in canon[ds] if i in elig[ds][m]]
            w = masked(rw, [i in elig[ds][m] for i in canon[ds]])
            layers = {}
            scores = {}
            for name in (AE, "quad", "sqrt"):
                if name == "sqrt" and ds == CF and not bonus:
                    continue
                layers[name] = [picks[ds, m, b, name] for b in TEN_BANKS]
                hs = np.stack([hvec(cache, ds, m, AE, ids, l) for l in layers[name]])
                scores[name] = bank_mean(hs, bw, w)
                if name != AE:
                    scores[f"full_minus_{name}"] = scores[AE] - scores[name]
            models[m] = dict(layers=layers, **summarize(scores))
            values.append(scores)
        out[ds] = {"models": models, "macro": summarize(macro(values))}
    return out


def oracles(cache, ids):
    rows = {}
    total = 0
    for m, e in PAIRS:
        h = matrix(cache, ZS, m, e, ids)
        require(np.isfinite(h).all(), (m, e))
        total += h.size
        rows[f"{m}/{e}"] = {
            "uniform": float(h.mean()),
            "static_oracle": float(h.mean(0).max()),
            "static_layer": int(h.mean(0).argmax()),
            "dynamic_oracle": float(h.max(1).mean()),
        }
    require(total == 39200, total)
    return {
        "n": total,
        "per_pair": rows,
        "macro": {
            k: float(np.mean([r[k] for r in rows.values()]))
            for k in ("uniform", "static_oracle", "dynamic_oracle")
        },
    }


def intervention_effects(rows):
    selected = exp2.select_requests()
    ids = [r["id"] for r in selected]
    rels = np.array([r["metadata"]["relation_id"] for r in selected])
    rng = np.random.default_rng(4904)
    w = np.zeros((N + 1, 30))
    for rel in np.unique(rels):
        w[:, rels == rel] = weights(rng, 3) / 10
    out = {}
    for m in MODELS:
        layers = {}
        for layer in exp2.LAYERS:
            cells = {c: [rows[m, i, layer, c] for i in ids] for c in exp2.cells(m)}
            for group in cells.values():
                require(
                    all(
                        r["relation_id"] == rel
                        for r, rel in zip(group, rels, strict=True)
                    ),
                    m,
                )
            diagnostics = {}
            effects = {}
            for c, group in cells.items():
                diagnostics[c] = {}
                for field in (
                    "c0",
                    "v_norm",
                    "d_norm",
                    "delta_w_frob",
                    "analytic_dh_norm",
                    "actual_bf16_dh_norm",
                    "clamp_hit",
                    "clamp_rate",
                    "proj_energy",
                    "fit_loss_initial",
                    "fit_loss_final",
                    "final_nll",
                    "n_updates",
                    "initial_activation_norm",
                    "target_nll_delta",
                    "target_logit_delta",
                ):
                    x = np.array([r[field] for r in group], float)
                    diagnostics[c][field] = {
                        "mean": float(x.mean()),
                        "median": float(np.median(x)),
                    }
            for field in (
                "h_score",
                "eff",
                "gen",
                "loc",
                "kr",
                "actual_bf16_dh_norm",
                "analytic_dh_norm",
                "target_nll_delta",
            ):
                means = {
                    c: w @ np.array([r[field] for r in group])
                    for c, group in cells.items()
                }
                rr, rp, ar, ap = (means[c] for c in exp2.CORE_CELLS)
                effects[field] = {
                    **means,
                    "operator": (rr - rp + ar - ap) / 2,
                    "fitting": (rr - ar + rp - ap) / 2,
                    "interaction": rr - rp - ar + ap,
                    **{
                        f"{c}_minus_AP": means[c] - ap
                        for c in exp2.BRIDGES
                        if c in means
                    },
                }
            layers[layer] = effects
            out.setdefault(m, {})[f"L{layer}"] = {
                "diagnostics": diagnostics,
                "effects": {field: summarize(s) for field, s in effects.items()},
            }
        out[m]["L1_minus_mean_L6_L16"] = {
            field: summarize(
                {
                    k: x - (layers[6][field][k] + layers[16][field][k]) / 2
                    for k, x in values.items()
                }
            )
            for field, values in layers[1].items()
        }
    return out


def generations(rows):
    ids = sorted(exp3.targets())
    w = weights(np.random.default_rng(4904), 200)

    def array(layer, field):
        return np.array([rows[i, layer][field] for i in ids])

    def rate(mask):
        return ci(w @ mask.mean(axis=1))

    def table(a, b):
        masks = {
            f"{int(i)}_to_{int(j)}": (a == i) & (b == j)
            for i, j in product((False, True), repeat=2)
        }
        return {
            "counts": {k: int(mask.sum()) for k, mask in masks.items()},
            "fractions": {k: rate(mask) for k, mask in masks.items()},
            "accuracy_delta": rate(b.astype(float) - a),
        }

    base = array(1, "base_loc_correct").astype(bool)
    require(base.shape == (200, 2) and base.sum() == 27, "Invalid 3a base")
    out = {}
    post = {}
    for layer in exp3.LAYERS:
        require(
            np.array_equal(array(layer, "base_loc_correct"), base)
            and np.array_equal(
                array(layer, "base_loc_outputs"), array(1, "base_loc_outputs")
            ),
            layer,
        )
        post[layer] = array(layer, "post_loc_correct").astype(bool)
        out[f"L{layer}"] = {
            **table(base, post[layer]),
            "accuracy": rate(post[layer]),
            "prefix_retention": rate(array(layer, "post_loc_retained")),
        }
    wrong = ~post[1] & ~post[23]
    same = array(1, "post_loc_outputs") == array(23, "post_loc_outputs")
    transition = table(post[1], post[23])
    for name, mask in (
        ("wrong_unchanged", wrong & same),
        ("wrong_changed", wrong & ~same),
    ):
        transition[name] = {"count": int(mask.sum()), "fraction": rate(mask)}
    for field in ("h_score", "eff", "gen", "loc", "kr"):
        transition[field + "_delta"] = ci(w @ (array(23, field) - array(1, field)))
    out["L1_to_L23"] = transition
    return out


def probe_effects(rows, cache, ids):
    expected = exp3.expected_layers()
    for b in exp3.BANKS:
        require(
            rows[b]["conditions"]["orig_19_other"]["selected_layer"] == expected[b], b
        )
    out = {}
    for label, banks in (
        ("main", exp3.BANKS[:1]),
        ("ten", TEN_BANKS),
        ("all", exp3.BANKS),
    ):
        bw, rw = two_way(len(banks))
        traces = {}
        out[label] = {}
        for condition in exp3.CONDITIONS:
            layers = [rows[b]["conditions"][condition]["selected_layer"] for b in banks]
            values = {
                "avoid_L1": bw @ (np.array(layers) != 1),
                "layer": bw @ np.array(layers),
            }
            for metric in ("h_score", "gen", "loc"):
                mat = np.array(
                    [[cache[ZS, LL, R, i, l][metric] for i in ids] for l in layers]
                )
                values[metric] = bank_mean(mat, bw, rw)
            traces[condition] = values
            out[label][condition] = dict(
                layers=dict(zip(banks, layers)), **summarize(values)
            )
        for control in exp3.CONDITIONS[:2]:
            out[label]["same_minus_" + control] = summarize(
                {k: v - traces[control][k] for k, v in traces["same_2_rel"].items()}
            )
    return out


def collect(folder, key, expected, *, edits=True):
    found = {}
    for path in sorted(folder.glob("*.jsonl")):
        for row in records(path):
            if edits:
                validate_endpoint(row)
            k = key(row)
            require(
                k in expected and k not in found,
                f"Unexpected or duplicate {k} in {path}",
            )
            found[k] = row
    return found


def analyze(partial):
    status = {}
    cache = load_phase50_endpoints()
    for path, folder in DIRECTORIES.items():
        expected = plan_keys(checked_plan(path))
        keys = {
            validate_endpoint(r) for p in folder.glob("*.jsonl") for r in records(p)
        }
        require(keys <= expected, f"Unplanned keys in {folder}")
        status[path.name] = [len(keys), len(expected)]
    selected = exp2.select_requests()
    edits = collect(
        exp2.FOLDER,
        lambda r: (r["model"], r["case_id"], r["layer"], r["cell"]),
        {
            (m, row["id"], l, c)
            for m in MODELS
            for row in selected
            for l in exp2.LAYERS
            for c in exp2.cells(m)
        },
    )
    gen = collect(
        exp3.GEN,
        lambda r: (r["case_id"], r["layer"]),
        set(product(exp3.targets(), exp3.LAYERS)),
    )
    probes = collect(exp3.PROBES, lambda r: r["bank_id"], set(exp3.BANKS), edits=False)
    status.update(
        exp2=[len(edits), 1800], exp3a=[len(gen), 600], exp3b=[len(probes), 11]
    )
    if not partial:
        require(
            all(a == b for a, b in status.values()),
            f"Incomplete inputs {status}. Use --partial for completed experiments.",
        )
    canon, elig = load_eval_ids()
    picks = controls()
    result = {
        "coverage": status,
        "bootstrap_draws": N,
        "seeds": {"request": 4904, "bank_request": 202761, "permutation": 42},
        "cf_zero_transitions": zero_transitions(cache, canon, elig, picks),
    }
    core = status[CORE.name][0] == 17676
    bonus = status[BONUS.name][0] == 898
    if core:
        choices = complete()[0]
        result["exp1"] = {
            "originals": originals(cache, canon, elig, choices),
            "zsre_dynamic": dynamic(cache, canon, choices, picks),
            "scale_controls": scales(cache, canon, elig, picks, bonus),
            "cf_ten_dynamic": "Incomplete support outside the approved plan",
        }
        if bonus:
            result["exp1"]["zsre_all_layers"] = oracles(cache, canon[ZS])
    if len(edits) == 1800:
        result["exp2"] = intervention_effects(edits)
    if len(gen) == 600:
        result["exp3a"] = generations(gen)
    if len(probes) == 11 and core:
        result["exp3b"] = probe_effects(probes, cache, canon[ZS])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    require(
        os.getenv("CUDA_VISIBLE_DEVICES") == "",
        "Run offline with CUDA_VISIBLE_DEVICES=''",
    )
    with threadpool_limits(1):
        result = analyze(args.partial)
    path = OUT / "analysis/phase50_r1_summary.json"
    save(path, result)
    print(path, result["coverage"], result["cf_zero_transitions"]["zero_share_pct"])


if __name__ == "__main__":
    main()
