"""Read-only joins and request-level inference for the 9,800-edit study."""

from collections import Counter, defaultdict
from itertools import product

import numpy as np
from scipy.stats import spearmanr

from ..assets import read_json
from ..empirical import statistics as stats
from ..empirical.journal import merged
from ..empirical.metrics_v7 import compute_empirical_h
from ..empirical.studies import METRICS
from ..phase28_fixed import analyze_fixed_revision as ref
from ..phase28_fixed.common import STATIC, read_replay
from . import config as c

METHODS = ("CT", "WilKE", ref.FIDAL)
DRAWS = 10000


def static_regret(h, selected):
    return float(h.mean(0).max() - np.mean(selected))


def direct_interaction(rome, ae, early=2, late=7):
    return (rome[:, early] - rome[:, late]) - (ae[:, early] - ae[:, late])


def decomposition(matrix, random, groups):
    observed = matrix.diagonal().mean()
    ordinary = np.empty(len(groups))
    for g in np.unique(groups):
        ix = np.flatnonzero(groups == g)
        ordinary[ix] = matrix[np.ix_(ix, ix)].mean(1)
    gain, _ = ref.donor_gain(matrix, groups)
    return {
        name: {
            "total": float(observed - random),
            "matching": float(m),
            "preference": float(observed - random - m),
        }
        for name, m in (
            ("ordinary", observed - ordinary.mean()),
            ("leave_self_out", gain),
        )
    }


def swaps(a, picks, rel):
    result = {}
    for name in METHODS:
        choice = picks[name]
        result[name] = {}
        for mode, groups in (("global", np.zeros(len(rel))), ("within_relation", rel)):
            block = result[name][mode] = {}
            for j, metric in ((4, "H"), (2, "Loc")):
                y = a[:, :, j]
                parts = decomposition(y[:, choice], y.mean(), groups)
                test = stats.conditional_swap(y, choice, groups, DRAWS)
                if (
                    abs(test["delta_match"] - parts["leave_self_out"]["matching"])
                    > 1e-12
                ):
                    raise ValueError("Swap algebra mismatch")
                block[metric] = dict(**parts, **test)
    return result


def swap_summary(panels):
    result = {}
    for mode, metric in product(("global", "within_relation"), ("H", "Loc")):
        tests = [v[mode][metric] for p in panels.values() for v in p.values()]
        stats.holm(tests, "p_holm")
        block = result[f"{mode}/{metric}"] = {
            "n": len(tests),
            "positive": sum(t["delta_match"] > 0 for t in tests),
            "significant_positive": sum(
                t["delta_match"] > 0 and t["p_holm"] < 0.05 for t in tests
            ),
        }
        for rule in ("ordinary", "leave_self_out"):
            x = np.array([t[rule]["matching"] for t in tests])
            total = np.mean([t[rule]["total"] for t in tests])
            pref = np.mean([t[rule]["preference"] for t in tests])
            block[rule] = {
                "total": total,
                "preference": pref,
                "matching": x.mean(),
                "absolute_matching": np.abs(x).mean(),
                "negative": int((x < 0).sum()),
                "range": [x.min(), x.max()],
                "retained_pct": 100 * pref / total if total else None,
            }
    return result


def contrast_bootstrap(matrices, shared, draws=DRAWS):
    """Resample recipients once per model, or once across models. Refit donor frequencies."""
    rng = np.random.default_rng(42)
    a = np.asarray(matrices)
    if shared:
        a = a.mean(0, keepdims=True)
    fixed, plugin = np.zeros((2, draws))
    flips = np.zeros(draws - 1)
    m, n, _ = a.shape
    delta = a.diagonal(axis1=1, axis2=2) - a.mean(2)
    for i, matrix in enumerate(a):
        ids = rng.integers(n, size=(draws, n))
        counts = np.zeros((draws, n))
        np.add.at(counts, (np.arange(draws)[:, None], ids), 1)
        fixed += delta[i][ids].mean(1) / m
        plugin += (
            matrix.diagonal()[ids].mean(1)
            - np.einsum("bi,ij,bj->b", counts, matrix, counts) / n**2
        ) / m
    signs = np.random.default_rng(42).choice([-1.0, 1.0], size=(draws - 1, m, n))
    flips[:] = np.einsum("ijk,jk->i", signs, delta) / (m * n)
    return {
        "delta": delta.mean(),
        "fixed_ci95": np.percentile(fixed, [2.5, 97.5]).tolist(),
        "plugin_ci95": np.percentile(plugin, [2.5, 97.5]).tolist(),
        "p": float(1 + (abs(flips) >= abs(delta.mean()) - 1e-12).sum()) / draws,
    }


def editor_contrast(profiles, choices):
    diff = np.array(
        [
            [(v["alphaedit"] - v["rome"])[:, choices[tag][m]] for m in METHODS]
            for tag, v in profiles.items()
        ]
    )

    def test(x):
        return {
            name: contrast_bootstrap(x.mean(1), shared)
            for name, shared in (("within_model", False), ("shared_ids", True))
        }

    effects = diff.diagonal(axis1=2, axis2=3).mean(-1) - diff.mean((2, 3))
    means = {
        ed: {
            tag: float(
                np.mean(
                    [
                        (
                            np.diag(v[ed][:, choices[tag][m]]).mean()
                            - v[ed][:, choices[tag][m]].mean()
                        )
                        for m in METHODS
                    ]
                )
            )
            for tag, v in profiles.items()
        }
        for ed in c.PRIMARY
    }
    return dict(
        **test(diff),
        by_editor=means,
        editor_means={ed: np.mean(list(v.values())) for ed, v in means.items()},
        by_model_method=effects.tolist(),
        leave_model={
            tag: test(np.delete(diff, i, axis=0)) for i, tag in enumerate(profiles)
        },
        leave_method={
            name: test(np.delete(diff, i, axis=1)) for i, name in enumerate(METHODS)
        },
        leave_one_pair=[
            float(np.delete(effects, i).mean()) for i in range(effects.size)
        ],
    )


def read_panel(panel, tag):
    ids = [r["id"] for r in panel["empirical"]]
    depth = c.DEPTHS[tag]
    new = {r["id"] for r in c.selected(panel, tag)}
    digest = panel["manifest_hash"]
    scans = c.collect(c.EMP, f"scan_{tag}", digest)
    required = {
        f"{ed}/{cid}/{l}" for ed, cid, l in product(c.PRIMARY, new, range(depth))
    }
    if set(scans) != required:
        raise ValueError(f"Scan coverage {tag} {len(scans)}/{len(required)}")
    all_values = {}
    for ed in c.PRIMARY:
        old = (
            merged(ref.EMP / "scans", f"{tag}_{ed}_empirical", ("case_id", "layer"))
            if tag != c.DEEP
            else {}
        )
        records = []
        for cid, l in product(ids, range(depth)):
            r = scans[f"{ed}/{cid}/{l}"] if cid in new else old[cid, l]
            if (
                (r["model"], r["editor"], r["case_id"], r["layer"]) != (tag, ed, cid, l)
                or not r["weight_restored"]
                or r["n_mmlu_base_correct"] != c.MMLU[tag]
                or compute_empirical_h(*(r[k] for k in METRICS[:4])) != r["h_score"]
            ):
                raise ValueError(f"Invalid scan {tag}/{cid}/{l}")
            records.append([r[k] for k in (*METRICS, "kl_global", "param_update_norm")])
        a = np.array(records, float).reshape(50, depth, -1)
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite scan")
        all_values[ed] = a
    picks, scores = {}, {}
    for name in METHODS:
        stem = ref.LOCATORS[name]
        old = (
            merged(ref.EMP / "locators", f"{tag}_empirical_{stem}", ("case_id",))
            if tag != c.DEEP
            else {}
        )
        added = c.collect(c.EMP, f"loc_{tag}_{stem}", digest)
        if set(added) != new:
            raise ValueError("Missing locator")
        locs = [added[i] if i in new else old[i,] for i in ids]
        if any(
            r["model"] != tag or r["case_id"] != i or r["method"] != stem
            for i, r in zip(ids, locs)
        ):
            raise ValueError("Misaligned locators")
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
    norm = read_json(c.EMP / f"w0_down_proj_norms_{tag}.json")
    w = np.asarray(norm["norms"])
    if (
        norm["manifest_hash"] != digest
        or norm["model"] != tag
        or len(w) != depth
        or not (np.isfinite(w) & (w > 0)).all()
    ):
        raise ValueError("Invalid W0 norms")
    picks["WilKE25"] = (all_values["rome"][:, :, 6] / w)[:, : depth // 2].argmin(1)
    if tag == c.DEEP:
        cal = read_json(c.ds.LGA)["datasets"]["cf_sealed"]
        lga = {"LGA": cal["lga_layer"], ref.LGA_ALT: cal["unfiltered_layer"]}
        static = read_json(c.ds.LOC / "oprank_ros_cf_sealed.json")["original"][
            "editors"
        ]
    else:
        lga = ref.lga_layers(tag)
        static = {
            ed: v[STATIC]
            for ed, v in read_replay(tag)["cf_sealed"].items()
            if ed in c.PRIMARY
        }
    picks.update({k: np.full(50, l) for k, l in lga.items()})
    return all_values, picks, scores, modules, static


def rank_stability(h, l):
    means = h.mean(0)
    sample = h[stats.bootstrap_indices(len(h), DRAWS)].mean(1)
    ranks = 1 + (sample > sample[:, [l]]).sum(1)
    return {
        "layer": l,
        "rank": int(1 + (means > means[l]).sum()),
        "regret": static_regret(h, h[:, l]),
        "top1": float(np.mean(sample.argmax(1) == l)),
        "best_layer_top1": float(np.mean(sample.argmax(1) == means.argmax())),
        "top1_frequency": (
            np.bincount(sample.argmax(1), minlength=h.shape[1]) / DRAWS
        ).tolist(),
        "top3": float(np.mean(ranks <= 3)),
        "rank_counts": np.bincount(ranks, minlength=h.shape[1] + 1)[1:].tolist(),
        "rank_ci95": np.percentile(ranks, [2.5, 97.5]).tolist(),
    }


def effectiveness(a, picks, ed, layer):
    h = a[:, :, 4]
    index = np.arange(len(a))
    best = int(h.mean(0).argmax())
    outcomes = {name: a[index, p] for name, p in picks.items()}
    outcomes.update(
        {
            "Fixed": a[:, c.FIXED_LAYERS[ed]],
            "Random": a.mean(1),
            "Uniform L5": a[:, 5],
            "Uniform L6": a[:, 6],
            "Best Fixed": a[:, best],
            "Oracle": a[index, h.argmax(1)],
            STATIC: a[:, layer],
        }
    )
    core = {k: outcomes[k] for k in ("Random", "Fixed", *ref.PUBLISHED, "Oracle")}
    tests = {
        name: ref.empirical_family(
            core, outcomes[name], exclude=name if name in core else "Fixed"
        )
        for name in ("Random", "Fixed", "Uniform L5", "Uniform L6")
    }
    alternatives = {}
    for alt, m in (
        ("WilKE25", "WilKE"),
        (ref.LGA_ALT, "LGA"),
        ("FiDAL-all@1", ref.FIDAL),
    ):
        alternatives[alt] = {
            "changed": int((picks[alt] != picks[m]).sum()),
            "vs_fixed": ref.empirical_family({**core, m: outcomes[alt]}, core["Fixed"]),
        }
    ceiling = h[:, : h.shape[1] // 2].max(1)
    return {
        "fixed_layer": c.FIXED_LAYERS[ed],
        "best_layer": best,
        "means": {k: ref.metrics(v) for k, v in outcomes.items()},
        "static_regret": {k: static_regret(h, v[:, 4]) for k, v in outcomes.items()},
        "tests": tests,
        "alternatives": alternatives,
        "wilke_regret": {
            "ceiling": stats.summary(h.max(1) - ceiling, DRAWS),
            "ranking": {
                m: stats.summary(ceiling - outcomes[m][:, 4], DRAWS)
                for m in ("WilKE", "WilKE25")
            },
        },
    }


def diagnostics(x, fixed):
    mask = (x[:, 0] == 1) & (x[:, 5] <= 0.02)
    loc = x[mask, 2]
    counts = Counter(
        "+".join(k for k, v in zip(ref.LABELS[:4], r) if v == 0)
        for r in fixed
        if r[4] == 0
    )
    return {
        "n": len(x),
        "efficacious": int((x[:, 0] == 1).sum()),
        "low_kl": len(loc),
        "loc_le_half": int((loc <= 0.5).sum()),
        "loc_zero": int((loc == 0).sum()),
        "loc_le_half_rate": float((loc <= 0.5).mean()) if len(loc) else None,
        "loc_zero_rate": float((loc == 0).mean()) if len(loc) else None,
        "fixed": {
            "n": len(fixed),
            "metrics": ref.metrics(fixed),
            "zero_h": sum(counts.values()),
            "zero_gen": int((fixed[:, 1] == 0).sum()),
            "zero_combinations": counts,
        },
    }


def centered(x):
    y = x - x[:1]
    return y - y.mean(0)


def empirical():
    panel = c.load_emp50()
    rel = np.array([r["metadata"]["relation_id"] for r in panel["empirical"]])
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
        values, picks, scores, modules, static = read_panel(panel, tag)
        profiles[tag] = {}
        choices[tag] = picks
        signals[tag] = {
            "picks": {m: v.tolist() for m, v in picks.items()},
            "fidal_modules": modules,
            "boundary": stats.distribution(picks[ref.FIDAL], c.DEPTHS[tag]),
        }
        for ed, v in values.items():
            key = f"{tag}/{ed}"
            a = v[:, :, :5]
            h = profiles[tag][ed] = a[:, :, 4]
            layer = static[ed]["selected_layer"]
            panels[key] = effectiveness(a, picks, ed, layer)
            matching[key] = swaps(a, picks, rel)
            curves[key] = {
                "mean": a.mean(0).tolist(),
                "se": (a.std(0, ddof=1) / np.sqrt(len(a))).tolist(),
                "static": rank_stability(h, layer),
                "centered_rho": {
                    m: stats.summary(stats.row_rho(centered(x), centered(h)), DRAWS)
                    for m, x in scores.items()
                },
            }
            for group in ("overall", tag, ed, key):
                groups[group].append((v.reshape(-1, 7), a[:, c.FIXED_LAYERS[ed]]))
        r, b = profiles[tag].values()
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
        direct_interaction(*profiles[c.DEEP].values()), DRAWS
    )
    checks = {
        k: diagnostics(np.concatenate(x), np.concatenate(f))
        for k, items in groups.items()
        for x, f in [zip(*items)]
    }
    if checks["overall"]["n"] != 9800:
        raise ValueError("Incomplete empirical panel")
    counts = {
        base: ref.counts(
            [p["tests"][base][m] for p in panels.values() for m in ref.PUBLISHED]
        )
        for base in ("Random", "Fixed", "Uniform L5", "Uniform L6")
    }
    alternative = {tag: {**p, "WilKE": p["WilKE25"]} for tag, p in choices.items()}
    return {
        "manifest_hash": panel["manifest_hash"],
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
            "summary": swap_summary(matching),
            "editor_contrast": editor_contrast(profiles, choices),
            "wilke25_contrast": editor_contrast(profiles, alternative),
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
