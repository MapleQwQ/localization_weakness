"""Eight-subject exploratory mechanism test of window continuity and decisions."""

from itertools import combinations, product

import numpy as np

from ..dsv_prod.registry import FRESH20, TAGS, development
from . import m2_robustness as m2
from . import stage2 as st
from .common import OUTCOMES, divide, loso, pick
from .m3_smoothing import translate

IDS = FRESH20[:8]
WINDOWS = ("MEMIT", "PMET")


def grid(src):
    return {
        (i, e, a)
        for i in IDS
        for e in WINDOWS
        for a in range(src.depth - src.configs[e].width + 1)
    }


def run(src, args):
    st.complete(src, "m5", grid(src) - src.points.keys(), args)


def joined(src):
    extra = st.read(src, "m5")
    src.validate(extra, grid(src) - src.points.keys())
    return src.points | extra


def zones(depth, w):
    return {
        "overlap": list(range(1, w)),
        "near": list(range(w, 10)),
        "far": list(range(10, min(15, depth - w) + 1)),
        "ge_2w": list(range(2 * w, depth - w + 1)),
    }


def continuity(x, w):
    """Pool equally within lag, then weight each lag equally. x is one outcome."""
    n, length = x.shape
    masks = zones(length + w - 1, w)
    den = np.square(x).mean()
    products = np.stack(
        [(x[:, :-k] * x[:, k:]).mean(1) for k in range(1, length)], axis=1
    )
    c = divide(products.mean(0), den)
    near, far = (np.array(masks[k]) - 1 for k in ("near", "far"))
    d = divide(products[:, near].mean(1) - products[:, far].mean(1), den)
    obs = d.mean()
    # Exact permutation of near/far labels on intact disjoint lag blocks.
    pool = np.r_[near, far]
    sets = np.array(list(combinations(pool, len(near))))
    a = c[sets].sum(1)
    null = a / len(near) - (c[pool].sum() - a) / len(far)
    flips = np.array(list(product((-1, 1), repeat=n))) @ d / n

    def test(values):
        return {
            "count": len(values),
            "mean": values.mean(),
            "ci95": np.percentile(values, [2.5, 97.5]),
            "p_upper": (values >= obs - 1e-12).mean() if den else None,
        }

    def pairs(gap):
        i, j = np.triu_indices(length, gap)
        return {
            "pairs_per_subject": len(i),
            "C": divide((x[:, i] * x[:, j]).mean(), den),
        }

    # Randomly permute intact pair products across disjoint slots, synchronously
    # across subjects. Unused long-lag slots have zero weight. The coefficients
    # sum to zero, so Var(D5) = sample variance of products times sum(weight²).
    i, j = np.triu_indices(length, w)
    lag = j - i
    pair_values = divide((x[:, i] * x[:, j]).mean(0), den)
    weights = np.where(
        lag <= 9, 1 / len(near), np.where(lag <= 15, -1 / len(far), 0)
    ) / (length - lag)
    pair_null = pairs(w)
    pair_null.update(
        D5_mean=0.0 if den else None,
        D5_sd=np.std(pair_values, ddof=1) * np.linalg.norm(weights),
    )
    return {
        "C": c[:15],
        "denominator": den,
        "D5": obs,
        "near": c[near].mean(),
        "far": c[far].mean(),
        "disjoint_pair_null": pair_null,
        "lag_ge_2w": pairs(2 * w),
        "lag_permutation": test(null),
        "subject_zone_swaps": test(flips),
    }


def neighbor_indices(valid, step, minimum=None, rng=None):
    """One row per center, -1 for absent neighbors. Match the eligible physical degree."""
    idx = np.arange(len(valid))
    result = np.full((len(idx), 2), -1, int)
    for i in idx[valid]:
        distance = np.abs(idx - i)
        js = idx[valid & (distance == step)]
        if minimum is not None:
            js = rng.choice(idx[valid & (distance >= minimum)], len(js), replace=False)
        result[i, : len(js)] = js
    return result


def smooth(s, indices):
    u = translate(s)
    other = np.where(indices >= 0, u[indices], np.inf).min(-1)
    return np.sqrt(u) * np.sqrt(np.minimum(u, other))


def decisions(scores, y, w):
    rng = np.random.default_rng(14)
    result = {}
    for name, step, gap in (
        ("Raw", 0, None),
        ("Physical ±1", 1, None),
        ("Disjoint ±w", w, None),
        ("Shuffled-100", 1, 1),
        ("Disjoint-Shuffled-100", w, w),
    ):
        draws = 100 if gap else 1
        winners = []
        for _ in range(draws):
            winners.append(
                [
                    pick(
                        s
                        if not step
                        else smooth(s, neighbor_indices(np.isfinite(s), step, gap, rng))
                    )
                    for s in scores
                ]
            )
        values = y[np.arange(len(y)), np.array(winners)].mean(0)
        result[name] = {
            "draws": draws,
            "metrics": dict(zip(OUTCOMES, values.mean(0), strict=True)),
            "switch_rate": np.mean(winners != pick(scores)),
            "subject_H": values[:, 0],
        }
    return result


def conditional(scores, y, relations, step):
    n = np.full_like(scores, np.nan)
    n[:, step:-step] = np.minimum(scores[:, : -2 * step], scores[:, 2 * step :])
    targets = m2.targets(y)
    h = y[:, :, 0]
    left, right = h[:, : -2 * step], h[:, 2 * step :]
    targets[:, step:-step, -2] = (left + right) / 2
    targets[:, step:-step, -1] = np.minimum(left, right)
    fit = m2.crossfit(scores, n, targets, IDS, relations)
    result = {"valid": len(fit["i"]), "total": scores.size, "folds": m2.folds(IDS)}
    for method in ("percentile", "raw_units", "request_FE", "stratified"):
        num, den = m2.moments(fit["i"], *fit[method], len(IDS))
        slope = divide(num.sum(0), den.sum(0))
        flips = np.array(list(product((-1, 1), repeat=len(IDS)))) @ num
        result[method] = {
            k: {
                "slope": v,
                "p_two_sided": (
                    np.abs(flips[:, j]) >= abs(num[:, j].sum()) - 1e-12
                ).mean()
                if den.sum()
                else None,
            }
            for j, (k, v) in enumerate(zip(m2.TARGETS, slope, strict=True))
        }
    return result


def analyze(src, points, e, relations):
    w = src.configs[e].width
    s = np.stack([st.raw_scores(src.base[i, e]) for i in IDS])
    y = np.array(
        [
            [[points[i, e, a][m] for m in st.METRICS] for a in range(s.shape[1])]
            for i in IDS
        ],
        float,
    )
    modes = {"raw": y, "layer_demeaned": y - y.mean(0), "doubly_demeaned": loso(y)}
    curves = {
        name: {k: continuity(z[:, :, j], w) for j, k in enumerate(OUTCOMES)}
        for name, z in modes.items()
    }
    return {
        "width": w,
        "zones": zones(src.depth, w),
        "lags": list(range(1, 16)),
        "pure_overlap": np.maximum(0, 1 - np.arange(1, 16) / w),
        "curves": curves,
        "primary": curves["doubly_demeaned"]["H"],
        "decisions": decisions(s, y, w),
        "conditional": {
            f"±{step}": conditional(s, y, relations, step) for step in (1, w)
        },
    }


def evaluate():
    facts = development()[1]
    relations = np.array([facts[i]["metadata"]["relation_id"] for i in IDS])
    cells = {}
    lines = [
        "# M5 · 8-subject exploratory mechanism test",
        "",
        "D5 averages disjoint near lags w–9 minus far lags 10–15. The denominator is the full-grid second moment.",
        "The pair null is the exact mean over all strictly disjoint pairs. Permutation p swaps whole disjoint lag labels. Subject p enumerates all 256 paired zone swaps.",
        "Decision rules use M3 signed translation and matched valid degree. M2 slopes use held-out center and neighbor percentiles on two-sided support.",
        "",
    ]
    for tag in TAGS:
        src = st.source(tag)
        points = joined(src)
        for e in WINDOWS:
            cell = f"{tag} / {e}"
            data = cells[cell] = analyze(src, points, e, relations)
            lines += [
                f"## {cell} · w={data['width']}",
                "",
                "|Doubly demeaned|Near|Far|D5|Pair null|C ≥ 2w|Permutation p|Subject p|",
                "|---|" + "---:|" * 7,
            ]
            for k, r in data["curves"]["doubly_demeaned"].items():
                vals = (
                    r["near"],
                    r["far"],
                    r["D5"],
                    r["disjoint_pair_null"]["C"],
                    r["lag_ge_2w"]["C"],
                    r["lag_permutation"]["p_upper"],
                    r["subject_zone_swaps"]["p_upper"],
                )
                lines.append(f"|{k}|" + "|".join(map(st.fmt, vals)) + "|")
            lines += [
                "",
                "|Lag|Pure overlap|H raw|H layer demeaned|H doubly demeaned|",
                "|---|---:|---:|---:|---:|",
            ]
            for j, v in enumerate(data["pure_overlap"]):
                lines.append(
                    f"|{j + 1}|{st.fmt(v)}|"
                    + "|".join(st.fmt(r["H"]["C"][j]) for r in data["curves"].values())
                    + "|"
                )
            lines += ["", "|Decision|H|Eff|Gen|Loc|KR|", "|---|" + "---:|" * 5]
            for k, r in data["decisions"].items():
                lines.append(
                    f"|{k}|" + "|".join(map(st.fmt, r["metrics"].values())) + "|"
                )
            for k, r in data["conditional"].items():
                lines += [
                    "",
                    f"M2 {k} H slope {st.fmt(r['percentile']['H']['slope'])} on {r['valid']}/{r['total']} sites.",
                ]
            lines.append("")
    st.report("m5", {"label": lines[0], "ids": IDS, "cells": cells}, lines)


if __name__ == "__main__":
    st.cli(run, evaluate)
