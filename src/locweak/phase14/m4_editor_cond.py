"""Own vs opposite editor selections, including exact matched layer marginals."""

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import rankdata

from .common import (
    ALL,
    CELLS,
    DSV,
    GEN,
    OP,
    OUT,
    OUTCOMES,
    ROS,
    SF,
    SUBSETS,
    blocks,
    divide,
    loso,
    pick,
    selected,
)
from .m3_smoothing import geo

PRIMARY = "DSV Smoothed"
MODES = ("direct", "static", "residual", "relation_static", "relation_residual")


def percentile(s):
    """Fraction of other finite subjects below, with half weight on ties."""
    ranks = rankdata(s, axis=0, nan_policy="omit")
    return divide(ranks - 1, np.isfinite(s).sum(0) - 1)


def assign(weights, counts):
    """One slot per unit of capacity. A missing edge has infinite cost."""
    counts = np.asarray(counts)
    if (
        counts.shape != (weights.shape[1],)
        or (counts < 0).any()
        or counts.sum() != len(weights)
    ):
        raise ValueError("Invalid layer capacities")
    slots = np.repeat(np.arange(len(counts)), counts)
    w = weights[:, slots]
    rows, cols = linear_sum_assignment(np.where(np.isfinite(w), -w, np.inf))
    p = np.empty(len(rows), int)
    p[rows] = slots[cols]
    np.testing.assert_array_equal(np.bincount(p, minlength=len(counts)), counts)
    return p


def matched(own, other, p, relations=None):
    ps = np.full((2, len(p)), -1, int)
    failures = []
    groups = [np.arange(len(p))] if relations is None else blocks(relations)
    for g in groups:
        counts = np.bincount(p[g], minlength=own.shape[1])
        try:
            placements = np.stack([assign(x[g], counts) for x in (own, other)])
        except ValueError as exc:
            failures.append(
                {
                    "block": "global" if relations is None else relations[g[0]],
                    "counts": counts,
                    "reason": str(exc),
                }
            )
            continue
        ps[:, g] = placements
    return ps, failures


def swap_components(y, p, q, relations):
    global_r = loso(y)
    within_r = loso(y, relations)
    values = np.stack(
        [
            selected(z, p) - selected(z, q)
            for z in (y, y - global_r, global_r, y - within_r, within_r)
        ],
        axis=-1,
    )
    for j in (1, 3):
        total = values[..., j] + values[..., j + 1]
        valid = np.isfinite(total)
        np.testing.assert_allclose(total[valid], values[..., 0][valid], atol=1e-12)
    return values


def dswap(y, p, relations, draws=1000):
    """Empirical permutation gap and its fixed-point-free analytic counterpart."""
    rng = np.random.default_rng(43)
    loo = np.full(len(p), np.nan)
    empirical = np.full_like(loo, np.nan)
    null = np.zeros(draws)
    for g in blocks(relations):
        n = len(g)
        if n < 2:
            continue
        block = y[g][:, p[g]]
        gap = np.diag(block)[:, None] - block
        loo[g] = gap.sum(1) / (n - 1)
        perms = rng.permuted(np.broadcast_to(np.arange(n), (draws, n)), axis=1)
        values = gap[np.arange(n), perms]
        empirical[g] = values.mean(0)
        null += values.sum(1)
    return empirical, loo, null / np.isfinite(loo).sum()


def association(s, y):
    """Request-level rank correlation and concordance. Outcome ties do not enter AUC."""
    valid = np.isfinite(s) & np.isfinite(y)

    def ranks(x):
        z = rankdata(np.where(valid, x, np.nan), axis=1, nan_policy="omit")
        return np.nan_to_num(z - (valid.sum(1, keepdims=True) + 1) / 2)

    a, b = ranks(s), ranks(y)
    rho = divide((a * b).sum(1), np.sqrt((a * a).sum(1) * (b * b).sum(1)))
    i, j = np.triu_indices(s.shape[1], 1)
    delta = np.sign(y[:, i] - y[:, j])
    ok = valid[:, i] & valid[:, j] & (delta != 0)
    agree = np.sign(s[:, i] - s[:, j]) * delta
    auc = 0.5 + 0.5 * divide(np.where(ok, agree, 0).sum(1), ok.sum(1))
    return np.stack((rho, auc), axis=1)


def associations(s, y, common):
    result = {}
    interior = np.ones_like(common)
    interior[:, [0, -1]] = False
    for support, mask in (
        ("valid", np.isfinite(s)),
        ("common", common),
        ("no_boundary", interior & np.isfinite(s)),
    ):
        x = np.where(mask, s, np.nan)
        score = loso(x)
        for j in (0, 2, 3):
            z = np.where(mask, y[:, :, j], np.nan)
            for label, a, b in (
                ("raw", x, z),
                ("residual", score, loso(z)),
                ("residual_score_raw_Y", score, z),
            ):
                result[f"{support}/{OUTCOMES[j]}/{label}"] = association(a, b)
    return result


def methods(panel, c):
    s = panel.scores[c]
    fixed = np.zeros_like(s[DSV])
    fixed[:, panel.fixed[c]] = 1
    return {
        SF: fixed,
        **{
            name + " " + mode: x
            for name in (DSV, OP, ROS, GEN, OUT, ALL)
            for mode, x in (("Raw", s[name]), ("Smoothed", geo(s[name])))
        },
    }


def means(x, axis):
    return divide(np.nansum(x, axis), np.isfinite(x).sum(axis))


def analyze(panel, inf):
    methods_by_cell = {c: methods(panel, c) for c in CELLS}
    common = {
        c: np.logical_and.reduce([np.isfinite(x) for x in s.values()])
        for c, s in methods_by_cell.items()
    }
    results = {}
    for name in methods_by_cell["JR"]:
        direct = []
        perm = []
        delta = {"global": [], "within_relation": []}
        assignment = {}
        assoc = []
        for j, c in enumerate(CELLS):
            y = panel.y[c]
            own = methods_by_cell[c][name]
            other = methods_by_cell[CELLS[j ^ 1]][name]
            p, q = pick(own), pick(other)
            direct.append(swap_components(y, p, q, panel.relations))
            h = y[:, :, 0]
            perm.append(dswap(h, p, panel.relations))
            assoc.append(associations(own, y, common[c]))
            a, b = percentile(own), percentile(other)
            outcomes = np.stack((h, loso(h), loso(h, panel.relations)), axis=-1)
            assignment[c] = {}
            for key, relations in (
                ("global", None),
                ("within_relation", panel.relations),
            ):
                ps, bad = matched(a, b, p, relations)
                realized = selected(outcomes, ps)
                realized[:, ps[0] < 0] = np.nan
                delta[key].append(realized[0] - realized[1])
                assignment[c][key] = {
                    "infeasible": bad,
                    "own": ps[0],
                    "swapped": ps[1],
                    "target": p,
                    "realized": means(realized, 1),
                }
        direct = np.stack(direct)
        empirical, loo, null = map(np.stack, zip(*perm, strict=True))
        if name == SF:
            np.testing.assert_array_equal(np.nan_to_num(loo), 0)
            np.testing.assert_array_equal(null, 0)
        groups = {}
        for label, js in SUBSETS.items():
            gap = null[js].mean(0)
            row = groups[label] = {
                "swap": means(direct[js], 1).mean(0),
                "direct_swappable": means(
                    np.where(
                        np.isfinite(direct[js, ..., 4]), direct[js, ..., 0], np.nan
                    ),
                    1,
                ).mean(0),
                "dSwap1k": gap.mean(),
                "LOO": means(loo[js], 1).mean(),
                "p_permutation": (1 + (gap <= 1e-12).sum()) / (len(gap) + 1),
            }
            for key, values in delta.items():
                z = np.stack(values)[js]
                row[key] = means(z, 1).mean(0)
            if label in ("macro", "non-LA", "non-Llama"):
                tests = row["tests"] = {}
                for key, z in (
                    ("swap", direct[js, :, 0, :]),
                    ("global", np.stack(delta["global"])[js]),
                    ("within_relation", np.stack(delta["within_relation"])[js]),
                    ("dSwap", np.stack([empirical[js], loo[js]], axis=-1)),
                ):
                    tests[key] = inf.ratios(z) if np.isfinite(z).any(1).all() else None
        associations_table = {}
        for k in assoc[0]:
            values = np.stack([a[k] for a in assoc])
            cell = means(values, 1)
            associations_table[k] = {
                "cells": cell,
                "macro": means(cell, 0),
                "n": np.isfinite(values).sum(1),
            }
        results[name] = {
            "groups": groups,
            "assignments": assignment,
            "association": associations_table,
        }
    groups = results[PRIMARY]["groups"]
    macro = groups["macro"]
    tests = macro["tests"]["within_relation"]
    primary = (
        tests[2]
        if tests
        else {"estimate": None, "ci95": [None, None], "p_sign_flip": 1.0}
    )
    return {
        "methods": results,
        "swap_columns": MODES,
        "outcomes": OUTCOMES,
        "assignment_columns": ["H", "residual", "relation_residual"],
        "association_columns": ["rho", "auc"],
        "swappable": np.isfinite(loo[0]).sum(),
        "primary": primary,
        "support": tests is not None
        and primary["estimate"] >= 0.005
        and primary["ci95"][0] > 0
        and macro["dSwap1k"] > 0
        and groups["non-Llama"]["within_relation"][2] > 0,
    }
