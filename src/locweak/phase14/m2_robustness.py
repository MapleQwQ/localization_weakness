"""Conditional support from neighbors, with subject-disjoint nuisance fits."""

from hashlib import sha256

import numpy as np
from scipy.interpolate import BSpline

from .common import ALL, CELLS, DSV, OP, OUT, ROS, divide, pick, selected
from .m3_smoothing import effective, geo, graph_scores, neighbors, path

TARGETS = ("H", "Gen", "Loc", "H=0", "Loc<0.5", "Loc=0", "H_nbr_mean", "H_nbr_min")
METHODS = (DSV, OP, ROS, OUT, ALL)


def folds(ids):
    return np.array([int(sha256(f"14:{i}".encode()).hexdigest(), 16) % 5 for i in ids])


def percentiles(values, layer, train):
    result = np.empty_like(values)
    for j in np.unique(layer):
        at = layer == j
        ref = np.sort(values[train & at], axis=0)
        if not len(ref):
            raise ValueError("Layer has no training support")
        for k, v in enumerate(ref.T):
            result[at, k] = np.searchsorted(v, values[at, k], side="right") / len(v)
    return result


def within(x, group):
    out = x.copy()
    totals = np.zeros((group.max() + 1, x.shape[1]))
    np.add.at(totals, group, x)
    out -= totals[group] / np.bincount(group)[group, None]
    return out


def ridge(x, y, train, request=None):
    """Solve multiple nuisance equations together, leaving the intercept unpenalized."""
    if request is not None:
        x, y = within(x, request), within(y, request)
    x = x - x[train].mean(0)
    y = y - y[train].mean(0)
    a = x[train]
    coeff = np.linalg.solve(a.T @ a + np.eye(a.shape[1]), a.T @ y[train])
    return y[~train] - x[~train] @ coeff


def crossfit(s, n, y, ids, relations, control=None):
    """Return held-out rows. No validation observations enter a training ECDF or fit."""
    i, l = np.where(np.isfinite(s) & np.isfinite(n))
    f = folds(ids)[i]
    raw = np.column_stack((s[i, l], n[i, l], (n if control is None else control)[i, l]))
    if not np.isfinite(raw).all():
        raise ValueError("Control changed interior support")
    y = y[i, l]
    layer = np.eye(s.shape[1])[l]
    rel = np.unique(relations, return_inverse=True)[1]
    relation = np.eye(rel.max() + 1)[rel[i]]
    summary = np.column_stack((np.nanmean(s, 1), np.nanstd(s, 1)))
    pct = np.empty_like(raw)
    oof = np.empty((len(l), 3 + y.shape[1]))
    fe = np.empty_like(oof)
    for k in range(5):
        train = f != k
        if train.all() or not train.any():
            raise ValueError("Empty fold")
        z = summary[np.unique(i[train])]
        std = z.std(0)
        profile = (summary[i] - z.mean(0)) / np.where(std > 0, std, 1.0)
        rank = percentiles(raw, l, train)
        a = rank[:, 0]
        spline = BSpline.design_matrix(
            a, [0.0] * 4 + [0.25, 0.5, 0.75] + [1.0] * 4, 3
        ).toarray()
        x = np.column_stack((layer, spline, layer * a[:, None], relation, profile))
        target = np.column_stack((rank[:, 1], raw[:, 1], rank[:, 2], y))
        pct[~train] = rank[~train]
        oof[~train] = ridge(x, target, train)
        fe[~train] = ridge(x, target, train, i)
    strata = l * 10 + np.minimum(9, (pct[:, 0] * 10).astype(int))
    strat = within(np.column_stack((pct[:, 1], y)), strata)
    return {
        "i": i,
        "l": l,
        "a": pct[:, 0],
        "b": pct[:, 1],
        "s": raw[:, 0],
        "n": raw[:, 1],
        "g": raw[:, 0] - raw[:, 1],
        "y": y,
        "percentile": (oof[:, 0], oof[:, 3:]),
        "raw_units": (oof[:, 1], oof[:, 3:]),
        "random_neighbor": (oof[:, 2], oof[:, 3:]),
        "request_FE": (fe[:, 0], fe[:, 3:]),
        "stratified": (strat[:, 0], strat[:, 1:]),
    }


def moments(i, b, y, n):
    num = np.zeros((n, y.shape[1]))
    np.add.at(num, i, b[:, None] * y)
    return num, np.bincount(i, b * b, minlength=n)[:, None]


def targets(y):
    h, gen, loc = y[:, :, 0], y[:, :, 2], y[:, :, 3]
    left, right = neighbors(h)
    # At a switched boundary winner the sole in-bounds neighbor defines both summaries.
    avg = (np.nan_to_num(left) + np.nan_to_num(right)) / (
        np.isfinite(left).astype(int) + np.isfinite(right)
    )
    return np.stack(
        (h, gen, loc, h == 0, loc < 0.5, loc == 0, avg, np.fmin(left, right)), axis=-1
    )


def slice_table(fit, n):
    a, l = fit["a"], fit["l"]
    residual = fit["percentile"][0]
    mat = np.column_stack((fit["y"], *(fit[k] for k in ("a", "b", "s", "n", "g"))))
    top = a >= 0.8
    pairs = []
    weights = np.zeros((n, mat.shape[1]))
    count = 0
    for layer in np.unique(l[top]):
        rows = top & (l == layer)
        lo, hi = np.quantile(residual[rows], [0.25, 0.75])
        if hi <= lo or rows.sum() < 2:
            continue
        plateau, spike = rows & (residual >= hi), rows & (residual <= lo)
        for mask, sign in ((plateau, 1), (spike, -1)):
            np.add.at(weights, fit["i"][mask], sign * mat[mask] / mask.sum())
        count += rows.sum()
        pairs.append(
            {
                "layer": layer,
                "n_top": rows.sum(),
                "n_plateau": plateau.sum(),
                "n_spike": spike.sum(),
                "plateau": mat[plateau].mean(0),
                "spike": mat[spike].mean(0),
            }
        )
    if not pairs:
        raise ValueError("No shared top-quintile layers")
    return {
        "n_top": top.sum(),
        "valid_rate": count / top.sum(),
        "layers": pairs,
        "delta": weights.sum(0) / len(pairs),
    }, weights * n / len(pairs)


def switch_table(s, y):
    p, q = pick(s), pick(geo(s))
    switched = p != q
    delta = selected(y, q) - selected(y, p)
    before, after = (np.isin(v, [0, s.shape[1] - 1]) for v in (p, q))
    groups = {
        "switched": switched,
        "exit": before & ~after,
        "entry": ~before & after,
        "interior": switched & ~before & ~after,
        "boundary_to_boundary": switched & before & after,
    }
    rows = {
        k: {"n": m.sum(), "delta": delta[m].mean(0) if m.any() else None}
        for k, m in groups.items()
    }
    conditional = delta[switched].mean(0) if switched.any() else np.zeros(y.shape[-1])
    np.testing.assert_allclose(delta.mean(0), switched.mean() * conditional, atol=1e-12)
    return dict(**rows, rate=switched.mean(), overall=delta.mean(0)), delta, switched


def analyze(panel, inf):
    result = {}
    n = len(panel.ids)
    for name in METHODS:
        cells = {}
        estimates = {}
        slices = []
        switches = []
        for c in CELLS:
            s = panel.scores[c][name]
            y = targets(panel.y[c])
            neighbor = np.minimum(*neighbors(s))
            order = np.stack(
                [
                    effective(path(s.shape[1], 0, j), np.isfinite(x))
                    for j, x in zip(panel.ids, s, strict=True)
                ]
            )
            control = graph_scores(s, order[None], True)[0]
            fit = crossfit(s, neighbor, y, panel.ids, panel.relations, control)
            row = cells[c] = {}
            valid = np.isfinite(s)
            inner = valid[:, 1:-1]
            row["support"] = {
                "total": s.size,
                "valid": len(fit["l"]),
                "valid_rate": len(fit["l"]) / s.size,
                "boundary": 2 * n,
                "invalid_center": (~inner).sum(),
                "invalid_neighbor": inner.sum() - len(fit["l"]),
                "by_layer": np.bincount(fit["l"], minlength=s.shape[1]),
            }
            row["units"] = {
                k: {"mean": fit[k].mean(), "std": fit[k].std()}
                for k in ("s", "n", "g", "a", "b")
            }
            row["slice"], weights = slice_table(fit, n)
            slices.append(weights)
            row["autopsy"], delta, mask = switch_table(s, y)
            switches.append((delta, mask))
            for method in (
                "percentile",
                "raw_units",
                "random_neighbor",
                "request_FE",
                "stratified",
            ):
                num, den = moments(fit["i"], *fit[method], n)
                estimates.setdefault(method, []).append((num, den))
                row[method] = divide(num.sum(0), den.sum(0))
        macro = {}
        for k, rows in estimates.items():
            num, den = map(np.stack, zip(*rows, strict=True))
            macro[k] = dict(zip(TARGETS, inf.ratios(num, den), strict=True))
        macro["slice"] = dict(
            zip(
                TARGETS, inf.ratios(np.stack(slices)[:, :, : len(TARGETS)]), strict=True
            )
        )
        macro["slice_bar"] = macro["slice"]["H"]["estimate"] >= 0.01
        delta, mask = map(np.stack, zip(*switches, strict=True))
        overall = delta.mean((0, 1))
        cond = delta[mask].mean(0) if mask.any() else None
        if cond is not None:
            np.testing.assert_allclose(overall, mask.mean() * cond, atol=1e-12)
        macro["autopsy"] = {
            "switch_rate": mask.mean(),
            "conditional": cond,
            "overall": overall,
        }
        result[name] = {"cells": cells, "macro": macro}
    primary = result[DSV]["macro"]["percentile"]["H"]
    return {
        "folds": folds(panel.ids),
        "outcomes": TARGETS,
        "slice_columns": (*TARGETS, "a", "b", "s", "n", "g"),
        "methods": result,
        "primary": primary,
        "support": primary["ci95"][0] > 0,
        "slice_bar": result[DSV]["macro"]["slice_bar"],
    }
