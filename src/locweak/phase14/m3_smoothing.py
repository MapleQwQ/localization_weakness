"""Physical and randomized smoothing on the original, possibly incomplete, layer grid."""

import numpy as np

from .common import CELLS, DSV, LOCATORS, OUTCOMES, divide, loso, pick, selected

RAW = "Raw"
GEO = "Physical-Geo"
FIX = "Fixed-Shuffle"
REQ = "Request-Shuffle"
OPERATORS = (RAW, GEO, FIX, REQ, "Physical-Min", "Physical-MA")


def translate(s):
    x = np.where(np.isfinite(s), np.asarray(s, float), np.nan)
    return x - np.minimum(0, np.nanmin(x, axis=-1, keepdims=True))


def neighbors(s):
    pad = np.pad(s, [(0, 0)] * (s.ndim - 1) + [(1, 1)], constant_values=np.nan)
    return pad[..., :-2], pad[..., 2:]


def geo(s, production=False):
    u = translate(s)
    left, right = neighbors(u)
    floor = np.fmin(u, np.fmin(left, right))
    if production:
        floor = np.where(np.isfinite(left) | np.isfinite(right), floor, 0.0)
    return np.sqrt(u) * np.sqrt(floor)


def physical(s):
    left, right = neighbors(s)
    count = 1 + np.isfinite(left).astype(int) + np.isfinite(right)
    return {
        RAW: s,
        GEO: geo(s),
        "Physical-Min": np.minimum(s, np.fmin(s, np.fmin(left, right))),
        "Physical-MA": (s + np.nan_to_num(left) + np.nan_to_num(right)) / count,
    }


def path(n, b, case_id=0, forbid=False):
    if forbid and n < 6:
        raise ValueError("Too short for edge exclusion")
    rng = np.random.default_rng([14, b, n, int(case_id)])
    order = np.arange(n)
    while True:
        order[1:-1] = rng.permutation(n - 2) + 1
        if not forbid or (np.abs(np.diff(order)) > 1).all():
            return order.copy()


def effective(order, valid):
    """Relabel vertices only within identical validity and valid-degree classes."""
    left, right = neighbors(valid.astype(float))
    degree = np.nan_to_num(left) + np.nan_to_num(right)
    classes = 3 * valid + degree
    # The endpoints stay locked. Preserve the random order within each interior class.
    result = order.copy()
    for label in np.unique(classes[1:-1]):
        slots = np.flatnonzero(classes[1:-1] == label) + 1
        pool = order[..., 1:-1]
        result[..., slots] = pool[classes[pool] == label].reshape(
            *order.shape[:-1], len(slots)
        )
    return result


def paths(ids, n):
    for kind, cases in ((FIX, [0]), (REQ, ids)):
        for forbid in (False, True):
            yield (
                kind + ("-no-edges" if forbid else ""),
                np.array([[path(n, b, i, forbid) for i in cases] for b in range(100)]),
            )


def graph_scores(s, order, neighbor_only=False, production=False):
    seq = np.take_along_axis(s[None], order, axis=-1)
    if neighbor_only:
        value = np.minimum(*neighbors(seq))
    else:
        value = geo(seq, production)
    return np.take_along_axis(value, order.argsort(-1), axis=-1)


def decomposition(y, p, q, relations=None):
    """Return total, LOSO static shift and residual gain for each subject."""
    r = loso(y, relations)
    prior = y - r

    def change(z):
        return selected(z, q) - selected(z, p)

    out = np.stack([change(z) for z in (y, prior, r)], axis=-1)
    if relations is not None:
        out[~np.isfinite(out).all(-1)] = np.nan
    np.testing.assert_allclose(out[..., 0], out[..., 1] + out[..., 2], atol=1e-12)
    return out


def controls(s):
    valid = np.isfinite(s)
    count = valid.sum(0)
    mean = divide(np.nansum(s, 0), count)
    sd = np.sqrt(divide(np.nansum((s - mean) ** 2, 0), count))
    z = (s - mean) / np.where(sd > 0, sd, 1)
    interior = s.copy()
    interior[:, [0, -1]] = np.nan
    return {
        "base": s,
        "within_relation": s,
        "no_boundary": interior,
        "z_scored": z,
        "static_profile": np.broadcast_to(mean, s.shape),
    }


def summarize_switches(values, switched):
    good = np.isfinite(values[..., 0])
    mask = switched & good
    return {
        "n": good.sum(),
        "switches": mask.sum(),
        "rate": mask.sum() / good.sum(),
        "overall": np.nanmean(values, axis=1).mean(0),
        "conditional": values[mask].mean(0) if mask.any() else None,
    }


def graph_table(y, s, orders, production=False):
    # Return per-graph means for the percentile, and per-subject averages for inference.
    values = {k: selected(y, pick(x)) for k, x in physical(s).items()}
    if production:
        values[GEO] = selected(y, pick(geo(s, True)))
    graphs = {}
    unique = np.unique(np.isfinite(s), axis=0)
    for key, order in orders.items():
        for preserve in [False, True] if key in (FIX, REQ) else [False]:
            idx = order
            if preserve:
                if len(unique) == 1:
                    idx = effective(order, unique[0])
                else:
                    idx = np.broadcast_to(order, (len(order), *s.shape)).copy()
                    for mask in unique:
                        group = np.all(np.isfinite(s) == mask, axis=1)
                        idx[:, group] = effective(idx[:, group], mask)
            name = key + ("-effective" if preserve else "")
            winners = pick(graph_scores(s, idx, production=production))
            draws = selected(y, winners)
            values[name] = draws.mean(0)
            graphs[name] = draws.mean(1)
    return values, graphs


def summarize_matrix(cells, inf):
    table = {}
    for name in cells["JR"][0]:
        y = np.stack([cells[c][0][name] for c in CELLS])
        row = table[name] = {c: v.mean(0) for c, v in zip(CELLS, y, strict=True)}
        row["macro"] = y.mean((0, 1))
        phys = np.stack([cells[c][0][GEO] for c in CELLS])
        if name != GEO:
            row["physical_minus"] = dict(
                zip(OUTCOMES, inf.ratios(phys - y), strict=True)
            )
        if name in cells["JR"][1]:
            draws = np.stack([cells[c][1][name] for c in CELLS])
            row["physical_percentile"] = {}
            for k, g, v in zip(
                (*CELLS, "macro"),
                [*draws, draws.mean(0)],
                [*phys.mean(1), phys.mean((0, 1))],
                strict=True,
            ):
                row["physical_percentile"][k] = {
                    "strict": 100 * (g < v).mean(0),
                    "inclusive": 100 * (g <= v).mean(0),
                }
            row["graph_H"] = draws[:, :, 0].mean(0)
    return table


def analyze(panel, inf):
    main, common = {}, {}
    switches = {}
    production = {}
    sizes = {}
    for j, c in enumerate(CELLS):
        y = panel.y[c]
        if j % 2 == 0:
            orders = dict(paths(panel.ids, y.shape[1]))
        scores = panel.scores[c]
        mask = np.logical_and.reduce([np.isfinite(s) for s in scores.values()])
        sizes[c] = {
            "common": mask.sum(),
            "valid": {k: np.isfinite(x).sum() for k, x in scores.items()},
        }
        for name in LOCATORS:
            s = scores[name]
            for group, x in ((main, s), (common, np.where(mask, s, np.nan))):
                group.setdefault(name, {})[c] = graph_table(y, x, orders)
            for key, x in controls(s).items():
                p, q = pick(x), pick(geo(x))
                vals = decomposition(
                    y[:, :, 0],
                    p,
                    q,
                    panel.relations if key == "within_relation" else None,
                )
                switches.setdefault(name, {}).setdefault(key, []).append((vals, p, q))
        s = scores[DSV]
        production[c] = graph_table(
            y, np.where(s >= 0, s, np.nan), orders, production=True
        )
    for arms in switches.values():
        for k, rows in arms.items():
            a, p, q = map(np.stack, zip(*rows, strict=True))
            b = p != q
            summary = {
                c: summarize_switches(x[None], m[None])
                for c, x, m in zip(CELLS, a, b, strict=True)
            }
            for j, c in enumerate(CELLS):
                y = panel.y[c][:, :, 0]
                valid = np.isfinite(a[j, :, 0])
                summary[c].update(
                    raw_H=selected(y, p[j])[valid].mean(),
                    geo_H=selected(y, q[j])[valid].mean(),
                )
                summary[c]["records"] = [
                    [panel.ids[i], p[j, i], q[j, i], *a[j, i]]
                    for i in np.flatnonzero(b[j] & np.isfinite(a[j, :, 0]))
                ]
            summary["macro"] = summarize_switches(a, b)
            summary["inference"] = dict(
                zip(("total", "depth", "residual"), inf.ratios(a), strict=True)
            )
            arms[k] = summary
    tables = {name: summarize_matrix(rows, inf) for name, rows in main.items()}
    tests = {k: tables[DSV][k]["physical_minus"]["H"] for k in (RAW, FIX, REQ)}
    residual = switches[DSV]["base"]["inference"]["residual"]["estimate"]
    primary = {
        "contrasts": tests,
        "p_sign_flip": max(t["p_sign_flip"] for t in tests.values()),
        "request_residual": residual,
    }
    return {
        "outcomes": OUTCOMES,
        "operators": OPERATORS,
        "support_counts": sizes,
        "matrix": tables,
        "common_support": {
            name: summarize_matrix(rows, inf) for name, rows in common.items()
        },
        "production_mask": summarize_matrix(production, inf),
        "record_columns": ["case_id", "p", "q", "total", "depth", "residual"],
        "decomposition_order": ["total", "depth", "residual"],
        "switches": switches,
        "primary": primary,
        "support": residual > 0
        and all(t["estimate"] >= 0.005 and t["ci95"][0] > 0 for t in tests.values()),
    }
