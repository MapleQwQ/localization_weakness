"""Lag curves and order nulls. Never subset the physical layer axis."""

import numpy as np
from scipy.stats import rankdata

from .common import CELLS, OUTCOMES, divide, loso

LAGS = range(1, 13)


def terms(x):
    """Per-request lag products and one full-vector second moment."""
    return np.stack([(x[:, :-k] * x[:, k:]).mean(1) for k in LAGS], axis=1), (
        x * x
    ).mean(1)


def finite_null(length):
    # For a centered vector, sum_{a!=b} x_a x_b = -sum_a x_a^2.
    return -1 / (length - 1)


def correlation(a, b):
    a = a - a.mean(0)
    b = b - b.mean(0)
    return divide((a * b).sum(0), np.sqrt((a * a).sum(0) * (b * b).sum(0)))


def curves(x):
    x = x[np.isfinite(x).all((1, 2))]
    num, den = terms(x)
    constant = np.ptp(x, axis=1) == 0
    result = {
        "n": len(x),
        "zero_variance": constant.mean(0),
        "C": divide(num.mean(0), den.mean(0)),
        "subject_normalized": np.nanmean(
            divide(num, np.where(constant, np.nan, den)[:, None, :]), axis=0
        ),
    }
    pearson, spearman = [], []
    for k in LAGS:
        a, b = (v.reshape(-1, x.shape[-1]) for v in (x[:, :-k], x[:, k:]))
        pearson.append(correlation(a, b))
        spearman.append(correlation(rankdata(a, axis=0), rankdata(b, axis=0)))
    result.update(pearson=pearson, spearman=spearman)
    for gap in (2, 8):
        a, b = np.triu_indices(x.shape[1], gap)
        result[f"pairs_ge_{gap}"] = len(a)
        result[f"C_ge_{gap}"] = divide((x[:, a] * x[:, b]).mean((0, 1)), den.mean(0))
    return result


def order_null(pair, draws=10000):
    """Synchronize both editors and outcomes. Shuffle already computed residuals."""
    n, length, m = pair[0].shape
    rng = np.random.default_rng(42)
    orders = rng.permuted(np.broadcast_to(np.arange(length), (draws, length)), axis=1)
    shared, independent = (np.empty((2, draws, 12, m)) for _ in range(2))
    for e, x in enumerate(pair):
        gram = np.einsum("ilm,ijm->ljm", x, x) / np.square(x).mean((0, 1)) / n
        for k in LAGS:
            shared[e, :, k - 1] = gram[orders[:, :-k], orders[:, k:]].mean(1)
    # A batch of orders is shared across outcomes and editors, independent across subjects.
    signals = np.ascontiguousarray(np.stack(pair).transpose(0, 3, 1, 2))
    flat = signals.reshape(2 * m, -1)
    scale = (flat * flat).sum(1) / length
    for start in range(0, draws, 128):
        end = min(start + 128, draws)
        idx = rng.permuted(
            np.broadcast_to(np.arange(length), (end - start, n, length)), axis=2
        )
        idx += length * np.arange(n)[None, :, None]
        for j, row in enumerate(flat):
            shuffled = row[idx]
            for k in LAGS:
                prod = np.einsum("dil,dil->d", shuffled[:, :, :-k], shuffled[:, :, k:])
                independent[j // m, start:end, k - 1, j % m] = prod / (
                    (length - k) * scale[j]
                )
    return shared, independent


def contrasts(c):
    far = c[..., 7:12, :].mean(-2)
    return {
        "C1": c[..., 0, :],
        "D1": c[..., 0, :] - far,
        "D1_3": c[..., :3, :].mean(-2) - far,
    }


def null_summary(draws, observed):
    result = {
        "curve_mean": draws.mean(0),
        "curve_ci95": np.percentile(draws, [2.5, 97.5], axis=0),
    }
    for k, z in contrasts(draws).items():
        result[k] = {
            "mean": z.mean(0),
            "ci95": np.percentile(z, [2.5, 97.5], axis=0),
            "p_upper": (1 + (z >= contrasts(observed)[k]).sum(0)) / (len(z) + 1),
        }
    return result


def analyze(panel, inf):
    tables = {}
    residuals = []
    for c in CELLS:
        x = panel.y[c]
        r = loso(x)
        residuals.append(r)
        tables[c] = {
            name: curves(z)
            for name, z in {
                "raw": x,
                "layer_demeaned": x - (x.sum(0) - x) / (len(x) - 1),
                "doubly_demeaned": r,
                "within_relation_doubly_demeaned": loso(x, panel.relations),
                "n_rel_ge_3": loso(x, panel.relations, 3),
            }.items()
        }
    macro = tables["macro"] = {}
    for mode, entry in tables["JR"].items():
        macro[mode] = {
            k: np.mean([tables[c][mode][k] for c in CELLS], axis=0) for k in entry
        }
        macro[mode].update(contrasts(macro[mode]["C"]))
    nums, dens = map(np.stack, zip(*(terms(x) for x in residuals), strict=True))
    tests = {
        k: dict(zip(OUTCOMES, inf.ratios(v, dens), strict=True))
        for k, v in contrasts(nums).items()
    }
    permutations = {}
    for i in range(0, 6, 2):
        for kind, z in zip(
            ("shared", "independent"), order_null(residuals[i : i + 2]), strict=True
        ):
            out = permutations.setdefault(kind, {"sum": np.zeros_like(z[0])})
            for e in range(2):
                c = CELLS[i + e]
                out[c] = null_summary(z[e], tables[c]["doubly_demeaned"]["C"])
                out["sum"] += z[e] / 6
    for out in permutations.values():
        out["macro"] = null_summary(out.pop("sum"), macro["doubly_demeaned"]["C"])
    d = tests["D1"]["H"]
    support = (
        tests["C1"]["H"]["estimate"] > 0
        and d["estimate"] >= 0.03
        and d["ci95"][0] > 0
        and all(p["macro"]["D1"]["p_upper"][0] < 0.05 for p in permutations.values())
        and macro["within_relation_doubly_demeaned"]["D1"][0] > 0
    )
    return {
        "lags": list(LAGS),
        "outcomes": OUTCOMES,
        "curves": tables,
        "excluded_singletons": len(panel.ids)
        - macro["within_relation_doubly_demeaned"]["n"],
        "finite_null": {c: finite_null(panel.y[c].shape[1]) for c in CELLS},
        "permutations": permutations,
        "tests": tests,
        "primary": d,
        "support": support,
    }
