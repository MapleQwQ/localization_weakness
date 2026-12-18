"""Within-request comparisons and paired subject-cluster inference."""

import numpy as np
from scipy.stats import rankdata


def loso(x):
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or len(x) < 2:
        raise ValueError("Expected multiple subjects by physical layer")
    return x - (x.sum(axis=0) - x) / (len(x) - 1)


def divide(num, den):
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=den != 0)


def _pairs(x):
    i, j = np.triu_indices(x.shape[-1], 1)
    return np.sign(x[..., i] - x[..., j])


def auc(score, outcome):
    x, y = _pairs(np.asarray(score, float)), _pairs(np.asarray(outcome, float))
    return 0.5 + 0.5 * divide((x * y).sum(-1), (y != 0).sum(-1))


def association(x, y):
    def ranks(a):
        r = rankdata(a, axis=-1)
        return r - r.mean(-1, keepdims=True)

    def cosine(a, b):
        return divide(
            (a * b).sum(-1), np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1)
        )

    return {
        "rho": cosine(ranks(x), ranks(y)),
        "auc": auc(x, y),
        "tau_b": cosine(_pairs(x), _pairs(y)),
    }


def holm(p):
    order = sorted(p, key=p.get)
    running = 0.0
    adjusted = {}
    for i, k in enumerate(order):
        running = max(running, min(1, (len(p) - i) * p[k]))
        adjusted[k] = running
    return adjusted


def mean(x, axis=None):
    a = np.asarray(x, float)
    return divide(np.nansum(a, axis=axis), np.isfinite(a).sum(axis=axis))


def paired(matrix, draws=10000):
    """[cells,subjects]. Resample the same IDs across every cell. Preserve
    request-equal cell means even when tied outcomes leave AUC undefined.
    """
    x = np.atleast_2d(matrix).astype(float)
    n = x.shape[1]
    valid = np.isfinite(x)
    if not valid.any(axis=1).all():
        return {
            "estimate": None,
            "ci95": [None, None],
            "p": None,
            "n": valid.sum(1).tolist(),
        }
    point = float(mean(x, 1).mean())
    idx = np.random.default_rng(42).integers(n, size=(draws, n))
    counts = np.zeros((draws, n), int)
    np.add.at(counts, (np.arange(draws)[:, None], idx), 1)
    boot = divide(counts @ np.nan_to_num(x).T, counts @ valid.T).mean(1)
    signs = np.random.default_rng(43).choice([-1, 1], size=(draws, n))
    null = (signs @ (np.nan_to_num(x) / valid.sum(1, keepdims=True)).T).mean(1)
    return {
        "estimate": point,
        "ci95": np.nanquantile(boot, [0.025, 0.975]).tolist(),
        "p": float((1 + (np.abs(null) >= abs(point) - 1e-14).sum()) / (draws + 1)),
        "n": valid.sum(1).tolist(),
    }
