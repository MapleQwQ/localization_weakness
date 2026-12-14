"""Subject-level inference. Undefined observations are excluded with explicit counts."""

from functools import lru_cache

import numpy as np
from scipy.stats import rankdata


def finite_mean(a, axis=None):
    a = np.asarray(a, float)
    valid = np.isfinite(a)
    n = valid.sum(axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.where(valid, a, 0).sum(axis=axis) / n, np.nan)


@lru_cache(maxsize=64)
def bootstrap_indices(n, draws):
    return np.random.default_rng(42).integers(n, size=(draws, n), dtype=np.int32)


def summary(values, draws):
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    if not len(a):
        return dict(n=0, mean=None, ci95=None)
    boot = a[bootstrap_indices(len(a), draws)].mean(1)
    return dict(n=len(a), mean=float(a.mean()), ci95=np.quantile(boot, [0.025, 0.975]).tolist())


def paired_test(delta, draws):
    a = delta[np.isfinite(delta)]
    out = summary(a, draws)
    p = None
    if len(a):
        signs = np.random.default_rng(42).integers(2, size=(draws - 1, len(a))) * 2 - 1
        nums = [float(v).as_integer_ratio() for v in a]
        denominator = max(d for _, d in nums)
        exact = np.array([num * (denominator // d) for num, d in nums], dtype=object)
        extreme = np.abs(signs @ exact) >= abs(exact.sum())
        p = (1 + int(extreme.sum())) / draws
    return dict(**out, p=p)


def holm(rows, key):
    ordered = sorted((r for r in rows if r["p"] is not None), key=lambda r: r["p"])
    for row in rows:
        row[key] = None
    previous = 0.0
    for j, row in enumerate(ordered):
        previous = max(previous, min(1.0, row["p"] * (len(rows) - j)))
        row[key] = previous


def distribution(picks, depth):
    valid = np.asarray(picks)
    counts = np.bincount(valid[valid >= 0], minlength=depth)
    nonzero = counts[counts > 0]
    freq = nonzero / nonzero.sum() if len(nonzero) else nonzero
    return dict(
        counts=counts.tolist(),
        n=int(counts.sum()),
        distinct=len(nonzero),
        mode=int(counts.argmax()) if len(freq) else None,
        mode_count=int(counts.max()),
        mode_concentration=float(freq.max()) if len(freq) else None,
        boundary_fraction=float(counts[list({0, 1, depth - 1})].sum() / counts.sum()) if len(freq) else None,
        entropy_bits=float(-(freq * np.log2(freq)).sum()) if len(freq) else None,
    )


def row_rho(x, y):
    """Pairwise-complete, tie-aware Spearman coefficients along the last axis."""
    valid = np.isfinite(x) & np.isfinite(y)
    x = rankdata(np.where(valid, x, np.nan), axis=-1, nan_policy="omit")
    y = rankdata(np.where(valid, y, np.nan), axis=-1, nan_policy="omit")
    x -= finite_mean(x, -1)[..., None]
    y -= finite_mean(y, -1)[..., None]
    denom = np.sqrt(np.nansum(x * x, axis=-1) * np.nansum(y * y, axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nansum(x * y, axis=-1) / denom


def row_auc(signal, damage, threshold):
    valid = np.isfinite(signal) & np.isfinite(damage)
    high = valid & (damage >= threshold)
    ranks = rankdata(np.where(valid, signal, np.nan), axis=1, nan_policy="omit")
    pos = high.sum(1)
    denom = pos * (valid.sum(1) - pos)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (np.where(high, ranks, 0).sum(1) - pos * (pos + 1) / 2) / denom


def conditional_swap(y, picks, groups, draws):
    """Exclude self as donor. Stratified subject bootstrap re-estimates donor frequencies."""
    rng = np.random.default_rng(42)
    boots = np.zeros(draws)
    perm = np.zeros(draws - 1, dtype=object)
    ratios = [float(v).as_integer_ratio()[1] for v in y[np.isfinite(y)]]
    common_denominator = max(ratios, default=1)
    total, n, pairs = 0.0, 0, 0
    for group in np.unique(groups):
        ix = np.flatnonzero(groups == group)
        a = picks[ix]
        # Complete donor support for each retained recipient within the stratum.
        ix = ix[np.isfinite(y[ix][:, a]).all(1)]
        if len(ix) < 2:
            continue
        a = picks[ix]
        m = len(ix)
        observed = y[ix, a]
        donor_outcomes = y[ix][:, a]
        diff = observed[:, None] - donor_outcomes
        # Compare permutations to the identity exactly, including ties across strata.
        exact = np.array(
            [
                [num * (common_denominator // den) for num, den in (float(v).as_integer_ratio() for v in row)]
                for row in donor_outcomes
            ],
            dtype=object,
        )
        exact_diff = exact.diagonal()[:, None] - exact
        total += diff.sum() / (m - 1)
        n += m
        pairs += m * (m - 1)
        for start in range(0, draws, 256):
            size = min(256, draws - start)
            sample = rng.integers(m, size=(size, m))
            # Counts include self, whose contrast is exactly zero.
            counts = np.zeros((size, m), int)
            np.add.at(counts, (np.arange(size)[:, None], sample), 1)
            boots[start : start + size] += np.einsum("bi,ij,bj->b", counts, diff, counts, optimize=True) / (
                m - 1
            )
            size = min(size, draws - 1 - start)
            if size:
                assignment = rng.permuted(np.tile(np.arange(m), (size, 1)), axis=1)
                perm[start : start + size] += exact_diff[np.arange(m), assignment].sum(1)
    return dict(
        n=n,
        valid_swaps=pairs,
        delta_match=total / n if n else None,
        ci95=np.quantile(boots / n, [0.025, 0.975]).tolist() if n else None,
        p=(1 + int((perm <= 0).sum())) / draws if n else None,
    )
