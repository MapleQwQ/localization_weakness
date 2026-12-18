"""Whole-subject inference. Arrays have axes subject, cell, layer (NaN off support)."""
from itertools import combinations

import numpy as np

DRAWS = 10_000
SEED = 42


def bootstrap_counts(n, draws=DRAWS):
    sampled = np.random.default_rng(SEED).integers(n, size=(draws, n))
    return np.eye(n, dtype=np.int8)[sampled].sum(1)


def divide(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, a / b, np.nan)


def mean(x, axis=None):
    return divide(np.nansum(x, axis=axis), np.isfinite(x).sum(axis=axis))


def number(value):
    return float(value) if np.isfinite(value) else None


def interval(samples):
    valid = samples[np.isfinite(samples)]
    return np.percentile(valid, [2.5, 97.5]).tolist() if len(valid) else None


def loso(values, counts=None):
    """Drop *all* draws of the focal identity from its donors, including duplicates."""
    values = np.asarray(values, float)
    n = len(values)
    weights = np.ones((1, n)) if counts is None else np.atleast_2d(counts)
    donors = weights[:, None, :] * (1 - np.eye(n))
    flat = values.reshape(n, -1)
    # Explicit small contraction avoids a threaded BLAS launch for every chunk.
    sums = np.einsum("bij,jk->bik", donors, np.nan_to_num(flat))
    sizes = np.einsum("bij,jk->bik", donors, np.isfinite(flat))
    residuals = (flat - divide(sums, sizes)).reshape(len(weights), *values.shape)
    return residuals[0] if counts is None else residuals


def row_stats(x, y):
    """Return Spearman rho and discordant-outcome concordance within each row.

    Sum of pairwise signs is twice the centered midrank. Missing pairs add
    zero to both sums. Counting both orientations cancels in the ratio.
    """
    valid = np.isfinite(x) & np.isfinite(y)

    def signs(values):
        a = np.where(valid, values, np.nan)
        u, v = a[..., :, None], a[..., None, :]
        return np.subtract(u > v, u < v, dtype=np.int8)

    dx, dy = signs(x), signs(y)
    rx, ry = dx.sum(-1, dtype=float), dy.sum(-1, dtype=float)
    rho = divide((rx * ry).sum(-1), np.sqrt((rx**2).sum(-1) * (ry**2).sum(-1)))
    concordance = .5 + .5 * divide((dx * dy).sum((-2, -1)), np.count_nonzero(dy, axis=(-2, -1)))
    return rho, concordance


def _aggregate(rows, counts):
    # Equal cell weight within subject, then equal subject weight.
    by_subject = mean(rows, -1)
    return divide(np.nansum(by_subject * counts, -1), (np.isfinite(by_subject) * counts).sum(-1))


def _common(rows):
    """Paired estimates use exactly the same informative requests for each signal."""
    return np.where(np.isfinite(rows).all(0, keepdims=True), rows, np.nan)


def _residual_rows(xs, y, counts, eligible):
    indices = (counts[:, :, None] > 0) & eligible
    yr = loso(y, counts)[indices]
    results = np.full((len(xs), 2, *indices.shape), np.nan)
    for target, x in zip(results, xs, strict=True):
        rho, concordance = row_stats(loso(x, counts)[indices], yr)
        target[0][indices], target[1][indices] = rho, concordance
    return _common(results)


def sign_flip(subjects):
    """Exact two-sided randomization distribution for up to 20 subject blocks."""
    values = subjects[np.isfinite(subjects)]
    if not values.size:
        return None
    null = np.array([0.])
    for value in values:
        null = np.concatenate((null + value, null - value))
    return float(np.mean(np.abs(null) >= abs(values.sum()) - 1e-12))


def holm(pvalues):
    bound, adjusted = 0., {}
    for j, key in enumerate(sorted(pvalues, key=lambda k: 1 if pvalues[k] is None else pvalues[k])):
        p = pvalues[key]
        if p is not None:
            bound = max(bound, (len(pvalues) - j) * p)
        adjusted[key] = None if p is None else min(1., bound)
    return adjusted


def summarize(rows, boot):
    return dict(estimate=number(mean(mean(rows, -1))), n_informative=int(np.isfinite(rows).sum()),
                n_subjects=int(np.isfinite(rows).any(-1).sum()), ci95=interval(boot),
                valid_draws=int(np.isfinite(boot).sum()),
                per_cell=[number(v) for v in mean(rows, 0)],
                per_cell_n=np.isfinite(rows).sum(0).tolist())


def association(signals, outcome, counts, *, sensitivity=False):
    """One or more matched signals. Returns summaries and aligned bootstrap samples."""
    names = list(signals)
    xs = np.asarray(list(signals.values()), float)
    valid = np.isfinite(xs).all(0) & np.isfinite(outcome)
    # Remove unused padding and pack restricted strata before quadratic pair work.
    columns = valid.any(0)
    width = max(1, int(columns.sum(-1).max()))
    order = np.argsort(~columns, axis=-1, kind="stable")[:, :width]
    xs = np.take_along_axis(np.where(valid, xs, np.nan), order[None, None], axis=-1)
    y = np.take_along_axis(np.where(valid, outcome, np.nan), order[None], axis=-1)
    raw = _common(np.array([row_stats(x, y) for x in xs]))
    # A constant raw outcome must never gain information just from centering.
    eligible = np.isfinite(raw[0, 1])
    n = len(y)
    point = _residual_rows(xs, y, np.ones((1, n)), eligible)[:, :, 0]
    samples = np.full((len(xs), 2, len(counts)), np.nan)
    if eligible.any():
        for start in range(0, len(counts), 32):
            w = counts[start:start + 32]
            rows = _residual_rows(xs, y, w, eligible)
            samples[:, :, start:start + len(w)] = _aggregate(rows, w)
    reports, boots = {}, {}
    for j, name in enumerate(names):
        report = reports[name] = {}
        boots[name] = samples[j]
        for k, metric in enumerate(("rho", "concordance")):
            report["raw_" + metric] = summarize(raw[j, k], _aggregate(raw[j, k], counts))
            report[metric] = summarize(point[j, k], samples[j, k])
        if sensitivity:
            contributions = mean(point[j, 0], -1)
            report["p_randomization"] = sign_flip(contributions)
            largest = np.argsort(-contributions, kind="stable")[:3]
            deletion = np.ones((n + 1, n)) - np.eye(n + 1, n)
            deletion[-1, largest] = 0
            rerun = _aggregate(_residual_rows(xs, y, deletion, eligible)[j, 0], deletion)
            report.update(leave_one_out=[number(r) for r in rerun[:-1]],
                          largest_removed=largest.tolist() if np.isfinite(contributions).sum() >= 3 else [],
                          leave_three_out=number(rerun[-1]) if np.isfinite(contributions).sum() > 3 else None)
    return reports, boots


def paired(signals, y, counts):
    reports, boots = association(signals, y, counts)
    contrasts = {}
    for a, b in combinations(signals, 2):
        diff = contrasts[f"{a} - {b}"] = {}
        for k, metric in enumerate(("rho", "concordance")):
            x, y0 = reports[a][metric]["estimate"], reports[b][metric]["estimate"]
            samples = boots[a][k] - boots[b][k]
            diff[metric] = dict(estimate=x - y0 if None not in (x, y0) else None,
                                ci95=interval(samples), valid_draws=int(np.isfinite(samples).sum()))
    return dict(matched=reports, differences=contrasts)
