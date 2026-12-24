"""Phase 28 inference, extended to paired panels with missing model cells."""

from functools import lru_cache

import numpy as np

from ..phase28_fixed import analyze_fixed_revision as ref
from ..phase28_fixed.common import DYNAMIC, STATIC


@lru_cache(maxsize=4)
def _draws(sizes, seed, draws):
    """One bootstrap multiplicity and one sign per shared request and draw."""
    rng = np.random.default_rng(seed)
    blocks = []
    for n in sizes:
        indices = rng.integers(0, n, size=(draws, n))
        indices += n * np.arange(draws)[:, None]
        counts = np.bincount(indices.ravel(), minlength=n * draws).reshape(draws, n)
        signs = rng.choice((-1.0, 1.0), size=(draws, n))
        blocks.append((counts, signs))
    return blocks


def _groups(keys):
    return [
        np.array([i for i, (d, _) in enumerate(keys) if d == ds])
        for ds in sorted({d for d, _ in keys})
    ]


def paired_inference(keys, a, b, seed=2027):
    """Rows are request IDs. Columns are equal-weight model/editor cells.

    Missing cells must be identical across methods. Bootstrap the union of IDs
    once per dataset, normalizing each cell by its own sampled valid count.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    keys = [(ds, str(cid)) for ds, cid in keys]
    if (
        a.shape != b.shape
        or a.ndim not in (1, 2)
        or len(a) != len(keys)
        or len(set(keys)) != len(keys)
        or not np.array_equal(np.isnan(a), np.isnan(b))
        or np.isinf([a, b]).any()
    ):
        raise ValueError("Invalid paired panels")
    if a.ndim == 1:
        return ref.infer(keys, a, b, seed)
    if np.isfinite(a).all():
        return ref.infer(keys, a.mean(1), b.mean(1), seed)
    order = sorted(range(len(keys)), key=keys.__getitem__)
    x, y = a[order], b[order]
    groups = _groups([keys[i] for i in order])
    draws = _draws(tuple(map(len, groups)), seed, ref.DRAWS)
    boot, flips = np.zeros((2, ref.DRAWS))
    mean_a = mean_b = 0.0
    effects = []
    for ix, (counts, signs) in zip(groups, draws, strict=True):
        valid = np.isfinite(x[ix])
        if not valid.any(0).all() or not valid.any(1).all():
            raise ValueError("Empty cell or request")
        diff = np.nan_to_num(x[ix] - y[ix])
        mean_a += float(np.nanmean(x[ix], 0).mean()) / len(groups)
        mean_b += float(np.nanmean(y[ix], 0).mean()) / len(groups)
        # Combine columns with identical coverage before resampling.
        contribution = (diff / valid.sum(0)).mean(1)
        effects.extend(contribution)
        flips += np.einsum("ij,j->i", signs, contribution) / len(groups)
        for mask in np.unique(valid.T, axis=0):
            v = diff[:, (valid == mask[:, None]).all(0)].sum(1) / a.shape[1]
            denom = counts[:, mask].sum(1)
            if not denom.all():
                raise ValueError("Empty sampled cell")
            boot += np.einsum("ij,j->i", counts, v) / denom / len(groups)
    delta = mean_a - mean_b
    wins = sum(float(v) > 1e-12 for v in effects)
    losses = sum(float(v) < -1e-12 for v in effects)
    return {
        "n_subjects": len(keys),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta": delta,
        "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
        "p_two_sided": float(
            (1 + (np.abs(flips) >= abs(delta) - 1e-12).sum()) / (ref.DRAWS + 1)
        ),
        "wins": wins,
        "losses": losses,
        "ties": len(keys) - wins - losses,
    }


def metrics(keys, values):
    """Equal datasets, then equal cells. For banks count zeros before averaging."""
    if values.ndim == 3:
        values = values[None]
    if np.isfinite(values).all() and len(set(map(len, _groups(keys)))) == 1:
        return ref.metrics(values)
    parts = []
    for ix in _groups(keys):
        for cell in range(values.shape[2]):
            block = values[:, ix, cell, :]
            parts.append(ref.metrics(block[:, np.isfinite(block[0, :, 4])]))
    return {k: float(np.mean([p[k] for p in parts])) for k in parts[0]}


def comparison(keys, values, seed=2027):
    h = {k: v[:, :, 4] for k, v in values.items()}
    return {
        "n": len(keys),
        "means": {m: metrics(keys, values[m]) for m in ref.METHODS},
        "paired": {
            m: ref.adjust(
                {b: paired_inference(keys, h[m], h[b], seed) for b in ref.BASES}
            )
            for m in ref.FOCAL
        },
        "dynamic_minus_static": paired_inference(keys, h[DYNAMIC], h[STATIC], seed),
    }


def bank_summary(keys, values, banks):
    """Average bank outcomes within requests before inference on the ten-bank mean."""
    if any(v.shape[0] != 10 for v in banks.values()):
        raise ValueError("Exactly ten extra banks required")
    averaged = {**values, **{m: v.mean(0) for m, v in banks.items()}}
    table = comparison(keys, averaged, 202705)
    table.update(stability={}, bank_tests={})
    for m in ref.FOCAL:
        table["means"][m] = metrics(keys, banks[m])
        scores = banks[m][:, :, :, 4]
        h = (
            scores.mean(2).mean(1)
            if np.isfinite(scores).all()
            else np.nanmean(scores, axis=1).mean(1)
        )
        table["stability"][m] = {"means": h.tolist(), "sd": float(h.std(ddof=1))}
    h = {m: v[:, :, :, 4] for m, v in banks.items()}
    for base in ("Fixed", "LGA"):
        h[base] = np.broadcast_to(values[base][:, :, 4], h[STATIC].shape)
    for label, x, y in (
        ("S>Fixed", STATIC, "Fixed"),
        ("D>Fixed", DYNAMIC, "Fixed"),
        ("D>S", DYNAMIC, STATIC),
        ("S>LGA", STATIC, "LGA"),
    ):
        tests = ref.adjust(
            {
                str(i + 1): paired_inference(keys, h[x][i], h[y][i], 202706 + i)
                for i in range(10)
            }
        )
        table["bank_tests"][label] = {
            "positive": sum(t["delta"] > 0 for t in tests.values()),
            "significant_positive": sum(
                t["delta"] > 0 and t["p_holm"] < 0.05 for t in tests.values()
            ),
            "significant_negative": sum(
                t["delta"] < 0 and t["p_holm"] < 0.05 for t in tests.values()
            ),
            "tests": tests,
        }
    return table
