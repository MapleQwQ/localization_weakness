"""Paired subject inference. Cell outcomes are averaged before any resampling."""
from collections import defaultdict
from statistics import fmean

import numpy as np

DRAWS = 50_000
SEED = 42


def holm(pvalues):
    adjusted = {}
    bound = 0.
    for j, name in enumerate(sorted(pvalues, key=pvalues.get)):
        bound = max(bound, (len(pvalues) - j) * pvalues[name])
        adjusted[name] = min(bound, 1.)
    return adjusted


def interval(samples):
    return np.percentile(samples, [2.5, 97.5]).tolist()


def paired(effects, emp, draws=DRAWS, *, interaction=False):
    """Bootstrap fixed subject-level paired differences within EMP and HIST."""
    rng = np.random.default_rng(SEED)
    parts = [np.array([v for i, v in effects.items() if (i in emp) == flag], float)
             for flag in (True, False)]
    parts = [x for x in parts if x.size]
    n = len(effects)
    if not n:
        raise ValueError("Empty paired test")
    simulations = [rng.choice(x, size=(draws, len(x))).mean(1) for x in parts]
    if interaction:
        a, b = parts
        return dict(estimate=float(a.mean() - b.mean()), ci95=interval(simulations[0] - simulations[1]))
    samples = sum(sim * len(x) for sim, x in zip(simulations, parts, strict=True)) / n
    values = np.concatenate(parts)
    signs = rng.integers(0, 2, size=(draws, n), dtype=np.int8) * 2 - 1
    null = (signs * values).mean(1)
    observed = float(values.mean())
    return dict(n_subjects=n, estimate=observed, ci95=interval(samples),
                p_randomization=tail(null, observed))


def tail(null, observed):
    return (1 + int(np.count_nonzero(np.abs(null) >= abs(observed) - 1e-12))) / (len(null) + 1)


def derangements(n, draws, rng):
    """Uniform permutations conditional on having no fixed points."""
    if n < 2:
        raise ValueError("No distinct donor")
    indices = np.arange(n)
    result = np.empty((draws, n), dtype=int)
    pending = np.arange(draws)
    while pending.size:
        candidates = rng.permuted(np.broadcast_to(indices, (len(pending), n)), axis=1)
        valid = (candidates != indices).all(1)
        result[pending[valid]] = candidates[valid]
        pending = pending[~valid]
    return result


def relation_swap(ids, relations, picks, truth, *, draws=0):
    """picks[cell][id] and truth[cell][id, layer] share the recipient's support.

    Use the exact leave-self-out donor expectation for point effects and CIs.
    Each permutation uses the same donor across all cells of a subject.
    """
    groups = defaultdict(list)
    for i in ids:
        groups[relations[i]].append(i)
    rng = np.random.default_rng(SEED)
    null = np.zeros(draws)
    effects, changes, by_relation = {}, {}, {}
    per_cell = {cell: [] for cell in picks}
    for relation, block in groups.items():
        n = len(block)
        if n < 2:
            continue
        matrix, changed = np.zeros((n, n)), np.zeros((n, n))
        for cell, layers in picks.items():
            h = np.array([[truth[cell][i, layers[j]]["h_score"] for j in block] for i in block])
            diff = h.diagonal()[:, None] - h
            per_cell[cell].extend((diff.sum(1) / (n - 1)).tolist())
            matrix += diff / len(picks)
            v = np.array([layers[i] for i in block])
            changed += (v[:, None] != v) / len(picks)
        gains = matrix.sum(1) / (n - 1)
        effects.update(zip(block, gains.tolist(), strict=True))
        changes.update(zip(block, (changed.sum(1) / (n - 1)).tolist(), strict=True))
        by_relation[relation] = dict(n=n, estimate=float(gains.mean()))
        if draws:
            donors = derangements(n, draws, rng)
            # Permuted donor H minus its exact conditional expectation.
            null += (gains - matrix[np.arange(n), donors]).sum(1)
    n = len(effects)
    mean = fmean(effects.values()) if n else None
    result = dict(n_subjects=n, n_instances=n * len(picks), recipient_equal=mean,
                  relation_balanced=fmean(x["estimate"] for x in by_relation.values()) if n else None,
                  layer_change_rate=fmean(changes.values()) if n else None, by_relation=by_relation,
                  per_cell={"/".join(c): fmean(v) if v else None for c, v in per_cell.items()},
                  leave_one_relation_out={
                      r: fmean(v for i, v in effects.items() if relations[i] != r)
                      for r in by_relation if len(by_relation) > 1})
    if n and draws:
        result["p_permutation"] = tail(null / n, mean)
    return result, effects
