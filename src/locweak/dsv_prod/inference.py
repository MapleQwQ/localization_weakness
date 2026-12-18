"""Paired subject inference. Average repeated measurements before resampling."""

import numpy as np


def resamples(n, draws):
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=draws)
    signs = np.random.default_rng(43).choice([-1, 1], size=counts.shape)
    return counts, signs


def ci(x, counts):
    boot = np.einsum("bn,n->b", counts, x) / len(x)
    return np.percentile(boot, [2.5, 97.5]).tolist()


def paired(delta, counts, signs):
    observed = float(delta.mean())
    null = np.einsum("bn,n->b", signs, delta) / len(delta)
    return {
        "delta_H": observed,
        "ci95": ci(delta, counts),
        "p_sign_flip": (1 + int((np.abs(null) >= abs(observed) - 1e-12).sum())) / (len(null) + 1),
        "wtl": [int(f(delta, 0).sum()) for f in (np.greater, np.equal, np.less)],
    }


def swap(matrix, groups, draws, seed):
    """matrix[cell, i, j] = H_i(pi_j). Permute subjects jointly across cells.

    Compute leave-self-out effects exactly. Ordinary random permutations include
    fixed points. The one-sided test counts assignments at least as good as pi.
    """
    null = np.zeros((matrix.shape[0], draws))
    effects = []
    rng = np.random.default_rng(seed)
    for group in groups:
        n = len(group)
        if n < 2:
            continue
        block = matrix[:, group][:, :, group]
        gap = np.diagonal(block, axis1=1, axis2=2)[:, :, None] - block
        effects.append(gap.sum(-1) / (n - 1))
        # Share assignments across cells without materializing draws x cells x n.
        permutations = rng.permuted(np.broadcast_to(np.arange(n), (draws, n)), axis=1)
        for j, g in enumerate(gap):
            null[j] += g[np.arange(n), permutations].sum(1)
    if not effects:
        return [
            {"n": 0, "delta_H": None, "p_permutation": None, "ci95": None} for _ in range(len(matrix) + 1)
        ]
    effects = np.concatenate(effects, axis=1)
    n = effects.shape[1]
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1 / n), size=draws)
    result = []
    for x, d in zip([*effects, effects.mean(0)], [*null, null.mean(0)], strict=True):
        boot = np.einsum("bn,n->b", counts, x) / n
        result.append(
            {
                "n": n,
                "delta_H": float(x.mean()),
                "ci95": np.percentile(boot, [2.5, 97.5]).tolist(),
                "p_permutation": (1 + int((d <= 1e-12).sum())) / (1 + draws),
            }
        )
    return result
