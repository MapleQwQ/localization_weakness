"""Tiny active-set projection onto {w: m + A w >= 0}."""
from functools import lru_cache
from itertools import combinations

import numpy as np

FEAS_TOL = 1e-5


@lru_cache(None)
def _supports(n, width):
    # An optimum needs at most rank(A) independent active normals even
    # when many more are tight. Pad smaller systems with identity equations.
    ix = np.array([s + (n,) * (width - k) for k in range(1, width + 1)
                   for s in combinations(range(n), k)])
    pad = ix == n
    return np.where(pad, 0, ix), (~pad)[..., None], np.eye(width) * pad[..., None]


def _svd_candidates(normals, rhs):
    """Avoid normal equations for singular or ill-conditioned active sets."""
    u, s, vt = np.linalg.svd(normals, full_matrices=False)
    inv = np.divide(1., s, out=np.zeros_like(s), where=s > s[:, :1] * np.finfo(float).eps)
    coords = (u.swapaxes(1, 2) @ rhs) * inv[..., None]
    w = vt.swapaxes(1, 2) @ coords
    lam = u @ (coords * inv[..., None])
    error = normals.swapaxes(1, 2) @ lam - w
    stable = (np.abs(error) <= 1e-7 * (1 + np.abs(w))).all((1, 2))
    return w, lam, stable


def solve_qp(A, m):
    """Return (minimum squared norm, w), or (inf, None) if infeasible.

    Enumerate supports I in one batch. KKT requires w = A_I.T @ lambda,
    nonnegative multipliers, tight active rows and primal feasibility.
    """
    A, m = np.asarray(A, float), np.asarray(m, float)
    if (A.ndim != 2 or m.shape != (len(A),) or len(A) > 8
            or not np.isfinite(A).all() or not np.isfinite(m).all()):
        raise ValueError("Expected at most eight finite constraints")
    n, d = A.shape
    if (m >= 0).all():
        return 0., np.zeros(d)
    if not d or np.any((A == 0).all(1) & (m < 0)):
        return np.inf, None
    ix, mask, padding = _supports(n, min(n, d))
    normals = A[ix] * mask
    rhs = -m[ix, None] * mask
    transposed = normals.swapaxes(1, 2)
    try:
        lam = np.linalg.solve(normals @ transposed + padding, rhs)
        w = transposed @ lam
        tight = np.abs(normals @ w - rhs) <= 1e-9
        stable = tight.all((1, 2))
        if not stable.all():
            raise np.linalg.LinAlgError
    except np.linalg.LinAlgError:
        w, lam, stable = _svd_candidates(normals, rhs)
        stable &= (np.abs(normals @ w - rhs) <= 1e-9).all((1, 2))
    w = w[..., 0]
    slack = w @ A.T + m
    ok = stable & (lam >= -1e-10).all((1, 2)) & (slack >= -min(1e-9, FEAS_TOL)).all(1)
    if not ok.any():
        return np.inf, None
    costs = np.where(ok, np.einsum("ij,ij->i", w, w), np.inf)
    best = costs.argmin()
    return float(costs[best]), w[best]
