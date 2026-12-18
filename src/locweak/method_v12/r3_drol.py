"""Method 09. All decisions are functions of local responses in physical order."""
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

import numpy as np

SHUFFLES = 1000
SHUFFLE_SEED = 42


@dataclass(frozen=True)
class LocalTrigger:
    """One row per placement, including invalid slots so adjacency is preserved.

    For stacked site responses Z and command C, phi = <Z,C>/||C||² and
    psi = ||Z||/||C||. Rank-one adapters reduce these to k·d and |k·d|.
    """
    phi_pos: np.ndarray
    psi_neg: np.ndarray | None
    sigma: np.ndarray
    bare_descent_pos: np.ndarray | None
    valid: np.ndarray


class EditorAdapter(Protocol):
    """Dense, low-rank, sparse and translated multi-site placements share this boundary."""
    def local_trigger(self, bank: str = "univ20", omit: int | None = None) -> LocalTrigger: ...


@dataclass(frozen=True)
class CachedAdapter:
    arrays: dict
    index: int

    def local_trigger(self, bank="univ20", omit=None):
        a, j = self.arrays, self.index
        if omit is None:
            sigma = a["sigma_" + bank][j]
        else:
            key = {"univ20": "sigma_loo20", "bg8": "sigma_loo8"}[bank]
            sigma = a[key][j, omit]
        descent = a["bare_descent_ok"][j] if "bare_descent_ok" in a else None
        valid = a["valid"][j] if "valid" in a else np.ones_like(sigma, bool)
        negative = a["psi_neg_sub"][j] if "psi_neg_sub" in a else None
        return LocalTrigger(a["phi_pos"][j], negative, sigma, descent, valid)


@dataclass(frozen=True)
class Result:
    layer: int | np.ndarray
    scores: np.ndarray
    valid: np.ndarray
    r_signed: np.ndarray
    r: np.ndarray
    r_rob: np.ndarray
    degenerate_fallback: int


def drol_score(phi_pos, sigma, *, psi_neg=None, descent_ok=None, mode="drol", perm=None):
    """perm lists physical layers in adjacency order, optionally one order per row."""
    phi, sigma = np.asarray(phi_pos, float), np.asarray(sigma, float)
    if sigma.ndim != 1 or not len(sigma) or phi.shape != (len(sigma), 3):
        raise ValueError("Expected [L,3] positives and [L] sigma")
    a = phi.min(-1)
    valid = np.isfinite(sigma) & (sigma > 0) & np.isfinite(a)
    if descent_ok is not None:
        valid &= np.asarray(descent_ok, bool)
    numerator = a - .5
    if psi_neg is not None:
        psi = np.asarray(psi_neg, float)
        if psi.ndim == 2:
            psi = psi.max(-1)
        if psi.shape != a.shape:
            raise ValueError("Expected negative maxima [L] or responses [L,Q]")
        valid &= np.isfinite(psi)
        numerator = np.minimum(numerator, .5 - psi)
    signed = np.divide(numerator, sigma, out=np.full_like(a, np.nan), where=valid)
    r = np.maximum(0., signed)
    physical = np.arange(len(a))
    order = physical if perm is None else np.asarray(perm)
    if (order.ndim not in (1, 2) or order.shape[-1] != len(a)
            or not np.issubdtype(order.dtype, np.integer) or not (np.sort(order) == physical).all()):
        raise ValueError("Expected permutations of all physical layers")

    # A missing side contributes +inf. Isolated layers cannot win on robustness,
    # but remain candidates for nominal scoring and signed fallback.
    ordered = np.where(valid, r, np.inf)[order]
    edge = np.full((*order.shape[:-1], 1), np.inf)
    padded = np.concatenate((edge, ordered, edge), axis=-1)
    adjacent = np.minimum(padded[..., :-2], padded[..., 2:])
    minima = np.minimum(ordered, adjacent)
    robust = np.empty_like(minima)
    np.put_along_axis(robust, order, np.where(np.isfinite(adjacent), minima, 0.), axis=-1)
    robust[..., ~valid] = np.nan
    if mode == "drol":
        scores = np.sqrt(r * robust)
    elif mode == "nominal":
        scores = np.broadcast_to(r, robust.shape)
    elif mode == "nbrmin":
        scores = robust
    else:
        raise ValueError(mode)
    eligible = np.where(valid, scores, -np.inf)
    fallback = np.argmax(np.where(valid, signed, -np.inf))  # zero if all invalid
    winner = np.where(eligible.max(-1) > 0, eligible.argmax(-1), fallback)
    return Result(int(winner) if winner.ndim == 0 else winner, scores, valid, signed, r,
                  robust, int(not valid.any()))


@lru_cache(maxsize=None)
def permutations(depth):
    rng = np.random.default_rng(SHUFFLE_SEED)
    orders = rng.permuted(np.broadcast_to(np.arange(depth), (SHUFFLES, depth)), axis=1)
    orders.setflags(write=False)
    return orders


def score(trigger, **kwargs):
    return drol_score(trigger.phi_pos, np.where(trigger.valid, trigger.sigma, np.nan), **kwargs)


def score_all(adapter: EditorAdapter, swapped: EditorAdapter | None = None):
    t = adapter.local_trigger()
    results = {"DROL": score(t)}
    if t.bare_descent_pos is not None:
        results["DROL-Descent"] = score(t, descent_ok=t.bare_descent_pos)
    results["DROL-Bg8"] = score(adapter.local_trigger("bg8"))
    if t.psi_neg is not None:
        results["DROL-Sub"] = score(t, psi_neg=t.psi_neg)
    results["DROL-Nominal"] = score(t, mode="nominal")
    results["DROL-NbrMin"] = score(t, mode="nbrmin")
    results["DROL-SelfCtx"] = score(adapter.local_trigger("self"))
    if swapped is not None:
        results["DROL-Swapped"] = score(swapped.local_trigger())
    results["DROL-ShufAdj"] = score(t, perm=permutations(len(t.sigma)))
    return results


def deletion_winners(adapter: EditorAdapter):
    return {name: [score(adapter.local_trigger(bank, j)).layer for j in range(count)]
            for name, bank, count in (("DROL", "univ20", 20), ("DROL-Bg8", "bg8", 8))}
