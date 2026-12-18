"""Robust Transferable Edit Progress. All arrays retain physical layer order."""
from dataclasses import dataclass
from itertools import combinations
from typing import Protocol

import numpy as np

from .adapters import swap_operator
from .r3_drol import drol_score

VIEWS = ("bare", "gp1", "ref1", "ref2", "gp2")
MAIN, PREFIX, REF = (0, 1, 2, 3), (0, 1, 4), (0, 2, 3)
STEPS = (1, 3)


class LocalAction(Protocol):
    """One placement, with arbitrary dense, sparse or stacked exit features.

    Z_pos and g_pos_all contain aligned [tokens, features] arrays per view.
    Nuisance observations use the subject-last exit only. Coupled blocks
    supply local replay differences at their common exit.
    """
    C: np.ndarray
    Z_pos: tuple[np.ndarray, ...]
    g_pos_all: tuple[np.ndarray, ...]
    g_pos_subj: np.ndarray
    subject_positions: tuple[int, ...]

    def nuisance_proj(self, direction: np.ndarray) -> np.ndarray:
        """Support of the shared ellipsoid along one or more directions."""
        ...


def moments(bg, sub):
    """Signed projections [...,entity,context] and [...,substitution]."""
    bg, sub = np.asarray(bg, float), np.asarray(sub, float)
    means = bg.mean(-1)
    return (np.square(bg - means[..., None]).mean((-2, -1)),
            np.square(means).mean(-1), np.square(sub).mean(-1))


@dataclass(frozen=True)
class ExitAction:
    C: np.ndarray
    Z_pos: tuple[np.ndarray, ...]
    g_pos_all: tuple[np.ndarray, ...]
    g_pos_subj: np.ndarray
    subject_positions: tuple[int, ...]
    Z_bg: np.ndarray  # [entity, context, features]
    Z_sub: np.ndarray  # [substitution, features]

    def nuisance_proj(self, direction):
        v = np.asarray(direction, float)
        bg = np.einsum("ecd,...d->...ec", self.Z_bg, v)
        sub = np.einsum("sd,...d->...s", self.Z_sub, v)
        return np.sqrt(sum(moments(bg, sub)))


def action_inputs(action: LocalAction):
    c = np.asarray(action.C, float)
    norm2 = c @ c
    c = c / norm2 if norm2 > 0 else np.full_like(c, np.nan)
    phi = [z[t] @ c for z, t in zip(action.Z_pos, action.subject_positions, strict=True)]
    b = [np.vdot(g, z) for g, z in zip(action.g_pos_all, action.Z_pos, strict=True)]
    return np.min(phi) - .5, action.nuisance_proj(c), np.asarray(b), action.nuisance_proj(action.g_pos_subj)


def solve(m, s_c, b, s):
    """Exact envelope maximum, scalar or batched, with views on the last axis.

    Until the first zero, the lower envelope consists of concave arcs.
    Each arc maximizes at a stationary point or an endpoint (including
    switches). The origin contributes zero. With no command constraint
    pass m=1, s_c=0. Individual peak heights give only an upper bound.
    Unbounded positive zero-noise placements are invalid, never infinite.
    """
    m, s_c, b, s = (np.asarray(x, float) for x in (m, s_c, b, s))
    if not b.ndim or not b.shape[-1] or b.shape != s.shape:
        raise ValueError("Expected aligned nonempty downstream views")
    m, s_c = np.broadcast_to(m, b.shape[:-1]), np.broadcast_to(s_c, b.shape[:-1])
    invalid = (~np.isfinite(m) | ~np.isfinite(s_c) | (s_c < 0)
               | (~np.isfinite(b) | ~np.isfinite(s) | (s < 0)).any(-1))
    zero = (m <= 0) | (b.min(-1) <= 0)
    # Nonpositive objectives are already settled. Otherwise a zero-noise
    # domain is unbounded, so exclude that placement from the ranking.
    invalid |= ~zero & (s_c == 0) & (s == 0).all(-1)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        roots = np.where(s > 0, b / s, np.inf)
        cap = np.minimum(np.where(s_c > 0, m / s_c, np.inf), roots.min(-1))
        cap = np.where(invalid | zero, 0., cap)
        stationary = np.clip(roots / 2, 0., cap[..., None])
        candidates = [cap, *np.moveaxis(stationary, -1, 0)]
        for i, j in combinations(range(b.shape[-1]), 2):
            diff = s[..., i] - s[..., j]
            x = (b[..., i] - b[..., j]) / diff
            candidates.append(np.where((np.abs(diff) > 1e-15) & (x >= 0) & (x <= cap), x, 0.))
        rho = np.stack(candidates, -1)
        residual = (b[..., None, :] - rho[..., None] * s[..., None, :]).min(-1)
        best = np.maximum(0., (rho * residual).max(-1))
    result = np.where(invalid | ~np.isfinite(best), np.nan, best)
    return result.item() if result.ndim == 0 else result


def adjacency(r):
    """Invalid sites break adjacency. A valid isolated site has zero support."""
    r = np.asarray(r, float)
    padded = np.pad(np.where(np.isfinite(r), r, np.inf), 1, constant_values=np.inf)
    other = np.minimum(padded[:-2], padded[2:])
    return np.sqrt(r) * np.sqrt(np.where(np.isfinite(other), np.minimum(r, other), 0.))


@dataclass(frozen=True)
class Result:
    scores: np.ndarray
    nominal: np.ndarray
    degenerate_zero_nuisance: np.ndarray
    layer: int | None

    @property
    def valid(self):
        return np.isfinite(self.scores)


def score(phi, b, subj, sigma, views=MAIN, *, erosion=True, margin=True, nominal=False):
    m = phi[:, views].min(-1) - .5
    s = sigma[:, None] * np.abs(subj[:, views]) if erosion else np.zeros_like(b[:, views])
    if not margin:
        m, sigma = np.ones_like(m), np.zeros_like(sigma)
    r = solve(m, sigma, b[:, views], s)
    scores = r if nominal else adjacency(r)
    # All-zero ties use the first valid physical layer. No external default.
    winner = int(np.nanargmax(scores)) if np.isfinite(scores).any() else None
    return Result(scores, r, (sigma == 0) & (s == 0).all(-1), winner)


def scales(a, e):
    w, bg, sub = moments(a["psi_bg"][e], a["psi_sub"][e])
    # The frozen Round 3 contraction centers keys BEFORE projecting and
    # rounds each entity's shrunk moment in fp32. Preserve those exact bits.
    shrunk = (a["sigma_bg8"][e] if "sigma_bg8" in a else
              np.sqrt(.9 * w + .1 * a["iso_trace_bg"][e]))
    return dict(total=np.sqrt(w + bg + sub), W=shrunk, Bbg=np.sqrt(bg),
                WBbg=np.sqrt(w + bg), Sub=np.sqrt(sub))


def score_all(arrays, editor, editors=("rome", "alphaedit")):
    """The two K slices of phi coincide for a rank-one action with a shared dual."""
    e = editors.index(editor)
    other = editors.index(swap_operator(editor))
    sigmas = scales(arrays, e)
    swapped = scales(arrays, other)["total"]
    results = {}

    def inputs(index, k):
        return tuple(np.asarray(arrays[key][index, STEPS.index(k)], float)
                     for key in ("phi_pos", "b_pos", "b_pos_subj"))

    for k in (3, 1):
        x = inputs(e, k)
        sigma = sigmas["total"]
        results[f"RTEP-k{k}"] = score(*x, sigma)
        for key in ("W", "Bbg", "WBbg", "Sub"):
            results[f"RTEP-{key}-k{k}"] = score(*x, sigmas[key])
        for key, kwargs in (("NoErosion", dict(erosion=False)), ("NoMargin", dict(margin=False)),
                            ("Nominal", dict(nominal=True)), ("Prefix", dict(views=PREFIX)),
                            ("RefOnly", dict(views=REF))):
            results[f"RTEP-{key}-k{k}"] = score(*x, sigma, **kwargs)
        results[f"Arb-Bg8-k{k}"] = score(*x, sigmas["W"], PREFIX, erosion=False)
        results[f"RTEP-Swapped-k{k}"] = score(*inputs(other, k), swapped)
    d = drol_score(inputs(e, 1)[0][:, PREFIX], sigmas["W"])
    results["DROL-Bg8"] = Result(d.scores, d.r, sigmas["W"] == 0, d.layer if d.valid.any() else None)
    return results
