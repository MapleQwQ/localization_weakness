"""Physical-order DSV selection. No learned coefficients or fallback layers."""

import re
from dataclasses import dataclass

import numpy as np

EPS = 1e-12
ABLATIONS = ("NoDel", "NoG", "NoS", "Nom")


@dataclass(frozen=True)
class SelectionResult:
    anchor: int | None
    status: str
    scores: np.ndarray
    S: np.ndarray
    R: np.ndarray


def subject_span(prompt, subject):
    """Use the rightmost exact match, then a case-insensitive flexible-space match."""
    if not subject or not subject.strip():
        return None
    start = prompt.rfind(subject)
    if start >= 0:
        return start, start + len(subject)
    matches = list(re.finditer(r"\s+".join(map(re.escape, subject.split())), prompt, re.IGNORECASE))
    return matches[-1].span() if matches else None


def locate_subject_last(tokenizer, prompt, subject):
    span = subject_span(prompt, subject)
    if span is None:
        return None
    offsets = tokenizer(prompt, return_offsets_mapping=True)["offset_mapping"]
    return max(
        (i for i, (lo, hi) in enumerate(offsets) if hi > span[0] and lo < span[1] and hi > lo), default=None
    )


def score_dsv(A, phi_pos, sigma_ctx, G_cap, *, ablation=None):
    """Select in physical order using raw WikiBank48 and three fixed contexts.

    A[P] is delivery, phi_pos[P,3] the signed projections, sigma_ctx[P]
    the within-entity RMS and G_cap[P] the mean sigmoid of linearized
    margins at capped-20 (or the specified editor horizon). All inputs must
    be finite at a site and sigma_ctx > 1e-12. Invalid sites remain NaN.
    S = min_q(sign(phi_pos[p,0]) * phi_pos[p,q]) / sigma_ctx[p].
    R = A*S*G_cap. For nonnegative R, take sqrt(R[p])*sqrt(min(R[j]))
    over eligible j in {p-1,p,p+1} in bounds. No adjacent support gives
    zero. Ties go to the lowest physical index. Nom retains signed R
    without smoothing. All ablations preserve the original input mask.
    """
    if ablation is not None and ablation not in ABLATIONS:
        raise ValueError(ablation)
    a, phi, sigma, g = (np.asarray(x, float) for x in (A, phi_pos, sigma_ctx, G_cap))
    if a.ndim != 1 or phi.shape != (len(a), 3) or sigma.shape != a.shape or g.shape != a.shape:
        raise ValueError("Expected [P], [P,3], [P], [P]")
    good = np.isfinite(a) & np.isfinite(phi).all(1) & np.isfinite(g) & np.isfinite(sigma) & (sigma > EPS)
    with np.errstate(invalid="ignore", over="ignore"):
        oriented = (np.sign(phi[:, :1]) * phi).min(-1)
        s = np.divide(oriented, sigma, out=np.full_like(a, np.nan), where=good)
        r = (1 if ablation == "NoDel" else a) * (1 if ablation == "NoS" else s)
        r = r * (1 if ablation == "NoG" else g)
        r = np.where(good & np.isfinite(r), r, np.nan)
        scores = r
        if ablation != "Nom":
            r = np.where(r >= 0, r, np.nan)
            pad = np.pad(np.where(np.isfinite(r), r, np.inf), 1, constant_values=np.inf)
            neighbor = np.minimum(pad[:-2], pad[2:])
            scores = np.sqrt(r) * np.sqrt(np.where(np.isfinite(neighbor), np.minimum(r, neighbor), 0.0))
    anchor = int(np.nanargmax(scores)) if np.isfinite(scores).any() else None
    return SelectionResult(anchor, "ok" if anchor is not None else "no_valid_placement", scores, s, r)


def nullable(x):
    x = np.asarray(x, float)
    return np.where(np.isfinite(x), x, None).tolist()


def profile(A, phi_pos, sigma_ctx, G_cap):
    args = A, phi_pos, sigma_ctx, G_cap
    result = score_dsv(*args)
    return {
        "anchor": result.anchor,
        "status": result.status,
        "scores": nullable(result.scores),
        "A": nullable(A),
        "phi_pos": nullable(phi_pos),
        "sigma_ctx": nullable(sigma_ctx),
        "G_cap": nullable(G_cap),
        "S": nullable(result.S),
        "ablations": {k: score_dsv(*args, ablation=k).anchor for k in ABLATIONS},
    }
