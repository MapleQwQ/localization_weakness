"""Editor-independent expected success-weighted perturbation energy in physical order."""

from dataclasses import dataclass

import numpy as np
from scipy.special import expit

from .core import EPS, subject_span

ENTITIES = ("Mount Fuji", "Ada Lovelace", "UNESCO", "Carbon dioxide")
SUB = "ESPE-V (Sub4)"
DET = "ESPE-V (DetSub4)"
INSIDE = "Inside-Logistic (Sub4)"
ARMS = (SUB, DET, "ESPE", INSIDE)


def det_sub4(req):
    span = subject_span(req.prompt, req.subject)
    if span is None:
        raise ValueError("Missing substitution span")
    lo, hi = span
    return tuple(req.prompt[:lo] + s + req.prompt[hi:] for s in ENTITIES)


@dataclass(frozen=True)
class Energy:
    anchor: int | None
    status: str
    scores: np.ndarray
    U: np.ndarray


def score_espe(A, phi_pos, sigma_ctx, m_pos, d_sub, *, ablation=None, depth_d2=None):
    """Compute the joint expectation, retaining sign reversals in squared responses.

    depth_d2 is the leave-one-subject-out second moment for the depth control.
    No ablation changes the eligibility of the observed inputs.
    """
    if ablation not in (None, "ESPE", "Inside-Logistic", "Nom", "NoSmooth"):
        raise ValueError(ablation)
    a, phi, sigma, m, d = (np.asarray(v, float) for v in (A, phi_pos, sigma_ctx, m_pos, d_sub))
    if (
        a.ndim != 1
        or sigma.shape != a.shape
        or phi.shape != (a.size, 3)
        or m.shape != phi.shape
        or d.shape != (a.size, 4)
    ):
        raise ValueError("Expected [P], [P,3], [P], [P,3], [P,4]")
    valid = np.isfinite(a) & (a > 0) & np.isfinite(sigma) & (sigma > EPS)
    for x in (phi, m, d):
        valid &= np.isfinite(x).all(1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        c = np.abs(phi[:, 0]) / a
        valid &= np.isfinite(c) & (c > EPS)
        x = phi / c[:, None]
        s = sigma / c
        d2 = np.square(d).mean(1)
        if depth_d2 is not None:
            d2 = np.asarray(depth_d2, float)
            if d2.shape != a.shape or (d2 < 0).any() or not np.isfinite(d2).all():
                raise ValueError("Invalid depth control")
        t = np.sqrt(1 + (3 / np.pi**2) * d2)
        inside = ablation == "Inside-Logistic"
        prob = expit(m / t[:, None] if inside else m)
        utility = (prob * np.square(x)).mean(1) / (s if inside or ablation == "ESPE" else s * t)
        valid &= np.isfinite(utility)
        u = np.where(valid, utility, np.nan)
    scores = u
    if ablation not in ("Nom", "NoSmooth"):
        pad = np.pad(np.where(valid, u, np.inf), 1, constant_values=np.inf)
        neighbor = np.minimum(pad[:-2], pad[2:])
        scores = np.sqrt(u) * np.sqrt(np.where(np.isfinite(neighbor), np.minimum(u, neighbor), 0.0))
    anchor = int(np.nanargmax(scores)) if valid.any() else None
    return Energy(anchor, "ok" if anchor is not None else "no_valid_placement", scores, u)


def selections(A, phi_pos, sigma_ctx, m_pos, d_sub):
    args = A, phi_pos, sigma_ctx, m_pos
    return {
        SUB: score_espe(*args, d_sub["Sub4"]),
        DET: score_espe(*args, d_sub["DetSub4"]),
        "ESPE": score_espe(*args, d_sub["Sub4"], ablation="ESPE"),
        INSIDE: score_espe(*args, d_sub["Sub4"], ablation="Inside-Logistic"),
    }
