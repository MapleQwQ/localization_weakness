"""Subject-aligned arrays. Missing subjects retain their original resampling column."""

from dataclasses import dataclass

import numpy as np

from ..dsv_prod.inference import resamples
from ..dsv_prod.verify_dev100 import CELLS, GROUPS

OUTCOMES = ("H", "Eff", "Gen", "Loc", "KR")
DSV, SG, ESPE, OP, ROS, GEN, LDS, CT, WILKE, OUT, ALL = LOCATORS = (
    "DSV",
    "S×G",
    "ESPE",
    "OpRank-AllL",
    "ROS-Unit-AllL",
    "ROS-Unit-Gen3-NoNeg",
    "LDS-SFT",
    "CT",
    "WilKE",
    "FiDAL out@1",
    "FiDAL all@1",
)
SF = "Strong-Fixed"
SUBSETS = {k: GROUPS[k] for k in (*CELLS, "macro", "non-LA", "non-Llama")}


@dataclass
class Panel:
    ids: tuple
    relations: np.ndarray
    scores: dict
    y: dict
    fixed: dict
    audit: dict


def blocks(relations):
    for key in np.unique(relations):
        yield np.flatnonzero(relations == key)


def divide(a, b):
    return np.divide(
        a,
        b,
        out=np.full(np.broadcast_shapes(np.shape(a), np.shape(b)), np.nan),
        where=b != 0,
    )


def loso(x, relations=None, minimum=2):
    """Request centering followed by leave-self-out layer centering, including masked sites."""
    valid = np.isfinite(x)
    centered = x - divide(
        np.nansum(x, axis=1, keepdims=True), valid.sum(1, keepdims=True)
    )
    out = np.full_like(centered, np.nan)
    for g in [np.arange(len(x))] if relations is None else blocks(relations):
        if len(g) >= minimum:
            z = centered[g]
            residual = z - divide(np.nansum(z, axis=0) - z, valid[g].sum(0) - 1)
            # Avoid creating arbitrary ranks from roundoff on identical static profiles.
            out[g] = np.where(np.ptp(z, axis=0) == 0, 0.0, residual)
    return out


def pick(s):
    return np.nanargmax(s, axis=-1)


def selected(y, p):
    return y[np.arange(len(y)), p]


class Inference:
    """Bootstrap ratios with fixed cross-fitted quantities. Flip one sign per subject."""

    def __init__(self, n=100, draws=10000):
        self.counts, self.signs = (a.astype(float) for a in resamples(n, draws))

    def ratios(self, num, den=None):
        # [cell, subject, endpoint]. Recompute the ratio in each cell on every draw.
        num = np.asarray(num, float)
        if den is None:
            den = np.isfinite(num)
        den = np.broadcast_to(den, num.shape)
        valid = np.isfinite(num) & np.isfinite(den)
        a, b = (np.where(valid, x, 0.0) for x in (num, den))
        total = b.sum(1, keepdims=True)
        if (total <= 0).any():
            raise ValueError("Empty estimator support")
        contributions = (a / total).mean(0)
        obs = contributions.sum(0)
        flips = self.signs @ contributions
        p = (1 + (np.abs(flips) >= np.abs(obs) - 1e-12).sum(0)) / (1 + len(flips))
        if np.all(b == 1):
            boot = self.counts @ contributions
        else:
            boot = sum(
                divide(self.counts @ x, self.counts @ w)
                for x, w in zip(a, b, strict=True)
            ) / len(a)
        bounds = np.nanpercentile(boot, [2.5, 97.5], axis=0)
        return [
            {"estimate": v, "ci95": ci, "p_sign_flip": prob, "valid_draws": n}
            for v, ci, prob, n in zip(
                obs, bounds.T, p, np.isfinite(boot).sum(0), strict=True
            )
        ]

    def one(self, x):
        return self.ratios(np.atleast_2d(x)[..., None])[0]


def holm(raw):
    adjusted = {}
    running = 0.0
    for j, k in enumerate(sorted(raw, key=raw.get)):
        running = max(running, (len(raw) - j) * raw[k])
        adjusted[k] = min(1.0, running)
    return adjusted
