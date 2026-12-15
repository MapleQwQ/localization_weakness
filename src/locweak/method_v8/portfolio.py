"""Nested portfolios fitted exclusively to calibration H."""

import numpy as np

from ..empirical.analysis import _load_scans
from ..empirical.config import PHASE7_MODELS, RESULTS_DIR
from .data import SCAN_SPLIT_SHA, panel


def build(cal_h):
    h = np.asarray(cal_h, dtype=float)
    if h.ndim != 2 or not h.size or not np.isfinite(h).all():
        raise ValueError("Expected a complete finite calibration matrix")
    layers = list(range(h.shape[1]))
    means = h.mean(axis=0)
    ranked = sorted(layers, key=lambda l: (-means[l], l))
    greedy = ranked[:1]
    while len(greedy) < min(8, len(layers)):
        current = h[:, greedy].max(axis=1)
        greedy.append(
            min(
                set(layers) - set(greedy),
                key=lambda l: (-np.maximum(current, h[:, l]).mean(), -means[l], l),
            )
        )
    return dict(
        strong_fixed=ranked[0],
        cal_mean_h=means.tolist(),
        all_layers=layers,
        top_mean={str(k): ranked[:k] for k in (2, 4, 8)},
        greedy_complementary={str(k): greedy[:k] for k in (2, 4, 8)},
    )


def calibrated(tag, editor):
    values, _ = _load_scans(
        RESULTS_DIR / "scans",
        f"{tag}_{editor}_calibration",
        panel("calibration"),
        PHASE7_MODELS[tag].depth,
        SCAN_SPLIT_SHA,
    )
    return build(values["h_score"])
