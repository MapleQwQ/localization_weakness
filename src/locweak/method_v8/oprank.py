"""Frozen all-depth transfer and spillover ranks and deployment choices."""

import numpy as np
from scipy.stats import rankdata


def midrank(values):
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected a finite, nonempty layer vector")
    return (rankdata(x) - 0.5) / len(x)


def projections(probes, group, field, depth):
    return np.array(
        [
            [p["M4"][str(i)][field] for i in range(depth)]
            for p in probes
            if p["group"] == group
        ],
        dtype=float,
    ).reshape(-1, depth)


def scores(prefixes, siblings, variant="OpRank"):
    if len(prefixes) != 2:
        raise ValueError("Expected two frozen prefixes")
    transfer = midrank(np.mean(prefixes, axis=0))
    spill = (
        midrank(-np.abs(siblings).mean(axis=0))
        if len(siblings)
        else np.full_like(transfer, 0.5)
    )
    if variant == "Transfer-Only":
        return transfer
    if variant == "Spillover-Only":
        return spill
    if variant != "OpRank":
        raise ValueError("Unknown score")
    # Sum integer half-rank units to preserve mathematical ties at any depth.
    units = 2 * len(transfer)
    return (np.rint(transfer * units) + np.rint(spill * units)) / (2 * units)


def pick(values, order=None):
    layers = list(range(len(values))) if order is None else order
    return int(max(layers, key=lambda layer: values[layer]))
