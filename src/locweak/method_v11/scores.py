"""Pure layer scores and frozen decision rules, independent of scan outcomes."""
import hashlib
import math

import numpy as np
import torch
from scipy.stats import rankdata

from .qp_solver import solve_qp

PRIMARY = ("SOA-Top4", "SMTE", "ROS", "ECJF-Full")
CONTROLS = {
    "SOA-Top4": ("SOA-Top2", "SOA-AllL", "SOA-Swapped", "SOA-Shuffled"),
    "SMTE": ("SMTE-Bare", "SMTE-Mean", "SMTE-NonSubject-Span", "SMTE-Swapped"),
    "ROS": ("ROS-Isotropic", "ROS-SpilloverOnly", "ROS-CardinalRatio", "ROS-OpRankStyle",
            "ROS-AllL", "ROS-OpRankStyle-AllL"),
    "ECJF-Full": ("ECJF-Bare", "ECJF-Pos", "ECJF-FullSpace"),
}
METHODS = (*PRIMARY, *(c for controls in CONTROLS.values() for c in controls))


def shuffled_dual(d, model, editor, case_id, layer):
    seed = hashlib.sha256(f"{model}|{editor}|{case_id}|{layer}".encode()).digest()
    rng = torch.Generator().manual_seed(int.from_bytes(seed[:8], "big"))
    return d[torch.randperm(d.numel(), generator=rng).to(d.device)]


def cosine(x, y):
    nx, ny = float(x.norm()), float(y.norm())
    if min(nx, ny) <= 1e-8:
        return None
    return float(x @ y) / (nx * ny)


def soa(keys, gradients, span, dual):
    c = keys @ dual
    s = span[-1]
    g = gradients[s]
    coupling = float(c[s])
    diag = dict(grad_norm=float(g.norm()), dual_norm=float(dual.norm()),
                bare_coupling=coupling, b_norm=None, cos_non_subject=None)
    if not coupling:
        return None, diag
    weights = c / coupling
    b = weights @ gradients
    weights[list(span)] = 0
    diag.update(b_norm=float(b.norm()), cos_non_subject=cosine(g, weights @ gradients))
    return cosine(g, b), diag


def fidelity(part, total):
    denom = float(part @ part + total @ total)
    return 2 * float(part @ total) / denom if denom else None


def non_subject_span(span, prompt_length):
    return [t for t in range(prompt_length) if t not in span][-len(span):]


def transport(keys, gradients, span, prompt_length, dual):
    c = keys @ dual
    b = c @ gradients
    subject = list(span)
    control = non_subject_span(span, prompt_length)
    return b, fidelity(c[subject] @ gradients[subject], b), fidelity(c[control] @ gradients[control], b)


def smte(rows):
    own, control, swapped = zip(*rows, strict=True)
    def worst(values):
        return None if None in values else min(values)
    return {"SMTE": worst(own), "SMTE-Bare": own[0],
            "SMTE-Mean": None if None in own else sum(own) / len(own),
            "SMTE-NonSubject-Span": worst(control), "SMTE-Swapped": worst(swapped)}


def covariance_factor(keys):
    """[subjects, contexts, d_ff] -> centered rows and trace(S_hat) / d_ff."""
    x = (keys - keys.mean(1, keepdim=True)).flatten(0, 1)
    return x, x.square().mean()


def variance(factor, dual):
    x, trace_mean = factor
    return .9 * (x @ dual).square().mean() + .1 * trace_mean * dual.dot(dual)


def ros(positive_keys, negative_keys, dual, factor):
    p = positive_keys @ dual
    if p[0] < 0:
        p = -p
    n = (negative_keys @ dual).abs()
    sigma = math.sqrt(float(variance(factor, dual)))
    diag = dict(positive=p.tolist(), negative_abs=n.tolist(), sigma=sigma)
    scores = dict.fromkeys(("ROS", "ROS-Isotropic", "ROS-SpilloverOnly", "ROS-CardinalRatio"))
    if len(n) and p[0] > 0:
        minimum, spill = float(p.min()), float(n.max())
        gap = minimum - spill
        scores.update({"ROS": gap / (2 * sigma) if sigma else None,
                       "ROS-Isotropic": gap / (2 * float(dual.norm())),
                       "ROS-SpilloverOnly": -spill,
                       "ROS-CardinalRatio": minimum / (float(n.mean()) + 1e-8)})
    return scores, diag


def rank_ros(layers, rank):
    for support, suffix in ((rank[:4], ""), (rank, "-AllL")):
        name = "ROS-OpRankStyle" + suffix
        valid = []
        for layer in support:
            row = layers[layer]
            row["scores"][name] = None
            if row["scores"]["ROS-Isotropic"] is not None:
                valid.append(layer)
        if valid:
            info = [layers[layer]["ros"] for layer in valid]
            ranks = (rankdata([np.mean(r["positive"]) for r in info])
                     + rankdata([-np.mean(r["negative_abs"]) for r in info]))
            for layer, score in zip(valid, ranks, strict=True):
                layers[layer]["scores"][name] = float(score)


def basis(rows):
    _, singular, vt = np.linalg.svd(np.asarray(rows, float), full_matrices=False)
    keep = (singular > 0) & (singular >= 1e-7 * singular[0])
    return vt[keep].T


def ecjf(subject_grads, deployed, margins, dual_norm, weight_norm):
    b = np.asarray(deployed, float)
    u, full = basis(subject_grads), basis(b)
    a = b @ u
    scale = (dual_norm / weight_norm) ** 2
    scores = {}
    for name, matrix in (("Bare", a[:1]), ("Pos", a[:3]), ("Full", a), ("FullSpace", b @ full)):
        norm2, _ = solve_qp(matrix, margins[:len(matrix)])
        # JSON null denotes +infinity, never a finite imputation.
        scores["ECJF-" + name] = scale * norm2 if math.isfinite(norm2) else None
    return scores, dict(rank=u.shape[1], full_rank=full.shape[1], projected=a.tolist())


def oriented(name, value):
    if value is None:
        return None
    return -value if name.startswith("ECJF-") else value


def select(layers, rank):
    """Stable max in CAL order, with an explicit Strong-Fixed fallback."""
    picks, fallback = {}, {}
    for name in METHODS:
        support = rank if name.endswith("-AllL") else rank[:2 if name == "SOA-Top2" else 4]
        field = {"SOA-Top2": "SOA-Top4", "SOA-AllL": "SOA-Top4", "ROS-AllL": "ROS"}.get(name, name)
        values = {layer: oriented(name, layers[layer]["scores"][field]) for layer in support}
        valid = [layer for layer, v in values.items() if v is not None and math.isfinite(v)]
        fallback[name] = not valid
        picks[name] = max(valid, key=values.get) if valid else rank[0]
    return picks, fallback
