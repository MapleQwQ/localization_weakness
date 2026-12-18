"""Prespecified rules. Score keys are layer indices, never scan outcomes."""
from itertools import combinations
from math import exp
from statistics import fmean

from .probes import NEG


def sigmoid(m):
    z = exp(-abs(m))
    return 1 / (1 + z) if m >= 0 else z / (1 + z)


def _hm(*xs):
    return len(xs) / sum(1 / max(x, 1e-4) for x in xs)


def summarize(kinds, after, base):
    """First row is efficacy. Empty contrast sets impose no constraint, flagged by n_loc."""
    positive, loc, drop = [], [], []
    for kind, a, b in zip(kinds[1:], after[1:], base[1:], strict=True):
        margin = a["min_margin"]
        if kind == NEG:
            loc.append(margin)
            drop.append(max(0, b["min_margin"] - margin))
        else:
            positive.append((kind, sigmoid(margin)))
    eff = after[0]["min_margin"]
    e = sigmoid(eff)
    g = fmean(p for _, p in positive)
    utility = [0.8 * (p + q) - 0.6 * p * q
               for (u, p), (v, q) in combinations(positive, 2) if u != v]
    ug = fmean(utility) if utility else g
    preservation = fmean(map(sigmoid, loc)) if loc else 1.0
    return dict(E_soft=e, E_hard=int(eff > 0), G=g, U_G=ug, L_soft=preservation,
                L_hard=fmean(x > 0 for x in loc) if loc else 1.0, n_loc=len(loc),
                D_loc=fmean(drop) if drop else 0.0, H=_hm(e, g, preservation),
                H_exp=_hm(e, ug, preservation))


def _best(scores, key, a0=None, rank=()):
    order = {l: j for j, l in enumerate(rank)}
    return min(scores, key=lambda l: (-scores[l][key], l != a0, order.get(l, len(order)), l))


def R1_Constrained_UG(scores, a0, *, hard=False, rank=()):
    b = scores[a0]
    metrics = ("E_hard", "L_hard") if hard else ("E_soft", "L_soft")
    feasible = {l: s for l, s in scores.items() if all(s[k] >= b[k] for k in metrics)}
    return _best(feasible, "U_G", a0, rank)


def R2_Counterfactual_H(scores):
    return _best(scores, "H")


def R2b_Expected_H(scores):
    return _best(scores, "H_exp")


def R3_Gen_Only(scores):
    return _best(scores, "U_G")


def R4_Margin_Drop_Constrained(scores, a0, *, rank=()):
    b = scores[a0]
    feasible = {l: s for l, s in scores.items()
                if s["E_soft"] >= b["E_soft"] and s["D_loc"] <= b["D_loc"]}
    return _best(feasible, "U_G", a0, rank)


def select(scores, rank):
    """For restricted sets use the best calibration-ranked member as reference."""
    a0 = next(l for l in rank if l in scores)
    return dict(R1=R1_Constrained_UG(scores, a0, rank=rank),
                R1_hard=R1_Constrained_UG(scores, a0, rank=rank, hard=True),
                R2=R2_Counterfactual_H(scores), R2b=R2b_Expected_H(scores),
                R3=R3_Gen_Only(scores), R4=R4_Margin_Drop_Constrained(scores, a0, rank=rank))
