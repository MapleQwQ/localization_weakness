"""Preregistered CFFR and DBI. Last candidate axis is physical order."""
from dataclasses import dataclass

import numpy as np

from .adapters import swap_operator

POS = ("bare", "gp1", "gp2")
FAMILIES = ("bg", "sub", "attr")
SUBSETS = {"Full": FAMILIES, "BgSub": ("bg", "sub"), "BgOnly": ("bg",),
           "SubOnly": ("sub",), "AttrOnly": ("attr",)}
CFFR = (*SUBSETS, "BarePos", "SufPos", "BinaryF", "SubIntr", "NoCap", "WorstPos")
DBI = ("Full", "BgSub", "SubOnly", "BgOnly", "NoPres")


@dataclass(frozen=True)
class Result:
    scores: np.ndarray
    secondary: np.ndarray | None = None

    @property
    def rejected(self):
        return int(np.isnan(self.scores).sum())

    @property
    def layer(self):
        # +/- infinity are legitimate limits of the window score.
        valid = np.flatnonzero(~np.isnan(self.scores))
        if not len(valid):
            raise ValueError("No valid physical layer")
        secondary = (np.zeros_like(self.scores) if self.secondary is None
                     else np.where(np.isnan(self.secondary), -np.inf, self.secondary))
        order = np.lexsort((valid, -secondary[valid], -self.scores[valid]))
        return int(valid[order[0]])


def crossing(gap, slope):
    """A satisfied threshold needs no delivery. Unreachable thresholds take infinity."""
    with np.errstate(divide="ignore", invalid="ignore"):
        time = np.where(gap <= 0, 0., np.where(slope > 0, gap / slope, np.inf))
    return np.where(np.isfinite(slope) & np.isfinite(gap), time, np.nan)


class Policy:
    """One editor at one request, optionally omitting one preservation probe."""
    def __init__(self, arrays, index, drop=None):
        self.budget = np.asarray(arrays["tau_max"][index], float)
        self.norm = np.asarray(arrays["frobenius"][index], float)
        self.valid = (np.isfinite(self.norm) & (self.norm > 0)
                      & np.isfinite(self.budget) & (self.budget > 0))
        self.a = {q: np.asarray(arrays[q + ".a"][index], float) for q in (*POS, "q_suf")}
        m = {q: np.asarray(arrays[q + ".m"], float) for q in POS}
        with np.errstate(invalid="ignore"):
            delivered = m["bare"] + self.budget[:, None] * self.a["bare"]
            self.capacity = np.exp(-np.logaddexp(0., -delivered).mean(-1))
        self.gains = {q: a.mean(-1) for q, a in self.a.items()}
        self.t_plus = np.maximum.reduce([
            crossing(np.log(2 * len(m[q])) - m[q], self.a[q]).max(-1) for q in POS])
        self.energy, self.binary, self.t_minus = {}, {}, {}
        for f in FAMILIES:
            def field(key, shared=False):
                raw = np.asarray(arrays[f"{f}.{key}"], float)
                if drop is not None and drop[0] == f:
                    raw = np.delete(raw, drop[1], axis=0)
                return raw[:, None] if shared else raw[:, index]

            self.energy[f] = field("energy").mean(0)
            self.binary[f] = field("binary_fisher").mean(0)
            # Stable forms of m-logit(p/2) and logit((1+p)/2)-m.
            old_gap = np.logaddexp(np.log(2.), field("m_old", True))
            limit = crossing(old_gap, -field("a_old")).min(0)
            if f == "sub":
                a = field("a_new")
                self.a_new = a.mean(0)
                new_gap = np.logaddexp(np.log(2.), -field("m_new", True))
                limit = np.minimum(limit, crossing(new_gap, a).min(0))
                p = field("p_new", True)
                self.intrusion = (p * (1 - p) * np.maximum(0, a)**2).mean(0)
            self.t_minus[f] = limit

    def cffr(self, variant="Full"):
        risks = self.binary if variant == "BinaryF" else self.energy
        families = SUBSETS.get(variant, FAMILIES)
        energy = sum(risks[f] for f in families)
        if variant == "SubIntr":
            # Add one-sided binary Fisher inside the Sub family before averaging.
            energy = energy + self.intrusion
        energy = energy / len(families)
        queries = (*POS, "q_suf") if variant == "SufPos" else POS
        if variant == "BarePos":
            queries = ("bare",)
        reduce = np.min if variant == "WorstPos" else np.mean
        gain = reduce([self.gains[q] for q in queries], axis=0)
        numerator = np.maximum(0, gain)
        if variant != "NoCap":
            numerator *= self.capacity
        valid = self.valid & np.isfinite(energy) & (energy >= 0) & np.isfinite(numerator)
        nonzero = energy[valid & (energy > 0)]
        eps = 1e-8 * np.median(nonzero) if nonzero.size else 0.
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.where(numerator == 0, 0., numerator / np.sqrt(energy + eps))
        return Result(np.where(valid, score, np.nan))

    def dbi(self, variant="Full", secondary=None):
        limit = self.budget
        if variant != "NoPres":
            for f in SUBSETS[variant]:
                limit = np.minimum(limit, self.t_minus[f])
        with np.errstate(divide="ignore", invalid="ignore"):
            score = np.log(limit) - np.log(self.t_plus)
        if secondary is None:
            secondary = self.cffr().scores
        return Result(np.where(self.valid, score, np.nan), secondary)


def score_all(arrays, editor, editors, *, swapped_editor=None):
    policy = Policy(arrays, editors.index(editor))
    results = {"CFFR-" + v: policy.cffr(v) for v in CFFR}
    for v in DBI:
        results["DBI-" + v] = policy.dbi(v, results["CFFR-Full"].scores)
    other = swapped_editor or swap_operator(editor)
    if other in editors:
        swapped = Policy(arrays, editors.index(other))
        results["CFFR-Swapped"] = swapped.cffr()
        results["DBI-Swapped"] = swapped.dbi()
    return results
