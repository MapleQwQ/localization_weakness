"""Stateless all-layer scores. Array index is always physical layer number."""
from dataclasses import dataclass

import numpy as np

EPS = 1e-12
POS = ("bare", "gp1", "gp2")
PRES = ("pres1", "pres2")
ECPT = {
    "ECPT": POS + PRES,
    "ECPT-HeldOut": POS[1:] + PRES,
    "ECPT-BareOnly": ("bare",),
    "ECPT-NoPres": POS,
    "ECPT-Unscaled": POS + PRES,
    "ECPT-RelPara": ("bare", "gp1", "para") + PRES,
    "ECPT-Swapped": POS + PRES,
    "ECPT-UnitNorm": POS + PRES,
}
CRT = ("CRT-R4", "CRT-R8", "CRT-Swapped", "CRT-NoPres", "CRT-Unscaled")


@dataclass(frozen=True)
class Result:
    scores: np.ndarray
    scale: np.ndarray

    @property
    def rejected(self):
        return int((~np.isfinite(self.scores)).sum())

    @property
    def layer(self):
        valid = np.flatnonzero(np.isfinite(self.scores))
        if not len(valid):
            raise ValueError(f"Rejected all {self.rejected} layers")
        return int(valid[np.argmax(self.scores[valid])])


def _fit(numerator, denominator, budget):
    value = numerator / (denominator + EPS)
    valid = (np.isfinite(value) & np.isfinite(denominator) & np.isfinite(budget)
             & (budget >= 0) & (denominator >= 0))
    return np.where(valid, np.clip(value, 0, budget), np.nan)


def fit_tau(m, a, tau_max):
    """m[T], a[L,T]. Fit on bare only, even for HeldOut."""
    m, a = np.asarray(m, float), np.asarray(a, float)
    gaps = np.maximum(0, np.log(2 * len(m)) - m)
    return _fit((a * gaps).sum(-1), (a * a).sum(-1), tau_max)


def _result(scores, scale):
    return Result(np.where(np.isfinite(scores) & np.isfinite(scale), scores, np.nan), scale)


def ecpt(m, a, tau_max, variant="ECPT", *, frobenius=None):
    """Mean log likelihood with equal query weights and per-query token means."""
    queries = ECPT[variant]

    def response(q):
        x = np.asarray(a[q], float)
        if variant == "ECPT-UnitNorm":
            norm = np.asarray(frobenius, float)[:, None]
            # A zero operator stays zero. Keep the same scalar step budget.
            x = x / np.where(norm == 0, 1, np.where(np.isfinite(norm) & (norm > 0), norm, np.nan))
        return x

    with np.errstate(invalid="ignore", over="ignore"):
        tau = (np.ones_like(tau_max, dtype=float) if variant == "ECPT-Unscaled"
               else fit_tau(m["bare"], response("bare"), tau_max))
        values = []
        for q in queries:
            predicted = m[q] + tau[:, None] * response(q)
            ll = -np.logaddexp(0, -predicted)
            values.append(np.where(np.isfinite(predicted), ll, np.nan).mean(-1))
        return _result(np.mean(values, axis=0), tau)


def crt(dot, t2, proj, beta_max, variant="CRT-R8"):
    if variant not in CRT:
        raise ValueError(variant)
    count = 4 if variant == "CRT-R4" else 8
    queries = POS[1:] if variant == "CRT-NoPres" else POS[1:] + PRES

    def norm2(q):
        x = np.asarray(proj[q], float)
        if x.shape[-1] < count:
            raise ValueError("Missing Rademacher projections")
        return (x[:, :count] ** 2).mean(-1)

    with np.errstate(invalid="ignore", over="ignore"):
        beta = (np.ones_like(beta_max, dtype=float) if variant == "CRT-Unscaled"
                else _fit(dot["bare"], norm2("bare"), beta_max))
        residual = sum(beta**2 * norm2(q) - 2 * beta * dot[q] + t2[q] for q in queries)
        return _result(1 - residual / (sum(t2[q] for q in queries) + EPS), beta)


def score_all(arrays, editor, editors, *, swapped_editor=None):
    """Swap the entire operator, including its budget, before fitting."""
    from .adapters import swap_operator

    queries = POS + PRES
    positive_and_pres = queries + (("para",) if "para.m" in arrays else ())
    other = swapped_editor or swap_operator(editor)
    results = {}
    for name in (*ECPT, *CRT):
        if name == "ECPT-RelPara" and "para.m" not in arrays:
            continue
        if name.endswith("-Swapped") and other not in editors:
            continue
        idx = editors.index(other if name.endswith("-Swapped") else editor)

        def field(key, prompts=queries, shared=False):
            return {q: arrays[f"{q}.{key}"] if shared else arrays[f"{q}.{key}"][idx]
                    for q in prompts}

        if name in ECPT:
            results[name] = ecpt(field("m", positive_and_pres, True), field("a", positive_and_pres),
                                  arrays["tau_max"][idx], name, frobenius=arrays["frobenius"][idx])
        else:
            results[name] = crt(field("dot"), field("t2", shared=True), field("proj"),
                                 arrays["beta_max"][idx], name)
    return results
