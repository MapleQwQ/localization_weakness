"""Reciprocal Edit Transfer. Physical placements stay in order, including invalid ones."""
from dataclasses import dataclass
from typing import Callable, Mapping, Protocol, Sequence

import numpy as np
import torch

from .adapters import swap_operator


class PlacementDisplacement(Protocol):
    """At each site capture (W0 input, downstream output adjoint) over ALL tokens.

    RankOne implements this directly for affine sites. A block site may instead
    pack the entire replay input (including masks/position data) in the first
    slot. For a coupled window use one replay from its entrance to its exit.
    """
    @property
    def sites(self) -> tuple[str, ...]: ...

    @property
    def tau_max(self) -> float: ...

    def contract(self, capture: Mapping[str, tuple[object, torch.Tensor]]) -> torch.Tensor: ...


def contract(capture, groups: Sequence[Sequence[PlacementDisplacement]]) -> torch.Tensor:
    """One W0 adjoint can score heterogeneous placements and source updates."""
    return torch.stack([torch.stack([op.contract(capture) for op in row]) for row in groups])


@dataclass(frozen=True)
class BlockReplay:
    """delta_h(x) returns edited_block(x) - base_block(x) at a common input."""
    site: str
    delta_h: Callable
    tau_max: float

    @property
    def sites(self):
        return (self.site,)

    @torch.no_grad()
    def contract(self, capture):
        x, g_out = capture[self.site]
        change = self.delta_h(x)
        if change.shape != g_out.shape:
            raise ValueError("Block output and adjoint must align")
        return (change * g_out).sum()


@dataclass(frozen=True)
class Result:
    scores: np.ndarray
    zero_update_layers: int

    @property
    def valid(self):
        return np.isfinite(self.scores)

    @property
    def layer(self):
        return int(self.scores.argmax()) if self.valid.any() else None


def dose(arrays, editor_index, threshold=0.):
    """Native clamp-limited scalar per [source,placement]."""
    a, e = arrays, editor_index
    budget = a["tau_max"][e].astype(float)
    alpha = np.zeros_like(budget)
    for i in range(3):
        mask = a["mask"][i]
        gap = np.maximum(0., threshold - a["m0_pos"][i, mask].astype(float)).mean()
        progress = a["T_pos"][e, i, i][:, mask].mean(-1, dtype=float)
        np.divide(gap, progress, out=alpha[i], where=progress > 1e-8)
    return np.clip(alpha, 0., budget)


def score(arrays, editor_index, *, threshold=None, single=False, self_only=False,
          families=("bg", "sub"), with_q4=False):
    """T_pos[E,I,J,L,T], T_neg_family[E,I,B,L]. Only real target tokens enter means."""
    a, e = arrays, editor_index
    scale = np.ones_like(a["tau_max"][e], float) if threshold is None else dose(a, e, threshold)
    risks, zeros = [], []
    for i in range(1 if single or self_only else 3):
        norm = a["frobenius"][e, i]
        budget = a["tau_max"][e, i]
        valid = np.isfinite(norm) & (norm >= 0) & np.isfinite(budget) & (budget >= 0)
        zero = (norm == 0) & valid
        zeros.append(zero)
        alpha = scale[i]
        views = [0] if self_only else [j for j in range(4 if with_q4 else 3) if j != i]
        pos = []
        for j in views:
            mask = a["mask"][j]
            base = a["m0_pos"][j, mask].astype(float)
            change = a["T_pos"][e, i, j][:, mask]
            change = np.where(zero[:, None], 0., change)
            valid &= np.isfinite(change).all(-1)
            pos.append(np.logaddexp(0., -(base + alpha[:, None] * change)).mean(-1))
        if threshold is not None:
            valid &= zero | np.isfinite(a["T_pos"][e, i, i][:, a["mask"][i]]).all(-1)
        harm = np.zeros_like(alpha)
        for family in families:
            key = "bg" if family == "bg8" else family
            n = 8 if family == "bg8" else None
            base = a["m0_neg_" + key][:n, None].astype(float)
            change = np.where(zero, 0., a["T_neg_" + key][e, i, :n])
            valid &= np.isfinite(change).all(0)
            loss = np.logaddexp(0., -(base + alpha * change)) - np.logaddexp(0., -base)
            harm = np.maximum(harm, np.sqrt(np.mean(np.maximum(0., loss)**2, axis=0)))
        risk = np.maximum.reduce(pos) + harm
        risks.append(np.where(valid & np.isfinite(risk), risk, np.inf))
    return Result(-np.maximum.reduce(risks), int(np.logical_or.reduce(zeros).sum()))


def score_all(arrays, editor, editors=("rome", "alphaedit")):
    """RET-Cal is reported as RET-Cal0 to distinguish the two thresholds."""
    e = editors.index(editor)
    variants = {
        "RET": {}, "RET-Cal0": dict(threshold=0.), "RET-Cal2": dict(threshold=2.),
        "RET-SingleSource": dict(single=True),
        "RET-SingleSource-Cal0": dict(single=True, threshold=0.),
        "RET-SingleSource-Cal2": dict(single=True, threshold=2.),
        "RET-SelfOnly": dict(self_only=True), "RET-PosOnly": dict(families=()),
        "RET-PosOnly-Cal0": dict(families=(), threshold=0.),
        "RET-BgOnly": dict(families=("bg",)), "RET-SubOnly": dict(families=("sub",)),
        "RET-Bg8": dict(families=("bg8", "sub")), "RET-WithQ4": dict(with_q4=True),
    }
    if "T_neg_attr" in arrays:
        variants["RET-WithAttr2"] = dict(families=("bg", "sub", "attr"))
    with np.errstate(invalid="ignore"):
        results = {k: score(arrays, e, **v) for k, v in variants.items()}
        other = swap_operator(editor)
        if other in editors:
            for suffix, t in (("", None), ("-Cal0", 0.), ("-Cal2", 2.)):
                results["RET-Swapped" + suffix] = score(arrays, editors.index(other), threshold=t)
    return results
