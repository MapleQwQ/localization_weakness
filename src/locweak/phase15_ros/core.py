"""Core pure-math ROS-Unit-AllL scoring, covariance factor, and operator-specificity controls.

Zero edits, zero gradients, zero CAL-TopK, zero sealed data.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

import numpy as np
import torch


SHRINKAGE_ALPHA = 0.1
UNIT_BOUNDARY = 0.5


@dataclass(frozen=True)
class ContextFactor:
    """Within-entity context-variation covariance factor at one layer.

    Given keys of shape [M, C, d_ff], centers each entity across its C contexts:
        X = keys - mean_c(keys)   shape [M*C, d_ff]
        Sigma = (1 - alpha) * (X^T X) / (M*C) + alpha * (tr(S_hat) / d_ff) * I
    """

    x: torch.Tensor  # [M*C, d_ff], float32
    trace_mean: torch.Tensor  # scalar: tr(S_hat) / d_ff
    diag: torch.Tensor  # [d_ff]: diagonal of regularized Sigma
    bare_neg: torch.Tensor  # [M, d_ff]: unedited bare keys for negative bank

    @classmethod
    def build(cls, keys: torch.Tensor, alpha: float = SHRINKAGE_ALPHA) -> "ContextFactor":
        keys = keys.float()
        if keys.ndim != 3 or keys.size(1) < 2:
            raise ValueError(f"Expected [M, C>=2, d_ff] keys, got {tuple(keys.shape)}")
        centered = (keys - keys.mean(dim=1, keepdim=True)).flatten(0, 1)
        sq = centered.square()
        trace_mean = sq.mean()
        diag = (1.0 - alpha) * sq.mean(dim=0) + alpha * trace_mean
        return cls(
            x=centered.contiguous(),
            trace_mean=trace_mean,
            diag=diag.contiguous(),
            bare_neg=keys[:, 0, :].contiguous(),
        )

    def sigma(self, d: torch.Tensor, alpha: float = SHRINKAGE_ALPHA) -> torch.Tensor:
        """Compute sqrt(d^T Sigma d) for a 1D vector [d_ff] or 2D batch [B, d_ff]."""
        d = d.float()
        z = self.x @ d if d.ndim == 1 else d @ self.x.T
        norm2 = d.dot(d) if d.ndim == 1 else d.square().sum(dim=-1)
        var = (1.0 - alpha) * z.square().mean(dim=-1) + alpha * self.trace_mean * norm2
        return var.clamp_min(0.0).sqrt()

    def sigma_controls(self, d: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute isotropic, trace-scaled isotropic, and diagonal denominators."""
        d = d.float()
        norm2 = d.dot(d) if d.ndim == 1 else d.square().sum(dim=-1)
        iso_raw = norm2.clamp_min(0.0).sqrt()
        iso_trace = (self.trace_mean * norm2).clamp_min(0.0).sqrt()
        diag_var = (d.square() @ self.diag) if d.ndim == 2 else torch.dot(d.square(), self.diag)
        diag_sd = diag_var.clamp_min(0.0).sqrt()
        return {"iso_raw": iso_raw, "iso_trace": iso_trace, "diag": diag_sd}


def orient_positive(pos: list[float] | np.ndarray) -> list[float]:
    """Orient signs using bare prompt pos[0] so bare projection is positive."""
    arr = [float(v) for v in pos]
    return [-v for v in arr] if arr[0] < 0 else arr


def is_pos_finite(x: float | None) -> bool:
    return x is not None and math.isfinite(x) and x > 0.0


def ros_unit_radius(
    pos: list[float] | np.ndarray,
    sigma: float,
    neg_max: float | None = None,
    *,
    boundary: float = UNIT_BOUNDARY,
) -> float | None:
    """Closed-form ROS-Unit signed robust separation radius.

    R_l = min(a_l - 0.5, 0.5 - b_l) / sigma_l
    where a_l = min_{q in Q+} d_l^T k_l(q), b_l = max_{q in Q-} |d_l^T k_l(q)|.
    If neg_max is None, reduces to (a_l - 0.5) / sigma_l.
    Requires bare positive trigger pos[0] > 0 (after orientation if requested upstream) and sigma > 0.
    """
    if not len(pos) or not is_pos_finite(float(pos[0])) or not is_pos_finite(float(sigma)):
        return None
    a = float(min(pos))
    margin = a - boundary if neg_max is None else min(a - boundary, boundary - float(neg_max))
    return margin / float(sigma)


def ros_mid_radius(
    pos: list[float] | np.ndarray,
    sigma: float,
    neg_max: float | None = None,
) -> float | None:
    """Floating-midpoint ROS radius: (a_l - b_l) / (2 sigma_l) or a_l / sigma_l."""
    if not len(pos) or not is_pos_finite(float(pos[0])) or not is_pos_finite(float(sigma)):
        return None
    a = float(min(pos))
    if neg_max is None:
        return a / float(sigma)
    return (a - float(neg_max)) / (2.0 * float(sigma))


def ros_unit_nodenom(
    pos: list[float] | np.ndarray,
    neg_max: float | None = None,
    *,
    boundary: float = UNIT_BOUNDARY,
) -> float | None:
    """Unnormalized numerator min(a_l - 0.5, 0.5 - b_l) without covariance denominator."""
    if not len(pos) or not is_pos_finite(float(pos[0])):
        return None
    a = float(min(pos))
    return a - boundary if neg_max is None else min(a - boundary, boundary - float(neg_max))


def plain_key_dual(k0: torch.Tensor) -> torch.Tensor:
    """Plain key similarity direction scaled to exact unit delivery d^T k0 = 1."""
    k = k0.float()
    denom = torch.dot(k, k)
    if float(denom) <= 1e-12:
        return torch.zeros_like(k)
    return k / denom


def random_unit_duals(
    k0: torch.Tensor,
    tag: str,
    editor: str,
    case_id: str,
    layer: int,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> torch.Tensor:
    """Generate K random Gaussian directions calibrated to exact unit delivery d^T k0 = 1."""
    k = k0.float()
    d_ff = k.numel()
    out = []
    for seed in seeds:
        digest = hashlib.sha256(f"p15-randdir|{tag}|{editor}|{case_id}|{layer}|{seed}".encode()).digest()
        gen = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "big"))
        r = torch.randn(d_ff, generator=gen, dtype=torch.float32).to(k.device)
        dot = torch.dot(r, k)
        if abs(float(dot)) <= 1e-8:
            out.append(torch.zeros_like(k))
        else:
            out.append(r / dot)
    return torch.stack(out, dim=0)


def shuffled_duals(
    d: torch.Tensor,
    tag: str,
    editor: str,
    case_id: str,
    layer: int,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> torch.Tensor:
    """Coordinate-permuted duals preserving exact L2 norm ||d||_2."""
    d = d.float()
    out = []
    for seed in seeds:
        digest = hashlib.sha256(f"p15-shufdual|{tag}|{editor}|{case_id}|{layer}|{seed}".encode()).digest()
        gen = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "big"))
        perm = torch.randperm(d.numel(), generator=gen).to(d.device)
        out.append(d[perm])
    return torch.stack(out, dim=0)


def select_best_layer(scores_1d: np.ndarray | list[float | None]) -> int:
    """Deterministic argmax over all legal finite layers; lowest index breaks ties."""
    best_idx = -1
    best_val = -math.inf
    for idx, val in enumerate(scores_1d):
        if val is not None and math.isfinite(float(val)):
            v = float(val)
            if v > best_val:
                best_val = v
                best_idx = idx
    return best_idx if best_idx >= 0 else 0
