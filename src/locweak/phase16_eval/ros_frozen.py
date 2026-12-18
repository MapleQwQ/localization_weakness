"""Frozen deployment implementation of ROS-Unit-AllL (20-Bank Gen3, All-20-Neg, unsmoothed).

Pre-registered contract (Phase 16 Freeze):
- Visible input: LocatorInput(case_id, subject, prompt) ONLY. No target, old answer,
  paraphrase, locality, portability, or relation_id may enter localization.
- Positive contexts (Gen3):
    0: bare prompt x
    1: "In an encyclopedia entry, " + x
    2: "According to published records, " + x
- Unlabeled 20-entity in-domain bank:
    20 unique (subject, prompt) pairs from an authorized non-test partition,
    captured under the exact same 3 Gen3 contexts with zero correctness screening.
    Within-entity centered covariance with shrinkage alpha = 0.1:
        X = K - mean_c(K)  in R^{(20*3) x d_ff}
        S = (X^T X) / 60
        Sigma = 0.9 * S + 0.1 * (tr(S) / d_ff) * I
    Negative bank: all 20 bare keys of the 20 bank entities (All-20-Neg).
- Scoring rule across all legal layers l in {0, ..., L-1}:
    a_l = min_{q in Q+(x)} d_l^T k_l(q)
    b_l = max_{j in 1..20} |d_l^T k_l(q_j^-)|
    sigma_l = sqrt(d_l^T Sigma_l d_l)
    R_l^unit = min(a_l - 0.5, 0.5 - b_l) / sigma_l
- Validity, sign, tie-breaking, and no-valid-layer policy:
    * Reject ANY layer with nonfinite d_l, pos, neg_max, sigma_l, or trace_mean.
    * Reject ANY layer with trace_mean <= 0 or sigma_l <= 0.
    * Reject ANY layer with nonpositive raw bare delivery pos[0] <= 0 (no silent sign flip).
    * Ties broken deterministically by lowest physical layer index.
    * If no legal layer is valid, return selected_layer=None and status="no_valid_layer"
      (never silently return L0).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Iterable, Sequence

import numpy as np
import torch


SHRINKAGE_ALPHA: float = 0.1
UNIT_BOUNDARY: float = 0.5
GEN3_PREFIXES: tuple[str, str, str] = (
    "",
    "In an encyclopedia entry, ",
    "According to published records, ",
)
BANK_SIZE: int = 20


@dataclass(frozen=True)
class LocatorInput:
    """Strictly isolated locator-visible input.

    Physically excludes target, original_target, paraphrase, locality, portability,
    and relation_id so evaluation fields cannot leak into layer selection.
    """

    case_id: str
    subject: str
    prompt: str

    def __post_init__(self) -> None:
        if not isinstance(self.case_id, str) or not self.case_id.strip():
            raise ValueError("LocatorInput.case_id must be a non-empty string")
        if not isinstance(self.subject, str) or not self.subject.strip():
            raise ValueError("LocatorInput.subject must be a non-empty string")
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("LocatorInput.prompt must be a non-empty string")
        if self.subject not in self.prompt:
            raise ValueError(f"Subject {self.subject!r} not found in prompt {self.prompt!r}")


def gen3_contexts(bare_prompt: str) -> tuple[str, str, str]:
    """Return the exact 3 frozen Gen3 context prompts (bare first)."""
    return tuple(f"{prefix}{bare_prompt}" for prefix in GEN3_PREFIXES)


def _all_finite_tensor(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t).all().item())


def _is_finite_float(x: float | None) -> bool:
    return x is not None and isinstance(x, (int, float, np.floating, np.integer)) and math.isfinite(float(x))


def _is_pos_finite_float(x: float | None) -> bool:
    return _is_finite_float(x) and float(x) > 0.0


@dataclass(frozen=True)
class FrozenContextFactor:
    """Within-entity context-variation covariance factor at one layer.

    Rejects nonfinite keys; explicitly tracks whether trace_mean > 0 so zero-variance
    layers (e.g. GPT-J L0) are cleanly marked invalid rather than producing NaN/Inf.
    """

    x: torch.Tensor  # [M*C, d_ff], float32
    trace_mean: torch.Tensor  # scalar float32: tr(S_hat) / d_ff
    diag: torch.Tensor  # [d_ff], float32
    bare_neg: torch.Tensor  # [M, d_ff], float32
    valid: bool  # True iff finite and trace_mean > 0

    @classmethod
    def build(cls, keys: torch.Tensor, alpha: float = SHRINKAGE_ALPHA) -> "FrozenContextFactor":
        if not (0.0 <= alpha <= 1.0):
            raise ValueError(f"Shrinkage alpha must lie in [0, 1], got {alpha}")
        keys64 = keys.double()
        if keys64.ndim != 3 or keys64.size(0) < 1 or keys64.size(1) < 2:
            raise ValueError(f"Expected [M>=1, C>=2, d_ff] keys, got {tuple(keys64.shape)}")
        if not _all_finite_tensor(keys64):
            raise ValueError("Nonfinite values in context bank keys")
        centered64 = (keys64 - keys64.mean(dim=1, keepdim=True)).flatten(0, 1)
        sq64 = centered64.square()
        trace_mean64 = sq64.mean()
        raw_energy = float(keys64.square().mean().item())
        tm_val = float(trace_mean64.item())
        # Guard against FP32/FP64 rounding dust on zero-context-variance layers (e.g. GPT-J L0)
        rel_floor = 1e-12 * max(1.0, raw_energy)
        centered = centered64.float()
        trace_mean = trace_mean64.float()
        diag = ((1.0 - alpha) * sq64.mean(dim=0) + alpha * trace_mean64).float()
        valid = math.isfinite(tm_val) and tm_val > rel_floor and _all_finite_tensor(diag)
        return cls(
            x=centered.contiguous(),
            trace_mean=trace_mean,
            diag=diag.contiguous(),
            bare_neg=keys[:, 0, :].float().contiguous(),
            valid=valid,
        )

    def sigma(self, d: torch.Tensor, alpha: float = SHRINKAGE_ALPHA) -> torch.Tensor:
        """Return sqrt(d^T Sigma d); returns NaN for invalid factor or nonfinite d."""
        d = d.float()
        if not self.valid:
            return torch.full(d.shape[:-1], float("nan"), dtype=torch.float32, device=d.device)
        z = self.x @ d if d.ndim == 1 else d @ self.x.T
        norm2 = d.dot(d) if d.ndim == 1 else d.square().sum(dim=-1)
        var = (1.0 - alpha) * z.square().mean(dim=-1) + alpha * self.trace_mean * norm2
        finite_d = torch.isfinite(d).all(dim=-1)
        out = torch.where(finite_d & torch.isfinite(var) & (var > 0.0), var.clamp_min(0.0).sqrt(), torch.nan)
        return out

    def sigma_controls(self, d: torch.Tensor) -> dict[str, torch.Tensor]:
        """Compute isotropic (IsoRaw), trace-scaled isotropic (IsoTrace), and diagonal (Diag) denominators."""
        d = d.float()
        finite_d = torch.isfinite(d).all(dim=-1)
        norm2 = d.dot(d) if d.ndim == 1 else d.square().sum(dim=-1)
        iso_raw = torch.where(finite_d & (norm2 > 0.0), norm2.clamp_min(0.0).sqrt(), torch.nan)
        if not self.valid:
            nan_like = torch.full_like(iso_raw, float("nan"))
            return {"iso_raw": iso_raw, "iso_trace": nan_like, "diag": nan_like}
        iso_trace_var = self.trace_mean * norm2
        iso_trace = torch.where(
            finite_d & torch.isfinite(iso_trace_var) & (iso_trace_var > 0.0),
            iso_trace_var.clamp_min(0.0).sqrt(),
            torch.nan,
        )
        diag_var = (d.square() @ self.diag) if d.ndim == 2 else torch.dot(d.square(), self.diag)
        diag_sd = torch.where(
            finite_d & torch.isfinite(diag_var) & (diag_var > 0.0),
            diag_var.clamp_min(0.0).sqrt(),
            torch.nan,
        )
        return {"iso_raw": iso_raw, "iso_trace": iso_trace, "diag": diag_sd}


def ros_unit_radius_strict(
    pos: Sequence[float] | np.ndarray,
    sigma: float | None,
    neg_max: float | None = None,
    *,
    boundary: float = UNIT_BOUNDARY,
) -> float | None:
    """Strict closed-form ROS-Unit signed robust separation radius.

    Rejects:
      - empty pos or any nonfinite element in pos
      - nonpositive bare delivery pos[0] <= 0 (strict positive bare delivery convention)
      - nonfinite or nonpositive sigma
      - nonfinite or negative neg_max (when provided)
    """
    if not len(pos):
        return None
    vals = [float(v) for v in pos]
    if not all(math.isfinite(v) for v in vals):
        return None
    if vals[0] <= 0.0:
        return None
    if not _is_pos_finite_float(sigma):
        return None
    a = min(vals)
    if neg_max is None:
        margin = a - boundary
    else:
        if not _is_finite_float(neg_max) or float(neg_max) < 0.0:
            return None
        margin = min(a - boundary, boundary - float(neg_max))
    score = margin / float(sigma)
    return score if math.isfinite(score) else None


def ros_mid_radius_strict(
    pos: Sequence[float] | np.ndarray,
    sigma: float | None,
    neg_max: float | None = None,
) -> float | None:
    """Strict floating-midpoint ROS radius (a - b) / (2 sigma) or a / sigma."""
    if not len(pos):
        return None
    vals = [float(v) for v in pos]
    if not all(math.isfinite(v) for v in vals) or vals[0] <= 0.0:
        return None
    if not _is_pos_finite_float(sigma):
        return None
    a = min(vals)
    if neg_max is None:
        score = a / float(sigma)
    else:
        if not _is_finite_float(neg_max) or float(neg_max) < 0.0:
            return None
        score = (a - float(neg_max)) / (2.0 * float(sigma))
    return score if math.isfinite(score) else None


def ros_unit_nodenom_strict(
    pos: Sequence[float] | np.ndarray,
    neg_max: float | None = None,
    *,
    boundary: float = UNIT_BOUNDARY,
) -> float | None:
    """Strict unnormalized numerator min(a - 0.5, 0.5 - b)."""
    if not len(pos):
        return None
    vals = [float(v) for v in pos]
    if not all(math.isfinite(v) for v in vals) or vals[0] <= 0.0:
        return None
    a = min(vals)
    if neg_max is None:
        score = a - boundary
    else:
        if not _is_finite_float(neg_max) or float(neg_max) < 0.0:
            return None
        score = min(a - boundary, boundary - float(neg_max))
    return score if math.isfinite(score) else None


@dataclass(frozen=True)
class SelectionDecision:
    """Deterministic layer selection output with explicit no-valid-layer policy."""

    selected_layer: int | None
    score: float | None
    status: str  # "ok" or "no_valid_layer"
    n_valid_layers: int
    n_total_layers: int
    tie_count: int


def select_best_layer_strict(scores: Sequence[float | None] | np.ndarray) -> SelectionDecision:
    """Argmax over all legal finite layers; ties broken by lowest index.

    Never silently returns 0 when no valid layer exists: returns selected_layer=None
    and status="no_valid_layer".
    """
    n_total = len(scores)
    best_idx: int | None = None
    best_val = -math.inf
    n_valid = 0
    finite_vals: list[float] = []
    for idx, val in enumerate(scores):
        if _is_finite_float(val):
            v = float(val)
            n_valid += 1
            finite_vals.append(v)
            if v > best_val:
                best_val = v
                best_idx = idx
    if best_idx is None:
        return SelectionDecision(
            selected_layer=None,
            score=None,
            status="no_valid_layer",
            n_valid_layers=0,
            n_total_layers=n_total,
            tie_count=0,
        )
    ties = sum(1 for v in finite_vals if abs(v - best_val) <= 1e-12) - 1
    return SelectionDecision(
        selected_layer=best_idx,
        score=best_val,
        status="ok",
        n_valid_layers=n_valid,
        n_total_layers=n_total,
        tie_count=max(0, ties),
    )


def scale_match_dual(d_ctrl: torch.Tensor, k0: torch.Tensor, target_delivery: float) -> torch.Tensor:
    """Rescale a control dual direction so its bare delivery equals target_delivery.

    Isolates operator DIRECTION from delivery scale (fixes Phase 15 reviewer critique
    on SwappedEditor / ShuffledDual controls).
    """
    d_ctrl = d_ctrl.float()
    k0 = k0.float()
    if not _is_pos_finite_float(target_delivery):
        return torch.full_like(d_ctrl, float("nan"))
    dot = float(torch.dot(d_ctrl, k0).item())
    if not math.isfinite(dot) or abs(dot) <= 1e-8:
        return torch.full_like(d_ctrl, float("nan"))
    return d_ctrl * (float(target_delivery) / dot)


def plain_key_dual(k0: torch.Tensor, target_delivery: float = 1.0) -> torch.Tensor:
    """Plain key similarity direction scaled to target_delivery (default 1.0)."""
    k = k0.float()
    denom = float(torch.dot(k, k).item())
    if not math.isfinite(denom) or denom <= 1e-12 or not _is_pos_finite_float(target_delivery):
        return torch.full_like(k, float("nan"))
    return k * (float(target_delivery) / denom)


def random_delivery_matched_duals(
    k0: torch.Tensor,
    target_delivery: float,
    tag: str,
    editor: str,
    case_id: str,
    layer: int,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> torch.Tensor:
    """Random Gaussian directions calibrated to exact bare delivery target_delivery."""
    k = k0.float()
    d_ff = k.numel()
    out = []
    for seed in seeds:
        digest = hashlib.sha256(f"p16-randdir|{tag}|{editor}|{case_id}|{layer}|{seed}".encode()).digest()
        gen = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "big"))
        r = torch.randn(d_ff, generator=gen, dtype=torch.float32).to(k.device)
        out.append(scale_match_dual(r, k, target_delivery))
    return torch.stack(out, dim=0)


def shuffled_delivery_matched_duals(
    d_own: torch.Tensor,
    k0: torch.Tensor,
    target_delivery: float,
    tag: str,
    editor: str,
    case_id: str,
    layer: int,
    seeds: tuple[int, ...] = (0, 1, 2),
) -> torch.Tensor:
    """Coordinate-permuted duals rescaled to exact bare delivery target_delivery."""
    d_own = d_own.float()
    out = []
    for seed in seeds:
        digest = hashlib.sha256(f"p16-shufdual|{tag}|{editor}|{case_id}|{layer}|{seed}".encode()).digest()
        gen = torch.Generator(device="cpu").manual_seed(int.from_bytes(digest[:8], "big"))
        perm = torch.randperm(d_own.numel(), generator=gen).to(d_own.device)
        out.append(scale_match_dual(d_own[perm], k0, target_delivery))
    return torch.stack(out, dim=0)


def score_layer_from_dual(
    pos_keys: torch.Tensor,  # [3, d_ff]
    d: torch.Tensor,  # [d_ff]
    factor: FrozenContextFactor,
    *,
    boundary: float = UNIT_BOUNDARY,
) -> dict[str, float | None]:
    """Evaluate frozen ROS-Unit and its exact denominator/boundary/negative ablations for one dual."""
    d = d.float()
    if not _all_finite_tensor(d) or not _all_finite_tensor(pos_keys):
        return {
            "ros_unit": None,
            "ros_unit_noneg": None,
            "ros_mid": None,
            "ros_iso_raw": None,
            "ros_iso_trace": None,
            "ros_diag": None,
            "ros_nodenom": None,
            "bare_delivery": None,
            "a": None,
            "b": None,
            "sigma": None,
        }
    pos = (pos_keys.float() @ d).tolist()
    neg_all = (factor.bare_neg @ d).abs()
    neg_max = float(neg_all.max().item()) if _all_finite_tensor(neg_all) else None
    sigma_full = float(factor.sigma(d).item())
    ctrls = factor.sigma_controls(d)
    s_iso_raw = float(ctrls["iso_raw"].item())
    s_iso_trace = float(ctrls["iso_trace"].item())
    s_diag = float(ctrls["diag"].item())
    return {
        "ros_unit": ros_unit_radius_strict(pos, sigma_full, neg_max, boundary=boundary),
        "ros_unit_noneg": ros_unit_radius_strict(pos, sigma_full, None, boundary=boundary),
        "ros_mid": ros_mid_radius_strict(pos, sigma_full, neg_max),
        "ros_iso_raw": ros_unit_radius_strict(pos, s_iso_raw, neg_max, boundary=boundary),
        "ros_iso_trace": ros_unit_radius_strict(pos, s_iso_trace, neg_max, boundary=boundary),
        "ros_diag": ros_unit_radius_strict(pos, s_diag, neg_max, boundary=boundary),
        "ros_nodenom": ros_unit_nodenom_strict(pos, neg_max, boundary=boundary),
        "bare_delivery": float(pos[0]) if math.isfinite(float(pos[0])) else None,
        "a": float(min(pos)) if all(math.isfinite(float(v)) for v in pos) else None,
        "b": neg_max,
        "sigma": sigma_full if math.isfinite(sigma_full) else None,
    }


def deterministic_bank_sample(
    candidates: Iterable[LocatorInput],
    *,
    dataset_name: str,
    forbidden_subjects: set[str],
    size: int = BANK_SIZE,
    salt: str = "Phase16-ROS-20Bank-v1",
) -> list[LocatorInput]:
    """Deterministically sample `size` unique-subject in-domain bank entries without any screening."""
    by_subj: dict[str, LocatorInput] = {}
    for item in candidates:
        key = " ".join(item.subject.casefold().split())
        if not key or key in forbidden_subjects or key in by_subj:
            continue
        by_subj[key] = item
    ordered = sorted(
        by_subj.values(),
        key=lambda x: hashlib.sha256(f"{salt}|{dataset_name}|{x.case_id}|{x.subject}".encode()).hexdigest(),
    )
    if len(ordered) < size:
        raise ValueError(f"Insufficient disjoint bank subjects for {dataset_name}: {len(ordered)} < {size}")
    return ordered[:size]
