"""Frozen OpRank-AllL (20-Bank, zero-target, zero-covariance, zero-hyperparameter) locator.

Exact mathematical specification frozen from Phase 17 (`phase16_eval/run_locators.py:207-242`):
  - Input: LocatorInput(case_id, subject, prompt) ONLY (never target, paraphrases, locality, or relation_id).
  - Positive probes Q^+: 2 non-bare generic prefixes ("In an encyclopedia entry, " + x,
    "According to published records, " + x).
  - Negative probes Q^-: 20 unlabeled in-domain bare prompts from a disjoint bank.
  - Raw transfer:  T_l(x) = mean_{q in Q^+} d_l^T k_l(q)
  - Raw spillover: P_l(x) = mean_{q in Q^-} |d_l^T k_l(q)|
  - Cross-layer rank aggregation over finite layers:
        S_l(x) = RankNorm_l(T_l(x)) + RankNorm_l(-P_l(x))
  - Selection: argmax_l S_l(x), breaking ties by lowest physical layer index.
  - Zero-label static control (`OpRank-Static`): run frozen OpRank-AllL on the 20 unlabeled bank
    requests (leave-one-out: using the other 19 bank prompts as negatives) and pick the modal layer
    (ties broken by highest mean OpRank score across the 20 bank items, then lowest layer index).
"""

from __future__ import annotations

from collections import Counter
import math
from typing import Sequence

import numpy as np
import torch

from ..phase16_eval.ros_frozen import (
    gen3_contexts,
    plain_key_dual,
    scale_match_dual,
    select_best_layer_strict,
)


def nonbare_prefixes(prompt: str) -> tuple[str, str]:
    """Return the two frozen generic non-bare prefixes used by OpRank-AllL."""
    ctxs = gen3_contexts(prompt)
    return (ctxs[1], ctxs[2])


def rank_norm(vals: np.ndarray) -> np.ndarray:
    """Rank-normalize finite values in [0, 1] (higher = better), exact Phase 17 convention."""
    arr = np.asarray(vals, dtype=np.float64)
    out = np.full_like(arr, np.nan, dtype=np.float64)
    good = np.isfinite(arr)
    n_good = int(good.sum())
    if n_good == 0:
        return out
    if n_good == 1:
        out[good] = 0.5
        return out
    order = np.argsort(arr[good], kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, n_good)
    out[good] = ranks
    return out


def score_oprank_from_arrays(
    transfer: np.ndarray,
    spillover: np.ndarray,
) -> dict[str, list[float | None]]:
    """Compute OpRank-AllL, Transfer-Only, and Spillover-Only layer scores from raw [L] arrays."""
    r_tr = rank_norm(transfer)
    r_sp = rank_norm(-np.asarray(spillover, dtype=np.float64))
    op = [
        float(a + b) if (np.isfinite(a) and np.isfinite(b)) else None
        for a, b in zip(r_tr, r_sp, strict=True)
    ]
    tr = [float(a) if np.isfinite(a) else None for a in r_tr]
    sp = [float(b) if np.isfinite(b) else None for b in r_sp]
    return {
        "OpRank-AllL": op,
        "OpRank-TransferOnly": tr,
        "OpRank-SpilloverOnly": sp,
    }


def compute_transfer_spillover_single_layer(
    pos_nonbare_keys: torch.Tensor,
    neg_bare_keys: torch.Tensor,
    dual: torch.Tensor,
) -> tuple[float, float]:
    """Compute scalar (transfer, spillover) at one layer from keys and analytic dual vector.

    pos_nonbare_keys: [2, d_ff]
    neg_bare_keys:    [M, d_ff]
    dual:             [d_ff]
    """
    d = dual.float()
    if not torch.isfinite(d).all():
        return (float("nan"), float("nan"))
    pk = pos_nonbare_keys.float()
    nk = neg_bare_keys.float()
    if not (torch.isfinite(pk).all() and torch.isfinite(nk).all()):
        return (float("nan"), float("nan"))
    t_val = float((pk @ d).mean().item())
    p_val = float((nk @ d).abs().mean().item())
    if not (math.isfinite(t_val) and math.isfinite(p_val)):
        return (float("nan"), float("nan"))
    return (t_val, p_val)


def compute_oprank_controls_single_layer(
    pos_g3_keys: torch.Tensor,
    neg_bare_keys: torch.Tensor,
    dual_own: torch.Tensor,
    dual_swapped: torch.Tensor,
) -> dict[str, tuple[float, float]]:
    """Compute raw (transfer, spillover) for OpRank and all operator-specificity controls at one layer.

    pos_g3_keys: [3, d_ff] where [0]=bare, [1:3]=two non-bare Gen3 prefixes.
    """
    k0 = pos_g3_keys[0].float()
    pk_nb = pos_g3_keys[1:3].float()
    nk = neg_bare_keys.float()

    own_ts = compute_transfer_spillover_single_layer(pk_nb, nk, dual_own)
    swap_raw_ts = compute_transfer_spillover_single_layer(pk_nb, nk, dual_swapped)

    # Scale-matched controls matched to own bare delivery d_own^T k0
    bare_del = float(torch.dot(dual_own.float(), k0).item()) if torch.isfinite(dual_own).all() else float("nan")
    if math.isfinite(bare_del) and bare_del > 0.0:
        d_pk_unit = plain_key_dual(k0, bare_del)
        pk_unit_ts = compute_transfer_spillover_single_layer(pk_nb, nk, d_pk_unit)
        d_sw_unit = scale_match_dual(dual_swapped.float(), k0, bare_del)
        swap_unit_ts = compute_transfer_spillover_single_layer(pk_nb, nk, d_sw_unit)
    else:
        pk_unit_ts = (float("nan"), float("nan"))
        swap_unit_ts = (float("nan"), float("nan"))

    return {
        "own": own_ts,
        "swapped_raw": swap_raw_ts,
        "swapped_unit": swap_unit_ts,
        "plain_key_unit": pk_unit_ts,
    }


def select_oprank_static_from_bank(
    bank_transfers: np.ndarray,
    bank_spillovers: np.ndarray,
) -> tuple[int, list[int], list[float]]:
    """Determine zero-label deployable `OpRank-Static` layer from M unlabeled bank requests.

    bank_transfers:  [M, L] transfer of each bank item i using its own dual d_{i,l}
    bank_spillovers: [M, L] leave-one-out spillover of bank item i over the OTHER M-1 bank keys

    Returns (static_layer, per_bank_picks, mean_oprank_scores_by_layer).
    """
    m_size, depth = bank_transfers.shape
    per_item_picks: list[int] = []
    score_mat = np.full((m_size, depth), np.nan, dtype=np.float64)
    for i in range(m_size):
        sc = score_oprank_from_arrays(bank_transfers[i], bank_spillovers[i])["OpRank-AllL"]
        dec = select_best_layer_strict(sc)
        if dec.selected_layer is not None:
            per_item_picks.append(int(dec.selected_layer))
        for l, v in enumerate(sc):
            if v is not None and math.isfinite(v):
                score_mat[i, l] = v

    mean_scores = [
        float(np.nanmean(score_mat[:, l])) if np.isfinite(score_mat[:, l]).any() else -1.0
        for l in range(depth)
    ]
    if not per_item_picks:
        return (0, [], mean_scores)

    counts = Counter(per_item_picks)
    max_cnt = max(counts.values())
    tied = [l for l, c in counts.items() if c == max_cnt]
    # Break modal ties by highest mean bank OpRank score, then lowest physical layer index
    best_l = sorted(tied, key=lambda l: (-mean_scores[l], l))[0]
    return (int(best_l), per_item_picks, mean_scores)
