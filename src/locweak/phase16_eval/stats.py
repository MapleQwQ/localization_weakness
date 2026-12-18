"""Subject-keyed statistical analysis, stratified bootstrap, ordinary permutation,
Holm-Bonferroni correction, and pre-registered claim-withdrawal evaluation (Phase 16).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any, Mapping, Sequence

import numpy as np


DEFAULT_DRAWS = 10_000
DEFAULT_SEED = 2027
KR_NI_MARGIN = -0.005
LOC_NI_MARGIN = -0.015


def align_by_subject(
    records_a: Sequence[Mapping[str, Any]],
    records_b: Sequence[Mapping[str, Any]],
    *,
    key_fields: tuple[str, ...] = ("dataset", "case_id"),
    value_field: str = "h_score",
) -> tuple[list[tuple[str, ...]], np.ndarray, np.ndarray]:
    """Strictly align two record collections by globally unique subject key.

    Guarantees row-order invariance: shuffling either input list produces identical
    ordered keys and paired numeric arrays.
    """
    map_a: dict[tuple[str, ...], float] = {}
    for row in records_a:
        k = tuple(str(row[f]) for f in key_fields)
        if k in map_a:
            raise ValueError(f"Duplicate subject key in A: {k}")
        map_a[k] = float(row[value_field])

    map_b: dict[tuple[str, ...], float] = {}
    for row in records_b:
        k = tuple(str(row[f]) for f in key_fields)
        if k in map_b:
            raise ValueError(f"Duplicate subject key in B: {k}")
        map_b[k] = float(row[value_field])

    if set(map_a) != set(map_b):
        only_a = len(set(map_a) - set(map_b))
        only_b = len(set(map_b) - set(map_a))
        raise ValueError(f"Subject key mismatch: {only_a} only in A, {only_b} only in B")

    ordered_keys = sorted(map_a)
    arr_a = np.array([map_a[k] for k in ordered_keys], dtype=np.float64)
    arr_b = np.array([map_b[k] for k in ordered_keys], dtype=np.float64)
    if not (np.isfinite(arr_a).all() and np.isfinite(arr_b).all()):
        raise ValueError("Nonfinite metric values in aligned subject arrays")
    return ordered_keys, arr_a, arr_b


def aggregate_subject_means(
    rows: Sequence[Mapping[str, Any]],
    *,
    subject_fields: tuple[str, ...] = ("dataset", "case_id"),
    cell_fields: tuple[str, ...] = ("model", "editor"),
    value_field: str = "h_score",
) -> dict[tuple[str, ...], float]:
    """Aggregate equal-weighted cell averages per globally unique subject key.

    Ensures identical cell coverage across every subject before averaging.
    """
    by_subj: dict[tuple[str, ...], dict[tuple[str, ...], float]] = defaultdict(dict)
    for r in rows:
        sk = tuple(str(r[f]) for f in subject_fields)
        ck = tuple(str(r[f]) for f in cell_fields)
        if ck in by_subj[sk]:
            raise ValueError(f"Duplicate cell {ck} for subject {sk}")
        val = float(r[value_field])
        if not math.isfinite(val):
            raise ValueError(f"Nonfinite {value_field} for {sk}, {ck}")
        by_subj[sk][ck] = val

    expected_cells: set[tuple[str, ...]] | None = None
    out: dict[tuple[str, ...], float] = {}
    for sk in sorted(by_subj):
        cells = set(by_subj[sk])
        if expected_cells is None:
            expected_cells = cells
        elif cells != expected_cells:
            raise ValueError(f"Incomplete cell set for subject {sk}: got {len(cells)} vs {len(expected_cells)}")
        out[sk] = float(np.mean([by_subj[sk][c] for c in sorted(cells)]))
    return out


def stratified_paired_inference(
    keys: Sequence[tuple[str, ...]],
    vals_a: np.ndarray,
    vals_b: np.ndarray,
    *,
    strata: Sequence[str] | None = None,
    draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_SEED,
    ni_margin: float | None = None,
) -> dict[str, Any]:
    """Stratified whole-subject paired bootstrap 95% CI + two-sided paired sign-flip p-value.

    If `strata` is given (e.g., dataset name per subject), bootstrap resamples within each
    stratum with replacement and computes the equal-stratum-weight mean (so every dataset
    has equal weight regardless of dataset N). If `strata` is None, uses simple whole-subject
    bootstrap.
    """
    # Canonical sort by key guarantees row-order invariance even if caller passed unsorted arrays.
    order = sorted(range(len(keys)), key=lambda i: keys[i])
    a = np.asarray(vals_a, dtype=np.float64)[order]
    b = np.asarray(vals_b, dtype=np.float64)[order]
    diff = a - b
    n = len(diff)
    if n == 0:
        raise ValueError("Empty sample for paired inference")

    rng = np.random.default_rng(seed)

    if strata is None:
        obs = float(diff.mean())
        mean_a = float(a.mean())
        mean_b = float(b.mean())
        idx = rng.integers(0, n, size=(draws, n))
        boot = diff[idx].mean(axis=1)
        signs = rng.choice((-1.0, 1.0), size=(draws, n))
        flips = (signs * diff[None, :]).mean(axis=1)
    else:
        st_ordered = [str(strata[i]) for i in order]
        groups: dict[str, list[int]] = defaultdict(list)
        for i, s in enumerate(st_ordered):
            groups[s].append(i)
        snames = sorted(groups)
        k_strata = len(snames)
        obs = float(np.mean([diff[groups[s]].mean() for s in snames]))
        mean_a = float(np.mean([a[groups[s]].mean() for s in snames]))
        mean_b = float(np.mean([b[groups[s]].mean() for s in snames]))
        boot = np.zeros(draws, dtype=np.float64)
        flips = np.zeros(draws, dtype=np.float64)
        for s in snames:
            g_idx = np.array(groups[s], dtype=np.int64)
            gd = diff[g_idx]
            m = len(gd)
            b_idx = rng.integers(0, m, size=(draws, m))
            boot += gd[b_idx].mean(axis=1) / k_strata
            g_signs = rng.choice((-1.0, 1.0), size=(draws, m))
            flips += (g_signs * gd[None, :]).mean(axis=1) / k_strata

    lo, hi = np.percentile(boot, [2.5, 97.5])
    p_two = float((np.sum(np.abs(flips) >= abs(obs) - 1e-12) + 1) / (draws + 1))
    wins = int(np.sum(diff > 1e-12))
    losses = int(np.sum(diff < -1e-12))
    ties = int(n - wins - losses)
    res: dict[str, Any] = {
        "n_subjects": n,
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta": obs,
        "ci95": [float(lo), float(hi)],
        "p_two_sided": p_two,
        "wins": wins,
        "losses": losses,
        "ties": ties,
    }
    if ni_margin is not None:
        res["ni_margin"] = float(ni_margin)
        res["noninferior"] = bool(float(lo) >= float(ni_margin))
    return res


def holm_bonferroni(p_values: Mapping[str, float]) -> dict[str, float]:
    """Holm-Bonferroni step-down adjusted p-values for a pre-registered test family."""
    items = sorted(p_values.items(), key=lambda kv: (kv[1], kv[0]))
    m = len(items)
    adjusted: dict[str, float] = {}
    running_max = 0.0
    for rank, (name, p) in enumerate(items):
        val = min(1.0, max(running_max, float(p) * (m - rank)))
        running_max = val
        adjusted[name] = val
    return adjusted


def ordinary_stratum_permutation(
    subject_keys: Sequence[tuple[str, ...]],
    strata: Sequence[str],
    chosen_layers: Mapping[tuple[str, ...], dict[tuple[str, ...], int]],
    endpoint_h: Mapping[tuple[tuple[str, ...], tuple[str, ...], int], float],
    *,
    draws: int = DEFAULT_DRAWS,
    seed: int = DEFAULT_SEED + 101,
) -> dict[str, Any]:
    """Ordinary within-stratum assignment permutation test (shared across cells per draw).

    Permutes which subject receives which chosen layer within each stratum of size >= 2,
    excluding singleton strata transparently. Tests H0: request-to-layer matching carries
    no value beyond the locator's stratum-level marginal layer distribution.
    """
    keys = sorted(subject_keys)
    by_stratum: dict[str, list[tuple[str, ...]]] = defaultdict(list)
    for k, s in zip(subject_keys, strata, strict=True):
        by_stratum[str(s)].append(k)
    active_strata = {s: sorted(ks) for s, ks in sorted(by_stratum.items()) if len(ks) >= 2}
    excluded_singletons = sum(len(ks) for ks in by_stratum.values() if len(ks) < 2)
    if not active_strata:
        return {"error": "No strata with >= 2 subjects", "excluded_singletons": excluded_singletons}

    # Check that all required (subject, cell, layer) endpoints exist for active strata.
    sample_cells = sorted(chosen_layers[next(iter(keys))])
    obs_vals = []
    for s, ks in active_strata.items():
        for k in ks:
            obs_vals.append(
                float(np.mean([endpoint_h[(k, c, chosen_layers[k][c])] for c in sample_cells]))
            )
    obs_mean = float(np.mean(obs_vals))

    rng = np.random.default_rng(seed)
    perm_means = np.empty(draws, dtype=np.float64)
    n_active = sum(len(ks) for ks in active_strata.values())

    for d in range(draws):
        total = 0.0
        for s, ks in active_strata.items():
            m = len(ks)
            perm = rng.permutation(m)
            for idx_i, k_i in enumerate(ks):
                k_src = ks[int(perm[idx_i])]
                cell_sum = 0.0
                for c in sample_cells:
                    cell_sum += endpoint_h[(k_i, c, chosen_layers[k_src][c])]
                total += cell_sum / len(sample_cells)
        perm_means[d] = total / n_active

    delta = obs_mean - float(perm_means.mean())
    p_one = float((np.sum(perm_means >= obs_mean - 1e-12) + 1) / (draws + 1))
    p_two = float((np.sum(np.abs(perm_means - perm_means.mean()) >= abs(delta) - 1e-12) + 1) / (draws + 1))
    return {
        "n_active_subjects": n_active,
        "n_active_strata": len(active_strata),
        "excluded_singletons": excluded_singletons,
        "observed_mean": obs_mean,
        "perm_null_mean": float(perm_means.mean()),
        "matching_gain": delta,
        "p_one_sided": p_one,
        "p_two_sided": p_two,
    }


@dataclass(frozen=True)
class ClaimWithdrawalReport:
    """Automatic enforcement of pre-registered Phase 16 claim-withdrawal gates."""

    primary_superiority_sf: bool
    architectural_generality: bool
    operator_direction_specificity: bool
    offdiag_covariance_necessity: bool
    negative_sample_necessity: bool
    knowledge_preservation_guardrails: bool
    notes: dict[str, str]


def evaluate_claim_gates(
    *,
    primary_vs_sf: Mapping[str, Any],
    lomo_vs_sf: Mapping[str, Mapping[str, Any]],
    vs_plain_key: Mapping[str, Any],
    vs_swapped_unit: Mapping[str, Any],
    vs_diag: Mapping[str, Any],
    vs_iso_trace: Mapping[str, Any],
    vs_noneg: Mapping[str, Any],
    kr_vs_sf: Mapping[str, Any],
    loc_vs_sf: Mapping[str, Any],
) -> ClaimWithdrawalReport:
    """Evaluate all pre-registered claim-withdrawal gates deterministically."""
    notes: dict[str, str] = {}

    sup_ok = (
        primary_vs_sf["delta"] > 0.0
        and primary_vs_sf["ci95"][0] > 0.0
        and primary_vs_sf["p_two_sided"] < 0.05
    )
    notes["primary_superiority_sf"] = (
        "PASS" if sup_ok else "WITHDRAW: raw unsmoothed ROS did not pass primary alpha=0.05 superiority vs Strong-Fixed"
    )

    # Architectural generality fails if removing any single model collapses delta <= 0
    lomo_positive = all(v["delta"] > 0.0 for v in lomo_vs_sf.values()) if lomo_vs_sf else False
    notes["architectural_generality"] = (
        "PASS" if lomo_positive else "RESTRICT: gain depends on a single model family (leave-one-model-out <= 0)"
    )

    op_ok = (
        vs_plain_key["delta"] > 0.0
        and vs_plain_key["p_two_sided"] < 0.05
        and vs_swapped_unit["delta"] > 0.0
        and vs_swapped_unit["p_two_sided"] < 0.05
    )
    notes["operator_direction_specificity"] = (
        "PASS" if op_ok else "RESTRICT: scale-matched operator direction controls not both significantly beaten"
    )

    cov_ok = (
        vs_diag["delta"] > 0.0
        and vs_diag["p_two_sided"] < 0.05
        and vs_iso_trace["delta"] > 0.0
        and vs_iso_trace["p_two_sided"] < 0.05
    )
    notes["offdiag_covariance_necessity"] = (
        "PASS" if cov_ok else "RESTRICT: claim layer-dependent context normalization only, not off-diagonal indispensability"
    )

    neg_ok = vs_noneg["delta"] > 0.0 and vs_noneg["p_two_sided"] < 0.05
    notes["negative_sample_necessity"] = (
        "PASS" if neg_ok else "RESTRICT: negative-sample term did not yield significant marginal gain"
    )

    pres_ok = bool(kr_vs_sf.get("noninferior", False)) and bool(loc_vs_sf.get("noninferior", False))
    notes["knowledge_preservation_guardrails"] = (
        "PASS" if pres_ok else "WITHDRAW: KR or Loc noninferiority guardrail failed"
    )

    return ClaimWithdrawalReport(
        primary_superiority_sf=sup_ok,
        architectural_generality=lomo_positive,
        operator_direction_specificity=op_ok,
        offdiag_covariance_necessity=cov_ok,
        negative_sample_necessity=neg_ok,
        knowledge_preservation_guardrails=pres_ok,
        notes=notes,
    )
