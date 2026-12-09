"""Inference on paired requests. All resampling uses a local random generator."""

from collections import Counter
from itertools import product
import math

import numpy as np
from .metrics import compute_spearman_rho


def select_witnessed_no_kl(probe_record, *, eps=1e-6):
    profile = probe_record.get("smooth_profile", probe_record)
    gains = {int(k): float(v) for k, v in profile["per_layer_G"].items()}
    flips = {int(k): v for k, v in probe_record["flips"].items()}
    if not math.isfinite(eps) or eps < 0 or probe_record["valid_witness_count"] < 0:
        raise ValueError("Invalid witness count or threshold")
    if not gains or gains.keys() != flips.keys() or not all(map(math.isfinite, gains.values())):
        raise ValueError("Incomplete or nonfinite witness profile")
    order = sorted(gains, key=lambda l: (-max(0.0, gains[l]), l))
    top = order[0]
    if gains[top] <= eps:
        return None
    if probe_record["valid_witness_count"] and flips[top]:
        return next((l for l in order if gains[l] >= gains[top] / 2 and not flips[l]), top)
    return top


def compute_conditional_layer_swap(
    outcome_matrix, picks, *, n_boot=10000, n_perm=9999, seed=42, eq_band=0.02, direction: str = "higher"
):
    """Rows are recipients, columns are layer IDs. Direction selects the beneficial permutation tail."""
    if direction not in ("higher", "lower"):
        raise ValueError("direction must be 'higher' or 'lower'")
    picks = list(picks)
    layers = list(dict.fromkeys(picks))
    n = len(picks)
    if n < 2 or len(outcome_matrix) != n or n_boot < 1 or n_perm < 0 or eq_band <= 0:
        raise ValueError("Invalid swap design")
    y = np.array([[row[l] for l in layers] for row in outcome_matrix], dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Swap requires complete finite donor support")
    a = np.array([layers.index(l) for l in picks])
    ix = np.arange(n)
    own = y[ix, a]
    # Within-row differences avoid cancellation and make constant policies exactly zero.
    contrasts = own[:, None] - y
    counts = np.bincount(a, minlength=len(layers))
    delta = (contrasts @ counts).mean() / (n - 1)
    rng = np.random.default_rng(seed)
    draws = rng.integers(n, size=(n_boot, n))
    multiplicity = np.stack([(a[draws] == l).sum(1) for l in range(len(layers))], axis=1)
    boot = (contrasts[draws].sum(1) * multiplicity).sum(1) / (n * (n - 1))
    # A permutation keeps the layer histogram fixed. Its delta is monotone in
    # the sum of assigned outcomes. Compare paired differences to the identity.
    # Integer ratios give exact tie comparisons even for sub-ulp differences
    # between the assignment totals. All binary64 denominators are powers of 2.
    ratios = [[float(v).as_integer_ratio() for v in row] for row in y]
    denominator = max(d for row in ratios for _, d in row)
    integers = [[v * (denominator // d) for v, d in row] for row in ratios]
    exact_y = np.asarray(integers, dtype=object)
    exact_y -= exact_y[ix, a][:, None]
    extreme = 0
    for start in range(0, n_perm, 256):
        assignments = rng.permuted(np.tile(a, (min(256, n_perm - start), 1)), axis=1)
        perm_minus_observed = exact_y[ix, assignments].sum(1)
        extreme += int(
            np.count_nonzero(perm_minus_observed >= 0 if direction == "higher" else perm_minus_observed <= 0)
        )
    ci = np.quantile(boot, [0.025, 0.05, 0.95, 0.975]).tolist()
    return dict(
        layer_histogram=dict(Counter(picks)),
        n_distinct_layers=len(layers),
        fraction_changing_layer=float((n * n - counts @ counts) / (n * (n - 1))),
        coverage=1.0,
        n_required=n * len(layers),
        realized_mean=own.mean(),
        donor_mean=own.mean() - delta,
        delta_match=delta,
        ci95=[ci[0], ci[3]],
        ci90=ci[1:3],
        direction=direction,
        p_one_sided=(1 + extreme) / (1 + n_perm),
        eq_supported=ci[1] > -eq_band and ci[2] < eq_band,
    )


def within_request_spearman(x_matrix, y_matrix, *, n_boot=10000, seed=42):
    rhos = []
    for x, y in zip(x_matrix, y_matrix, strict=True):
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.shape != y.shape or x.ndim != 1:
            raise ValueError("Mismatched layer vectors")
        valid = np.isfinite(x) & np.isfinite(y)
        rho = compute_spearman_rho(x[valid], y[valid])
        rhos.append(np.nan if rho is None else rho)
    bounds = None
    defined = int(np.isfinite(rhos).sum())
    if defined:
        draws = np.random.default_rng(seed).choice(rhos, (n_boot, len(rhos)))
        counts = np.isfinite(draws).sum(1)
        means = np.nansum(draws, axis=1)[counts > 0] / counts[counts > 0]
        bounds = np.quantile(means, [0.025, 0.975]).tolist() if len(means) else None
    return dict(
        mean_rho=np.nanmean(rhos) if defined else None, n_defined=defined, n_total=len(x_matrix), ci95=bounds
    )


def amortized_cost_table(setup_s, loc_s_mean, edit_s_mean, *, Ns=(1, 5, 30, 100), n_observed=None):
    if not all(math.isfinite(x) and x >= 0 for x in (setup_s, loc_s_mean, edit_s_mean)):
        raise ValueError("Invalid latency")
    if any(type(n) is not int or n < 1 for n in Ns):
        raise ValueError("Deployment sizes must be positive integers")
    return [
        dict(
            N=n,
            T_bar=setup_s / n + loc_s_mean + edit_s_mean,
            is_projection=n_observed is not None and n > n_observed,
        )
        for n in Ns
    ]


def solve_crossover(setup_a, marg_a, setup_b, marg_b):
    if not all(math.isfinite(x) and x >= 0 for x in (setup_a, marg_a, setup_b, marg_b)):
        raise ValueError("Invalid latency")
    setup, marginal = setup_a - setup_b, marg_a - marg_b
    root = -setup / marginal if marginal else None
    if marginal < 0 and setup > 0:
        state, first = "becomes_cheaper", math.floor(root) + 1
    elif marginal > 0 and setup < 0:
        state, first = "initially_cheaper", 1 if root > 1 else None
    elif setup <= 0 and marginal <= 0 and (setup or marginal):
        state, first = "always_cheaper", 1
    else:
        state, first = ("tie" if not setup and not marginal else "never_cheaper"), None
    return dict(status=state, N_star=root if root and root > 0 else None, first_integer=first)


def holm_adjust(p_values):
    p = np.asarray(p_values, float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid p-value")
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1.0, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted.tolist()


def paired_sign_randomization_p(diffs, *, n_perm=10000, seed=42):
    x = np.asarray(diffs, float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Expected finite paired differences")
    if not x.any():
        return 1.0
    exact = len(x) <= 12
    signs = (
        np.array(list(product((-1, 1), repeat=len(x))))
        if exact
        else np.random.default_rng(seed).choice([-1, 1], size=(n_perm, len(x)))
    )
    # Pair the observed sign assignment with its negative in the two-sided tail.
    observed = abs(math.fsum(x))
    bound = np.spacing(np.abs(x).sum()) * 2
    ge = (np.abs((signs * x).sum(1)) >= observed - bound).sum()
    return float((ge + int(not exact)) / (len(signs) + int(not exact)))
