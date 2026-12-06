"""Outcome and localization metrics on the unit interval."""

import math
from collections.abc import Mapping, Sequence
from itertools import combinations

from scipy.stats import spearmanr

from .types import DiagnosticRecord, EditMetrics


def compute_regression_rate(base_correct_mask, post_correct_mask) -> float | None:
    pairs = list(zip(base_correct_mask, post_correct_mask, strict=True))
    correct = sum(bool(base) for base, _ in pairs)
    return sum(bool(base) and not post for base, post in pairs) / correct if correct else None


def clip01(value: float) -> float:
    return min(1.0, max(0.0, value))


def compute_h_score(eff, gen, loc_reg, gen_reg) -> float | None:
    if any(value is None for value in (eff, gen, loc_reg, gen_reg)):
        return None
    terms = (clip01(eff), clip01(gen), 1 - loc_reg, 1 - gen_reg)
    return 4 / sum(1 / term for term in terms) if min(terms) > 0 else 0.0


def compute_gen_reg(knowledge, code) -> float | None:
    return (knowledge + code) / 2 if knowledge is not None and code is not None else None


def compute_edit_metrics(eff, gen, locality, knowledge, code) -> EditMetrics:
    loc_reg, gen_reg_k, gen_reg_c = (
        compute_regression_rate(*pair) if pair is not None else None
        for pair in (locality, knowledge, code)
    )
    gen_reg = compute_gen_reg(gen_reg_k, gen_reg_c)
    return EditMetrics(eff, gen, loc_reg, gen_reg_k, gen_reg_c, gen_reg,
                       compute_h_score(eff, gen, loc_reg, gen_reg))


def compute_recovery(clean, perturbed, edited) -> float | None:
    gap = clean - perturbed
    return clip01((edited - perturbed) / gap) if gap > 0 else None


def compute_spearman_rho(scores, effects) -> float | None:
    if isinstance(scores, Mapping) and isinstance(effects, Mapping):
        keys = [key for key in scores if key in effects and effects[key] is not None]
        scores, effects = [scores[key] for key in keys], [effects[key] for key in keys]
    if len(scores) != len(effects):
        raise ValueError("Score and effect vectors must align")
    if len(set(scores)) < 2 or len(set(effects)) < 2:
        return None
    rho = float(spearmanr(scores, effects).statistic)
    return rho if math.isfinite(rho) else None


def compute_top_k_hit(selected_layer: int, effects: Mapping[int, float], fraction=0.2) -> bool | None:
    if not 0 < fraction <= 1:
        raise ValueError("fraction must fall in (0, 1]")
    values = sorted((v for v in effects.values() if v is not None), reverse=True)
    if not values or effects.get(selected_layer) is None:
        return None
    # Include layers tied at the cutoff.
    return effects[selected_layer] >= values[math.ceil(fraction * len(values)) - 1]


def compute_top_k_hit_adjusted(selected_layer: int, effects: Mapping[int, float], fraction=0.2):
    """Return (raw_hit, tie_split_hit, positive_hit, gap_to_best) avoiding zero-tie inflation."""
    if not 0 < fraction <= 1:
        raise ValueError("fraction must fall in (0, 1]")
    clean = {k: v for k, v in effects.items() if v is not None}
    if not clean or selected_layer not in clean:
        return None, None, None, None
    values = sorted(clean.values(), reverse=True)
    slots = math.ceil(fraction * len(values))
    cutoff = values[slots - 1]
    selected = clean[selected_layer]
    raw_hit = float(selected >= cutoff)
    above = sum(v > cutoff for v in values)
    tied = sum(v == cutoff for v in values)
    tie_split = 1.0 if selected > cutoff else ((slots - above) / tied if selected == cutoff else 0.0)
    best = values[0]
    positive_hit = float(selected > 0 and selected >= cutoff) if best > 0 else None
    return raw_hit, tie_split, positive_hit, best - selected


def compute_delta_swap(own, swapped) -> float | None:
    return own - swapped if own is not None and swapped is not None else None


def compute_avoidable_damage(selected_layer, efficacy, regression, tolerance=0.0) -> float | None:
    success, damage = efficacy.get(selected_layer), regression.get(selected_layer)
    if success is None or damage is None:
        return None
    comparable = [regression[layer] for layer, value in efficacy.items()
                  if value is not None and abs(value - success) <= tolerance
                  and regression.get(layer) is not None]
    return damage - min(comparable)


def compute_agreement_rate(selections: Sequence) -> float | None:
    """Mean exact agreement over unordered run pairs."""
    pairs = list(combinations(selections, 2))
    return sum(first == second for first, second in pairs) / len(pairs) if pairs else None


def compute_cost_ratio(localization_s, editing_s) -> float | None:
    total = localization_s + editing_s
    return localization_s / total if total > 0 else None


def compute_diagnostics(scores, profiles, selected_layer, *, swapped=None, selections=(),
                        localization_s=None, editing_s=None, tolerance=0.0) -> DiagnosticRecord:
    h_scores = {layer: record.h_score for layer, record in profiles.items()}
    efficacy = {layer: record.eff for layer, record in profiles.items()}
    locality = {layer: record.loc_reg for layer, record in profiles.items()}
    general = {layer: record.gen_reg for layer, record in profiles.items()}
    return DiagnosticRecord(
        score_effect_rho=compute_spearman_rho(scores, h_scores),
        score_gen_rho=compute_spearman_rho(scores, {k: v.gen for k, v in profiles.items()}),
        score_locality_rho=compute_spearman_rho(
            scores, {k: 1 - v if v is not None else None for k, v in locality.items()}
        ),
        top_20_hit=compute_top_k_hit(selected_layer, h_scores),
        delta_swap=compute_delta_swap(h_scores.get(selected_layer), swapped),
        avoidable_loc_damage=compute_avoidable_damage(selected_layer, efficacy, locality, tolerance),
        avoidable_gen_damage=compute_avoidable_damage(selected_layer, efficacy, general, tolerance),
        agreement=compute_agreement_rate(selections),
        loc_time_s=localization_s,
        cost_ratio=(compute_cost_ratio(localization_s, editing_s)
                    if localization_s is not None and editing_s is not None else None),
    )
