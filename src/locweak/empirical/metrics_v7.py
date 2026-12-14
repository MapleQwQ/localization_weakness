"""Request-level effectiveness and base-correct retention estimands."""

import math


def compute_empirical_h(eff, gen, loc, kr) -> float | None:
    terms = (eff, gen, loc, kr)
    if any(x is None or not math.isfinite(x) for x in terms):
        return None
    if min(terms) <= 0:
        return 0.0
    return 4 / sum(1 / min(1.0, x) for x in terms)


def retention_rate(base_correct_mask, post_correct_mask) -> float | None:
    retained = [post for base, post in zip(base_correct_mask, post_correct_mask, strict=True) if base]
    return sum(retained) / len(retained) if retained else None
