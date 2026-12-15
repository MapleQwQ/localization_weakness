"""Subject-aligned inference for the frozen nine-test family."""

import numpy as np

from ..empirical.statistics import holm, paired_test
from .protocol import ALPHA, SEED


def holm_family(rows):
    if len(rows) != 9:
        raise ValueError("The primary Holm family requires nine tests")
    holm(rows, "p_holm")
    for row in rows:
        row["decision"] = "PASS" if row["p_holm"] <= ALPHA else "FAIL"
    return rows


def paired(name, delta, cells, draws):
    # Axis 0 is the six cells in fixed order. A sign belongs to a subject.
    result = paired_test(np.mean(delta, axis=0), draws)
    return dict(
        test=name,
        cell_effects=dict(zip(cells, np.mean(delta, axis=1), strict=True)),
        **result,
    )


def exact_units(values):
    """Convert binary floats to common integer units before permutation sums."""
    pairs = [float(x).as_integer_ratio() for x in values.flat]
    scale = max(b for _, b in pairs)
    ints = [a * (scale // b) for a, b in pairs]
    dtype = np.int64 if max(map(abs, ints)) * values.size * 2 < 2**63 else object
    return np.array(ints, dtype=dtype).reshape(values.shape)


def aligned_swap(matrices, picks, groups, ids, cells, draws):
    """matrices[c,i,j] is the executed outcome on i at subject j's pick in cell c."""
    values = np.asarray(matrices, float)
    picks, groups = np.asarray(picks), np.asarray(groups)
    n_cells, n = picks.shape
    if values.shape != (n_cells, n, n) or not np.isfinite(values).all():
        raise ValueError("Swap requires a complete aligned donor matrix")
    perm_rng, boot_rng = np.random.default_rng(SEED), np.random.default_rng(SEED)
    units = exact_units(values)
    perm_delta = np.zeros((draws - 1, n_cells), dtype=units.dtype)
    boots = np.zeros((draws, n_cells))
    effects, changed = np.zeros(n_cells), np.zeros(n_cells, int)
    counts, strata, eligible = {}, {}, []
    pairs = 0
    for label in np.unique(groups):
        ix = np.flatnonzero(groups == label)
        m = counts[str(label)] = len(ix)
        if m < 2:
            continue
        eligible.extend(ids[i] for i in ix)
        pairs += m * (m - 1)
        assigned = picks[:, ix]
        changes = (assigned[:, :, None] != assigned[:, None, :]).sum((1, 2))
        changed += changes
        strata[str(label)] = dict(
            changed_layer_pairs=dict(zip(cells, changes, strict=True)),
            distinct_picks={
                c: len(set(row)) for c, row in zip(cells, assigned, strict=True)
            },
        )
        y = values[:, ix][:, :, ix]
        diff = y.diagonal(axis1=1, axis2=2)[:, :, None] - y
        effects += diff.sum(axis=(1, 2)) / (m - 1)
        u = units[:, ix][:, :, ix]
        own = u.diagonal(axis1=1, axis2=2).sum(1)
        for start in range(0, draws, 256):
            b = min(256, draws - start)
            sample = boot_rng.integers(m, size=(b, m))
            counts_b = np.zeros((b, m), int)
            np.add.at(counts_b, (np.arange(b)[:, None], sample), 1)
            # Re-estimate donor frequencies in each bootstrap stratum, excluding the
            # recipient occurrence. Its diagonal contrast is identically zero.
            boots[start : start + b] += np.einsum(
                "bi,cij,bj->bc", counts_b, diff, counts_b, optimize=True
            ) / (m - 1)
            b = min(b, draws - 1 - start)
            if b:
                donors = perm_rng.permuted(np.tile(np.arange(m), (b, 1)), axis=1)
                perm_delta[start : start + b] += (
                    u[:, np.arange(m), donors].sum(-1).T - own
                )
    n = len(eligible)

    def estimate(total, bootstrap, null):
        return dict(
            mean=float(total / n) if n else None,
            ci95=np.quantile(bootstrap / n, [0.025, 0.975]).tolist() if n else None,
            p=(1 + int((null >= 0).sum())) / draws,
            n=n,
            degenerate_null=bool(np.all(null == 0)),
        )

    per_cell = {
        c: estimate(effects[i], boots[:, i], perm_delta[:, i])
        for i, c in enumerate(cells)
    }
    return dict(
        **estimate(effects.mean(), boots.mean(1), perm_delta.sum(1)),
        eligible_ids=eligible,
        relation_sizes=counts,
        ordered_donor_pairs=pairs,
        by_stratum=strata,
        distinct_picks={
            c: len(set(row[np.isin(ids, eligible)]))
            for c, row in zip(cells, picks, strict=True)
        },
        changed_layer_pairs=dict(zip(cells, changed, strict=True)),
        cells=per_cell,
        cell_effects={c: r["mean"] for c, r in per_cell.items()},
    )
