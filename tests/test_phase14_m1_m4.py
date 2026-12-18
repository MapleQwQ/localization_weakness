"""Synthetic checks only. No experiment caches required."""

from itertools import permutations

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from locweak.phase14 import m1_continuity as m1
from locweak.phase14 import m2_robustness as m2
from locweak.phase14 import m3_smoothing as m3
from locweak.phase14 import m4_editor_cond as m4
from locweak.phase14.common import Inference, holm, loso, pick


@pytest.mark.parametrize("length", [28, 32, 36])
def test_m1_centering_exact_null_and_noise(length):
    x = np.random.default_rng(14).normal(size=(4000, length))
    r = loso(x)
    assert_allclose(r.mean(1), 0, atol=1e-14)
    a, b = np.triu_indices(length, 1)
    c = (r[:, a] * r[:, b]).mean() / (r * r).mean()
    assert_allclose(c, m1.finite_null(length), atol=1e-14)
    num, den = m1.terms(r)
    curve = num.mean(0) / den.mean()
    assert np.max(np.abs(curve - c)) < 0.014
    assert abs(curve[0] - curve[7:].mean()) < 0.014
    raw, den = m1.terms(x)
    assert np.max(np.abs(raw.mean(0) / den.mean())) < 0.014


def test_m1_synchronized_orders_and_relations():
    x = np.random.default_rng(1).normal(size=(12, 28, 2))
    r = loso(x)
    for null in m1.order_null([r, r], 500):
        assert_allclose(null[0], null[1])
        assert_allclose(null.mean((0, 1)), m1.finite_null(28), atol=0.028)
    rel = np.array([0] * 9 + [1, 1, 2])
    z = loso(x, rel)
    assert np.isnan(z[-1]).all()
    assert_allclose(z[9], (x[9] - x[10]) - (x[9] - x[10]).mean(0))
    assert np.isnan(loso(x, rel, 3)[9:]).all()


def test_m1_denominator_and_pair_enumeration():
    x = np.random.default_rng(42).normal(size=(6, 16, 1))
    x[0] = 0
    table = m1.curves(x)
    assert table["pairs_ge_8"] == 36
    assert_allclose(table["zero_variance"], 1 / 6)
    expected = (x[:, :-12] * x[:, 12:]).sum() / 4 / ((x * x).sum() / 16)
    assert_allclose(table["C"][-1], expected)


def test_m2_no_leakage_and_plateau_signal():
    rng = np.random.default_rng(14)
    ids = list(map(str, range(160)))
    fold = m2.folds(ids)
    assert set(fold) == set(range(5))
    assert_array_equal(m2.folds(ids[::-1]), fold[::-1])
    s = rng.uniform(size=(len(ids), 20))
    n = np.minimum(*m3.neighbors(s))
    y = np.stack(
        (np.nan_to_num(n) + 0.3 * s, np.broadcast_to(np.sin(np.arange(20)), s.shape)),
        axis=2,
    )
    rel = np.arange(len(ids)) % 6
    fit = m2.crossfit(s, n, y, ids, rel)
    b, z = fit["percentile"]
    num, den = m2.moments(fit["i"], b, z, len(ids))
    beta = num.sum(0) / den.sum(0)
    assert beta[0] > 0.6 and abs(beta[1]) < 0.001
    inference = Inference(len(ids), 500).ratios(num[None], den[None])
    assert inference[0]["ci95"][0] > 0.6
    assert inference[1]["ci95"][0] < 0 < inference[1]["ci95"][1]
    # Perturb every other subject in the same validation fold, preserving the focal row.
    change = fold == fold[0]
    change[0] = False
    s[change] += 50
    y[change] -= 27
    other = m2.crossfit(s, np.minimum(*m3.neighbors(s)), y, ids, rel)
    focal = fit["i"] == 0
    for k in ("a", "b"):
        assert_array_equal(fit[k][focal], other[k][focal])
    for k in ("percentile", "raw_units", "request_FE"):
        for x, v in zip(fit[k], other[k], strict=True):
            assert_allclose(x[focal], v[focal], atol=1e-12)


def test_m2_boundary_autopsy():
    s = np.array([[9, 1, 7, 7, 6], [0, 1, 2, 3, 4]], float)
    y = m2.targets(np.random.default_rng(4).random((2, 5, 5)))
    r, d, m = m2.switch_table(s, y)
    assert r["exit"]["n"] == 1
    assert_allclose(r["overall"], d[m].mean(0) * r["rate"])
    assert_allclose(y[:, 0, 6], y[:, 1, 0])


@pytest.mark.parametrize("case", [0, 677])
def test_m3_degree_and_path_seed(case):
    n = 28
    for seed in range(10):
        order = m3.path(n, seed, case)
        expected = np.random.default_rng([14, seed, n, case]).permutation(
            np.arange(1, n - 1)
        )
        assert_array_equal(order, np.r_[0, expected, n - 1])
        assert_array_equal(
            np.bincount(np.r_[order[:-1], order[1:]]), [1] + [2] * (n - 2) + [1]
        )
        assert np.all(abs(np.diff(m3.path(n, seed, case, True))) >= 2)
        valid = np.arange(n) % 5 != 0

        def degrees(p, valid=valid):
            flags = np.pad(valid[p].astype(int), 1)
            return (flags[:-2] + flags[2:])[p.argsort()]

        assert_array_equal(degrees(m3.effective(order, valid)), degrees(np.arange(n)))


def test_m3_signed_smoothing_no_compression_and_ties():
    x = np.array([[-3, 1, np.nan, 2, 6], [2, 2, np.nan, 1, 1]], dtype=np.float32)
    assert_allclose(m3.translate(x), [[0, 4, np.nan, 5, 9], x[1]])
    assert m3.geo(x).dtype == np.float64
    assert_allclose(m3.geo(x)[0], [0, 0, np.nan, 5, np.sqrt(45)])
    assert_array_equal(pick(m3.geo(x)), [4, 0])
    order = np.array([[[0, 2, 1, 3, 4]]])
    shuffled = m3.graph_scores(x, order)
    assert_allclose(shuffled[0, :, 1], m3.geo(x[:, order[0, 0]])[:, 2])


def test_m3_switch_identity_and_m4_static_decomposition():
    y = np.random.default_rng(7).normal(size=(8, 20))
    p, q = np.arange(8), np.arange(8)[::-1]
    rel = np.arange(8) % 3
    component = m4.swap_components(y, p, q, rel)
    for j, g in ((1, None), (3, rel)):
        total, depth, res = m3.decomposition(y, p, q, g).T
        assert_allclose(total, depth + res)
        assert_allclose(component[:, 0], component[:, j] + component[:, j + 1])
        assert_allclose(res, -component[:, j + 1])
        others = np.arange(1, 8) if g is None else [3, 6]
        assert_allclose(depth[0], (y[others, 7] - y[others, 0]).mean())


def test_m4_assignment_is_exact_optimum_and_handles_infeasible_blocks():
    s = np.array([[9, 8, 0], [8, 2, 0], [8, 3, 0], [6, 8, 9]], float)
    p = m4.assign(s, [2, 1, 1])
    assert_array_equal(np.bincount(p), [2, 1, 1])

    def score(q):
        return s[np.arange(4), q].sum()

    assert score(p) == max(score(q) for q in permutations([0, 0, 1, 2]))
    t = s.copy()
    t[:2, 1] = np.nan
    ps, failures = m4.matched(s, t, np.array([0, 1, 0, 2]), np.array([1, 1, 2, 2]))
    assert failures[0]["block"] == 1
    assert (ps[:, :2] == -1).all()
    for row in ps:
        assert_array_equal(np.sort(row[2:]), [0, 2])
    assert_allclose(
        m4.percentile(np.array([[1.0], [1.0], [4.0]]))[:, 0], [0.25, 0.25, 1]
    )


def test_m4_fixed_swap_and_loo():
    rel = np.array([0, 0, 0, 1, 1, 2])
    y = np.eye(6)
    for p, v in ((np.zeros(6, int), 0), (np.arange(6), 1)):
        empirical, loo, draws = m4.dswap(y, p, rel)
        assert np.isnan(loo[-1])
        assert_array_equal(loo[:-1], v)
        assert_allclose(empirical[:-1].mean(), draws.mean())
        if v == 0:
            assert_array_equal(draws, 0)
        else:
            assert_allclose(draws.mean(), 0.6, atol=0.04)


def test_m4_auc_ignores_outcome_ties_and_halves_score_ties():
    result = m4.association(np.array([[1, 1, 2, np.nan]]), np.array([[0, 1, 1, 9]]))
    assert_allclose(result[0], [0.5, 0.75])


def test_cluster_ratios_correction_and_holm():
    inf = Inference(8, 1000)
    a = np.random.default_rng(8).normal(size=(2, 8, 1))
    b = np.abs(a) + 0.1
    r = inf.ratios(a, b)[0]
    boot = np.stack(
        [(inf.counts @ x) / (inf.counts @ y) for x, y in zip(a, b, strict=True)]
    )
    assert_allclose(r["ci95"], np.percentile(boot.mean(0), [2.5, 97.5]))
    assert inf.one([a[0, :, 0], -a[0, :, 0]])["p_sign_flip"] == 1
    assert holm({"a": 0.02, "b": 0.001, "c": 0.025, "d": 0.5}) == {
        "a": 0.06,
        "b": 0.004,
        "c": 0.06,
        "d": 0.5,
    }


def test_m4_constant_score_profile_has_no_residual_ranking():
    x = np.zeros((100, 28))
    x[:, 3] = 1
    r = loso(x)
    assert_array_equal(r, 0)
    rho, auc = m4.association(r, np.random.default_rng(1).normal(size=x.shape)).T
    assert np.isnan(rho).all()
    assert_array_equal(auc, 0.5)


def test_m3_graph_averaging_is_subject_first_and_uses_physical_ties():
    s = np.array([[0.0, 2.0, 1.0, 2.0, 2.0, 0.0], [1.0, 4.0, 3.0, 3.0, 2.0, 0.0]])
    y = np.arange(12).reshape(2, 6, 1)
    orders = np.array([[m3.path(6, j)] for j in range(5)])
    values, graphs = m3.graph_table(y, s, {m3.FIX: orders})
    expected = []
    for (order,) in orders:
        z = m3.geo(s[:, order])[:, np.argsort(order)]
        expected.append(y[np.arange(2), pick(z)])
    assert_allclose(values[m3.FIX], np.mean(expected, axis=0))
    assert_allclose(graphs[m3.FIX], np.mean(expected, axis=1))


def test_m2_training_ecdf_is_layer_specific_with_ties():
    data = np.array([[1.0], [1.0], [2.0], [3.0], [1.0], [2.0]])
    layers = np.array([1, 1, 1, 1, 2, 2])
    train = np.array([True, True, True, False, False, True])
    assert_allclose(
        m2.percentiles(data, layers, train)[:, 0], [2 / 3, 2 / 3, 1, 1, 0, 1]
    )
