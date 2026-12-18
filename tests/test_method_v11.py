"""CPU unit and acceptance tests for Phase 11 (Method v3: SOA, SMTE, ROS, ECJF)."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from locweak.method_v11 import analyze_v11, observables_v11, panels, probes_v11, qp_solver, scores


def test_panel_disjointness_and_counts():
    assert len(panels.CAL_20_IDS) == 20
    assert len(panels.PILOT_20_IDS) == 20
    assert len(panels.FRESH_20_IDS) == 20
    assert len(panels.DEV_80_IDS) == 80
    assert len(panels.REP_60_IDS) == 60
    assert len(panels.REP_38_NON_DONOR_IDS) == 38
    assert set(panels.FRESH_20_IDS).isdisjoint(panels.CAL_20_IDS)
    assert set(panels.FRESH_20_IDS).isdisjoint(panels.PILOT_20_IDS)
    assert set(panels.FRESH_20_IDS).isdisjoint(panels.ROUND2_DONOR_IDS)
    assert set(panels.FRESH_20_IDS) | set(panels.REP_60_IDS) == set(panels.DEV_80_IDS)


def test_paraphrase_coverage_and_zero_exact_overlap():
    for cid, fact in panels.FACTS.items():
        ctx = probes_v11.contexts(fact)
        assert set(ctx) == {"bare", "prefix", "para"}
        assert fact.subject in ctx["bare"]
        assert fact.subject in ctx["prefix"]
        assert fact.subject in ctx["para"]
    audit = probes_v11.audit_overlap()
    assert audit["prefix"]["n"] == 120
    assert audit["para"]["n"] == 120
    assert audit["prefix"]["exact"] == []
    assert audit["para"]["exact"] == []


def test_negatives_strictly_cal20_only():
    cal_margins = {cid: 1.5 for cid in panels.CAL_20_IDS}
    for cid in panels.FRESH_20_IDS:
        negs = probes_v11.negatives(cid, cal_margins)
        assert len(negs) == 2
        assert all(d["source_id"] in panels.CAL_20_IDS for d in negs)
        assert all(d["margin"] > 0 for d in negs)
    # If all CAL20 fail base check, return empty list cleanly
    assert probes_v11.negatives(panels.FRESH_20_IDS[0], {cid: -0.5 for cid in panels.CAL_20_IDS}) == []


def test_soa_and_smte_exact_formulas():
    # Construct keys and gradients where non-subject amplifies along same direction:
    # SOA cosine = 1.0, while SMTE symmetric fidelity < 1.0!
    k = torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])  # tokens 0,1,2; subject span = (0,)
    g = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    d = torch.tensor([1.0, 0.0])
    a_val, diag = scores.soa(k, g, (0,), d)
    assert math.isclose(a_val, 1.0, rel_tol=1e-6)
    assert math.isclose(diag["bare_coupling"], 1.0, rel_tol=1e-6)
    assert math.isclose(diag["b_norm"], 6.0, rel_tol=1e-6)

    b, f_subj, f_ctrl = scores.transport(k, g, (0,), 3, d)
    # B^S = [1, 0], B = [6, 0] -> F = 2*(1*6)/(1 + 36) = 12/37 < 1
    assert math.isclose(f_subj, 12.0 / 37.0, rel_tol=1e-6)
    # Control span = last 1 non-subject token = [2] -> B^C = [3, 0] -> F = 2*18/(9+36) = 36/45 = 0.8
    assert math.isclose(f_ctrl, 0.8, rel_tol=1e-6)

    # Exact orthogonal non-subject component: B^S = [1, 0], B = [1, 1]
    g2 = torch.tensor([[1.0, 0.0], [0.0, 0.5], [0.0, 0.0]])
    a2, _ = scores.soa(k, g2, (0,), d)
    assert math.isclose(a2, 1.0 / math.sqrt(2.0), rel_tol=1e-6)
    _, f2, _ = scores.transport(k, g2, (0,), 3, d)
    assert math.isclose(f2, 2.0 / 3.0, rel_tol=1e-6)


def test_ros_low_rank_covariance_identity_and_radius():
    torch.manual_seed(0)
    keys = torch.randn(20, 3, 16)
    factor = scores.covariance_factor(keys)
    # Explicit full covariance matrix
    centered = (keys - keys.mean(1, keepdim=True)).reshape(-1, 16)
    sigma_hat = (centered.T @ centered) / len(centered)
    sigma_full = 0.9 * sigma_hat + 0.1 * (torch.trace(sigma_hat) / 16.0) * torch.eye(16)
    dual = torch.randn(16)
    expected_var = float(dual @ sigma_full @ dual)
    got_var = float(scores.variance(factor, dual))
    assert math.isclose(got_var, expected_var, rel_tol=1e-5)

    p_keys = torch.tensor([[2.0] + [0.0] * 15, [1.5] + [0.0] * 15, [1.8] + [0.0] * 15])
    n_keys = torch.tensor([[0.5] + [0.0] * 15, [-0.6] + [0.0] * 15])
    d_unit = torch.tensor([1.0] + [0.0] * 15)
    out, diag = scores.ros(p_keys, n_keys, d_unit, factor)
    # min(p) = 1.5, max(|n|) = 0.6 -> gap = 0.9
    assert math.isclose(out["ROS"], 0.9 / (2.0 * diag["sigma"]), rel_tol=1e-6)
    assert math.isclose(out["ROS-Isotropic"], 0.9 / 2.0, rel_tol=1e-6)
    assert math.isclose(out["ROS-SpilloverOnly"], -0.6, rel_tol=1e-6)


def test_qp_solver_exact_cases():
    # Already feasible -> cost 0
    c, w = qp_solver.solve_qp(np.array([[1.0, 0.0]]), np.array([0.5]))
    assert c == 0.0 and np.allclose(w, [0.0, 0.0])

    # Single active constraint: x >= 2 -> w = [2, 0], cost = 4
    c, w = qp_solver.solve_qp(np.array([[1.0, 0.0]]), np.array([-2.0]))
    assert math.isclose(c, 4.0, rel_tol=1e-7) and np.allclose(w, [2.0, 0.0])

    # Two orthogonal active constraints: x >= 1, y >= 2 -> w = [1, 2], cost = 5
    c, w = qp_solver.solve_qp(np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([-1.0, -2.0]))
    assert math.isclose(c, 5.0, rel_tol=1e-7) and np.allclose(w, [1.0, 2.0])

    # Redundant parallel constraint: x >= 1 and x >= 3 -> w = [3, 0], cost = 9
    c, w = qp_solver.solve_qp(np.array([[1.0, 0.0], [1.0, 0.0]]), np.array([-1.0, -3.0]))
    assert math.isclose(c, 9.0, rel_tol=1e-7) and np.allclose(w, [3.0, 0.0])

    # Conflicting infeasible: x >= 1 and -x >= 1
    c, w = qp_solver.solve_qp(np.array([[1.0, 0.0], [-1.0, 0.0]]), np.array([-1.0, -1.0]))
    assert math.isinf(c) and w is None

    # Preservation constraint active: x + y >= 2 and -y >= -0.5 (i.e. y <= 0.5)
    # Closest point to 0 with x + y >= 2 and y <= 0.5 is (1.5, 0.5), cost = 2.5
    c, w = qp_solver.solve_qp(np.array([[1.0, 1.0], [0.0, -1.0]]), np.array([-2.0, 0.5]))
    assert math.isclose(c, 2.5, rel_tol=1e-6) and np.allclose(w, [1.5, 0.5], atol=1e-6)


def test_ecjf_infeasible_and_feasible():
    g = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    b = np.array([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    margins = np.array([-1.0, -1.5, -0.5, 0.2])  # x>=1, x+y>=1.5, y>=0.5, y<=0.2 -> Full infeasible, Pos feasible!
    out, _ = scores.ecjf(g, b, margins, dual_norm=2.0, weight_norm=4.0)
    scale = (2.0 / 4.0) ** 2
    assert math.isclose(out["ECJF-Bare"], scale * 1.0, rel_tol=1e-6)
    assert out["ECJF-Pos"] is not None and out["ECJF-Pos"] >= scale * 1.25 - 1e-6
    assert out["ECJF-Full"] is None


def test_analyzer_synthetic_smoke():
    cells = [("m1", "rome"), ("m1", "alphaedit")]
    ids = panels.FRESH_20_IDS[:6]
    ranks = {c: [0, 1, 2, 3, 4] for c in cells}
    records, picks, truth = {}, {}, {}
    rng = np.random.default_rng(7)
    for c in cells:
        records[c] = {}
        picks[c] = {}
        truth[c] = {}
        for i in ids:
            layers = {}
            for l in ranks[c]:
                sc = {m: float(rng.normal()) for m in scores.METHODS}
                for m in scores.METHODS:
                    if m.startswith("ECJF-"):
                        sc[m] = abs(sc[m])
                layers[str(l)] = dict(scores=sc)
                h = float(rng.uniform(0.2, 0.9))
                truth[c][i, l] = dict(eff=1.0, gen=0.5, loc=0.9, kr=0.99, h_score=h)
            pk, fb = scores.select({int(k): v for k, v in layers.items()}, ranks[c])
            records[c][i] = dict(
                case_id=i, cal_rank=ranks[c], layers=layers, picks=pk, fallback=fb,
                n_neg=2, n_same_rel=1, base_margins=[-1.0, -1.0, -1.0, 0.5, 0.6],
                cal_margins={cid: 1.0 for cid in panels.CAL_20_IDS},
                times=dict(SOA=0.1, SMTE=0.2, ROS=0.05, ECJF=0.3), seconds=0.4,
                setup=dict(calibration_and_norms=1.0, duals=1.0, swapped_duals=1.0, n_pending=6),
            )
            picks[c][i] = {**pk, "Strong-Fixed": 0, "Dev-Modal Static": 1, "OpRank-Top2": 0, "OpRank-AllL": 2}
    res = analyze_v11.analyze(ids, records, ranks, picks, truth, draws=200)
    assert "macro" in res["tables"]
    assert set(res["methods"]) == set(scores.PRIMARY)
    md = analyze_v11.markdown(dict(panel="fresh20", draws=200, overlap=probes_v11.audit_overlap(), panels=dict(fresh20=res)))
    assert "SOA-Top4" in md and "ECJF-Full" in md
