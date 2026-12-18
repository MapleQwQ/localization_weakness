"""Unit tests for Phase 15 ROS-Unit-AllL math, r-ROME symmetry, and data isolation."""

from __future__ import annotations

import math

import numpy as np
import torch

from locweak.dsv_prod.bank import WIKIBANK48
from locweak.method_v11.panels import CAL_20_IDS, DEV_80_IDS, FACTS, PILOT_20_IDS
from locweak.phase15_ros.core import (
    ContextFactor,
    orient_positive,
    plain_key_dual,
    random_unit_duals,
    ros_mid_radius,
    ros_unit_nodenom,
    ros_unit_radius,
    select_best_layer,
    shuffled_duals,
)
from locweak.phase15_ros.r_rome_editor import extract_r_rome_dual, rewrite_key_consistent
from locweak.editors.rome_editor import ROMEConfig


def test_ros_unit_closed_form_and_scale_sensitivity():
    # Under unit scale, a=0.9, b=0.1, sigma=0.2 -> min(0.4, 0.4) / 0.2 = 2.0
    assert math.isclose(ros_unit_radius([1.0, 0.9, 0.95], 0.2, 0.1), 2.0, rel_tol=1e-9)
    # Under-delivering layer a=0.2, b=0.02, sigma=0.01 -> ROS-Mid explodes (+9.0), ROS-Unit rejects (-30.0)
    r_mid = ros_mid_radius([0.25, 0.2, 0.22], 0.01, 0.02)
    r_unit = ros_unit_radius([0.25, 0.2, 0.22], 0.01, 0.02)
    assert r_mid > 0 and r_unit < 0
    # Scaling (pos, neg, sigma) by c=0.1 leaves ROS-Mid IDENTICAL but breaks ROS-Unit!
    r_mid_scaled = ros_mid_radius([0.1, 0.09, 0.095], 0.02, 0.01)
    r_mid_orig = ros_mid_radius([1.0, 0.9, 0.95], 0.2, 0.1)
    assert math.isclose(r_mid_scaled, r_mid_orig, rel_tol=1e-9)
    assert ros_unit_radius([0.1, 0.09, 0.095], 0.02, 0.1 * 0.1) < 0
    # Spillover-heavy layer b=0.6 -> negative margin (-0.1 / sigma)
    assert math.isclose(ros_unit_radius([1.0, 0.95], 0.2, 0.6), -0.5, rel_tol=1e-9)
    # No-neg reduces to (a - 0.5) / sigma
    assert math.isclose(ros_unit_radius([1.0, 0.8], 0.2, None), 1.5, rel_tol=1e-9)
    assert math.isclose(ros_unit_nodenom([1.0, 0.8], 0.3), 0.2, rel_tol=1e-9)
    # Invalid bare <= 0 or sigma <= 0 returns None
    assert ros_unit_radius([0.0, 0.8], 0.2, 0.1) is None
    assert ros_unit_radius([-1.0, 0.8], 0.2, 0.1) is None
    assert ros_unit_radius([1.0, 0.8], 0.0, 0.1) is None


def test_context_factor_shrinkage_and_batch_parity():
    torch.manual_seed(0)
    keys = torch.randn(12, 3, 16)
    cf = ContextFactor.build(keys, alpha=0.1)
    # Verify exact quadratic form matches explicit Sigma matrix
    centered = (keys - keys.mean(1, keepdim=True)).flatten(0, 1)
    s_hat = (centered.T @ centered) / centered.size(0)
    sigma_mat = 0.9 * s_hat + 0.1 * (torch.trace(s_hat) / 16.0) * torch.eye(16)
    d = torch.randn(16)
    expected = float((d @ sigma_mat @ d).sqrt())
    assert math.isclose(float(cf.sigma(d)), expected, rel_tol=1e-5)
    # Batch parity
    D = torch.randn(5, 16)
    batch_s = cf.sigma(D)
    for k in range(5):
        assert math.isclose(float(batch_s[k]), float(cf.sigma(D[k])), rel_tol=1e-5)
    # Controls
    ctrls = cf.sigma_controls(d)
    assert math.isclose(float(ctrls["iso_raw"]), float(d.norm()), rel_tol=1e-6)
    assert math.isclose(float(ctrls["diag"]), float((d.square() @ torch.diag(sigma_mat)).sqrt()), rel_tol=1e-5)


def test_operator_specificity_controls():
    torch.manual_seed(7)
    k0 = torch.randn(32)
    dk = plain_key_dual(k0)
    assert math.isclose(float(torch.dot(dk, k0)), 1.0, rel_tol=1e-5)
    dr = random_unit_duals(k0, "gpt-j-6b", "rome", "123", 5)
    assert dr.shape == (5, 32)
    for r in dr:
        assert math.isclose(float(torch.dot(r, k0)), 1.0, rel_tol=1e-4)
    d = torch.randn(32)
    ds = shuffled_duals(d, "gpt-j-6b", "rome", "123", 5)
    for s in ds:
        assert math.isclose(float(s.norm()), float(d.norm()), rel_tol=1e-5)


def test_r_rome_consistent_denominator_exact():
    torch.manual_seed(11)
    keys = torch.randn(3, 16)
    hp = ROMEConfig(mom2_adjustment=False)
    u, denom = rewrite_key_consistent(keys, 0, hp)
    k_avg = keys.mean(0)
    assert denom > 0
    assert math.isclose(float(torch.dot(k_avg, u)), float(denom), rel_tol=1e-6)
    d = extract_r_rome_dual(keys, 0, hp)
    assert math.isclose(float(torch.dot(d, k_avg)), 1.0, rel_tol=1e-5)


def test_wikibank48_disjoint_from_dev100_and_cal20():
    dev_cal_ids = set(CAL_20_IDS) | set(DEV_80_IDS) | set(PILOT_20_IDS)
    assert len(dev_cal_ids) == 120
    fact_subjects = {FACTS[i].subject.casefold().strip() for i in dev_cal_ids}
    bank_subjects = {s.casefold().strip() for s, _ in WIKIBANK48}
    assert fact_subjects.isdisjoint(bank_subjects), f"Overlap: {fact_subjects & bank_subjects}"


def test_orient_and_select_best():
    assert orient_positive([-1.0, -0.8, 0.2]) == [1.0, 0.8, -0.2]
    assert orient_positive([1.0, 0.8, -0.2]) == [1.0, 0.8, -0.2]
    assert select_best_layer([None, -2.0, 1.5, 1.5, float("nan")]) == 2
    assert select_best_layer([None, float("nan")]) == 0
