"""Phase 16 Freeze Verification Unit Tests.

Closes all 5 pre-registration blockers programmatically:
  1. Frozen ROS-Unit-AllL strict NaN/Inf/empty-support/negative-delivery rejection & tie-breaking.
  2. Strict data isolation via LocatorInput (impossible to leak target/paraphrase/locality/relation).
  3. Scale-matched operator specificity controls (exact bare delivery equality).
  4. Dev-100 cached parity with independent reviewer's 20-Bank Gen3 (All-20-Neg) check.
  5. Upstream-aligned r-ROME consistent denominator & residual math.
  6. Subject-keyed aggregation & row-shuffle invariance for bootstrap/sign-flip/Holm/permutation.
"""

from __future__ import annotations

from dataclasses import fields
import json
import math
import random

import numpy as np
import pytest
import torch

from locweak.dsv_prod.registry import ROOT
from locweak.editors.rome_editor import ROMEConfig
from locweak.phase16_eval.datasets import flatten_aliases, matches_any_alias, to_locator_input
from locweak.phase16_eval.r_rome_upstream import RROMEUpstreamEditor, extract_r_rome_dual, rewrite_key_consistent
from locweak.phase16_eval.ros_frozen import (
    FrozenContextFactor,
    LocatorInput,
    deterministic_bank_sample,
    gen3_contexts,
    plain_key_dual,
    random_delivery_matched_duals,
    ros_mid_radius_strict,
    ros_unit_radius_strict,
    scale_match_dual,
    score_layer_from_dual,
    select_best_layer_strict,
    shuffled_delivery_matched_duals,
)
from locweak.phase16_eval.stats import (
    aggregate_subject_means,
    align_by_subject,
    evaluate_claim_gates,
    holm_bonferroni,
    ordinary_stratum_permutation,
    stratified_paired_inference,
)


def test_strict_ros_rejects_nan_inf_nonpos_and_empty_support():
    # Rejects NaN/Inf anywhere in pos (not just pos[0])
    assert ros_unit_radius_strict([1.0, float("nan"), 0.9], 0.2, 0.1) is None
    assert ros_unit_radius_strict([1.0, float("inf"), 0.9], 0.2, 0.1) is None
    assert ros_unit_radius_strict([1.0, 0.9], float("nan"), 0.1) is None
    assert ros_unit_radius_strict([1.0, 0.9], 0.2, float("nan")) is None
    assert ros_unit_radius_strict([1.0, 0.9], 0.2, -0.01) is None
    # Rejects nonpositive bare delivery (no silent sign flip!)
    assert ros_unit_radius_strict([-1.0, -0.9, -0.95], 0.2, 0.1) is None
    assert ros_unit_radius_strict([0.0, 0.9, 0.95], 0.2, 0.1) is None
    assert ros_mid_radius_strict([1.0, float("nan")], 0.2, 0.1) is None

    # Empty support MUST NOT silently return L0
    dec_empty = select_best_layer_strict([None, float("nan"), None])
    assert dec_empty.selected_layer is None
    assert dec_empty.status == "no_valid_layer"
    assert dec_empty.n_valid_layers == 0

    # Ties broken deterministically by lowest layer index
    dec_tie = select_best_layer_strict([None, 1.5, 1.5, 1.0])
    assert dec_tie.selected_layer == 1
    assert dec_tie.status == "ok"
    assert dec_tie.tie_count == 1
    assert dec_tie.n_valid_layers == 3


def test_zero_variance_context_factor_marked_invalid():
    # Identical keys across contexts (mimics GPT-J L0 zero context variance)
    base = torch.randn(20, 1, 16)
    keys = base.expand(20, 3, 16).clone()
    cf = FrozenContextFactor.build(keys, alpha=0.1)
    assert cf.valid is False
    d = torch.randn(16)
    assert math.isnan(float(cf.sigma(d).item()))
    out = score_layer_from_dual(torch.randn(3, 16), d, cf)
    assert out["ros_unit"] is None

    # Nonfinite bank keys raise ValueError immediately
    bad = keys.clone()
    bad[0, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        FrozenContextFactor.build(bad)


def test_locator_input_strict_data_isolation():
    allowed_fields = {f.name for f in fields(LocatorInput)}
    assert allowed_fields == {"case_id", "subject", "prompt"}

    row = {
        "case_id": "test_1",
        "dataset": "wiki_cf",
        "subject": "Leonardo DiCaprio",
        "prompt": "The country of citizenship of Leonardo DiCaprio is",
        "target": "Syria",
        "original_target": "United States",
        "generalization_prompts": ["Leonardo DiCaprio is a citizen of"],
        "locality": [{"prompt": "Brad Pitt is a citizen of", "targets": ["United States"]}],
        "relation_id": "P27",
    }
    inp = to_locator_input(row)
    assert inp.case_id == "test_1"
    assert not hasattr(inp, "target")
    assert not hasattr(inp, "generalization_prompts")
    assert not hasattr(inp, "locality")
    assert not hasattr(inp, "relation_id")

    # Gen3 prefixes contain zero relation templates or target strings
    ctxs = gen3_contexts(inp.prompt)
    assert len(ctxs) == 3
    assert ctxs[0] == inp.prompt
    assert all("Syria" not in c and "United States" not in c for c in ctxs)


def test_scale_matched_operator_controls_exact_delivery():
    torch.manual_seed(42)
    k0 = torch.randn(64)
    d_own = torch.randn(64)
    target_del = 0.73  # mimics AlphaEdit under-unit bare delivery
    d_own = scale_match_dual(d_own, k0, target_del)
    assert math.isclose(float(torch.dot(d_own, k0)), target_del, rel_tol=1e-5)

    pk = plain_key_dual(k0, target_del)
    assert math.isclose(float(torch.dot(pk, k0)), target_del, rel_tol=1e-5)

    rands = random_delivery_matched_duals(k0, target_del, "gpt-j-6b", "alphaedit", "c1", 5)
    assert rands.shape == (3, 64)
    for r in rands:
        assert math.isclose(float(torch.dot(r, k0)), target_del, rel_tol=1e-4)

    shufs = shuffled_delivery_matched_duals(d_own, k0, target_del, "gpt-j-6b", "alphaedit", "c1", 5)
    assert shufs.shape == (3, 64)
    for s in shufs:
        assert math.isclose(float(torch.dot(s, k0)), target_del, rel_tol=1e-4)


def test_deterministic_bank_sample_disjoint_and_order_invariant():
    cands = [
        LocatorInput(case_id=f"id_{i}", subject=f"Ent{i}", prompt=f"Fact about Ent{i} is")
        for i in range(40)
    ]
    forbidden = {"ent0", "ent1", "ent2"}
    b1 = deterministic_bank_sample(cands, dataset_name="wiki_cf", forbidden_subjects=forbidden, size=20)
    rev = list(reversed(cands))
    b2 = deterministic_bank_sample(rev, dataset_name="wiki_cf", forbidden_subjects=forbidden, size=20)
    assert [x.case_id for x in b1] == [x.case_id for x in b2]
    assert len({x.subject.casefold() for x in b1}) == 20
    assert {x.subject.casefold() for x in b1}.isdisjoint(forbidden)


def test_upstream_r_rome_dual_and_flatten_aliases():
    torch.manual_seed(9)
    keys = torch.randn(3, 32)
    hp = ROMEConfig(mom2_adjustment=False)
    u, denom = rewrite_key_consistent(keys, 0, hp)
    d = extract_r_rome_dual(keys, 0, hp)
    assert float(denom) > 0
    assert math.isclose(float(torch.dot(d, keys.mean(0))), 1.0, rel_tol=1e-5)
    assert RROMEUpstreamEditor.name == "r-ROME"

    assert flatten_aliases([["Syrian pound", "SYP"], "Syrian pound"]) == ["Syrian pound", "SYP"]
    assert matches_any_alias("SYP is the currency", ["Syrian pound", "SYP"])
    assert not matches_any_alias("USD is the currency", ["Syrian pound", "SYP"])


def test_stats_row_shuffle_invariance_and_holm_and_permutation():
    rng = random.Random(123)
    rows_a = []
    rows_b = []
    for ds in ("wiki_cf", "wiki_recent", "zsre"):
        for cid in range(15):
            for model in ("gpt-j-6b", "llama3.1"):
                for ed in ("rome", "alphaedit"):
                    base = 0.5 + 0.01 * cid + (0.05 if ds == "zsre" else 0.0)
                    rows_a.append({"dataset": ds, "case_id": f"{ds}_{cid}", "model": model, "editor": ed, "h_score": base + 0.04})
                    rows_b.append({"dataset": ds, "case_id": f"{ds}_{cid}", "model": model, "editor": ed, "h_score": base})

    agg_a1 = aggregate_subject_means(rows_a)
    agg_b1 = aggregate_subject_means(rows_b)
    shuf_a = list(rows_a)
    shuf_b = list(rows_b)
    rng.shuffle(shuf_a)
    rng.shuffle(shuf_b)
    agg_a2 = aggregate_subject_means(shuf_a)
    agg_b2 = aggregate_subject_means(shuf_b)

    rec_a1 = [{"dataset": k[0], "case_id": k[1], "h_score": v} for k, v in agg_a1.items()]
    rec_b1 = [{"dataset": k[0], "case_id": k[1], "h_score": v} for k, v in agg_b1.items()]
    rec_a2 = [{"dataset": k[0], "case_id": k[1], "h_score": v} for k, v in agg_a2.items()]
    rec_b2 = [{"dataset": k[0], "case_id": k[1], "h_score": v} for k, v in agg_b2.items()]
    rng.shuffle(rec_a2)
    rng.shuffle(rec_b2)

    k1, a1, b1 = align_by_subject(rec_a1, rec_b1)
    k2, a2, b2 = align_by_subject(rec_a2, rec_b2)
    assert k1 == k2
    assert np.array_equal(a1, a2)
    assert np.array_equal(b1, b2)

    res1 = stratified_paired_inference(k1, a1, b1, strata=[k[0] for k in k1], draws=2000, seed=77)
    res2 = stratified_paired_inference(k2, a2, b2, strata=[k[0] for k in k2], draws=2000, seed=77)
    assert res1 == res2
    assert math.isclose(res1["delta"], 0.04, rel_tol=1e-9)

    adj = holm_bonferroni({"m1": 0.01, "m2": 0.04, "m3": 0.03})
    assert math.isclose(adj["m1"], 0.03)
    assert math.isclose(adj["m3"], 0.06)
    assert math.isclose(adj["m2"], 0.06)

    # Ordinary within-stratum permutation detects exact request matching
    subjs = [("ds", f"s{i}") for i in range(10)]
    strata = ["r1"] * 5 + ["r2"] * 5
    chosen = {sk: {("m", "e"): i} for i, sk in enumerate(subjs)}
    ep = {(sk, ("m", "e"), l): (1.0 if l == i else 0.0) for i, sk in enumerate(subjs) for l in range(10)}
    perm = ordinary_stratum_permutation(subjs, strata, chosen, ep, draws=500, seed=11)
    assert perm["observed_mean"] == 1.0
    assert perm["matching_gain"] > 0.5
    assert perm["p_one_sided"] < 0.01

    # Claim withdrawal check
    fail = {"delta": 0.01, "ci95": [-0.01, 0.03], "p_two_sided": 0.2, "noninferior": True}
    ok = {"delta": 0.05, "ci95": [0.02, 0.08], "p_two_sided": 0.001, "noninferior": True}
    gates = evaluate_claim_gates(
        primary_vs_sf=fail,
        lomo_vs_sf={"no_gptj": fail, "no_llama": ok},
        vs_plain_key=ok,
        vs_swapped_unit=ok,
        vs_diag=fail,
        vs_iso_trace=fail,
        vs_noneg=fail,
        kr_vs_sf=ok,
        loc_vs_sf=ok,
    )
    assert gates.primary_superiority_sf is False
    assert gates.operator_direction_specificity is True
    assert gates.offdiag_covariance_necessity is False
    assert gates.knowledge_preservation_guardrails is True


def test_dev100_cached_parity_all20_neg():
    """Verify frozen ros_unit_radius_strict matches Phase 15 reviewer's exact 20-Bank Gen3 (All-20-Neg) check."""
    rv_dir = ROOT / "results/phase11_method_v3/ros_verify"
    if not rv_dir.exists():
        pytest.skip("Phase 11 ros_verify cache not present")
    from locweak.phase14 import dev100 as d14
    from locweak.phase14 import common as cm

    panel = d14.load()
    ids = list(panel.ids)
    cells = (("JR", "gpt-j-6b", "rome"), ("JA", "gpt-j-6b", "alphaedit"),
             ("LR", "llama3.1", "rome"), ("LA", "llama3.1", "alphaedit"),
             ("QR", "qwen3-8B", "rome"), ("QA", "qwen3-8B", "alphaedit"))
    h_idx = cm.OUTCOMES.index("H")
    cell_means = []
    for cell, tag, ed in cells:
        rows = {}
        with (rv_dir / f"{tag}_{ed}.jsonl").open() as fh:
            for line in fh:
                r = json.loads(line)
                rows[r["case_id"]] = r
        picks = []
        for cid in ids:
            r = rows[cid]
            depth = len(r["layers"])
            sc = []
            for l in range(depth):
                ld = r["layers"][str(l)]
                pos_g3 = [ld["pos"][0], ld["pos"][1], ld["pos"][2]]
                b_all20 = max(abs(float(x)) for x in ld["neg_all20_abs"])
                sc.append(ros_unit_radius_strict(pos_g3, ld["sigma_gen3"], b_all20))
            dec = select_best_layer_strict(sc)
            assert dec.status == "ok" and dec.selected_layer is not None
            picks.append(dec.selected_layer)
        hs = [panel.y[cell][i, picks[i], h_idx] for i in range(len(ids))]
        cell_means.append(float(np.mean(hs)))
    macro = float(np.mean(cell_means))
    # Exact parity with Phase 15 independent reviewer's 20-Bank Gen3 (All-20-Neg) replay (0.663829)
    assert math.isclose(macro, 0.663829, abs_tol=1e-5), f"Unexpected Dev-100 parity macro H: {macro}"
