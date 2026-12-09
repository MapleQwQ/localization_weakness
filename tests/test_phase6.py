"""CPU-only factorial replay, assignment inference, official probes and serving costs."""

from pathlib import Path
import sys

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from test_tiny_e2e import small_tokenizer
from phase4_dinm_parity import parity
from phase6_common import GAIN, H, METRICS, NO_KL, PAIR, R5, SMOOTH, WIT, read
from phase6_endpoints import parity as endpoint_parity
from run_phase6_p61_rq1_ledger import analyze as ledger
from run_phase6_p62_rq2_mechanisms import analyze as mechanisms
from run_phase6_p63_layer_swaps import analyze as swaps
from locweak.editors.dinm_official import DINMOfficialEditor
from locweak.locators.fper_loc import FPERLocator
from locweak.phase6_utils import (
    amortized_cost_table,
    compute_conditional_layer_swap,
    holm_adjust,
    paired_sign_randomization_p,
    select_witnessed_no_kl,
    solve_crossover,
    within_request_spearman,
)
from locweak.types import EditRequest, LocalizationResult


@pytest.fixture
def tiny():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    tok = small_tokenizer()
    net = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(tok),
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    ).eval()
    return (
        net,
        tok,
        EditRequest(
            "a", "safety", "The capital of Spain is", "Madrid", "London", locality=(("red", "blue green"),)
        ),
    )


@pytest.mark.parametrize("steps", [False, True, 0, -1, 3.0, "3", None])
def test_official_invalid_steps(steps):
    with pytest.raises(ValueError, match="positive integer"):
        DINMOfficialEditor(steps=steps)


@pytest.mark.parametrize("steps", [3, 10])
def test_official_upstream_tiny_parity(tiny, steps):
    net, tok, req = tiny
    editor = DINMOfficialEditor() if steps == 10 else DINMOfficialEditor(steps)
    assert editor.config(net, LocalizationResult("key", (0,)))["steps"] == steps
    fixture = parity(net, tok, req, 0, steps=steps)
    assert fixture["weight_equal"] and fixture["steps"] == steps and fixture["benign_kl_detached"]


def test_official_external_kl_and_restoration(tiny):
    net, tok, req = tiny

    class Bank:
        def compute_kl(self, model):
            return 0.25

    locator = FPERLocator(DINMOfficialEditor(), Bank(), score_mode="smooth")
    assert (locator.T_steps, locator.m_steps, locator._short_editor().options["steps"]) == (10, 3, 3)
    with pytest.raises(ValueError, match="accelerate=False"):
        FPERLocator(DINMOfficialEditor(), Bank(), accelerate=True)
    initial = {k: p.clone() for k, p in net.named_parameters()}
    r = locator.evaluate_layer(net, tok, req, 0)
    assert r["K"] == 0.25 and r["G"] == r["base_loss"] - r["new_loss"]
    assert r["score_smooth"] == max(r["G"], 0) / (1 + 0.25 / 0.02)
    assert r["steps_run"] == 3 and all(torch.equal(p, initial[k]) for k, p in net.named_parameters())


def test_no_kl_ranking_plateau_and_abstention():
    gains = dict(enumerate([1, 1, 0.5, 0.49, 0, -1, 0, 0]))
    flips = dict.fromkeys(gains, 0)
    p = dict(valid_witness_count=2, flips=flips, smooth_profile=dict(per_layer_G=gains, per_layer_K={}))
    for kl in (np.linspace(0, 2, 8), np.arange(8)[::-1], [1e8] * 8):
        p["smooth_profile"]["per_layer_K"] = dict(enumerate(kl))
        flips.update({0: 0, 1: 0, 2: 0})
        assert select_witnessed_no_kl(p) == 0
        flips[0] = 1
        assert select_witnessed_no_kl(p) == 1
        flips[1] = 1
        assert select_witnessed_no_kl(p) == 2
        flips[2] = 1
        assert select_witnessed_no_kl(p) == 0
    gains[3] = 2.01
    assert select_witnessed_no_kl(p) == 3
    p["valid_witness_count"] = 0
    flips[3] = 1
    assert select_witnessed_no_kl(p) == 3
    p["smooth_profile"]["per_layer_G"] = {k: 1e-6 for k in gains}
    assert select_witnessed_no_kl(p) is None


def test_swap_constant_and_off_diagonal_bootstrap():
    y = np.array([[1.0, 2.0], [2.0, 5.0], [3.0, 7.0]])
    picks = [0, 1, 0]
    constant = compute_conditional_layer_swap(y, [1] * 3, n_boot=200, n_perm=99)
    assert constant["delta_match"] == 0.0 and constant["ci95"] == [0.0, 0.0]
    assert constant["eq_supported"] and constant["p_one_sided"] == 1.0

    def literal(ix):
        return np.mean(
            [
                y[i, picks[i]] - np.mean([y[i, picks[j]] for b, j in enumerate(ix) if b != a])
                for a, i in enumerate(ix)
            ]
        )

    result = compute_conditional_layer_swap(y, picks, n_boot=200, n_perm=99)
    assert result["delta_match"] == pytest.approx((-0.5 + 3 - 2) / 3)
    assert result["fraction_changing_layer"] == pytest.approx(4 / 6)
    draws = np.random.default_rng(42).integers(3, size=(200, 3))
    np.testing.assert_allclose(result["ci95"], np.quantile([literal(ix) for ix in draws], [0.025, 0.975]))
    assert 0.01 <= result["p_one_sided"] <= 1
    assert result == compute_conditional_layer_swap(y, picks, n_boot=200, n_perm=99)


def test_swap_direction_selects_inclusive_tail():
    picks = list(range(6))
    damage = 1.0 - np.eye(len(picks))
    params = dict(n_perm=999, n_boot=100)
    lower = compute_conditional_layer_swap(damage, picks, direction="lower", **params)
    higher = compute_conditional_layer_swap(damage, picks, direction="higher", **params)
    assert lower["direction"] == "lower" and higher["direction"] == "higher"
    assert lower["delta_match"] == higher["delta_match"] == -1.0
    assert lower["ci95"] == higher["ci95"]
    assert lower["p_one_sided"] <= 0.05 and higher["p_one_sided"] == 1.0
    tied = compute_conditional_layer_swap(damage, [0] * 6, direction="lower", **params)
    assert tied["p_one_sided"] == 1.0
    with pytest.raises(ValueError, match="direction"):
        compute_conditional_layer_swap(damage, picks, direction="two-sided", **params)


def test_cross_session_endpoint_parity():
    metrics = dict.fromkeys(METRICS, 0.0)
    step = dict(loss=0.3, benign_kl=0.0, kl_requires_grad=False)
    expected = dict(metrics=metrics, metrics_160=metrics, delta_l2=1.0, steps=1, trace=[step])
    actual = dict(
        expected,
        weight_restored=True,
        delta_l2=1.0 + 1e-7,
        trace=[dict(step, loss=0.3 + 2e-7, benign_kl=1e-7)],
    )
    delta = endpoint_parity(actual, expected)
    assert delta["delta_l2_abs_diff"] == abs(actual["delta_l2"] - expected["delta_l2"])
    assert delta["max_trace_abs_diff"] == abs(actual["trace"][0]["loss"] - step["loss"])
    for field in ("metrics", "metrics_160"):
        with pytest.raises(ValueError, match=field):
            endpoint_parity(dict(actual, **{field: dict(metrics, Eff=1e-7)}), expected)
    for update, field in [
        (dict(delta_l2=1.01), "delta_l2"),
        (dict(steps=2), "steps"),
        (dict(trace=[]), "trace length"),
        (dict(trace=[dict(step, kl_requires_grad=True)]), "structure"),
        (dict(trace=[dict(step, benign_kl=0.01)]), "benign_kl"),
    ]:
        with pytest.raises(ValueError, match=field):
            endpoint_parity(dict(actual, **update), expected)


def test_archived_official_development_parity(monkeypatch):
    import run_phase6_p64_official_dinm as official
    from types import SimpleNamespace

    tag = PAIR[0]
    archive = read(official.R4 / "e2_editor_dependence/parity" / (tag + ".json"))
    records = {
        r["case_id"]: dict(r, initial_loss=r["initial_loss"] + 1e-7, delta_l2=r["delta_l2"] + 1e-7)
        for r in archive
    }
    monkeypatch.setattr(official.assets, "safeedit_dev", lambda: [SimpleNamespace(id=i) for i in records])
    monkeypatch.setattr(official, "upstream_parity", lambda net, tok, r, l, *, steps: dict(records[r.id]))
    reports = official.upstream(tag, None, None)
    for r, old in zip(reports["10"], archive, strict=True):
        assert r["initial_loss_abs_diff"] == abs(r["initial_loss"] - old["initial_loss"])
        assert r["delta_l2_abs_diff"] == abs(r["delta_l2"] - old["delta_l2"])
    records[archive[0]["case_id"]]["steps"] -= 1
    with pytest.raises(ValueError, match="steps"):
        official.upstream(tag, None, None)


def test_spearman_uses_tied_average_ranks_and_drops_constants():
    x = [[1, 1, 3], [1, 1, 1], [1, 2, 3]]
    y = [[1, 2, 3], [3, 2, 1], [3, 2, 1]]
    r = within_request_spearman(x, y)
    assert r["n_defined"] == 2 and r["n_total"] == 3
    assert r["mean_rho"] == pytest.approx((np.sqrt(3) / 2 - 1) / 2)
    assert r["ci95"] == pytest.approx([-1, np.sqrt(3) / 2])
    assert within_request_spearman([[2, 2]], [[1, 2]])["ci95"] is None


def test_costs_and_randomization():
    arms = read(R5 / "p53_deployment/qwen3-14B/model_summary.json")["report"]["safety"]["arms"]
    a, b = arms["MLP old/new gradient-dot baseline"], arms["Online Smooth F-PER"]
    r = solve_crossover(a["setup_s"], a["edit_s"] + a["hot_s"], b["setup_s"], b["hot_s"] + b["edit_s"])
    assert r["N_star"] == pytest.approx(22.496, abs=0.001) and r["first_integer"] == 23
    assert solve_crossover(5, 1, 1, 3)["first_integer"] == 3
    assert solve_crossover(0, 1, 0, 2)["status"] == "always_cheaper"
    assert solve_crossover(1, 2, 1, 2)["status"] == "tie"
    costs = amortized_cost_table(30, 3, 2, n_observed=30)
    assert [c["T_bar"] for c in costs] == [35, 11, 6, 5.3]
    assert [c["is_projection"] for c in costs] == [False, False, False, True]
    assert holm_adjust([0.03, 0.01, 0.8]) == pytest.approx([0.06, 0.03, 0.8])
    assert paired_sign_randomization_p([1, 1, 1]) == 0.25


def test_full_cpu_archive_replay():
    l, r, s = ledger(), mechanisms(), swaps()
    assert r["audit"] == dict(
        full_key_endpoints=784, restored=784, finite_full_gains=784, archived_picks_reproduced=196
    )
    for t in PAIR:
        p = r["models"][t]
        assert p["oracle"]["max_abs_residual"] < 1e-12 and p["oracle"]["n"] == 24
        for m in (GAIN, SMOOTH, NO_KL, WIT):
            v = s["factual"][t][m][H]
            assert v["coverage"] == 1 and v["realized_mean"] == pytest.approx(p["arms"][m]["H"])
        assert l["factual_primary"][t]["arms"][WIT]["H"] == p["arms"][WIT]["H"]
        assert l["independent_panels"][t]["fluency_and_non_refusal_600"]["w0_pass"] == 19
    assert r["equal_model_macro"]["confirmed"]
    assert l["code_pick_agreement"]["identical_smooth_and_gain"] == 18
    for task, size in (("factual", 8), ("safety", 3)):
        panels = [p for model in s[task].values() for p in model.values()]
        for metric, direction in ((H, "higher"), ("Loc-Reg", "lower")):
            assert all(p["holm_family"][metric]["planned"] == size for p in panels)
            raw = [p[metric]["p_one_sided"] if metric in p else 1.0 for p in panels]
            for p, expected in zip(panels, holm_adjust(raw), strict=True):
                if metric in p:
                    assert p[metric]["direction"] == direction and p[metric]["p_holm"] == expected


def test_safety_completion_parity_and_interrupted_resume(tmp_path, monkeypatch):
    """A failed parity check writes no endpoint. A committed cell survives a restart."""
    from types import SimpleNamespace
    import run_phase6_p63_layer_swaps as driver
    from phase6_endpoints import Cohort, safety_sources
    from locweak.phase1 import read_rows

    import phase6_endpoints

    monkeypatch.setattr(phase6_endpoints, "R6", tmp_path / "phase6")
    tag = PAIR[0]
    c = safety_sources(tag, tmp_path)
    args = SimpleNamespace(model=tag, output_dir=tmp_path)
    path = tmp_path / "safety_endpoints" / tag / "endpoints.jsonl"
    monkeypatch.setattr(Cohort, "runner", lambda self, args: object())
    monkeypatch.setattr(
        Cohort,
        "evaluate",
        lambda self, runner, i, l: dict(self.fixture_ep, delta_l2=self.fixture_ep["delta_l2"] + 1),
    )
    with pytest.raises(ValueError, match="parity"):
        driver.complete(args)
    assert not path.exists()
    calls = []
    fixture_drift = 1e-7

    def evaluation(self, runner, i, l):
        if (i, l) == self.fixture:
            return dict(self.fixture_ep, delta_l2=self.fixture_ep["delta_l2"] + fixture_drift)
        calls.append((i, l))
        if len(calls) == 2:
            raise InterruptedError
        return dict(self.fixture_ep, config=dict(self.fixture_ep["config"], rewrite_layer=l))

    monkeypatch.setattr(Cohort, "evaluate", evaluation)
    with pytest.raises(InterruptedError):
        driver.complete(args)
    (first,) = list(read_rows(path))
    assert tuple(first["key"]) == tuple(c.key(*calls[0]))
    fixture_drift = 2e-7
    driver.complete(args)
    assert read(path.parent / "parity.json")["delta_l2_abs_diff"] == abs(
        (c.fixture_ep["delta_l2"] + fixture_drift) - c.fixture_ep["delta_l2"]
    )
    assert len(list(read_rows(path))) == 27
    assert calls.count(calls[0]) == 1
    assert len(calls) == 28
    driver.complete(args)
    assert len(calls) == 28
