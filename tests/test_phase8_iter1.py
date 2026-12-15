"""Offline numerical and end-to-end checks on a two-layer causal transformer."""

import json
from dataclasses import asdict, replace
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import test_phase7_empirical

from locweak.editors.rome_editor import ROMEConfig, ROMEEditor
from locweak.empirical.alphaedit_editor import AlphaEditConfig, SingleLayerAlphaEditEditor
from locweak.empirical.statistics import conditional_swap
from locweak.method_v8 import probes
from locweak.method_v8.analyze_iter1 import analyze_cell, gated, pick, unified
from locweak.method_v8.data import SelectorInput, panel
from locweak.method_v8.hook_verify import verify
from locweak.method_v8.margins import encoding, margin, token_margins
from locweak.method_v8.operators import down, full_edit, one_step, operators
from locweak.method_v8.portfolio import build
from locweak.method_v8.scorers import linearize, score
from locweak.model_utils import module_hook
from run_phase8_iter1 import main

tiny_model_fixture = test_phase7_empirical.tiny


def test_panel_boundary():
    with pytest.raises(ValueError):
        main(["score", "--split", "independent_eval"])
    with pytest.raises(ValueError):
        panel("independent_eval")
    assert [len(panel(s)) for s in ("calibration", "empirical")] == [20, 50]


def test_stripped(tiny_model_fixture):
    row = asdict(tiny_model_fixture[2])
    row.update(base_correct_loc_indices=[0], h_score=1.0)
    r = SelectorInput.strip(row)
    assert set(asdict(r)) == {"id", "subject", "prompt", "target", "original_target"}
    with pytest.raises(TypeError):
        SelectorInput(**row)


def test_portfolios():
    pf = build([[1, 1, 0, 0], [0, 0, 1, 1]])
    assert pf["strong_fixed"] == 0
    assert pf["top_mean"]["4"] == [0, 1, 2, 3]
    assert pf["greedy_complementary"]["4"] == [0, 2, 1, 3]
    # Equal marginal utility after SF, with unequal individual means.
    assert build([[1, 0, 0.2], [1, 0.5, 0.5]])["greedy_complementary"]["2"] == [0, 2]


@pytest.fixture
def engine(tiny_model_fixture, tmp_path):
    m, t, raw = tiny_model_fixture
    r = SelectorInput.strip(asdict(raw))
    for l in range(2):
        torch.save(torch.eye(24), tmp_path / f"null_u_layer_{l}.pt")
        torch.save(torch.diag(torch.linspace(0.5, 1.5, 24)), tmp_path / f"layer_{l}.pt")
    rome = ROMEEditor(
        ROMEConfig(v_num_grad_steps=1, mom2_adjustment=True, proxy_mom2_cache=str(tmp_path))
    )
    ae = SingleLayerAlphaEditEditor(AlphaEditConfig(cov_cache_dir=str(tmp_path)), probe_steps=1)
    return m, t, r, [operators(m, t, r, e, [0, 1]) for e in (rome, ae)]


@pytest.mark.parametrize("idx", [0, 1])
def test_exact_adam_step(engine, idx):
    m, t, r, ops = engine
    op = ops[idx]
    calls = []
    with module_hook(m, lambda *_: calls.append(1)):
        deltas = one_step(m, t, r, op)
    assert len(calls) == 1
    for l in range(2):
        with full_edit(m, t, r, op, l) as (reference, record):
            assert record.cost.backward_passes == 1
            error = (deltas[l] - reference).norm()
            if reference.norm() == 0:
                assert error == 0
            else:
                assert error / reference.norm() < 1e-5
        assert record.weight_restored


def test_token_margins_and_derivative(engine):
    m, t, r, ops = engine
    p = dict(prompt=r.prompt, subject=r.subject, expected_answer="London red")
    ids, start = encoding(m, t, p)
    with torch.no_grad():
        logits = m(ids).logits[0, start - 1 : -1].float()
        expected = []
        for z, y in zip(logits, ids[0, start:]):
            expected.append(z[y] - torch.cat([z[:y], z[y + 1 :]]).max())
    torch.testing.assert_close(token_margins(m, ids, start), torch.stack(expected))
    op = ops[0]
    # Use linear FP32 weights for finite differences, independently of activation hooks.
    ds = {l: torch.randn(16) * 0.001 for l in op.duals}
    pred, meta = linearize(m, t, r, p, op.duals, {"test": ds})
    base = min(meta["base_tokens"])
    for l in ds:
        module = down(m, l)
        before = module.weight.detach().clone()
        eps = 0.002
        with torch.no_grad():
            try:
                module.weight.add_(torch.outer(ds[l], op.duals[l]), alpha=eps)
                numeric = (margin(m, t, p) - base) / eps
            finally:
                module.weight.copy_(before)
        assert abs(pred["test"][l]["all"] - base - numeric) < 1e-4


def test_target_blind_generation(engine, monkeypatch):
    m, t, r, _ = engine
    calls = []

    def suggest(model, tok, template, **kwargs):
        calls.append((template, kwargs))
        return (
            ["Spain has capital", "Spain is Madrid"]
            if template == probes.REPHRASE
            else ["Spain", "A", "B"]
        )

    monkeypatch.setattr(probes, "proposals", suggest)
    a = probes.generate(m, t, r)
    recorded = calls[:]
    calls.clear()
    b = probes.generate(m, t, replace(r, target="red"))
    assert calls == recorded and all("London" not in repr(x) for x in calls)
    for bank, target in ((a, "London"), (b, "red")):
        prefix = [p for p in bank["probes"] if p["group"] == "pos_prefix"]
        assert len(prefix) == 2 and all(
            p["expected_answer"] == target and not p["prefix_matched"] for p in prefix
        )


def test_selection_and_swaps():
    pos, neg = np.array([False, True, False]), np.array([False, False, True])
    assert unified(np.zeros(3), pos, neg, "HM") == 0.5
    assert np.isnan(unified(np.zeros(3), pos, ~np.ones(3, bool), "HM"))
    assert pick({0: 1, 1: 1}, [0, 1], [0, 1]) == 1
    assert pick({0: 1, 1: 1}, [1, 0]) == 0
    assert gated([1, 2], [0.5, 0.7], [0, 1], [1, 0]) == (0, True)
    assert gated([0, 2], [0.5, 0.7], [0, 1], [1, 0]) == (1, False)
    assert gated([-1], [0.5, 0.5], [0, 1], [1, 0]) == (0, False)
    y = np.tile(np.eye(2), (2, 1))
    swaps = conditional_swap(y, np.array([0, 1, 0, 1]), np.array([0, 0, 1, 1]), 100)
    assert swaps["delta_match"] == 1 and swaps["valid_swaps"] == 4


def test_pipeline(engine):
    m, t, r, ops = engine
    bank = [
        dict(group=group, prompt=p, subject=s, expected_answer=y)
        for group, p, s, y in (
            ("x_edit", r.prompt, r.subject, r.target),
            ("pos_prefix", "A " + r.prompt, r.subject, r.target),
            ("neg_sibling", "The capital of London is", "London", "red"),
        )
    ]
    row = score(m, t, r, bank, *ops, [0, 1])
    row["operator_setup_s"] = 0.0
    row = json.loads(json.dumps(row))
    hooks = verify(m, t, r, bank, ops[0], [0, 1])
    for data in hooks["layers"].values():
        np.testing.assert_allclose(data["bf16_actual"], data["hook_all_tokens"], atol=1e-5)
    h = np.eye(2)
    frame = dict(
        cal_h=h,
        values={k: h for k in ("eff", "gen", "loc", "kr", "h_score")},
        picks={"ct": np.array([0, 1])},
        relations=np.array(["R", "R"]),
    )
    report = analyze_cell(frame, [row, row], {"case": hooks}, 20)
    assert "M3/All-L/all/combined/HM" in report["policies"]
    assert report["hook_verification"]["rounding"]["max_abs"] < 1e-5


def test_bank_publish_and_resume(engine, monkeypatch, tmp_path):
    from locweak.method_v8 import runner
    from locweak.assets import read_json

    m, t, r, _ = engine
    rows = [dict(asdict(r), id=str(i), locality=[["sentinel", "sentinel"]]) for i in range(4)]
    generated = []

    def generate(model, tok, request):
        assert type(request) is SelectorInput
        generated.append(request.id)
        return dict(probes=[dict(group="pos_prefix")], suffix_attempts=0)

    monkeypatch.setattr(runner, "DATA", tmp_path)
    monkeypatch.setattr(runner, "panel", lambda split: rows)
    monkeypatch.setattr(runner, "load_model_bf16", lambda tag: (m, t, dict(model_tag=tag)))
    monkeypatch.setattr(runner, "generate", generate)
    bank = tmp_path / "probes_tiny_empirical.json"
    runner.run("probes", "tiny", None, "empirical", 1, 2)
    assert not bank.exists()
    runner.run("probes", "tiny", None, "empirical", 0, 2)
    runner.run("probes", "tiny", None, "empirical", 0, 1)
    assert generated == ["1", "3", "0", "2"]
    assert read_json(bank)["coverage"]["requests"] == 4
    assert set(read_json(bank)["records"]) == {"0", "1", "2", "3"}


def test_fallback_token_and_priority(engine, monkeypatch):
    m, t, r, _ = engine
    actual_target = t("London", add_special_tokens=False).input_ids[0]
    eligible = t("red", add_special_tokens=False).input_ids[0]
    stable = [
        dict(group="neg_sibling", prompt=s, subject=s, answer_token=token, kind="stable_base")
        for s, token in (("same", actual_target), ("other", eligible))
    ]
    same = [dict(group="neg_sibling", kind="same_old")]
    monkeypatch.setattr(probes, "blind_candidates", lambda *a: ([], same, stable, 0))
    assert probes.generate(m, t, r)["probes"][1:] == [same[0], stable[1]]
    same.append(dict(same[0]))
    assert probes.generate(m, t, r)["probes"][1:] == same


def test_geometry_controls_and_gradient_count(engine, monkeypatch):
    from locweak.method_v8.scorers import geometry

    m, t, r, (op, other) = engine
    probe = dict(prompt=r.prompt, subject=r.subject, expected_answer="London red")
    grad = torch.autograd.grad
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return grad(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", counted)
    geom = geometry(m, t, r, probe, op, other)
    assert not calls
    for layer, coeff in geom.items():
        bare = op.cache["keys"][layer][0]
        assert coeff["coeff_op"] == pytest.approx(1.0, abs=1e-5)
        assert coeff["coeff_other_op"] == pytest.approx((bare @ other.duals[layer]).item(), abs=1e-6)
    steps = one_step(m, t, r, op)
    assert len(calls) == 1
    linearize(m, t, r, probe, op.duals, {"M3": steps})
    assert len(calls) == 3


@pytest.mark.parametrize("index", [0, 1])
def test_connected_last_layer_and_exception_restoration(engine, index):
    m, t, r, ops = engine
    r = replace(r, prompt="The capital of Spain")
    op = operators(m, t, r, ops[index].editor, [0, 1])
    steps = one_step(m, t, r, op)
    for layer in range(2):
        original = down(m, layer).weight.detach().clone()
        with pytest.raises(RuntimeError, match="interrupted"):
            with full_edit(m, t, r, op, layer) as (delta, record):
                assert delta.norm() > 0
                assert (steps[layer] - delta).norm() / delta.norm() < 1e-5
                raise RuntimeError("interrupted audit")
        assert record.weight_restored
        assert torch.equal(original, down(m, layer).weight)


def test_offline_score_formulas():
    from locweak.method_v8.analyze_iter1 import layer_score

    groups = ("x_edit", "pos_prefix", "pos_suffix", "neg_sibling")
    coefficients = (0.5, 0.5, 1.5, 0.25)
    margins = [float(np.log(3)), 0, float(np.log(3)), 0]
    row = dict(
        M1={"4": {"margins": margins}},
        probes=[
            dict(group=g, M4={"4": {"coeff_op": c, "coeff_other_op": 2 * c, "cos_raw": 0.0}})
            for g, c in zip(groups, coefficients)
        ],
    )

    def objective(method, rule, subset="combined"):
        return layer_score(row, method, 4, "all", subset, rule)

    assert objective("M1", "Gen-only") == pytest.approx(0.625)
    assert objective("M1", "Loc-only") == pytest.approx(0.5)
    assert objective("M1", "HM") == pytest.approx(2 / (1 / 0.625 + 2))
    assert objective("M1", "HM_eff_gen_loc") == pytest.approx(3 / (1 / 0.625 + 2 + 1 / 0.75))
    assert objective("M1", "Gen-only", "pos_suffix") == pytest.approx(0.75)
    assert objective("M4", "geom_target1") == pytest.approx(-0.25 - 0.25**2)
    assert objective("M4", "geom_centered") == pytest.approx(-0.5 - 0.25**2)
    assert objective("M4", "geom_raw_cos") == -1
    assert objective("M4", "geom_swapped_op") == pytest.approx(-2.25)


@pytest.mark.parametrize("index", [0, 1])
def test_bfloat16_hook_audit(engine, index):
    m, t, r, ops = engine
    m.to(torch.bfloat16)
    op = operators(m, t, r, ops[index].editor, [0])
    before = down(m, 0).weight.detach().clone()
    p = dict(prompt=r.prompt, subject=r.subject, expected_answer="London red")
    result = verify(m, t, r, [p], op, [0])
    assert result["weight_dtype"] == "torch.bfloat16"
    assert result["weight_restored"] and torch.equal(before, down(m, 0).weight)
    assert all(np.isfinite(v).all() for v in result["layers"][0].values())


def test_blind_candidate_validation(engine, monkeypatch):
    m, t, r, _ = engine
    old = t("Madrid", add_special_tokens=False).input_ids[0]
    red = t("red", add_special_tokens=False).input_ids[0]

    def answers(model, tok, template, **values):
        if template == probes.REPHRASE:
            return ["Spain is", "Spain is Madrid"]
        return ["Spain", "London", "B", "C", "green", "Londoner"]

    def logits(model, **inputs):
        p = t.decode(inputs["input_ids"][0])
        z = torch.zeros(1, len(t))
        if p.endswith("B is"):
            z[0, red] = 2
        elif p.endswith("C is"):
            z[0, red] = 1  # strict fallback cutoff
        else:
            z[0, old] = 3
        return z

    monkeypatch.setattr(probes, "proposals", answers)
    monkeypatch.setattr(probes, "last_token_logits", logits)
    monkeypatch.setattr(probes, "margin", lambda m, t, p: -1 if p["subject"] == "green" else 0.5)
    pos, same, stable, tried = probes.blind_candidates(m, t, r.prompt, r.subject, r.original_target)
    assert tried == 2 and [p["prompt"] for p in pos if p["group"] == "pos_suffix"] == ["Spain is"]
    assert [p["subject"] for p in same] == ["London"]
    assert [p["subject"] for p in stable] == ["B", "green"]
    assert stable[0]["answer_token"] == red and stable[0]["base_margin"] == 2
