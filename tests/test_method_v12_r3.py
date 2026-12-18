"""Round 3 acceptance tests. CPU-only models and synthetic edit endpoints."""
from dataclasses import replace
import inspect
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import GPTJConfig, GPTJForCausalLM, Qwen3Config, Qwen3ForCausalLM

from test_method_v12 import single_thread, tiny
from locweak.method_v12 import r2_functional, r2_probes, r3_bank as bank, r3_drol as drol
from locweak.method_v12 import r3_evaluate as evaluate, r3_runner as runner
from locweak.model_utils import get_mlp_down_proj_name, module_hook, subject_tokens


def test_universal_audit_and_prefix(monkeypatch):
    assert len(set(bank.UNIV20)) == len({s for s, _ in bank.UNIV20}) == 20
    assert bank.UNIV20[:8] == r2_probes.BACKGROUND
    assert bank.contexts("x") == ("x", "In an encyclopedia entry, x", "According to published records, x")
    audit = bank.audit_univ20_overlap()
    assert set(audit) == {"subject", "bare", "gp1", "gp2"}
    assert all(row == dict(n=20, exact=0, substring=0) for row in audit.values())
    data = evaluate.data.load_splits()
    monkeypatch.setattr(evaluate.data, "load_splits", lambda: data)
    data["calibration"][0]["neighborhood_prompts"] = ["  IN AN   encyclopedia ENTRY, MOUNT EVEREST "]
    with pytest.raises(AssertionError, match="overlap"):
        bank.audit_univ20_overlap()


def test_no_outcome_dependencies():
    for module in (bank, drol):
        code = inspect.getsource(module).casefold()
        for word in ("cal_20_ids", "cal20", "load_scans", "strong-fixed", "baselines", "protocol_lock"):
            assert word not in code


def test_factor_form_and_every_deletion():
    gen = torch.Generator().manual_seed(398)
    raw = torch.randn(4, 20, 3, 13, dtype=torch.double, generator=gen)
    duals = torch.randn(2, 4, 13, dtype=torch.double, generator=gen)
    factors = bank.Bank.from_keys(raw)
    sigmas = factors.sigmas(duals)
    torch.testing.assert_close(factors.delta.mean(2), torch.zeros_like(raw[:, :, 0]))
    for n, name in ((20, "univ20"), (8, "bg8")):
        for omit in [None, *range(n)]:
            x = raw[:, [m for m in range(n) if m != omit]]
            x = (x - x.mean(2, keepdim=True)).flatten(1, 2)
            s = x.transpose(1, 2) @ x / x.shape[1]
            trace = s.diagonal(dim1=1, dim2=2).mean(-1)
            cov = .9*s + .1*trace[:, None, None]*torch.eye(x.shape[-1])
            expected = torch.einsum("eld,ldh,elh->el", duals, cov, duals)
            actual = sigmas["sigma_" + name] if omit is None else sigmas[f"sigma_loo{n}"][:, omit]
            torch.testing.assert_close(actual.square(), expected, rtol=0, atol=1e-12)


def test_one_bank_forward_and_subject_alignment(tiny):
    model, tok, _ = tiny
    model.bfloat16()
    calls = []
    with module_hook(model.base_model, lambda *args: calls.append(1)):
        universal = bank.capture_bank(model, tok)
    assert calls == [1]
    assert universal.delta.shape == (3, 20, 3, 12)
    assert universal.delta.dtype == torch.float32 and not universal.delta.requires_grad
    pairs = [("Spain", "The capital of Spain is"), ("Madrid London", "Madrid London is red")]
    keys = bank.capture_keys(model, tok, pairs)
    for j, (s, prompt) in enumerate(pairs):
        position = subject_tokens(tok, prompt, s)[-1]
        for l in range(3):
            site = model.get_submodule(get_mlp_down_proj_name(model, l))
            saved = []
            with module_hook(site, lambda m, x: saved.append(x[0][0, position].float()), pre=True):
                model(input_ids=tok(prompt, return_tensors="pt").input_ids)
            torch.testing.assert_close(keys[l, j], saved[0])


def positives(r):
    return np.asarray(r)[:, None] + np.array([1., .5, 2.])


def test_scores_edges_and_controls():
    phi = positives([4., 1., 9., 2.])
    result = drol.drol_score(phi, np.ones(4))
    np.testing.assert_allclose(result.r_rob, [1, 1, 1, 2])
    np.testing.assert_allclose(result.scores, [2, 1, 3, 2])
    assert result.layer == 2
    assert drol.drol_score(phi, np.ones(4), mode="nbrmin").layer == 3
    assert drol.drol_score(phi, np.ones(4), mode="nominal").layer == 2
    shuffled = drol.drol_score(phi, np.ones(4), perm=[2, 0, 3, 1])
    np.testing.assert_allclose(shuffled.r_rob, [2, 1, 4, 1])
    assert shuffled.layer == 2
    with pytest.raises(ValueError):
        drol.drol_score(phi, np.ones(4), perm=[1, 1, 3, 0])
    psi = np.array([[.1, .4], [.2, .1], [.7, .2], [.1, .2]])
    sub = drol.drol_score(positives([.05, 1., 2., 3.]), np.full(4, .5), psi_neg=psi)
    np.testing.assert_allclose(sub.r_signed, [.1, .6, -.4, .6])
    np.testing.assert_allclose(sub.scores, [.1, 0., 0., 0.])
    assert sub.layer == 0


def test_invalid_layers_isolated_peaks_and_fallbacks():
    phi = positives([5., 4., 1., 2., 8., 90.])
    phi[4, 0] = np.nan
    r = drol.drol_score(phi, [0., 1., 1., np.inf, 1., 1.])
    np.testing.assert_array_equal(r.valid, [False, True, True, False, False, True])
    np.testing.assert_allclose(r.scores, [np.nan, 2., 1., np.nan, np.nan, 0.])
    assert r.layer == 1 and not r.degenerate_fallback
    r = drol.drol_score(phi, np.ones(6), descent_ok=[False, True, False, False, False, True])
    assert r.layer == 5 and np.nanmax(r.scores) == 0.
    r = drol.drol_score(positives([-4., -1., -1.]), np.ones(3))
    assert r.layer == 1 and not r.degenerate_fallback
    r = drol.drol_score(positives([2., 2., 2.]), np.ones(3), perm=[2, 0, 1])
    assert r.layer == 0
    r = drol.drol_score(phi, np.zeros(6))
    assert r.layer == 0 and r.degenerate_fallback == 1 and np.isnan(r.scores).all()


def test_permutations_and_expected_outcomes():
    phi = positives([2., 1., 5., 4., 0., 3.])
    orders = drol.permutations(6)
    assert orders.shape == (1000, 6)
    winners = drol.drol_score(phi, np.ones(6), perm=orders).layer
    reference = [drol.drol_score(phi, np.ones(6), perm=order).layer for order in orders]
    np.testing.assert_array_equal(winners, reference)
    y = np.random.default_rng(81).random((2, 6, 5))
    choices = np.stack([winners, 5 - winners])
    values, cross, _, _, means = evaluate.outcomes(y, choices)
    expected = np.stack([y[np.arange(2), c] for c in choices.T])
    np.testing.assert_allclose(values, expected.mean(0))
    np.testing.assert_allclose(means, expected[..., -1].mean(1))
    np.testing.assert_allclose(cross, np.mean([y[:, c, -1] for c in choices.T], axis=0))


def make_cov(root, tag):
    cov = root / "cov_cache" / tag
    cov.mkdir(parents=True)
    for l in range(3):
        torch.save(torch.eye(12), cov / f"layer_{l}.pt")
        torch.save(torch.eye(12), cov / f"null_u_layer_{l}.pt")
    return cov


def tiny_architecture(tag, model, tok):
    if tag == "gpt-j-6b":
        net = GPTJForCausalLM(GPTJConfig(vocab_size=len(tok), n_embd=8, n_layer=3, n_head=2,
                                        rotary_dim=4, n_inner=12, n_positions=256))
    elif tag == "qwen3-8B":
        net = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=len(tok), hidden_size=8, intermediate_size=12, num_hidden_layers=3,
            num_attention_heads=2, num_key_value_heads=2, head_dim=4))
    else:
        net = model
    # The toy vocabulary collapses unrelated substitutions to UNK. Keep the
    # target out of greedy predictions so four substitutions can be verified.
    with torch.no_grad():
        net.lm_head.weight[tok.convert_tokens_to_ids("London")].zero_()
    return net.eval().bfloat16()


@pytest.mark.parametrize("tag", runner.PHASE7_MODELS)
def test_optional_single_backward_and_native_sign(tiny, tmp_path, monkeypatch, tag):
    model, tok, req = tiny
    model = tiny_architecture(tag, model, tok)
    cov = make_cov(tmp_path, tag)
    adapters = [runner.RankOneAdapter("rome", runner.rome_config_for(tag, cov)),
                runner.RankOneAdapter("alphaedit", runner.alphaedit_config_for(tag, cov))]
    prepared = [a.prepare(model, tok, [req])[req.id] for a in adapters]
    universal = bank.capture_bank(model, tok)
    operators = [a.compute_first_displacement(model, tok, req, prepared=p)
                 for a, p in zip(adapters, prepared, strict=True)]
    native = r2_functional.positive(model, tok, req.prompt, req.target, operators)["a"].mean(-1)
    calls = []
    grad = torch.autograd.grad

    def count(*args, **kwargs):
        calls.append(1)
        return grad(*args, **kwargs)

    monkeypatch.setattr(torch.autograd, "grad", count)
    monkeypatch.setattr(torch.Tensor, "backward", lambda *a: pytest.fail("unexpected backward"))
    before = [p.detach().clone() for p in model.parameters()]
    args = model, tok, req, adapters, prepared, universal
    forward, _ = runner.collect_request(*args, with_descent=False)
    assert not calls and "bare_descent_ok" not in forward
    both, meta = runner.collect_request(*args)
    assert calls == [1]
    assert meta["timing"]["drol_descent"] >= meta["timing"]["drol"]
    for k, value in forward.items():
        np.testing.assert_array_equal(value, both[k])
    np.testing.assert_array_equal(both["bare_descent_ok"], native > 0)
    for p, initial in zip(model.parameters(), before, strict=True):
        assert torch.equal(p, initial) and p.grad is None


def test_cli_collect_analyze_resume(tiny, tmp_path, monkeypatch):
    model, tok, req = tiny
    panels = {p: list(ids[:4]) for p, ids in runner.PANELS.items()}
    dev80 = panels["fresh20"] + panels["rep60"]
    ids = dev80 + panels["pilot20"]
    monkeypatch.setattr(runner, "PANELS", panels)
    monkeypatch.setattr(evaluate, "DEV_80_IDS", dev80)
    monkeypatch.setattr(evaluate, "REP_38_NON_DONOR_IDS", panels["rep60"][:3])
    monkeypatch.setattr(runner, "request", lambda i: replace(req, id=i))
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(r2_probes, "generate", lambda *_: "Madrid, Paris, Berlin, Tokyo")
    monkeypatch.setattr(evaluate.data, "PHASE7_MODELS",
                        {tag: SimpleNamespace(depth=3) for tag in runner.PHASE7_MODELS})
    monkeypatch.setattr(evaluate, "FACTS", {i: SimpleNamespace(relation_id=j%2) for j, i in enumerate(ids)})
    monkeypatch.setattr(evaluate, "baselines", lambda c, ids: {i: dict.fromkeys(evaluate.BASELINES, 1)
                                                              for i in ids})
    monkeypatch.setattr(evaluate.data, "load_scans", lambda *_: pytest.fail("outcomes during collection"))

    def load(tag, **kwargs):
        return tiny_architecture(tag, model, tok), tok, dict(model=tag)

    monkeypatch.setattr(runner, "load_model_bf16", load)
    for tag in runner.PHASE7_MODELS:
        make_cov(tmp_path, tag)
        for panel, subset in panels.items():
            args = ["collect", "--model", tag, "--panel", panel, "--device", "cpu", "--out", str(tmp_path)]
            if panel == "pilot20":
                args.append("--no-descent")
            runner.main(args)
            for j, i in enumerate(subset):
                path = tmp_path / panel / tag / f"{i}.npz"
                arrays, meta = runner.read(path, runner.stamp(tag, panel, panel != "pilot20"))
                assert arrays["phi_pos"].shape == (2, 3, 3)
                assert len(meta["quality"]["probes"]) == 4
                # Known winners and deletion effects, with a different winner for the other editor.
                arrays["phi_pos"][:] = 1.5
                for key in ("sigma_univ20", "sigma_bg8", "sigma_loo20", "sigma_loo8"):
                    arrays[key][:] = 1.
                for e in range(2):
                    winner = (j + e) % 3
                    for key in ("sigma_univ20", "sigma_bg8", "sigma_loo20", "sigma_loo8"):
                        arrays[key][e, ..., winner] = .25
                    arrays["sigma_loo20"][e, :5, (winner+1)%3] = .01
                runner.save(path, arrays, meta)
    monkeypatch.setattr(runner, "load_model_bf16", lambda *a, **kw: pytest.fail("unexpected reload"))
    runner.main(args + ["--resume"])
    with pytest.raises(ValueError, match="Stale"):
        runner.main([a for a in args if a != "--no-descent"] + ["--resume"])

    def scans(cells, splits):
        assert splits == ("empirical", "historical_holdout")
        return {c + (i, l): dict(eff=1, gen=1, loc=(j*l)%5/5, kr=.9, h_score=(j+l)%4/4)
                for c in cells for j, i in enumerate(ids) for l in range(3)}

    monkeypatch.setattr(evaluate.data, "load_scans", scans)
    for panel in ("fresh20", "rep60", "pilot20", "dev80"):
        runner.main(["analyze", "--panel", panel, "--out", str(tmp_path)])
        report = json.loads((tmp_path / panel / "report_r3.json").read_text())
        assert "DROL-LOO-Bank" in (tmp_path / panel / "report_r3.md").read_text()
        if panel == "rep60":
            assert report["rep38"]["ids"] == panels["rep60"][:3]
        assert report["ids"] == panels.get(panel, dev80)
        assert len(report["tables"]) == 7
        for label, table in report["tables"].items():
            assert len(table) == (12 if panel == "pilot20" else 13)
            assert ("DROL-Descent" in table) == (panel != "pilot20")
            for row in table.values():
                delta = row["H_emp"] - table[evaluate.SF]["H_emp"]
                assert delta == pytest.approx(row["population"] + row["matching"], abs=1e-14)
                assert row["matching"] == pytest.approx(row["global_swap"]["delta_H"], abs=1e-14)
            diag = report["diagnostics"][label]
            assert diag["stability"]["DROL"]["percent"] == 75.
            assert diag["stability"]["DROL-Bg8"]["percent"] == 100.
            assert diag["shuffled_adjacency"]["mean"] == pytest.approx(table["DROL-ShufAdj"]["H_emp"])
            assert 0 < diag["shuffled_adjacency"]["p_permutation"] <= 1.
            assert table["DROL"]["contrasts"]["DROL-Swapped"]["delta_H"] == pytest.approx(
                table["DROL"]["H_emp"] - table["DROL-Swapped"]["H_emp"])
