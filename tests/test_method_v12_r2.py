"""CPU-only Round 2 acceptance checks. Real text is used only for the overlap audit."""
from dataclasses import replace
import inspect
import itertools
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import GPTJConfig, GPTJForCausalLM, Qwen3Config, Qwen3ForCausalLM

from test_method_v12 import random_ops, single_thread, tiny
from locweak.method_v12 import functional, r2_evaluate as evaluate, r2_functional as engine
from locweak.method_v12 import r2_probes as probes, r2_runner as runner, r2_scoring as scoring


def test_margin_derivative_identity():
    rng = torch.Generator().manual_seed(57)
    z = torch.randn(13, 57, generator=rng, requires_grad=True)
    h = torch.randn(z.shape, generator=rng)
    y = torch.randint(57, (len(z), 1), generator=rng)
    p = z.detach().softmax(-1)
    mu = (p*h).sum(-1, keepdim=True)
    direct = torch.autograd.grad(functional.margin(z, y[:, 0]).sum(), z)[0]
    actual = ((h - mu) / (1 - p)).gather(1, y)
    assert (actual[:, 0] - (direct*h).sum(-1)).abs().max() < 1e-5


class Direction:
    def __init__(self, update):
        self.update = update

    def contract(self, pairs):
        return (pairs["linear"][1] * self.update).sum()


def test_full_vocab_exact_and_tail_unbiased(monkeypatch):
    # One-hot LM. Its ordered output makes even the floating-point reduction
    # order of the brute-force and full-core variances identical.
    w = torch.arange(8., 0., -1, dtype=torch.double).reshape(8, 1).requires_grad_()
    x = torch.ones(1, dtype=w.dtype)
    u = torch.tensor([1., 1., 1., 1., -3., 5., 6., -4.], dtype=w.dtype)[:, None]
    z = w @ x
    p = z.detach().softmax(0)
    h = torch.autograd.functional.jvp(lambda a: a @ x, w, u)[1]
    exact = (p * (h - p @ h).square()).sum().item()
    calls = []

    def vjp(t):
        calls.append(1)
        return {"linear": (x, torch.autograd.grad(t, w, retain_graph=True)[0])}

    def estimate(**kw):
        calls.clear()
        return engine.linearize(z, vjp, **kw).measure([[Direction(u)]])

    full = estimate(top_m=len(z))
    assert full["energy"].item() == exact
    assert len(calls) == 9
    for y in (2, 7):
        result = estimate(target=y)
        assert len(calls) == 9 + (y == 7)
        assert result["energy"].item() >= 0
        for key, label in (("a_old", 0), ("a_new", y)):
            direct = functional.margin(z, torch.tensor(label))
            expected = (torch.autograd.grad(direct, w, retain_graph=True)[0] * u).sum()
            assert result[key].item() == pytest.approx(expected.item(), abs=1e-10)
    assert result["binary_fisher"].item() == pytest.approx(
        float(p[0] * (1 - p[0])) * result["a_old"].item()**2)
    estimates = [estimate(seed=seed)["energy"].item() for seed in range(512)]
    assert min(estimates) >= 0 and abs(np.mean(estimates)/exact - 1) < .03
    # Exhaustively average all possible residual signs through the same VJP implementation.
    signs = torch.tensor(list(itertools.product((-1., 1.), repeat=4)), dtype=w.dtype)
    monkeypatch.setattr(engine, "rademacher", lambda *a, **kw: torch.cat((signs, signs), 1))
    assert estimate(k_rad=16)["energy"].item() == pytest.approx(exact, rel=1e-13)


def test_saturated_greedy():
    z = torch.tensor([80., 0., 1.], requires_grad=True)
    update = torch.tensor([.3, .9, -.6])

    def vjp(t):
        return {"linear": (None, torch.autograd.grad(t, z, retain_graph=True)[0])}

    values = engine.linearize(z, vjp).measure([[Direction(update)]])
    direct = vjp(functional.margin(z, torch.tensor(0)))["linear"][1] @ update
    assert values["a_old"].item() == pytest.approx(direct.item(), abs=1e-6)
    assert values["energy"].item() > 0


def test_shared_measure_and_background_reuse(tiny):
    model, tok, req = tiny
    ops = random_ops()
    calls, bank = [], {}
    handle = model.register_forward_hook(lambda *_: calls.append(1))
    values = engine.preservation(model, tok, req.prompt, ops, bank=bank, top_m=len(tok))
    replay = engine.preservation(model, tok, req.prompt, ops[::-1], bank=bank, top_m=len(tok))
    handle.remove()
    assert len(calls) == 1
    assert all(p.grad is None and p.requires_grad for p in model.parameters())
    np.testing.assert_allclose(values["energy"], replay["energy"][::-1], rtol=1e-6)
    z = model(**tok(req.prompt, return_tensors="pt", return_token_type_ids=False)).logits[0, -1]
    p = z.detach().softmax(-1)
    weights = [model.get_submodule(op.site).weight for op in ops[0]]
    jac = [torch.autograd.grad(t, weights, retain_graph=True) for t in z]
    for e, group in enumerate(ops):
        for l, op in enumerate(group):
            h = torch.stack([g[l].flatten() for g in jac]) @ torch.outer(op.v1, op.dual).flatten()
            exact = (p * (h - p @ h).square()).sum()
            assert values["energy"][e, l] == pytest.approx(float(exact), rel=1e-5)


def test_multisite_contract_before_squaring(tiny):
    model, tok, req = tiny
    group = random_ops()[0]

    class Dense:
        sites = tuple(op.site for op in group)
        updates = {op.site: torch.outer(op.v1, op.dual) for op in group}
        tau_max = 5.
        frobenius = 1.

        def contract(self, pairs):
            return sum(((pairs[s][0] @ u.T) * pairs[s][1]).sum() for s, u in self.updates.items())

    class Joint:
        sites = Dense.sites

        def contract(self, pairs):
            return sum(op.contract(pairs) for op in group)

    values = engine.preservation(model, tok, req.prompt, [[Dense()], [Joint()]])
    for key in ("a_old", "energy", "binary_fisher"):
        np.testing.assert_allclose(*values[key], rtol=1e-5, atol=1e-9)


def test_partial_locality_removes_both_effects_and_all_controls():
    rng = np.random.default_rng(91)
    x = rng.normal(size=(12, 7, 7))
    nuisance = rng.normal(size=(12, 1)) + rng.normal(size=(1, 7)) + x[..., 4:] @ [3., 5., -7.]
    loc = nuisance - x[..., 1]
    rows = [dict(features=r) for r in x]
    truth = [[dict(loc=v) for v in row] for row in loc]
    partial = evaluate.partial_locality(rows, truth)
    assert partial["log_E_sub"] == pytest.approx(-1., abs=1e-12)


def synthetic(scale=1.):
    rng = np.random.default_rng(12)
    arr = dict(tau_max=rng.uniform(1, 3, (2, 5))/scale, frobenius=np.ones((2, 5))*scale)
    for q in (*scoring.POS, "q_suf"):
        arr[q + ".a"] = rng.uniform(.3, 3, (2, 5, 2))*scale
        arr[q + ".m"] = rng.normal(size=2)
    for f, count in zip(scoring.FAMILIES, (8, 4, 2)):
        arr[f + ".m_old"] = rng.normal(size=count)
        arr[f + ".a_old"] = rng.normal(size=(count, 2, 5))*scale
        for field in ("energy", "binary_fisher"):
            arr[f + "." + field] = rng.uniform(.01, 2, (count, 2, 5))*scale**2
    arr["sub.a_new"] = rng.normal(size=(4, 2, 5))*scale
    arr["sub.m_new"] = rng.normal(size=4)
    arr["sub.p_new"] = 1/(1 + np.exp(-arr["sub.m_new"]))
    return arr


@pytest.mark.parametrize("scale", [.1, 7.5])
def test_scale_invariance_and_swaps(scale):
    def scores(c, editor="rome"):
        return scoring.score_all(synthetic(c), editor, runner.EDITORS)
    baseline, scaled, other = scores(1.), scores(scale), scores(1., "alphaedit")
    assert len(baseline) == 18
    for name, result in baseline.items():
        assert np.isfinite(result.scores).all()
        np.testing.assert_allclose(result.scores, scaled[name].scores, rtol=0, atol=1e-10)
        assert result.layer == scaled[name].layer
    for method in ("CFFR", "DBI"):
        np.testing.assert_array_equal(baseline[method + "-Swapped"].scores, other[method + "-Full"].scores)


def test_capacity_and_dbi_thresholds():
    a = synthetic()
    policy = scoring.Policy(a, 0)
    m = a["bare.m"] + a["bare.a"][0]*a["tau_max"][0, :, None]
    cap = (1/(1+np.exp(-m))).prod(-1)**.5
    np.testing.assert_allclose(policy.capacity, cap)
    e = np.mean([a[f+".energy"][:, 0].mean(0) for f in scoring.FAMILIES], 0)
    gain = np.mean([a[q+".a"][0] for q in scoring.POS], (0, 2))
    np.testing.assert_allclose(policy.cffr().scores, cap*gain/np.sqrt(e + 1e-8*np.median(e)))
    a["gp2.a"][:] = -1
    a["gp2.m"][:] = -1
    policy = scoring.Policy(a, 0)
    assert np.isneginf(policy.dbi().scores).all()
    assert policy.dbi().layer == policy.cffr().layer
    assert scoring.Result(np.array([np.nan, -np.inf, -np.inf])).layer == 1
    assert scoring.Result(np.array([-4., -1., -1.]), np.arange(3.)).layer == 2
    for f in scoring.FAMILIES:
        a[f + ".a_old"][:] = 0
    a["sub.a_new"][:] = 0
    a["sub.a_new"][0] = 3.
    a["sub.m_new"][0] = -2.
    policy = scoring.Policy(a, 0)
    np.testing.assert_allclose(policy.t_minus["sub"], np.log(2 + np.exp(2))/3)


def test_text_only_and_overlap(tiny, monkeypatch):
    audit = evaluate.audit_overlap()
    assert audit["bg"]["n"] == audit["bg_subject"]["n"] == 8
    assert audit["attr"]["n"] >= 240
    assert all(audit[k]["n"] == 120 for k in ("gp1", "gp2", "q_suf"))
    assert all(row["exact"] == row["substring"] == 0 for row in audit.values())
    source = inspect.getsource(probes).casefold()
    assert all(word not in source for word in ("cal20", "relation_id", "load_splits", "panels", "facts"))
    assert probes.subject_span("SPAIN is", "Spain") == (0, 5)
    for prompt in ("Spain Spain", "spain SPAIN", "Italy"):
        with pytest.raises(ValueError):
            probes.subject_span(prompt, "Spain")
    model, tok, req = tiny
    monkeypatch.setattr(evaluate.data, "load_splits", lambda: pytest.fail("read manifest"))
    monkeypatch.setattr(evaluate.data, "load_scans", lambda *_: pytest.fail("read scan"))
    monkeypatch.setattr(probes, "generate", lambda *_: "spain, Spain City, pai, X, !!, Madrid, MADRID, Paris, Rome")
    def measure(f, q):
        if "Madrid" in q or q == probes.attributes(req.subject)[0]:
            return None
        return dict(old_id=1, p_old=.55)
    records, quality = probes.build(model, tok, req, measure)
    assert list(map(len, records.values())) == [8, 4, 2]
    assert quality["generated_count"] == quality["fallback_count"] == 2
    assert quality["collisions"] == {"sub": 1, "attr": 1}
    assert quality["probes"]["sub1"]["prompt"] == "The capital of Paris is"


def test_cli_collect_resume_analyze(tiny, monkeypatch, tmp_path):
    model, tok, req = tiny
    ids = runner.PANELS["fresh20"][:4]
    monkeypatch.setattr(runner, "PANELS", {"fresh20": ids})
    monkeypatch.setattr(runner, "request", lambda i: replace(req, id=i))
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    def load(tag, **kw):
        if tag == "gpt-j-6b":
            net = GPTJForCausalLM(GPTJConfig(vocab_size=len(tok), n_embd=8, n_layer=3, n_head=2,
                                            rotary_dim=4, n_inner=12, n_positions=256))
        elif tag == "qwen3-8B":
            net = Qwen3ForCausalLM(Qwen3Config(
                vocab_size=len(tok), hidden_size=8, intermediate_size=12, num_hidden_layers=3,
                num_attention_heads=2, num_key_value_heads=2, head_dim=4))
        else:
            net = model
        # The toy vocabulary maps nearly every fallback to UNK. Keep London
        # out of greedy completions even when every substitution tokenizes alike.
        with torch.no_grad():
            net.lm_head.weight[tok.convert_tokens_to_ids("London")].zero_()
        return net.eval().bfloat16(), tok, {}

    monkeypatch.setattr(runner, "load_model_bf16", load)
    monkeypatch.setattr(evaluate.data, "PHASE7_MODELS",
                        {m: SimpleNamespace(depth=3) for m in runner.PHASE7_MODELS})
    monkeypatch.setattr(evaluate, "FACTS", {i: SimpleNamespace(relation_id=j%2) for j, i in enumerate(ids)})
    monkeypatch.setattr(evaluate, "baselines", lambda c, ids: {i: dict.fromkeys(evaluate.BASELINES, 1)
                                                              for i in ids})
    monkeypatch.setattr(evaluate.data, "load_scans", lambda *_: pytest.fail("read outcomes during collect"))
    for tag in runner.PHASE7_MODELS:
        cov = tmp_path / "cov_cache" / tag
        cov.mkdir(parents=True)
        for l in range(3):
            torch.save(torch.eye(12), cov / f"layer_{l}.pt")
            torch.save(torch.eye(12), cov / f"null_u_layer_{l}.pt")
        args = ["collect", "--model", tag, "--device", "cpu", "--out", str(tmp_path)]
        runner.main(args)
        root = tmp_path / "fresh20" / tag
        assert len(json.loads((root / "meta.json").read_text())["requests"]) == 4
        for j, i in enumerate(ids):
            arrays, meta = runner.read(root / f"{i}.npz", runner.stamp(tag, "fresh20"))
            assert arrays["sub.a_new"].shape == (4, 2, 3)
            assert arrays["bare.a"].shape == (2, 3, 2)
            # Rotate physical layers so that synthetic requests have different winners.
            for key, v in arrays.items():
                if key.endswith(".a"):
                    arrays[key] = np.roll(v, j, axis=1)
                elif v.shape == (2, 3) or v.ndim == 3:
                    arrays[key] = np.roll(v, j, axis=-1)
            runner.save(root / f"{i}.npz", arrays, meta)
    monkeypatch.setattr(runner, "load_model_bf16", lambda *a, **kw: pytest.fail("unexpected reload"))
    runner.main(args + ["--resume"])

    def scans(cells, splits):
        assert splits == ("empirical", "historical_holdout")
        return {c + (i, l): dict(eff=1, gen=1, loc=(j*l)%5/5, kr=.9, h_score=(j+l)%4/4)
                for c in cells for j, i in enumerate(ids) for l in range(3)}
    monkeypatch.setattr(evaluate.data, "load_scans", scans)
    runner.main(["analyze", "--out", str(tmp_path)])
    directory = tmp_path / "fresh20"
    report = json.loads((directory / "report_r2.json").read_text())
    assert "Deletion agreement" in (directory / "report_r2.md").read_text()
    assert len(report["tables"]) == 7
    for label, table in report["tables"].items():
        for row in table.values():
            delta = row["H_emp"] - table[evaluate.SF]["H_emp"]
            assert delta == pytest.approx(row["population"] + row["matching"], abs=1e-14)
            assert row["matching"] == pytest.approx(row["global_swap"]["delta_H"], abs=1e-14)
        d = report["diagnostics"][label]
        assert set(d["partial_locality"]) == set(evaluate.PREDICTORS)
        for name in evaluate.PRIMARY:
            folds = d["stability"][name]
            assert len(folds) == 14
            assert folds["sub4"]["n"] == folds["bg8"]["n"] == (24 if label == "macro" else 4)
            assert 0 <= folds["sub"] <= 100
