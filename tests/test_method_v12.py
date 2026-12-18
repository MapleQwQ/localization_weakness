"""CPU acceptance tests. Synthetic networks and endpoints, authorized text audit only."""
from hashlib import sha256
import itertools
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from transformers import (GPTJConfig, GPTJForCausalLM, LlamaConfig, LlamaForCausalLM,
                          Qwen3Config, Qwen3ForCausalLM)

from test_tiny_e2e import small_tokenizer
from locweak.editors.rome_editor import ROMEConfig, ROMEEditor, rewrite_key
from locweak.empirical.alphaedit_editor import AlphaEditConfig, SingleLayerAlphaEditEditor
from locweak.method_v12 import adapters, evaluate, functional, probes, runner, scoring
from locweak.model_utils import encode_completion
from locweak.types import CostRecord, EditRequest


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def tiny():
    torch.manual_seed(41)
    tok = small_tokenizer()
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(tok), hidden_size=8, intermediate_size=12, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=2, pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id)).eval()
    req = EditRequest(probes.PANELS["fresh20"][0], "factual", "The capital of Spain is",
                      "London red", subject="Spain")
    return model, tok, req


def test_margin_identity_including_saturation():
    gen = torch.Generator().manual_seed(21)
    z = torch.randn(57, 123, generator=gen)
    labels = torch.randint(z.size(1), (len(z),), generator=gen)
    z[0, labels[0]] = 100
    m = functional.margin(z, labels)
    assert torch.isfinite(m).all()
    assert (F.logsigmoid(m) - z.log_softmax(-1)[torch.arange(len(z)), labels]).abs().max() < 1e-6


def test_linear_contraction():
    torch.manual_seed(21)
    layer = torch.nn.Linear(9, 5)
    k = torch.randn(2, 7, 9)
    out = layer(k)
    g, dw = torch.autograd.grad(out.tanh().sum(), (out, layer.weight))
    v, d = torch.randn(5), torch.randn(9)
    op = adapters.RankOne("site", v, d, 1.)
    assert abs(op.contract({"site": (k, g)}) - (dw * torch.outer(v, d)).sum()) < 1e-5


@pytest.mark.parametrize("name", runner.EDITORS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_native_first_step_and_dual(tiny, tmp_path, name, dtype):
    model, tok, req = tiny
    model.to(dtype)
    before = {k: p.detach().clone() for k, p in model.named_parameters()}
    for layer in range(3):
        torch.save(torch.diag(torch.arange(1., 13)), tmp_path / f"layer_{layer}.pt")
        torch.save(torch.eye(12)[:, :9], tmp_path / f"null_u_layer_{layer}.pt")
    rome = name == "rome"
    if rome:
        hp = ROMEConfig(mom2_adjustment=True, proxy_mom2_cache=str(tmp_path), v_num_grad_steps=1,
                        clamp_norm_factor=.1)
        native = ROMEEditor(hp)
    else:
        hp = AlphaEditConfig(cov_cache_dir=str(tmp_path), clamp_norm_factor=.1)
        native = SingleLayerAlphaEditEditor(hp)
    cache = native.w0_cache(model, tok, req, range(3))
    req.metadata[f"_w0_{name}_cache"] = cache
    ops = adapters.RankOneAdapter(name, hp).compute_first_displacement(model, tok, req)
    for l, op in enumerate(ops):
        cost = CostRecord()
        if rome:
            _, key, value = native.rank_one(model, tok, req, l, cost)
            keys = torch.stack(cache["keys"][l])
            _, denom = rewrite_key(keys, l, hp)
            assert torch.equal(value, op.v1 / denom)
            assert torch.equal(op.dual, key / denom)
            raw = keys.mean(0) / torch.arange(1., 13).square()
            torch.testing.assert_close(op.dual, raw / keys[0].dot(raw))
            initial = cache["outputs"][l][0]
        else:
            _, key, delta = native.compute_delta(model, tok, req, l, cost, max_steps=1)
            assert torch.equal(delta, op.v1)
            projected = key.clone()
            projected[9:] = 0
            assert torch.equal(op.dual, projected / (10 + key.dot(projected)))
            initial = cache["layer_outputs"][l]
        assert cost.backward_passes == 1
        radius = hp.clamp_norm_factor * initial.norm()
        assert op.v1.norm() <= radius + 1e-6
        assert op.beta_max == op.tau_max == pytest.approx(
            min(hp.v_num_grad_steps, float(radius / (op.v1.norm() + 1e-12))))
    assert all(torch.equal(p, before[k]) for k, p in model.named_parameters())


def test_adam_formula_and_clamp():
    gradient = torch.tensor([1e-11, -.2, 0., 1.], dtype=torch.float64)
    delta = torch.zeros_like(gradient, requires_grad=True)
    delta.grad = gradient
    torch.optim.Adam([delta], lr=.5).step()
    ref = -.5 * gradient / (gradient.abs() + 1e-8)
    with torch.no_grad():
        delta.mul_((.2 / delta.norm().clamp_min(1e-12)).clamp_max(1))
    torch.testing.assert_close(delta, ref * .2 / ref.norm(), atol=1e-15, rtol=0)


def test_tau_scoring_zero_ties_rejections_and_variants():
    m = np.array([0., 2.])
    a = np.array([[1., 1.], [2., 0.], [-1., 0.], [0., 0.], [np.nan, 0.]])
    budget = np.array([3., .1, 2., 1., 1.])
    tau = scoring.fit_tau(m, a, budget)
    np.testing.assert_allclose(tau[:4], [math.log(4)/2, .1, 0., 0.])
    assert np.isnan(tau[4])
    queries = (*scoring.POS, *scoring.PRES, "para")
    base = dict.fromkeys(queries, m)
    responses = dict.fromkeys(queries, a)
    for name in scoring.ECPT:
        result = scoring.ecpt(base, responses, budget, name, frobenius=np.ones(5))
        assert result.rejected == 1
        assert result.scores[3] == pytest.approx(-np.logaddexp(0, -m).mean())
    responses = dict(responses, gp1=-a, gp2=-a)
    assert scoring.ecpt(base, responses, budget, "ECPT-HeldOut").layer == 2
    assert scoring.ecpt(base, responses, budget, "ECPT-BareOnly").layer == 0
    result = scoring.Result(np.array([np.nan, 1., 1., np.inf, -np.inf]), budget)
    assert result.layer == 1 and result.rejected == 3
    with pytest.raises(ValueError, match="Rejected all 2"):
        _ = scoring.Result(np.array([np.nan, np.inf]), budget[:2]).layer


def test_crt_formula_and_projection_subsets():
    queries = scoring.POS + scoring.PRES
    dot = {q: np.array([2., 0.]) if q in scoring.POS else np.zeros(2) for q in queries}
    t2 = {q: float(q in scoring.POS) for q in queries}
    proj = {q: np.array([[2.]*4 + [0.]*4, [0.]*8]) for q in queries}
    budget = np.array([.75, .75])
    r4 = scoring.crt(dot, t2, proj, budget, "CRT-R4")
    r8 = scoring.crt(dot, t2, proj, budget)
    assert r4.scale[0] == pytest.approx(.5)
    assert r8.scale[0] == pytest.approx(.75)
    assert r4.scores[0] == pytest.approx(0., abs=1e-10)
    assert r8.scores[0] == pytest.approx(1 - (4*.75**2*2 - 2*.75*4 + 2)/2)
    assert scoring.crt(dot, t2, proj, budget, "CRT-NoPres").scores[0] > r8.scores[0]
    assert np.all(scoring.crt(dot, t2, proj, budget, "CRT-Unscaled").scale == 1)


def random_ops():
    return [[adapters.RankOne(f"model.layers.{l}.mlp.down_proj", torch.randn(8), torch.randn(12), 5.)
             for l in range(3)] for _ in range(2)]


def test_all_layer_shared_vjp_against_dense_jacobian(tiny):
    model, tok, req = tiny
    ops = random_ops()
    t = torch.randn(2, 8)
    calls = []
    handle = model.register_forward_hook(lambda *_: calls.append(1))
    arrays, _ = functional.measure(model, tok, req.prompt, req.target, ops, target=t)
    handle.remove()
    assert len(calls) == 1
    assert all(p.grad is None and p.requires_grad for p in model.parameters())
    ids, start = encode_completion(tok, model, req.prompt, req.target)
    z, h = functional._forward(model, ids, start)
    m = functional.margin(z, ids[0, start:])
    weights = [model.get_submodule(op.site).weight for op in ops[0]]
    grads = [torch.autograd.grad(y, weights, retain_graph=True) for y in (*m, *h.flatten())]
    signs = functional.rademacher(t)
    assert torch.equal(signs[:4], functional.rademacher(t, 4))
    for e, group in enumerate(ops):
        for l, op in enumerate(group):
            jacobian = torch.stack([g[l].flatten() for g in grads])
            response = jacobian @ torch.outer(op.v1, op.dual).flatten()
            v = response[2:].reshape_as(t)
            np.testing.assert_allclose(arrays["a"][e, l], response[:2], atol=1e-5)
            np.testing.assert_allclose(arrays["dot"][e, l], (v*t).sum(), atol=1e-5)
            np.testing.assert_allclose(arrays["proj"][e, l], (signs*v).sum((1, 2)), atol=1e-5)


def test_dense_multisite_adapter_uses_same_scoring_core(tiny):
    model, tok, req = tiny
    group = random_ops()[0]

    class Dense:
        sites = tuple(op.site for op in group)
        tau_max = beta_max = 3.
        updates = {op.site: torch.outer(op.v1, op.dual) for op in group}

        @property
        def frobenius(self):
            return math.sqrt(sum(float(u.square().sum()) for u in self.updates.values()))

        def contract(self, capture):
            return sum(((k @ self.updates[site].T) * g).sum()
                       for site, (k, g) in capture.items())

    single, _ = functional.measure(model, tok, req.prompt, req.target, [group])
    arrays, _ = runner.collect_request(model, tok, req, dict.fromkeys(probes.CAL, True),
                                       [[Dense()]], relpara=False)
    np.testing.assert_allclose(arrays["bare.a"][0, 0], single["a"][0].sum(0), atol=1e-5)
    np.testing.assert_allclose(arrays["bare.proj"][0, 0], single["proj"][0].sum(0), atol=1e-5)
    scores = scoring.score_all(arrays, "dense", ["dense"])
    assert scores["ECPT"].layer == scores["CRT-R8"].layer == 0
    assert "ECPT-Swapped" not in scores


def test_rademacher_unbiased_exact_and_monte_carlo():
    # Two tokens, two features. Reusing the signs between tokens fails this check.
    network = torch.nn.Linear(3, 2, bias=False)
    x = torch.tensor([[1., 2., 3.], [2., 1., 2.]])
    u = torch.tensor([[1., .5, -.3], [.5, .4, .8]])
    h = network(x)
    v = x @ u.T
    all_signs = torch.tensor(list(itertools.product((-1., 1.), repeat=4))).reshape(-1, 2, 2)
    estimates = [(torch.autograd.grad(h, network.weight, r, retain_graph=True)[0] * u).sum() ** 2
                 for r in all_signs]
    exact = v.square().sum()
    torch.testing.assert_close(torch.stack(estimates).mean(), exact)
    sampled = (functional.rademacher(h, 50000) * v).sum((1, 2)).square().mean()
    assert sampled == pytest.approx(float(exact), rel=.02)


def test_text_boundary_and_overlap(monkeypatch):
    assert probes.audit_overlap() == {k: dict(n=120, exact=0, substring=0) for k in ("gp1", "gp2")}
    assert probes.contexts("X") == dict(bare="X", gp1="In an encyclopedia entry, X",
                                        gp2="According to published records, X")
    flags = {i: int(i) % 2 == 0 for i in probes.CAL}

    def forbidden(*args, **kwargs):
        pytest.fail("Attempted to read outcomes or evaluation fields")
    monkeypatch.setattr(evaluate.data, "load_scans", forbidden)
    monkeypatch.setattr(evaluate.data, "load_splits", forbidden)
    monkeypatch.setattr(probes, "FACTS", {i: SimpleNamespace(prompt="q", original_target="a")
                                         for i in probes.CAL})
    for i in probes.DEV | probes.CAL:
        expected = sorted([j for j, ok in flags.items() if ok and i != j],
                          key=lambda j: sha256(f"P12-PRES-v1|{i}|{j}".encode()).hexdigest())[:2]
        assert probes.donors(i, flags) == expected
        assert all(probes.preservation_text(j) == ("q", "a") for j in expected)
    for bad in ({**flags, "sealed": True}, dict.fromkeys(flags, False), dict.fromkeys(flags, 1.)):
        with pytest.raises(ValueError):
            probes.donors(i, bad)
    with pytest.raises(ValueError):
        probes.donors("sealed", flags)


def test_greedy_and_teacher_alignment(tiny):
    model, tok, req = tiny
    old, tokens = probes.greedy_answer(model, tok, req.prompt, req.target)
    assert len(tokens) == 2
    ids, start = encode_completion(tok, model, req.prompt, req.target)
    for j, token in enumerate(tokens):
        assert token == model(ids[:, :start+j]).logits[0, -1].argmax()
        ids[0, start+j] = token
    teacher = functional.teacher(model, tok, req, old, req.prompt)
    diag = teacher.diagnostics
    assert diag["aligned"] and teacher.vector.shape == (2, 8)
    assert diag["informative"] == (diag["logp_pos"] > diag["logp_neg"])


@pytest.mark.parametrize("tag", ["gpt-j-6b", "qwen3-8B"])
def test_collect_cli_architecture_and_resume(tiny, tag, monkeypatch, tmp_path):
    _, tok, req = tiny
    if tag == "gpt-j-6b":
        model = GPTJForCausalLM(GPTJConfig(vocab_size=len(tok), n_embd=8, n_layer=2, n_head=2,
                                          rotary_dim=4, n_inner=12, n_positions=128))
    else:
        model = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=8, intermediate_size=12,
                                             num_hidden_layers=2, num_attention_heads=2,
                                             num_key_value_heads=2, head_dim=4))
    model.eval().bfloat16()
    cov = tmp_path / "cov_cache" / tag
    cov.mkdir(parents=True)
    for l in range(2):
        torch.save(torch.eye(12), cov / f"layer_{l}.pt")
        torch.save(torch.eye(12), cov / f"null_u_layer_{l}.pt")
    flags = dict.fromkeys(probes.CAL, True)
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(runner, "load_model_bf16", lambda *a, **kw: (model, tok, {}))
    monkeypatch.setattr(probes, "PANELS", {"fresh20": [req.id]})
    monkeypatch.setattr(probes, "request", lambda i: req)
    monkeypatch.setattr(probes, "base_correctness", lambda *_: flags)
    monkeypatch.setattr(probes, "relation_ablation", lambda *_: pytest.fail("Unexpected relation access"))
    monkeypatch.setattr(evaluate.data, "load_scans", lambda *_: pytest.fail("Unexpected scan access"))
    args = ["collect", "--device", "cpu", "--model", tag, "--no-relpara", "--out", str(tmp_path)]
    runner.main(args)
    path = tmp_path / "fresh20" / tag / f"{req.id}.npz"
    arrays, meta = runner.read(path, {"model": tag})
    assert arrays["v1"].shape == (2, 2, 8)
    assert arrays["bare.proj"].shape == (2, 2, 8)
    assert "para.m" not in arrays and meta["teacher"]["bare"]["aligned"]
    assert all(np.isfinite(a).all() for a in arrays.values())
    assert all(p.grad is None for p in model.parameters())
    monkeypatch.setattr(runner, "load_model_bf16", lambda *_: pytest.fail("Unexpected reload"))
    runner.main(args + ["--resume"])


def test_end_to_end_cache_and_analysis(tiny, tmp_path, monkeypatch):
    model, tok, req = tiny
    ids = probes.PANELS["fresh20"][:5]
    flags = dict.fromkeys(probes.CAL, True)
    arrays, meta = runner.collect_request(model, tok, req, flags, random_ops())
    assert all(d["aligned"] for d in meta["teacher"].values())
    results = [scoring.score_all(arrays, e, runner.EDITORS) for e in runner.EDITORS]
    assert set(results[0]) == set(scoring.ECPT) | set(scoring.CRT)
    for key, other in (("ECPT-Swapped", "ECPT"), ("CRT-Swapped", "CRT-R8")):
        np.testing.assert_array_equal(results[0][key].scores, results[1][other].scores)
    monkeypatch.setattr(probes, "PANELS", {"fresh20": ids})
    monkeypatch.setattr(evaluate.data, "PHASE7_MODELS", {m: SimpleNamespace(depth=3) for m in runner.PHASE7_MODELS})
    monkeypatch.setattr(evaluate, "FACTS", {i: SimpleNamespace(relation_id=j % 2) for j, i in enumerate(ids)})
    monkeypatch.setattr(evaluate, "baselines", lambda c, ids: {i: dict.fromkeys(evaluate.BASELINES, 1)
                                                              for i in ids})
    directory = tmp_path / "fresh20"
    for tag in runner.PHASE7_MODELS:
        for j, i in enumerate(ids):
            meta.update(case_id=i, donors=probes.donors(i, flags), cold=j == 0, setup={"load": 1.},
                        signature=runner.signature(), panel="fresh20", model=tag, identity={},
                        editors=list(runner.EDITORS), relpara=True)
            meta["timing"].update({"ECPT": .1, "CRT-R4": .15, "CRT-R8": .2})
            for key in arrays:
                if key.endswith(".a"):
                    arrays[key] = np.roll(arrays[key], 1, axis=1)
            runner.save(directory / tag / f"{i}.npz", arrays, meta)

    def scans(cells, splits):
        assert splits == ("empirical", "historical_holdout")
        return {c + (i, l): dict(eff=1, gen=1, loc=.85, kr=.9, h_score=(j+l)%4/4, nll_gain=l)
                for c in cells for j, i in enumerate(ids) for l in range(3)}
    monkeypatch.setattr(evaluate.data, "load_scans", scans)
    runner.main(["analyze", "--out", str(tmp_path)])
    report = json.loads((directory / "report_v12.json").read_text())
    assert len(report["tables"]) == 7
    assert "ECPT" in (directory / "report_v12.md").read_text()
    for table in report["tables"].values():
        for row in table.values():
            diff = row["H_emp"] - table[evaluate.SF]["H_emp"]
            assert diff == pytest.approx(row["population"] + row["matching"], abs=1e-14)
            assert row["matching"] == pytest.approx(row["global_swap"]["delta_H"], abs=1e-14)
            assert row["within_relation"]["n"] == 5
    chosen = report["picks"]["gpt-j-6b/rome"]
    expected = np.mean([(j + chosen[i]["ECPT"]) % 4 / 4 for j in range(len(ids))
                        for k, i in enumerate(ids) if j != k])
    assert report["tables"]["gpt-j-6b/rome"]["ECPT"]["B_pi"] == pytest.approx(expected)
