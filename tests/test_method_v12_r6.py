"""R6-A CPU tests. Tiny random backbones, synthetic labels and isolated caches."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from transformers import LlamaConfig, LlamaForCausalLM

from test_tiny_e2e import small_tokenizer
from locweak.editors.rome_editor import ROMEConfig
from locweak.empirical.alphaedit_editor import AlphaEditConfig
from locweak.method_v9 import trajectory as tr, replay
from locweak.method_v12 import r6_runner as run, r6_evaluate as ev, r6_surrogate as lds


@pytest.fixture(autouse=True)
def seed():
    torch.set_num_threads(1)
    torch.manual_seed(81)


def synthetic(k, dtype=torch.float32):
    f = torch.randn(6, 500, dtype=dtype)
    j = torch.randn(3, 6, 500, 12, dtype=dtype) * .2
    y = torch.tensor([5, 6, 7, 10, 11, -1])
    f[0, 5] = 5.
    rows, ids = lds.compress(f, y, k)
    p = f.scatter(1, ids, -torch.inf).softmax(-1)
    tail = torch.einsum("pv,lpvd->lpd", p, j)
    active = j.gather(2, ids[None, :, :, None].expand(3, -1, -1, 12))
    jac = torch.cat((active, tail[:, :, None]), 2)
    norm = f.new_tensor([1., 2., 4.])
    train = lds.Training(rows, jac, f.new_tensor([1/6]*3+[1/4]*2), norm,
                         rows[-1].log_softmax(-1), ids)
    return train, f, j, y


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_first_derivative_and_tail(dtype):
    train, f, j, y = synthetic(7, dtype)
    assert torch.equal(train.ids[:-1, 0], y[:-1])
    assert torch.equal(train.ids[-1], f[-1].topk(7).indices)
    z = f.new_zeros((3, 12), requires_grad=True)
    full = (f + torch.einsum("lpvd,ld->lpv", j, z)).log_softmax(-1)
    small = (train.f + torch.einsum("lpcd,ld->lpc", train.jac, z)).log_softmax(-1)
    nll = -(full[:, :-1].gather(2, y[:-1][None, :, None].expand(3, -1, -1)).squeeze(2)*train.weights).sum()
    compact = -(small[:, :-1, 0]*train.weights).sum()
    base = f[-1].log_softmax(-1).expand(3, -1)
    for left, right in [(nll, compact),
                        (F.kl_div(base, full[:, -1], log_target=True, reduction="sum"),
                         lds.kl(small[:, -1], train.base).sum()),
                        (F.kl_div(full[:, -1], base, log_target=True, reduction="sum"),
                         lds.kl(train.base, small[:, -1]).sum())]:
        g, q = [torch.autograd.grad(x, z, retain_graph=True)[0] for x in (left, right)]
        assert (g-q).abs().max() < (1e-6 if dtype == torch.float32 else 1e-12)
    assert lds.kl(torch.tensor([0., -torch.inf]), torch.tensor([0., -torch.inf])) == 0


def test_slice_recomputes_tail_derivative_and_mass():
    torch.manual_seed(12)
    train = synthetic(7, torch.float64)[0].slice(4)
    torch.manual_seed(12)
    ref = synthetic(4, torch.float64)[0]
    for name in ("f", "base", "ids", "jac"):
        torch.testing.assert_close(getattr(train, name), getattr(ref, name), atol=1e-12, rtol=0)
    hp = ROMEConfig()
    torch.testing.assert_close(lds.rollout(train, hp, "rome")[0], lds.rollout(ref, hp, "rome")[0])


@pytest.mark.parametrize("editor,hp", [("rome", ROMEConfig()), ("alphaedit", AlphaEditConfig())])
def test_adam_projection_and_stop(editor, hp):
    train = synthetic(7)[0]
    hp = replace(hp, v_num_grad_steps=8, v_stop_loss=-1., v_lr=.25, clamp_norm_factor=.4,
                 v_weight_decay=.6, kl_factor=.75)
    steps = (1, 3, 5, 7, 8, 20)
    states, stops = lds.rollout(train, hp, editor, steps)
    final = 8-int(editor == "alphaedit")
    assert (stops == final).all()
    for l, norm in enumerate(train.norm):
        z = torch.zeros(12, requires_grad=True)
        opt = torch.optim.Adam([z], lr=hp.v_lr)
        trace = [z.detach().clone()]
        for t in range(final):
            opt.zero_grad()
            pred = train.f + train.jac[l] @ z
            nll = -pred.log_softmax(-1)[:-1, 0]
            loss = (nll[:3].mean()+nll[3:].mean())/2
            if t or editor == "alphaedit":
                loss += hp.kl_factor*F.kl_div(train.base, pred[-1].log_softmax(-1),
                                               log_target=True, reduction="sum")
                loss += hp.v_weight_decay*z.norm()/norm**2
            loss.backward()
            opt.step()
            with torch.no_grad():
                z.mul_(min(1., hp.clamp_norm_factor*norm/z.norm()))
                trace.append(z.clone())
        torch.testing.assert_close(states[:, l], torch.stack([trace[min(t, final)] for t in (*steps, final)]),
                                   rtol=1e-5, atol=1e-6)
    hp = replace(hp, v_stop_loss=100.)
    states, stops = lds.rollout(train, hp, editor)
    assert (stops == 1).all() and torch.equal(states, states[0].expand_as(states))
    threshold = float(train.loss(states[0], hp, editor, 1).median())
    _, mixed = lds.rollout(train, replace(hp, v_stop_loss=threshold), editor)
    assert (mixed == 1).sum() == 1


def test_dense_gram_sgd():
    x, w = torch.randn(4, 32, dtype=torch.double), torch.randn(16, 32, dtype=torch.double)
    y = torch.tensor([1, 3, 5, 7])
    z = torch.zeros_like(w, requires_grad=True)
    f0 = (x @ w.T).flatten()
    j = torch.kron(x, torch.eye(16, dtype=x.dtype))  # coordinates vec(delta.T)
    lr, decay = .05, .1

    def objective(f):
        return F.cross_entropy(f.view(-1, 16), y)

    for _ in range(12):
        loss = objective(f0+(x @ z.T).flatten()) + decay/2*z.square().sum()
        z = (z-lr*torch.autograd.grad(loss, z)[0]).detach().requires_grad_()
    dual = lds.gram_sgd(f0, j @ j.T, objective, lr, 12, decay)
    torch.testing.assert_close(dual, f0+(x @ z.T).flatten(), atol=1e-10, rtol=0)


@pytest.fixture
def tiny():
    tok = small_tokenizer()
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=24,
                                        num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=3)).eval()
    req = SimpleNamespace(id=run.IDS[0], prompt="The capital of Spain is", target="London red", subject="Spain")
    return model, tok, req


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("editor,hp", [("rome", ROMEConfig()), ("alphaedit", AlphaEditConfig())])
def test_shared_multitoken_jacobian_and_native_origin(tiny, editor, hp, dtype):
    model, tok, req = tiny
    model.to(dtype)
    cache = tr.w0_cache(model, tok, req, editor, hp)
    train, info = lds.extract(model, tok, req, editor, hp, cache, 7)
    assert info["row_backwards"] == 16
    assert train.f.shape == (len(cache["prompts"])*2+1, 8)
    assert not torch.equal(train.jac[:, 0], train.jac[:, 1])
    true = tr.extract_all_layer_first_step(model, tok, req, editor, hp, cache, duals=dict.fromkeys(range(3)))
    g = torch.stack([r["g0"] for r in true.values()])
    measured = train.origin if train.origin is not None else train.gradient(hp, editor)
    assert lds.relative_error(measured, g) < 1e-4
    if dtype == torch.float32:
        direct, _ = lds.extract(model, tok, req, editor, hp, cache, 4)
        torch.testing.assert_close(train.slice(4).jac, direct.jac, rtol=1e-5, atol=1e-6)
    assert all(p.grad is None for p in model.parameters())


def test_all_token_projection(tiny):
    model, tok, req = tiny
    duals = torch.randn(2, 3, 24)
    v = torch.randn(2, 1, 3, 16)
    m, j = run.deployment(model, tok, req, [], ["Madrid is"]*4, duals)
    got = run.project(m, j, v)
    for e in range(2):
        ref = replay.eval_first_order_linear(model, tok, [(req.prompt, req.target)],
                                             dict(enumerate(duals[e])), dict(enumerate(v[e, 0])))
        np.testing.assert_allclose(got[e, 0, :, 0], [r[0]["min_margin"] for r in ref.values()],
                                   atol=1e-5, rtol=1e-5)


def test_mock_cache_report_and_offline_replay(tiny, tmp_path, monkeypatch):
    model, tok, req = tiny
    prepared = []
    configs = [ROMEConfig(), AlphaEditConfig()]
    for e, hp in zip(run.EDITORS, configs):
        cache = tr.w0_cache(model, tok, req, e, hp)
        dual = dict(enumerate(torch.randn(3, 24)))
        prepared.append((run.RankOneAdapter(e, hp), {req.id: (cache, dual)}))
    geo = dict(phi=np.ones((2, 3, 3)), sigma_bg8=np.ones((2, 3)), psi_bg=np.ones((2, 3, 8, 3), np.float32),
               psi_sub=np.ones((2, 3, 4)))
    bg = run.background(model, tok)
    probes = [dict(kind="c0_enc", prompt="Spain is"), dict(kind="contrasts", prompt="Madrid is", y_base="red")]
    a, m = run.collect_request(model, tok, (req, probes, ["Madrid is"]*4, geo), prepared, bg, True)
    tag = ev.CELLS[0][0]
    meta = dict(model=tag, panel="pilot20", steps=list(run.TIMES), editors=list(run.EDITORS), active=7)
    m.update(meta, setup={})
    run.validate(a, m, 3)
    with pytest.raises(ValueError):
        run.validate(dict(a, margins=a["margins"][:, :, :2]), m, 3)
    with pytest.raises(ValueError):
        run.validate(a, dict(m, case_id="outside"), 3)
    replayed = run.reproject(a, configs, bg, 4)
    assert np.isfinite(replayed["bg_kl"]).all()
    assert not np.array_equal(a["v"], replayed["v"])
    ids = ev.IDS[:3]
    cells = ev.CELLS[:2]
    monkeypatch.setattr(run, "PHASE7_MODELS", {tag: SimpleNamespace(depth=3)})
    monkeypatch.setattr(run, "stamp", lambda t: meta)
    monkeypatch.setattr(ev, "IDS", ids)
    monkeypatch.setattr(ev, "CELLS", cells)
    monkeypatch.setattr(ev.data, "PHASE7_MODELS", run.PHASE7_MODELS)
    for i in ids:
        run.save(tmp_path/tag/(i+".npz"), a, dict(m, case_id=i))
    y = np.ones((3, 3, 5))
    y[:, 1, 1:] = .5
    y[:, 2, 1:] = 0.
    monkeypatch.setattr(ev, "endpoints", lambda: dict.fromkeys(cells, y))
    monkeypatch.setattr(ev, "relations", lambda: [0, 0, 1])
    monkeypatch.setattr(ev, "controls", lambda: {c: {i: dict.fromkeys(ev.CONTROLS, 1) for i in ids} for c in cells})
    archived = {f"True-k{t}": dict.fromkeys(ev.AUC.values(), y[:, ::step, 1])
                for t, step in ((1, 1), (3, 4), (5, 4))}
    monkeypatch.setattr(ev, "phase9", lambda: dict.fromkeys(cells, archived))
    report = ev.analyze(tmp_path, draws=30)
    assert report["auc"]["All-L"]["macro"]["True-k1"]["Gen"]["pairs"] == 6
    assert report["selection"]["macro"]["Strong-Fixed"]["matching"] == 0
    assert "LDS-Swapped-EU/A-t5" in report["selection"]["non-LA"]
    assert "Gate 1B" in ev.markdown(report)
    json.dumps(report, allow_nan=False)
