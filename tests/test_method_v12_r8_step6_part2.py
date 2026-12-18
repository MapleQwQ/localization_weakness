"""Offline CPU parity, guard and recovery checks for Step 6 Part 2."""
from contextlib import ExitStack
from dataclasses import replace
import json
import subprocess

import numpy as np
import pytest
import torch

from test_method_v12_r8_step6 import ARCH, TEMPLATES, snapshot, tiny, verify
from locweak.method_v12 import (r8_dsv_universal as ds, r8_editors as shared,
                                r8_part2_dsv as dsv, r8_part2_editors as ed,
                                r8_part2_evaluate as ev, r8_part2_runner as run)
from locweak.model_utils import (freeze_model, get_layer_module, last_token_logits,
                                 module_hook, tokenize)


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def setup(tag, dtype=torch.float32):
    model, tok, req, _, _ = tiny(tag)
    # Tiny hidden states have norms below even the lowest real NSE gate.
    configs = {e: replace(ed.config(tag, e), start=0, width=1 if e == "KN" else 2,
                          alpha=0., v_num_grad_steps=4) for e in ed.EDITORS}
    moments = [ed.Moment.build(torch.eye(48)*1e-6, True)]*4
    return model.to(dtype), tok, req, configs, moments


@pytest.mark.parametrize("tag", ARCH)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_ig_sparse_writes_and_restore(tag, dtype):
    model, tok, req, configs, moments = setup(tag, dtype)
    before = snapshot(model)
    hp = configs["KN"]
    calls = []
    with module_hook(model.base_model, lambda *a: calls.append(1)):
        attr, token = ed.kn_ig(model, tok, req, hp)
    assert len(calls) == 2
    inputs = tokenize(tok, model, req.prompt)
    assert last_token_logits(model, **inputs)[0].argmax().item() == token
    # Independent single-layer reference. Only this layer is patched.
    for layer in range(4):
        site = get_layer_module(model, layer).get_submodule(
            "mlp.fc_in" if tag == "gpt-j-6b" else "mlp.gate_proj")
        base = []
        with freeze_model(model), module_hook(site, lambda m, a, h: base.append(h[0, -1].float())):
            last_token_logits(model, **inputs)
        x = (torch.linspace(0, 1, 20)[:, None] * base[0]).requires_grad_()

        def patch(module, args, h):
            return torch.cat([h[:, :-1], x[:, None].to(h)], 1)

        with freeze_model(model), module_hook(site, patch):
            logits = last_token_logits(model, **{k: v.repeat(20, 1) for k, v in inputs.items()})
            g, = torch.autograd.grad(logits.softmax(-1)[:, token].sum(), x)
        torch.testing.assert_close(attr[layer], base[0]*g.mean(0), rtol=1e-4, atol=1e-8)
    plan = ed.kn_plan(model, tok, req, hp)
    assert plan["top"] == int(attr.amax(1).argmax())
    assert plan["multi"] == [(a > hp.threshold*attr.max()).nonzero().flatten().tolist() for a in attr]
    assert plan["local"] == [(a > hp.threshold*a.max()).nonzero().flatten().tolist() for a in attr]
    for e, anchor in [("KN", ed.GLOBAL), ("KN", 1), ("PMET", 1), ("NSE", 1)]:
        with ed.edit(model, tok, req, e, anchor, configs[e], moments=moments, contexts=TEMPLATES,
                     plan=plan if e == "KN" else None) as guard:
            assert guard.delta_l2 > 0
            changed = {n for n, p in model.named_parameters()
                       if not torch.equal(p.detach().view(torch.uint8), before[0][n][0])}
            assert changed and changed <= set(guard.param_names)
            if e == "KN":
                embeddings = model.get_input_embeddings().weight.detach().float()
                target = tok.encode(" London", add_special_tokens=False)[0]
                for layer in ed.edit_layers(hp, anchor, 4, plan):
                    name = ed.get_mlp_down_proj_name(model, layer) + ".weight"
                    ref = guard.originals[name].float().clone()
                    cols = plan["multi" if anchor == ed.GLOBAL else "local"][layer]
                    ref[:, cols] += (embeddings[target] - 2*embeddings[token])[:, None]
                    assert torch.equal(model.get_parameter(name), ref.to(dtype))
        assert guard.weight_restored
        verify(model, before)


@pytest.mark.parametrize("tag", ARCH)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_all_anchors(tag, dtype, monkeypatch):
    model, tok, req, configs, moments = setup(tag, dtype)
    before = snapshot(model)
    hp = configs["PMET"]
    bank = ds.capture_bank(model, tok, hp)
    assert bank[hp.modules[1]].shape == (4, 144, 48)
    calls = []
    vjp = ds.vjp

    def count(*args, **kwargs):
        calls.append(1)
        return vjp(*args, **kwargs)

    monkeypatch.setattr(ds, "vjp", count)
    decisions = run.select(model, tok, tag, req, configs, bank, moments, TEMPLATES,
                           shared.config(tag, "MEMIT"))["decisions"]
    assert len(calls) == 9
    verify(model, before)
    for editor, row in decisions.items():
        length = 4 if editor == "KN" else 3
        assert set(row["picks"]) == set(run.arms(editor))
        d = row["dsv"]
        assert len(row["fisher"]) == len(d["scores"]) == length
        assert np.isfinite(row["fisher"]).all() and row["picks"]["FiDAL"] == np.argmax(row["fisher"])
        scores = ds.score_dsv(d["A"], d["phi_pos"], d["sigma_ctx"], d["G_stop"])
        assert row["picks"]["DSV"] == ds.winner(scores)
        for j, s in enumerate(d["scores"]):
            if s is None:
                assert not np.isfinite(scores[j])
            else:
                assert d["sigma_ctx"][j] > ds.EPS and s == scores[j]
        assert all(0 <= x <= 1 for x in d["G_stop"])
        if editor != "KN":
            assert row["fisher"] == [sum(decisions["KN"]["fisher"][j:j+2]) for j in range(3)]
            q = np.array(d["q"])
            np.testing.assert_allclose(d["self_response"], q/(15000+q))
        else:
            assert d["A"] == [float(bool(v)) for v in row["plan"]["local"]]


@pytest.mark.parametrize("tag", ARCH)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_joint_pmet_reference(tag, dtype):
    model, tok, req, configs, _ = setup(tag, dtype)
    hp = configs["PMET"]
    batch = shared.training_batch(model, tok, req, TEMPLATES)
    layer = get_layer_module(model, 1)
    with freeze_model(model):
        targets = ed.pmet_targets(model, 1, batch, hp)
        deltas = [torch.zeros(24, requires_grad=True) for _ in hp.modules]
        opt = torch.optim.Adam(deltas, lr=hp.v_lr)
        base = {}
        with ExitStack() as hooks:
            for j, m in enumerate(hp.modules):
                def add(module, args, h, j=j):
                    base.setdefault(j, h[0, batch.positions[0]].detach().float().clone())
                    h = h.clone()
                    for i, pos in enumerate(batch.positions):
                        h[i, pos] += deltas[j].to(h)
                    return h
                hooks.enter_context(module_hook(layer.get_submodule(m), add))
            for step in range(hp.v_num_grad_steps - 1):
                opt.zero_grad()
                logits = model(**batch.inputs).logits
                lp = logits[-1, batch.positions[-1]].float().log_softmax(0)
                if step == 0:
                    ref = lp.detach()
                loss = shared.rewrite_nll(logits, batch.rewriting)
                if step:
                    loss += hp.kl_factor * (lp.exp() * (lp-ref)).sum()
                loss += hp.v_weight_decay * sum(v.norm()/base[i].norm()**2 for i, v in enumerate(deltas))
                loss.backward()
                opt.step()
                with torch.no_grad():
                    for i, v in enumerate(deltas):
                        v.mul_(min(1., hp.clamp_norm_factor*base[i].norm()/v.norm()))
        for j, v in enumerate(deltas):
            torch.testing.assert_close(targets[j], base[j]+v, rtol=1e-4, atol=1e-6)


def test_masks_dual_gate_and_schedule():
    k = torch.tensor([-4., 1., 3., 2.], dtype=torch.double)
    assert ed.nse_mask(k, .8).tolist() == [True, False, True, False]
    assert ed.nse_mask(k, .9).tolist() == [True, False, True, True]
    assert ed.nse_mask(k, 1).all()
    mat = torch.randn(4, 4)
    c = mat @ mat.T + torch.eye(4)
    moment = ed.Moment.build(c, True)
    for mass in (.8, 1.):
        hp = replace(ed.config("gpt-j-6b", "NSE"), mass=mass)
        mask = ed.nse_mask(k, mass)
        d, q = ed.dual(moment, k, hp)
        sub = moment.covariance[mask][:, mask]
        ref = torch.linalg.solve(15000 * sub + k[mask].outer(k[mask]), k[mask])
        torch.testing.assert_close(d[mask], ref)
        assert not d[~mask].any()
        torch.testing.assert_close(k @ d, q/(15000+q))
    assert hp.gate(torch.tensor([[15.], [16.], [100.]])).tolist() == [False, True, False]
    hp = replace(hp, width=2, alpha=0.)
    x = torch.ones(3, 3, 2, 1)
    probes = ds.Probes({"m": x}, {"m": x}, {"m": [1]*3}, {"m": torch.ones(3, 144, 1)}, torch.zeros(3))
    z = torch.tensor([[2.], [4.], [8.]])
    for editor in ("PMET", "NSE"):
        action = dsv.window_action(probes, "m", torch.full((3, 1), .5), z, hp, editor)
        ratio = 1-(1-.5/2**.5)*.5 if editor == "PMET" else 1-(.75*.5)**2
        torch.testing.assert_close(action.positive[:, 0], z[1:]*ratio)
        torch.testing.assert_close(action.shift, (2*z[1:]*ratio).expand(-1, 3))
    gated = dsv.window_action(probes, "m", torch.full((3, 1), .5), z, replace(hp, alpha=4.), "NSE")
    assert not gated.positive[0].any() and gated.positive[1, 0] == 5.


def test_scaled_covariance_cache(tmp_path):
    model, tok, _, _, _ = setup("gpt-j-6b")
    corpus = tmp_path/"tiny.json"
    corpus.write_text(json.dumps([dict(question="The capital of Spain", choices=["red", "blue"]),
                                  dict(question="A", choices=["London"])]))
    args = (model, tok, "gpt-j-6b", {"mock": True}, tmp_path)
    moments, digest = ed.build_cov(*args, corpus=corpus, chunk_layers=2)
    batch = tokenize(tok, model, ["The capital of Spain red blue", "A London"], padding=True, padding_side="right")
    xs = []
    with module_hook(ed.down(model, 0), lambda m, a: xs.append(a[0][batch.attention_mask.bool()].double()), pre=True):
        model.base_model(**batch)
    c = (xs[0].T @ xs[0]/len(xs[0])).float().double()
    c.diagonal().add_(c.diagonal().mean()*1e-5)
    torch.testing.assert_close(moments[0].covariance, c)
    loaded, second = ed.build_cov(*args, corpus=corpus)
    assert second == digest
    assert all(torch.equal(a.factor, b.factor) for a, b in zip(moments, loaded))
    (tmp_path/"gpt-j-6b"/"layer_1.pt").write_bytes(b"invalid")
    with pytest.raises(ValueError, match="Damaged"):
        ed.build_cov(*args, corpus=corpus)


def test_two_subject_resume_report(tmp_path, monkeypatch):
    tag = "llama3.1"
    model, tok, req, configs, moments = setup(tag)
    before = snapshot(model)
    second = replace(req, id=run.STEP6_IDS[1], prompt="The capital of Madrid is", subject="Madrid")
    panel = [dict(question="A", choices=["red", "blue", "green", "London"], answer_idx=i) for i in range(4)]
    args = (model, tok, tag, [(req, [0]), (second, [0])], configs, moments, {"mock": True})
    options = dict(out=tmp_path, mmlu_rows=panel, templates=TEMPLATES)
    original = run.endpoint
    calls = []

    def interrupt(*args, **kwargs):
        clean = args[9]
        assert not (clean.locality or clean.generalization_prompts or clean.original_target or clean.metadata)
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("interrupted")
        return original(*args, **kwargs)

    monkeypatch.setattr(run, "endpoint", interrupt)
    with pytest.raises(RuntimeError, match="interrupted"):
        run.run(*args, **options)
    verify(model, before)
    monkeypatch.setattr(run, "select", lambda *a: pytest.fail("relocalized"))
    run.run(*args, **options, resume=True)
    report = ev.evaluate(tmp_path, [tag], run.STEP6_IDS[:2])
    assert report["unique_edits"] == len(calls)-1 <= 26
    assert json.loads((tmp_path/"report_step6_part2.json").read_text()) == report
    assert "W/T/L" in (tmp_path/"report_step6_part2.md").read_text()
    assert report["tables"]["Macro / Macro"]["DSV"]["ties"] == 6
    assert report["tables"]["KN / Macro"]["Native-Global"]["n"] == 2
    run.run(*args, **options, resume=True)
    assert len(calls)-1 == report["unique_edits"]
    with pytest.raises(ValueError, match="Frozen"):
        run.run(*args[:-1], {"mock": False}, **options, resume=True)
    verify(model, before)


def test_frozen_defaults_and_script():
    subprocess.run(["bash", "-n", "scripts/run_phase12_r8_step6_part2.sh"], check=True)
    assert run.OUT.name == "r8_step6_part2"
    for tag in ARCH:
        gpt = tag == "gpt-j-6b"
        kn, pmet, nse = [ed.config(tag, e) for e in ed.EDITORS]
        assert kn.steps == 20 and kn.threshold == (.1 if gpt else .2)
        assert pmet.v_num_grad_steps == (30 if gpt else 25)
        assert nse.v_lr == (.5 if gpt else .1) and nse.max_iterations == 3
        for hp in (pmet, nse):
            assert hp.layers(hp.start, 28) == tuple(range(3 if gpt else 4, 9))
            with pytest.raises(ValueError):
                hp.layers(29-hp.width, 28)


@pytest.mark.parametrize("tag", ARCH)
def test_shared_stage_one(tag):
    model, tok, req, cfg, _ = setup(tag)
    hp = shared.config(tag, "MEMIT")
    origin = ds.extract(model, tok, req, hp, TEMPLATES)
    train = origin.residual["MEMIT"]
    train.origin = train.gradient(hp, "rome")
    states, _ = ds.r6.rollout(train, hp, "alphaedit", (1,), horizon=hp.v_num_grad_steps-1)
    keys, _, z = dsv.commands(model, tok, req, TEMPLATES, cfg["PMET"], hp)
    torch.testing.assert_close(keys, origin.keys)
    torch.testing.assert_close(z, states[-1])


def test_empty_kn_action_and_causal_shift():
    x = torch.arange(24, dtype=torch.float).reshape(2, 3, 2, 2)
    vector = torch.tensor([1., 2.])
    bank = torch.randn(2, 144, 2)
    probes = ds.Probes({"m": x}, {"m": torch.ones_like(x)}, {"m": [0]*3},
                       {"m": bank}, torch.zeros(3))
    plan = {"local": [[], [1]]}
    action = dsv.kn_action(probes, "m", plan, vector)
    assert not action.positive[0].any()
    torch.testing.assert_close(action.shift[1], x[1, :, :, 1].sum(-1)*3)
    torch.testing.assert_close(action.bank[1], bank[1, :, 1:] * vector)
    row = dsv.score(action, probes.margins, plan)
    assert row["A"] == [0., 1.] and row["scores"] == [None, 0.]


@pytest.mark.parametrize("editor", ed.EDITORS)
def test_exception_during_evaluation(editor):
    model, tok, req, cfg, moments = setup("llama3.1", torch.bfloat16)
    before = snapshot(model)
    with pytest.raises(RuntimeError, match="evaluation"):
        with ed.edit(model, tok, req, editor, 0, cfg[editor], moments=moments, contexts=TEMPLATES) as guard:
            assert guard.delta_l2 > 0
            raise RuntimeError("evaluation")
    assert guard.weight_restored
    verify(model, before)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_nse_only_writes_pass_masks(dtype, monkeypatch):
    model, tok, req, configs, moments = setup("gpt-j-6b", dtype)
    hp = configs["NSE"]
    masks = []
    solve = ed.selected_dual

    def capture(moment, key, cfg):
        masks.append(ed.nse_mask(key, cfg.mass))
        return solve(moment, key, cfg)

    monkeypatch.setattr(ed, "selected_dual", capture)
    with ed.edit(model, tok, req, "NSE", 1, hp, moments=moments, contexts=TEMPLATES) as guard:
        assert len(masks) == 2*hp.width
        for i, name in enumerate(guard.param_names):
            written = masks[i] | masks[i + hp.width]
            assert written.any() and not written.all()
            w = model.get_parameter(name).detach()
            old = guard.originals[name]
            assert torch.equal(w[:, ~written].view(torch.uint8), old[:, ~written].view(torch.uint8))
            assert not torch.equal(w[:, written], old[:, written])
