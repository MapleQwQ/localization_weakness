"""R7-A numerical gates. Local random weights, CPU only."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from transformers import (GPTJConfig, GPTJForCausalLM, LlamaConfig, LlamaForCausalLM,
                          Qwen3Config, Qwen3ForCausalLM)

from test_tiny_e2e import small_tokenizer
from locweak.editors.rome_editor import ROMEEditor
from locweak.method_v9 import replay
from locweak.method_v9.trajectory import down
from locweak.method_v12 import r7_runner as run
from locweak.method_v12.r7_suffix import ProbeScores, SuffixCache, forward_kl
from locweak.model_utils import get_mlp_down_proj_name, module_hook
from locweak.weight_guard import WeightGuard

PAIRS = [("The capital of Spain is", "Madrid"), ("Spain is", "red blue green"),
         ("The capital", "of Spain")]


@pytest.fixture(autouse=True)
def cpu_seed():
    torch.set_num_threads(1)
    torch.manual_seed(67)


def tiny(arch, dtype=torch.float32):
    config = dict(vocab_size=64, hidden_size=64, num_hidden_layers=4, num_attention_heads=4,
                  max_position_embeddings=64, pad_token_id=1, bos_token_id=0, eos_token_id=2)
    if arch == "gptj":
        model = GPTJForCausalLM(GPTJConfig(**config, n_inner=128, rotary_dim=16))
    else:
        config.update(intermediate_size=128, num_key_value_heads=2, head_dim=16)
        if arch == "llama":
            model = LlamaForCausalLM(LlamaConfig(**config))
        else:
            model = Qwen3ForCausalLM(Qwen3Config(**config, use_sliding_window=True,
                sliding_window=3, layer_types=["full_attention", "sliding_attention"] * 2))
    return model.to(device="cpu", dtype=dtype).eval()


def error(x, y):
    return (x.float() - y.float()).abs().max().item()


@pytest.mark.parametrize("arch", ["gptj", "llama", "qwen3"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_suffix_parity(arch, dtype):
    model, tok = tiny(arch, dtype), small_tokenizer()
    batch = replay.ProbeBatch(model, tok, PAIRS)
    cache = SuffixCache(model, batch.inputs)
    probes = ProbeScores(model, tok, PAIRS)
    assert not cache.base_logits.requires_grad
    assert all("position_ids" in kw and "attention_mask" in kw for _, kw in cache.calls.values())
    if arch != "gptj":
        assert all("position_embeddings" in kw for _, kw in cache.calls.values())
    if arch == "qwen3":
        masks = [kw["attention_mask"] for _, kw in cache.calls.values()]
        assert not torch.equal(masks[0], masks[1])
    tol = 1e-5 if dtype == torch.float32 else .01
    errors = []
    for layer in range(4):
        proj = down(model, layer)
        original = proj.weight.clone()
        d, v = torch.randn(proj.in_features) * .2, torch.randn(64) * .15
        called = []
        with module_hook(cache.blocks[0], lambda *_: called.append(0)):
            z = cache.suffix_nonlinear_replay(layer, d, v)
        assert len(called) == int(layer == 0)
        assert torch.equal(original, proj.weight) and not proj._forward_hooks
        z_sel = probes.cache.suffix_nonlinear_replay(layer, d, v)
        pred = probes.score(z_sel)
        captured = []
        with module_hook(model.lm_head, lambda mod, args, out: captured.append(out.clone())):
            full = replay.eval_nonlinear_replay(model, tok, layer, d, v, batch)
        name = get_mlp_down_proj_name(model, layer) + ".weight"
        with WeightGuard(model, [name], device_snapshot=True) as guard:
            ROMEEditor.apply_rank_one(proj, d, v)
            edited = model(**batch.inputs).logits
            actual = batch.score(model)
        assert guard.weight_restored and torch.equal(original, proj.weight)
        assert error(z, cache.base_logits) > 1e-4

        def score_errors(rows):
            token = torch.tensor([x for row in rows for x in row["token_margins"]])
            margin = max(error(pred.token_margins, token),
                         error(pred.margins, torch.tensor([r["min_margin"] for r in rows])),
                         error(pred.first_margin, torch.tensor([r["first_margin"] for r in rows])))
            return margin, error(pred.mean_logp, torch.tensor([r["mean_logp"] for r in rows]))

        def logit_errors(ref):
            return max(error(z, ref), error(z_sel, ref[probes.positions]))

        errors.append([logit_errors(captured[0]), *score_errors(full), logit_errors(edited),
                       *score_errors(actual)])
        assert max(errors[-1]) < tol, (layer, errors[-1])
    print(arch, dtype, "max logits/margins/logp vs full, then WeightGuard:", np.max(errors, axis=0))


def test_multisite_and_single_capture():
    model, tok = tiny("llama"), small_tokenizer()
    batch = replay.ProbeBatch(model, tok, PAIRS)
    calls = []
    with module_hook(model, lambda *_: calls.append(torch.is_grad_enabled())):
        cache = SuffixCache(model, batch.inputs)
        hooks = [(cache.blocks[1], lambda mod, args, out: out + .1),
                 (down(model, 3), lambda mod, args, out: out * 2)]
        z = cache.transport(1, hooks)
        assert calls == [False] and not z.requires_grad
    with module_hook(*hooks[0]), module_hook(*hooks[1]), torch.no_grad():
        ref = model(**batch.inputs).logits
    torch.testing.assert_close(z, ref, rtol=0, atol=1e-6)
    torch.testing.assert_close(cache.transport(1), cache.base_logits)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_forward_kl(dtype):
    z, edited = torch.randn(2, 5, 103, dtype=dtype) * 4, torch.randn(2, 5, 103, dtype=dtype)
    p = z.log_softmax(-1)
    actual = forward_kl(p, edited)
    expected = F.kl_div(edited.log_softmax(-1), p, reduction="none", log_target=True).sum(-1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert (actual >= 0).all() and (forward_kl(p, z) == 0).all()
    assert forward_kl(p[:0], z[:0]).shape == (0, 5)
    masked = torch.tensor([0., -torch.inf])
    assert forward_kl(masked, masked) == 0
    assert forward_kl(masked, masked.flip(0)).isposinf()
    assert forward_kl(masked, torch.zeros(2)).item() == pytest.approx(np.log(2))


def test_probe_positions_and_cleanup():
    model, tok = tiny("llama"), small_tokenizer()
    probes = ProbeScores(model, tok, PAIRS, [1], ["Madrid", "The capital of Spain"])
    d, v = torch.randn(128), torch.randn(64)
    z = probes.cache.suffix_nonlinear_replay(1, d, v)
    scores = probes.score(z)
    # Last prompt positions, before the first contrast token and before padding.
    idx = ([1, 3, 4], [1, 0, 3])
    with torch.no_grad(), WeightGuard(model, [get_mlp_down_proj_name(model, 1)+".weight"]):
        ROMEEditor.apply_rank_one(down(model, 1), d, v)
        ref = model(**probes.inputs).logits[idx]
    base = model(**probes.inputs).logits[idx]
    expected = F.kl_div(ref.log_softmax(-1), base.log_softmax(-1), reduction="none", log_target=True)
    torch.testing.assert_close(scores.kl, expected.sum(-1), atol=1e-6, rtol=1e-5)
    top = ref[1:].topk(2).values
    torch.testing.assert_close(scores.margins[-2:], top[:, 0]-top[:, 1])

    def fail(*args):
        raise RuntimeError("injected failure")

    with pytest.raises(RuntimeError, match="injected failure"):
        probes.cache.transport(1, [(down(model, 1), fail)])
    assert not down(model, 1)._forward_hooks
    torch.testing.assert_close(probes.cache.transport(0), probes.cache.base_logits)


def test_collector_and_audit():
    model, tok = tiny("gptj"), small_tokenizer()
    req = SimpleNamespace(prompt=PAIRS[0][0], target=PAIRS[0][1])
    duals = [{l: torch.randn(128) for l in range(4)} for _ in range(2)]
    values = torch.randn(2, 5, 4, 64) * .1
    meta = dict(kinds=["edit", "x", "contrasts"], sub4=["London", "Madrid", "blue", "red"],
                steps=list(run.STEPS), panel="pilot20", editors=list(run.EDITORS), case_id=run.IDS[0])
    args = model, tok, req, PAIRS, meta, duals, values
    small, b, _ = run.transport(*args, small=True)
    tensors, full, batch = run.transport(*args)
    meta.update(timing=dict(B=b, full=full), audit=run.audit(model, batch, duals, values))
    arrays = {k: x.numpy() for k, x in tensors.items()}
    run.validate(arrays, meta, 4)
    assert b["probes"] == 7 and full["probes"] == len(PAIRS)+15
    torch.testing.assert_close(tensors["nl_margins"][..., -15:-8], small["nl_margins"])
    torch.testing.assert_close(tensors["nl_sub_kl"], small["nl_sub_kl"], atol=1e-6, rtol=1e-5)
    with pytest.raises(ValueError, match="Malformed"):
        run.validate(dict(arrays, nl_bg_kl=-np.ones_like(arrays["nl_bg_kl"])), meta, 4)


def test_policies_and_zero_gain():
    from locweak.method_v12 import r7_evaluate as ev

    kinds = ["edit", "positive"]
    linear = dict(m0=np.zeros(9), margins=np.zeros((2, 6, 4, 9)))
    nt = dict(m0_pos=np.zeros(17), nl_margins=np.zeros((2, 5, 4, 17)),
              nl_sub_kl=np.zeros((2, 5, 4, 4)), nl_bg_kl=np.zeros((2, 5, 4, 8)))
    m = nt["nl_margins"][0, 0]
    m[:, 2:5] = np.array([0., 1., 2., 3.])[:, None]
    m[:, 5:9] = np.array([0., 0., .3, 10.])[:, None]
    m[3, :2] = 5
    nt["nl_sub_kl"][0, 0, 3] = 1
    nt["nl_bg_kl"][0, 0, 2] = 1
    picks, scores = ev.policies(linear, nt, kinds, 0)
    assert picks["NT-KL-Exp-t1"] == picks["NT-KL-Inv-t1"] == 2
    assert picks["NT-KL-Bg8-t1"] == picks["NT-SFT-t1"] == 1
    assert picks["NT-Sel-t1"] == 2  # sigmoid(2) * 2 / 2.3 exceeds sigmoid(1)
    assert picks["NT-EU-A-t1"] == 3 and picks["NT-Sel-t20"] == 0
    assert picks[ev.LINEAR] == 0
    assert scores["Sub4-KL/t1"]["Loc"].tolist() == [0, 0, 0, -1]
    assert np.all(scores["LDS-NT/A-t1"]["Loc"] == 1)  # no archived contrasts
    assert len(picks) == 101


def test_mock_cache_report(tmp_path, monkeypatch):
    from locweak.method_v12 import r7_evaluate as ev

    rng = np.random.default_rng(71)
    root = tmp_path / "r7"
    monkeypatch.setattr(run.r6, "OUT", tmp_path / "r6")
    controls, end = {}, {}
    for tag, spec in run.PHASE7_MODELS.items():
        depth = spec.depth
        expected = run.stamp(tag)
        for e in run.EDITORS:
            controls[tag, e] = {i: {name: j for j, name in enumerate(ev.pilot.CONTROLS)}
                                for i in run.IDS}
            y = end[tag, e] = rng.random((20, depth, 5))
            y[:, :, 0] = 1.
            y[:, ::2, 1] = 0.
        for i in run.IDS:
            kinds = ["edit", "positive"] + (["contrasts"] if i != run.IDS[-1] else [])
            n = len(kinds)
            shape = (2, 5, depth)
            nt = dict(m0_pos=rng.normal(size=n+15), nl_margins=rng.normal(size=(*shape, n+15)),
                      nl_first_margin=rng.normal(size=(*shape, n+3)), nl_mean_logp=-rng.random((*shape, n+3)),
                      nl_sub_kl=rng.random((*shape, 4)), nl_bg_kl=rng.random((*shape, 8)),
                      nl_contrast_kl=rng.random((*shape, n-2)))
            timing = dict(full=dict(probes=n+15, base_s=.25, suffix_s=.75, total_s=1., peak_mb=100))
            checks = []
            if i == run.IDS[0]:
                timing["B"] = dict(timing["full"], probes=7, suffix_s=.25, total_s=.5)
                checks = [dict(editor=e, layer=l, step=10, max_margin_error=.2, max_logit_error=.1,
                               restored=True, tolerance=1.) for e in run.EDITORS for l in (0, depth//2, depth-1)]
            shared = dict(case_id=i, kinds=kinds, sub4=["a", "b", "c", "d"])
            meta = dict(expected, **shared, timing=timing, audit=checks,
                        setup=dict(dual_s=2., requests=20, peak_mb=123))
            run.r6.save(root/tag/f"{i}.npz", nt, meta)
            parent = dict(run.r6.stamp(tag), **shared, timing=dict(jacobian_s=.5, rollout_s=.25))
            linear = dict(m0=nt["m0_pos"][:-8], margins=rng.normal(size=(2, 6, depth, n+7)))
            run.r6.save(run.r6.OUT/tag/f"{i}.npz", linear, parent)
    monkeypatch.setattr(ev.pilot, "controls", lambda: controls)
    monkeypatch.setattr(ev.pilot, "endpoints", lambda: end)
    monkeypatch.setattr(ev.pilot, "relations", lambda: [j//2 for j in range(20)])
    report = ev.analyze(root, draws=64)
    assert report["endpoints"] == 3840
    tables = report["selection"]
    assert len(tables["macro"]) == 106
    for name, row in tables["macro"].items():
        assert row["delta_sf"] == pytest.approx(row["population"] + row["matching"])
        assert row["swapped"] + row["delta_swapped"] == pytest.approx(row["H_emp"])
        assert 0 < row["within_rel_p"] <= 1 and 0 < row["flip_p"] <= 1
        assert name in tables["non-LA"]
    for tag in run.PHASE7_MODELS:
        assert report["latency"][tag+"/B-first"]["estimated_total_s"] == pytest.approx(1.35)
        assert report["latency"][tag+"/full-all"]["n"] == 20
    auc = report["auc"]["macro"]
    assert auc["LDS/B-t1"]["Gen"]["pairs"] == auc["LDS-NT/B-t1"]["Gen"]["pairs"] > 0
    assert auc["Bg8-KL/t20"]["Loc"]["layer_adjusted"] is not None
    md = ev.markdown(report)
    assert "non-LA swapped" in md and "NT-SFT-Adj-t10" in md and "3840 endpoints" in md
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match="Pilot-20 only"):
        run.source("gpt-j-6b", "outside", {})
