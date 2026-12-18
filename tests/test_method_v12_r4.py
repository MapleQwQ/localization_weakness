"""CPU-only numerical and protocol tests for reciprocal edit transfer."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_method_v12 import single_thread, tiny
from test_method_v12_r3 import make_cov, tiny_architecture
from locweak.method_v9 import trajectory
from locweak.method_v12 import r4_evaluate as ev, r4_ret as ret, r4_runner as run, r4_verify as verify
from locweak.method_v12.adapters import RankOne
from locweak.model_utils import get_layer_module, module_hook


def cache(depth=5):
    rng = np.random.default_rng(24)
    mask = np.arange(4) < np.array([2, 1, 4, 3])[:, None]
    a = dict(mask=mask, tokens=np.where(mask, 1, -1), m0_pos=rng.normal(-2, 1, mask.shape),
             T_pos=rng.normal(size=(2, 3, 4, depth, 4)), tau_max=rng.uniform(.2, 3, (2, 3, depth)),
             frobenius=np.ones((2, 3, depth)))
    for i in range(3):
        a["T_pos"][:, i, i] += 1.5
    for j in range(4):
        a["T_pos"][:, :, j, :, ~mask[j]] = np.nan
    a["m0_pos"][~mask] = np.nan
    for f, b in (("bg", 20), ("sub", 4), ("attr", 2)):
        a["m0_neg_" + f] = rng.normal(size=b)
        a["T_neg_" + f] = rng.normal(size=(2, 3, b, depth))
    return a


def reference(a, variant):
    """Literal scalar loops, independent of the scoring implementation."""
    e = int("Swapped" in variant)
    result = []
    soft = lambda x: np.logaddexp(0., -x)
    for l in range(a["tau_max"].shape[-1]):
        risks = []
        for i in range(1 if "Single" in variant or "Self" in variant else 3):
            t = a["T_pos"][e, i, :, l]
            alpha = 1.
            if "Cal" in variant:
                m = a["m0_pos"][i, a["mask"][i]]
                gap = np.mean([max(0, int(variant[-1])-x) for x in m])
                progress = t[i, a["mask"][i]].mean()
                alpha = min(gap/progress, a["tau_max"][e, i, l]) if progress > 1e-8 else 0.
            views = [0] if "Self" in variant else [j for j in range(4 if "Q4" in variant else 3) if j != i]
            pos = max(np.mean([soft(a["m0_pos"][j, b] + alpha*t[j, b])
                               for b in np.where(a["mask"][j])[0]]) for j in views)
            neg = [0.]
            for f in ("bg", "sub", "attr"):
                if ("PosOnly" in variant or (f == "attr" and "Attr" not in variant)
                        or (f == "bg" and "SubOnly" in variant) or (f == "sub" and "BgOnly" in variant)):
                    continue
                harm = []
                for b, x in enumerate(a["m0_neg_" + f]):
                    if "Bg8" in variant and b >= 8:
                        break
                    change = a["T_neg_" + f][e, i, b, l]
                    harm.append(max(0., soft(x+alpha*change)-soft(x))**2)
                neg.append(np.sqrt(np.mean(harm)))
            risks.append(pos+max(neg))
        result.append(-max(risks))
    return result


@pytest.mark.parametrize("name", list(ret.score_all(cache(), "rome")))
def test_literal_formula(name):
    a = cache()
    r = ret.score_all(a, "rome")[name]
    expected = reference(a, name)
    np.testing.assert_allclose(r.scores, expected, rtol=1e-13)
    assert r.layer == np.argmax(expected)


def test_dose_and_zero_handling():
    a = cache()
    a["m0_pos"][0, :2] = [-4., 2.]
    a["tau_max"][0, 0] = 2.5
    a["T_pos"][0, 0, 0] = np.array([0., 1e-8, -5., .01, 2.])[:, None]
    np.testing.assert_allclose(ret.dose(a, 0)[0], [0, 0, 0, 2.5, 1])
    np.testing.assert_allclose(ret.dose(a, 0, 2)[0], [0, 0, 0, 2.5, 1.5])
    a["frobenius"][0, :, 1] = 0
    a["frobenius"][0, 2, 2:] = np.nan
    a["T_pos"][0, 1, 0, 0, 0] = np.nan
    base = max(np.logaddexp(0., -x[mask]).mean() for x, mask in zip(a["m0_pos"][:3], a["mask"][:3]))
    for name in ("RET", "RET-Cal0", "RET-Cal2"):
        r = ret.score_all(a, "rome")[name]
        assert r.layer == 1 and r.zero_update_layers == 1
        np.testing.assert_allclose(r.scores, [-np.inf, -base, -np.inf, -np.inf, -np.inf])
    a["frobenius"][0, 0, 1] = np.nan
    assert ret.score_all(a, "rome")["RET"].layer is None


def test_diagnostics_do_not_change_primary():
    a = cache()
    before = ret.score_all(a, "rome")
    a["T_pos"][:, :, 3] = -1e6
    a["T_neg_attr"][:] = -1e6
    after = ret.score_all(a, "rome")
    for key in after:
        if key in ("RET-WithQ4", "RET-WithAttr2"):
            assert after[key].scores.max() < -1e5
        else:
            np.testing.assert_array_equal(before[key].scores, after[key].scores)


def test_variable_pack():
    rows = [dict(tokens=np.arange(n), m=np.ones(n), a=np.ones((6, 5, n))) for n in (4, 1, 2, 3)]
    a = run.pack_positive(rows)
    assert a["T_pos"].shape == (6, 4, 5, 4)
    np.testing.assert_array_equal(a["mask"].sum(-1), [4, 1, 2, 3])
    np.testing.assert_array_equal(a["tokens"][~a["mask"]], -1)


def test_text_audit(monkeypatch):
    bank = run.r3_bank
    assert len(set(bank.UNIV20)) == 20 and bank.UNIV20[:8] == run.probes.BACKGROUND
    assert all(v == dict(n=20, exact=0, substring=0) for v in bank.audit_univ20_overlap().values())
    for ids in run.PANELS.values():
        for i in ids:
            views = run.views(run.request(i))
            assert len({v.prompt for v in views}) == 3 and all(v.id == i for v in views)
    case = run.request(run.PANELS["fresh20"][0])
    monkeypatch.setattr(bank, "UNIV20", ((case.subject, case.prompt), *bank.UNIV20[1:]))
    with pytest.raises(AssertionError, match="overlap"):
        bank.audit_univ20_overlap()


def test_distinct_native_views_and_single_factor_load(tiny, tmp_path, monkeypatch):
    model, tok, req = tiny
    # The toy WordLevel tokenizer otherwise maps both five-token prefixes to identical UNKs.
    tok.add_tokens(["In", "According", "published", "encyclopedia"])
    model.resize_token_embeddings(len(tok), mean_resizing=False)
    tag = "llama3.1"
    make_cov(tmp_path, tag)
    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path)
    load, paths = torch.load, []

    def record(path, **kw):
        paths.append(path)
        return load(path, **kw)

    monkeypatch.setattr(torch, "load", record)
    adapters, prepared, _ = run.prepare(model, tok, tag, [req, replace(req, id="other")])
    assert len(paths) == len(set(paths)) == 6
    for p in prepared:
        assert len(p) == 6
    groups = run.native(model, tok, req, adapters, prepared)
    diagnostics = run.source_diagnostics(groups)
    for e, adapter in enumerate(adapters):
        ops = groups[3*e:3*e+3]
        keys = []
        for i, view in enumerate(run.views(req)):
            c = trajectory.w0_cache(model, tok, view, adapter.editor, adapter.hp)
            assert c["prompts"][0] == view.prompt
            keys.append(c["keys"][1][0] if not e else c["keys"][1])
            steps = trajectory.extract_all_layer_first_step(model, tok, view, adapter.editor, adapter.hp, c)
            for l in range(3):
                assert torch.equal(ops[i][l].v1, steps[l]["delta_1"])
                assert torch.equal(ops[i][l].dual, steps[l]["d_l"])
        for i, j in [(0, 1), (1, 2), (0, 2)]:
            assert not torch.equal(keys[i], keys[j])
            for field in ("dual", "v1"):
                assert diagnostics[adapter.editor][field][f"{i}-{j}"] > 0
                assert any(not torch.equal(getattr(a, field), getattr(b, field))
                           for a, b in zip(ops[i], ops[j]))


@pytest.mark.parametrize("tag", run.PHASE7_MODELS)
def test_affine_real_blocks(tiny, tag):
    model, tok, req = tiny
    model = tiny_architecture(tag, model, tok)
    ids = tok(req.prompt, return_tensors="pt").input_ids
    op = RankOne("x", torch.randn(8), torch.randn(12), 1.)
    assert verify.affine_check(model, ids, 1, [op])[0]["passed"]


def test_block_replay_and_downstream_adjoint(tiny):
    model, tok, req = tiny
    ids = tok(req.prompt, return_tensors="pt").input_ids
    site = trajectory.down(model, 1)
    block = get_layer_module(model, 1)
    saved, outputs, keys = [], [], []
    handle = block.register_forward_pre_hook(lambda m, x, kw: saved.append((x, kw)), with_kwargs=True)
    with module_hook(site, lambda m, x, y: keys.append(x[0])), module_hook(
            block, lambda m, x, y: outputs.append(verify.hidden(y))):
        logits = model(input_ids=ids, use_cache=False).logits
    handle.remove()
    g, = torch.autograd.grad(logits[0, -1, 0], outputs)
    op = RankOne("site", torch.randn(8), torch.randn(12), 1.)

    def delta(inputs):
        args, kw = inputs
        with module_hook(site, lambda m, x, y: y + x[0] @ torch.outer(op.dual, op.v1)):
            return verify.hidden(block(*args, **kw)) - outputs[0]

    replay = ret.BlockReplay("block", delta, 1.)
    capture = dict(block=(saved[0], g), site=(keys[0], g))
    actual = ret.contract(capture, [[replay, op]])
    torch.testing.assert_close(actual[0, 0], actual[0, 1], rtol=1e-5, atol=1e-7)


def test_gate_and_restoration(tiny, tmp_path, monkeypatch):
    model, tok, req = tiny
    tag = "llama3.1"
    make_cov(tmp_path, tag)
    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run, "R3", tmp_path)
    monkeypatch.setattr(run.probes, "generate", lambda *_: "Madrid, Paris, Berlin, Tokyo")
    before = [p.detach().clone() for p in model.parameters()]
    result = verify.verify(model, tok, tag, [req], [1])
    json.dumps(result, allow_nan=False)
    assert len(result["measurements"]) == 18
    for row in result["measurements"]:
        assert len(row["exact"]) == len(row["predicted"]) == 14
        assert row["max_restoration_byte_diff"] == 0
    for x, y in zip(before, model.parameters()):
        assert torch.equal(x.view(torch.uint8), y.detach().view(torch.uint8))
    for pred, status in [([-.1, .2], "PASS"), ([.1, -.2], "FAIL")]:
        assert verify.summarize([dict(predicted=pred, exact=[-.1, .2],
                                      max_restoration_byte_diff=0.)])["status"] == status


def test_bank_reuse_collision_and_resume(tiny, tmp_path, monkeypatch):
    model, tok, req = tiny
    tag = "llama3.1"
    make_cov(tmp_path, tag)
    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run, "R3", tmp_path / "r3")
    monkeypatch.setattr(run, "PHASE7_MODELS", {tag: SimpleNamespace(depth=3)})
    ids = ["1", "2"]
    monkeypatch.setattr(run, "PANELS", dict(fresh20=ids))
    monkeypatch.setattr(run, "request", lambda i: replace(req, id=i))
    monkeypatch.setattr(run, "load_model_bf16", lambda *a, **kw: (model, tok, dict(tag=tag)))
    monkeypatch.setattr(run.probes, "generate", lambda *_: "Madrid, Paris, Berlin, Tokyo")
    # Force a genuine collision on the first generated probe.
    probe_ids = tok(req.prompt.replace(req.subject, "Madrid"), return_tensors="pt").input_ids
    token = int(model(input_ids=probe_ids).logits[0, -1].argmax())
    if token in tok.all_special_ids:
        with torch.no_grad():
            model.lm_head.weight[tok.all_special_ids] = 0.
        token = int(model(input_ids=probe_ids).logits[0, -1].argmax())
    req = replace(req, target=tok.convert_ids_to_tokens(token) + " red")
    texts = run.substitutions(model, tok, req, tmp_path / "absent")
    run.save(run.R3 / "fresh20" / tag / "1.npz", {},
             dict(case_id="1", panel="fresh20", model=tag, quality=dict(probes=texts["probes"], collisions=2)))
    calls, grad = [], torch.autograd.grad

    def record(*a, **kw):
        calls.append(1)
        return grad(*a, **kw)

    monkeypatch.setattr(torch.autograd, "grad", record)
    args = ["--model", tag, "--device", "cpu", "--out", str(tmp_path), "--attr2"]
    run.main(args)
    assert len(calls) == 20 + 2 * (8+4+2)
    run.main(args + ["--resume"])
    assert len(calls) == 48
    data = []
    for i in ids:
        a, meta = run.read(tmp_path / "fresh20" / tag / f"{i}.npz", run.stamp(tag, "fresh20", True))
        assert meta["quality"]["origin"] == ("r3" if i == "1" else "generated")
        assert meta["quality"]["probes"][0]["collision"] and meta["quality"]["collisions"] >= 1
        assert len(meta["quality"]["probes"]) == 4
        assert meta["backward_count"] == 20
        assert a["T_neg_bg"].shape == (2, 3, 20, 3)
        assert a["T_neg_attr"].shape == (2, 3, 2, 3)
        data.append(a)
    for k in a:
        np.testing.assert_array_equal(data[0][k], data[1][k])
    adapters, ready, _ = run.prepare(model, tok, tag, [req])
    groups = run.native(model, tok, req, adapters, ready)
    for b in (0, 7, 19):
        token, base, pairs = run.greedy(model, tok, run.r3_bank.UNIV20[b][1], groups)
        assert a["old_id_bg"][b] == token and a["m0_neg_bg"][b] == base
        direct = run.fn.contract(pairs, groups).reshape(2, 3, 3)
        torch.testing.assert_close(torch.from_numpy(a["T_neg_bg"][:, :, b]), direct)
    with pytest.raises(ValueError, match="Stale"):
        run.main(args[:-1] + ["--resume"])


def test_evaluation_end_to_end(tmp_path, monkeypatch):
    ids = list(ev.PANELS["fresh20"][:5])
    monkeypatch.setattr(ev, "PANELS", dict(fresh20=ids))
    monkeypatch.setattr(ev.data, "PHASE7_MODELS", {tag: SimpleNamespace(depth=5) for tag in run.PHASE7_MODELS})
    monkeypatch.setattr(ev, "baselines", lambda c, ids: {i: dict.fromkeys(ev.BASELINES, 2) for i in ids})
    monkeypatch.setattr(run, "R3", tmp_path / "missing")

    def scans(cells, splits):
        assert splits == ("empirical", "historical_holdout")
        return {c+(i, l): dict(eff=1, gen=.5, loc=.9, kr=.8, h_score=(j*l+2)%7/7)
                for c in cells for j, i in enumerate(ids) for l in range(5)}

    monkeypatch.setattr(ev.data, "load_scans", scans)
    for tag in run.PHASE7_MODELS:
        for j, i in enumerate(ids):
            a = cache()
            a["T_pos"][0, :, :, j] += 100
            for f in ("bg", "sub", "attr"):
                a["old_id_"+f] = np.zeros_like(a["m0_neg_"+f], dtype=int)
            meta = dict(run.stamp(tag, "fresh20", True), case_id=i, identity="test", cold=j == 0,
                        timing=dict(request=.1), setup=dict(load=2), peak_vram_mb=5, backward_count=20,
                        setup_backward_count=20, quality=dict(origin="generated", collisions=1))
            path = tmp_path / "fresh20" / tag / f"{i}.npz"
            run.save(path, a, meta)
    ev.main(["--panel", "fresh20", "--out", str(tmp_path)])
    report = json.loads((tmp_path / "fresh20/report_r4.json").read_text())
    assert set(report["swapped"]["RET"]) == {"JR", "QR", "non-LA"}
    for label, table in report["tables"].items():
        for row in table.values():
            assert row["population"] + row["matching"] == pytest.approx(row["contrasts"][ev.SF]["delta_H"])
            assert row["matching"] == pytest.approx(row["global_swap"]["delta_H"])
            assert sum(row["winner_histogram"]) == len(ids)*(6 if label == "macro" else 1)
    assert "Leave-positive" in (tmp_path / "fresh20/report_r4.md").read_text()
    a["frobenius"][:] = np.nan
    run.save(path, a, meta)
    monkeypatch.setattr(ev.data, "load_scans", lambda *_: pytest.fail("join after failure"))
    assert ev.analyze_panel("fresh20", tmp_path)["localization_failures"]
