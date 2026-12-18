"""CPU-only RTEP tests. Synthetic endpoints and in-memory toy networks."""
from dataclasses import replace
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_method_v12 import single_thread, tiny
from test_method_v12_r3 import make_cov, tiny_architecture
from locweak.editors.rome_editor import ROMEEditor, rewrite_key
from locweak.empirical.alphaedit_editor import SingleLayerAlphaEditEditor
from locweak.method_v9 import trajectory
from locweak.method_v12 import (r2_functional, r2_probes, r3_bank, r3_drol, r5_evaluate as ev,
                                r5_probes as probes, r5_rtep as rt, r5_runner as run)
from locweak.model_utils import module_hook
from locweak.types import CostRecord


def grid(m, c, b, s):
    cap = min([m / c if c else np.inf] + [x/y for x, y in zip(b, s) if y])
    r = np.linspace(0., cap, 100_000)
    return (r * (np.asarray(b) - r[:, None]*s).min(-1)).max()


@pytest.mark.parametrize("m,c,b,s", [
    (1., 4., [2.], [1.]),                       # boundary
    (2., 1., [3., 4.], [0., 0.]),               # linear
    (1., 1., [4., 6.], [3., 3.]),               # stationary at 2/3
    (1., 0., [1., 3.], [0., 1.]),               # switch at 2
    (1., 0., [1., 3., 4., 6.], [0., 1., 1., 0.]),
    (.5, 1., [2., 4., 7.], [3., 2., 1.]),
])
def test_dense_grid(m, c, b, s):
    actual = rt.solve(m, c, b, s)
    assert abs(actual - grid(m, c, b, s)) < 1e-12


def test_random_100k_grid_and_switch():
    rng = np.random.default_rng(921)
    for q in range(1, 5):
        b = rng.uniform(.02, .09, (6, q))
        s = rng.uniform(1., 2., (6, q))
        exact = rt.solve(1., 0., b, s)
        for x, y, value in zip(b, s, exact, strict=True):
            assert abs(value - grid(1., 0., x, y)) < 1e-12
    # Individual peaks would incorrectly give 2.25.
    assert rt.solve(1., 0., [1., 3.], [0., 1.]) == 2.


def test_guards_and_physical_adjacency():
    assert np.isnan(rt.solve(1., 0., [1.], [0.]))
    assert rt.solve(1., 0., [2.], [1.]) == 1
    assert rt.solve(0., 1., [2.], [1.]) == rt.solve(1., 1., [-1.], [0.]) == 0
    for args in [(np.nan, 1., [1.], [0.]), (0., np.nan, [1.], [0.]),
                 (1., 1., [np.nan], [0.]), (1., 1., [0.], [np.nan]), (1., 1., [1.], [-1.])]:
        assert np.isnan(rt.solve(*args))
    np.testing.assert_allclose(rt.adjacency([4, 1, 9, np.nan, 16, np.nan, 2, 8]),
                               [2, 1, 3, np.nan, 0, np.nan, 2, 4])
    x = np.ones((4, 5))
    result = rt.score(x, x, x, np.zeros(4))
    assert result.layer is None and result.degenerate_zero_nuisance.all()


def test_local_action_matrix_free():
    rng = np.random.default_rng(53)
    c = rng.normal(size=11)
    g = rng.normal(size=(4, 7, 11))
    p = rng.normal(size=(4, 7))
    bg, sub = rng.normal(size=(8, 3)), rng.normal(size=4)
    a = rt.ExitAction(c, tuple(p[..., None]*c), tuple(g), g[:, 2], (2,)*4,
                      bg[..., None]*c, sub[:, None]*c)
    m, s_c, b, s = rt.action_inputs(a)
    sigma = np.sqrt(np.mean(bg**2) + np.mean(sub**2))
    assert abs(s_c - sigma) < 1e-6 and abs(m - (p[:, 2].min() - .5)) < 1e-6
    np.testing.assert_allclose(b, (p * (g @ c)).sum(1), atol=1e-6, rtol=0)
    np.testing.assert_allclose(s, sigma * abs(g[:, 2] @ c), atol=1e-6, rtol=0)
    a = replace(a, Z_bg=rng.normal(size=(8, 3, 11)), Z_sub=rng.normal(size=(4, 11)))
    z = a.Z_bg.reshape(-1, 11)
    cov = z.T @ z / len(z) + a.Z_sub.T @ a.Z_sub / 4
    for v in g[:, 2]:
        np.testing.assert_allclose(a.nuisance_proj(v), np.sqrt(v @ cov @ v), atol=1e-12)


def cache(depth=7):
    rng = np.random.default_rng(314)
    shape = (2, 2, depth, 5)
    return dict(phi_pos=np.repeat(rng.uniform(.6, 2., (2, 1, depth, 5)), 2, axis=1),
                b_pos=rng.uniform(.1, 3., shape), b_pos_subj=rng.normal(size=shape),
                psi_bg=rng.normal(size=(2, depth, 8, 3)), psi_sub=rng.normal(size=(2, depth, 4)),
                iso_trace_bg=rng.random((2, depth)))


def test_drol_and_arb_reproduction_swaps_and_views():
    a = cache()
    scores = rt.score_all(a, "rome")
    assert len(scores) == 25
    w = a["psi_bg"][0].var(-1).mean(-1)
    sigma = np.sqrt(.9*w + .1*a["iso_trace_bg"][0])
    old = r3_drol.drol_score(a["phi_pos"][0, 0][:, rt.PREFIX], sigma)
    np.testing.assert_allclose(scores[ev.DROL].scores, old.scores, rtol=0, atol=1e-12)
    assert scores[ev.DROL].layer == old.layer
    other = rt.score_all(a, "alphaedit")
    for j, k in enumerate(rt.STEPS):
        b = a["b_pos"][0, j][:, rt.PREFIX].min(-1)
        np.testing.assert_allclose(scores[f"Arb-Bg8-k{k}"].scores, rt.adjacency(old.r*b), atol=1e-12, rtol=0)
        np.testing.assert_array_equal(scores[f"RTEP-Swapped-k{k}"].scores, other[f"RTEP-k{k}"].scores)
        np.testing.assert_array_equal(scores[f"RTEP-Nominal-k{k}"].scores, scores[f"RTEP-k{k}"].nominal)
    a["b_pos"][0, 1, :, 2] = -10
    new = rt.score_all(a, "rome")
    assert not new[ev.PRIMARY].scores.any()
    for name in ("RTEP-Prefix-k3", "Arb-Bg8-k3", ev.FIRST, ev.DROL):
        np.testing.assert_array_equal(scores[name].scores, new[name].scores)


def test_few_shot_audit_and_validation(monkeypatch):
    assert probes.audit_overlap()["subjects"] == 120
    for _, name, p, a, b in probes.EXAMPLES:
        assert probes.validate(p, name, a) and probes.validate(p, name, b)
    for rel, name in [("P17", "Vela Parcel"), ("P2067", "BMW Z4")]:
        with monkeypatch.context() as patch:
            patch.setattr(probes, "EXAMPLES", ((rel, name, "a", "b", "c"),))
            with pytest.raises(AssertionError, match="overlap"):
                probes.audit_overlap()
    prompt = "The capital of Spain is"
    for bad in (prompt, "An entry, " + prompt + ".", "spain's capital is", "Spain Spain is",
                "Spainish people live in", "Spain is", "Spain has a capital!", "Spain is " + "a " * 20,
                "Spain has [MASK]", prompt + " Paris", "Spain has a capital\nAnswer:"):
        assert probes.validate(prompt, "Spain", bad) is None
    x = probes.select(prompt, "Spain", " Spain's capital is.\n2. Spain's capital is?")
    assert x["views"]["ref1"] == "Spain's capital is"
    assert x["ref_source"] == {"ref1": "generated", "ref2": "fallback"}
    assert tuple(x["views"]) == rt.VIEWS
    y = probes.select(prompt, "Spain", "")
    assert y["views"]["ref2"] == y["views"]["gp2"]
    assert list(y["ref_source"].values()) == ["fallback"] * 2


def test_greedy_only(tiny, monkeypatch):
    model, tok, req = tiny

    def fake(**kw):
        assert kw["do_sample"] is False and kw["temperature"] is None and kw["num_beams"] == 1
        return kw["input_ids"]

    monkeypatch.setattr(model, "generate", fake)
    x = probes.generate(model, tok, req.prompt, req.subject)
    assert x["generation"] == ""
    assert req.target not in probes.instruction(req.prompt, req.subject)


@pytest.mark.parametrize("tag", run.PHASE7_MODELS)
def test_native_parity_and_full_token_progress(tiny, tmp_path, monkeypatch, tag):
    model, tok, req = tiny
    model = tiny_architecture(tag, model, tok)
    before = [p.detach().clone() for p in model.parameters()]
    make_cov(tmp_path, tag)
    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path)
    prepared, _ = run.prepare(model, tok, tag, [req])
    groups, duals, v, stats = run.native(model, tok, req, prepared)
    for e, (adapter, _) in enumerate(prepared):
        hp = adapter.hp
        name = adapter.editor
        assert hp.v_num_grad_steps == 3
        assert stats[name]["k1"]["backward_count"] == 1
        assert stats[name]["k3"]["backward_count"] == 9
        base = trajectory.w0_cache(model, tok, req, name, hp)
        req.metadata[f"_w0_{name}_cache"] = base
        for l in range(3):
            cost = CostRecord()
            if name == "rome":
                _, key, value = ROMEEditor(hp).rank_one(model, tok, req, l, cost)
                _, scale = rewrite_key(torch.stack(base["keys"][l]), l, hp)
                torch.testing.assert_close(v[e, 1, l]/scale, value, rtol=0, atol=0)
                torch.testing.assert_close(duals[e, l], key/scale, rtol=0, atol=0)
            else:
                ref = SingleLayerAlphaEditEditor(hp)
                _, _, value = ref.compute_delta(model, tok, req, l, cost, max_steps=3)
                torch.testing.assert_close(v[e, 1, l], value, rtol=0, atol=0)
            assert cost.backward_passes == 3
            original = trajectory.run_trajectory_checkpoints(model, tok, req, l, name,
                                                              replace(hp, v_num_grad_steps=25), base, (1, 3))
            assert torch.equal(v[e, 0, l], original["delta_1"])
            assert torch.equal(v[e, 1, l], original["delta_3"])
    phi, b, subj, count = run.positive(model, tok, req, req.prompt, groups, duals, v)
    assert count == 2 and subj.shape == b.shape == (2, 2, 3)
    for j in (0, 1):
        ops = [[replace(op, v1=v[e, j, l]) for l, op in enumerate(group)] for e, group in enumerate(groups)]
        expected = r2_functional.positive(model, tok, req.prompt, req.target, ops)["a"].mean(-1)
        np.testing.assert_allclose(b[:, j], expected, atol=1e-6)
    assert not torch.allclose(b, subj * phi[:, None])
    for initial, p in zip(before, model.parameters(), strict=True):
        assert torch.equal(initial, p) and p.grad is None


def test_pilot_baselines():
    for c in ev.data.CELLS:
        refs = ev.baselines(c, ev.data.PILOT_20_IDS)
        assert len(refs) == 20 and all(set(row) == set(ev.BASELINES) for row in refs.values())


def test_pair_auc_conditioning():
    x = np.array([[1., 2., 5.], [2., 2., 4.]])
    y = np.array([[0., .5, 1.], [0., 1., .5]])
    mask = np.array([[True, True, False], [True, True, True]])
    # First request contributes one win. Second contributes half, one and zero.
    auc = ev.pair_auc(x, y, mask)
    assert auc["pairs"] == 4 and auc["raw"] == .625
    # Centered scores are [-.5,0,.5] and [.5,0,-.5]. Each wins once.
    assert auc["layer_adjusted"] == .5
    assert ev.pair_auc(x, y, ~mask)["raw"] is None
    c = ev.JR
    z = np.stack([mask, y, y, y, y], axis=-1)
    report = ev.discrimination({c: z}, {c: dict.fromkeys(ev.METHODS, x)})
    assert report["macro"][ev.PRIMARY]["Gen"]["pairs"] == 1
    assert report["macro"][ev.FIRST]["Loc"] == auc


def test_collect_resume_and_dev80_reports(tiny, tmp_path, monkeypatch):
    model, tok, req = tiny
    panels = {k: list(ids[:2]) for k, ids in run.PANELS.items()}
    panels["dev80"] = panels["fresh20"] + panels["rep60"]
    registry = {k: SimpleNamespace(depth=3) for k in run.PHASE7_MODELS}
    monkeypatch.setattr(run, "PANELS", panels)
    monkeypatch.setattr(ev, "PANELS", panels)
    monkeypatch.setattr(run, "PHASE7_MODELS", registry)
    monkeypatch.setattr(ev.data, "PHASE7_MODELS", registry)
    monkeypatch.setattr(run, "request", lambda i: replace(req, id=i))
    monkeypatch.setattr(run, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run, "R3", tmp_path / "r3")
    monkeypatch.setattr(r2_probes, "generate", lambda *_: "Madrid, Paris, Berlin, Tokyo")
    monkeypatch.setattr(probes, "generate", lambda m, t, p, s: probes.select(p, s, "Spain's capital is"))
    monkeypatch.setattr(ev.data, "load_scans", lambda *_: pytest.fail("early endpoints"))
    tag = "llama3.1"
    make_cov(tmp_path, tag)
    model = model.bfloat16()
    monkeypatch.setattr(run, "load_model_bf16", lambda *a, **kw: (model, tok, dict(name=tag)))
    calls = []
    args = ["--model", tag, "--out", str(tmp_path), "--panel", "pilot20", "--device", "cpu"]
    with module_hook(model.base_model, lambda m, a, out: calls.append(out[0].size(0))):
        run.main(args)
    assert calls.count(24) == 1
    monkeypatch.setattr(run, "load_model_bf16", lambda *a, **kw: pytest.fail("reload"))
    run.main([*args, "--resume"])
    with pytest.raises(FileExistsError):
        run.main(args)
    path = tmp_path / "pilot20" / tag / (panels["pilot20"][0] + ".npz")
    a, meta = run.read(path, run.stamp(tag, "pilot20"))
    assert a["phi_pos"].shape == a["b_pos"].shape == (2, 2, 3, 5)
    assert meta["cold"] and meta["backward_count"] == 30
    assert meta["quality"]["origin"] == "generated"
    with pytest.raises(ValueError, match="Stale"):
        run.read(path, run.stamp(tag, "fresh20"))
    bank = r3_bank.capture_bank(model, tok)
    prepared, _ = run.prepare(model, tok, tag, [req])
    _, d, _, _ = run.native(model, tok, req, prepared)
    sigma = bank.sigmas(d)["sigma_bg8"].numpy()
    np.testing.assert_allclose(a["sigma_bg8"], sigma, rtol=0, atol=1e-12)
    for e, editor in enumerate(run.EDITORS):
        old = r3_drol.drol_score(a["phi_pos"][e, 0][:, rt.PREFIX], sigma[e])
        new = rt.score_all(a, editor)[ev.DROL]
        np.testing.assert_allclose(new.scores, old.scores, atol=1e-12, rtol=0)
        assert new.layer == old.layer
    # Reuse the real toy schema and vary scores for a synthetic six-cell join.
    ids = panels["dev80"]
    for tag in registry:
        for n, i in enumerate(ids):
            panel = "fresh20" if i in panels["fresh20"] else "rep60"
            arrays = dict(a, **cache(3))
            arrays["b_pos"] = np.roll(arrays["b_pos"], n, axis=2)
            record = dict(meta, **run.stamp(tag, panel))
            record.update(case_id=i, cold=n % 2 == 0)
            run.save(tmp_path / panel / tag / (i + ".npz"), arrays, record)
    monkeypatch.setattr(ev, "FACTS", {i: SimpleNamespace(relation_id=j//2) for j, i in enumerate(ids)})
    monkeypatch.setattr(ev, "baselines", lambda c, ids: {i: dict.fromkeys(ev.BASELINES, 1) for i in ids})
    rng = np.random.default_rng(11)

    def scans(cells, splits):
        assert splits == ("empirical", "historical_holdout")
        return {(*c, i, l): dict(eff=1., gen=rng.random(), loc=rng.uniform(.5, 1.), kr=1.,
                                 h_score=rng.random()) for c in cells for i in ids for l in range(3)}

    monkeypatch.setattr(ev.data, "load_scans", scans)
    ev.main(["--panel", "dev80", "--out", str(tmp_path)])
    path = tmp_path / "dev80/report_r5.json"
    report = json.loads(path.read_text())
    assert "Gen AUC" in path.with_suffix(".md").read_text()
    assert not report["localization_failures"] and report["ids"] == ids
    assert set(report["swapped"][ev.PRIMARY]) == {"non-LA", "JR", "QR"}
    assert report["auc"]["macro"][ev.PRIMARY]["Gen"]["pairs"] == 72
    for label, table in report["tables"].items():
        for row in table.values():
            assert sum(row["winner_histogram"]) == (24 if label == "macro" else 4)
            delta = row["contrasts"][ev.SF]["delta_H"]
            assert abs(row["population"] + row["matching"] - delta) < 1e-12
    assert len(ev.gates(dict(report, panel="fresh20"))["screen"]) == 8
