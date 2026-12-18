"""CPU parity tests for the compact PREFIX collector and offline joins."""
from types import SimpleNamespace

import numpy as np
import pytest

from test_method_v12 import single_thread, tiny
from test_method_v12_r3 import make_cov, tiny_architecture
from locweak.method_v12 import (r2_probes, r5_k1_evaluate as ev, r5_k1_runner as run,
                                r5_probes, r5_rtep as rt, r5_runner as old)


def check_slice(a, full):
    assert set(a) == set(full) - {"v_cos_1_3"}
    for key, x in a.items():
        expected = full[key]
        if key in run.POSITIVES:
            expected = expected[:, 0][:, :, [0, 1, 4]]
        elif key == "v_norm":
            expected = expected[:, 0]
        assert x.shape == expected.shape and x.dtype == expected.dtype
        assert x.tobytes() == expected.tobytes(), key


@pytest.mark.parametrize("panel", ["pilot20", "fresh20"])
@pytest.mark.parametrize("tag", run.PHASE7_MODELS)
def test_real_slice_and_arb_parity(panel, tag, tmp_path):
    expected = old.stamp(tag, panel)
    compact_stamp = run.stamp(tag, panel)
    for i in run.PANELS[panel]:
        path = old.OUT / panel / tag / f"{i}.npz"
        full, _ = old.read(path, expected)
        a, meta = run.read_legacy(path, expected)
        check_slice(a, full)
        # Round-trip real array bytes through the single-step schema.
        quality = dict(origin="r5" if panel == "pilot20" else "r3", probes=meta["quality"]["probes"])
        meta.update(compact_stamp, quality=quality, probe_backward_count=3, backward_count=5,
                    native={k: v["k1"] for k, v in meta["native"].items()})
        compact = tmp_path / path.name
        run.save(compact, a, meta)
        loaded, _ = run.read(compact, compact_stamp)
        check_slice(loaded, full)
        results = ev.score_all(loaded)
        for editor, row in results.items():
            original = rt.score_all(full, editor)
            for name, ref in ((ev.W, "Arb-Bg8-k1"), (ev.DROL, ev.DROL)):
                assert row[name].scores.tobytes() == original[ref].scores.tobytes()
                assert row[name].layer == original[ref].layer
            for name, control in ev.SWAPPED.items():
                assert row[control] is results[ev.swap_operator(editor)][name]


def test_progress_and_wsub():
    b = np.array([[4, 8, 9], [3, 1, 2], [8, 9, 10], [1, np.nan, 3],
                  [1, -2, 3], [3, 1, 3]], float)
    result = ev.progress_only(b)
    np.testing.assert_allclose(result.scores, [2, 1, np.sqrt(8), np.nan, 0, 0])
    assert result.layer == 2
    assert ev.progress_only(np.full_like(b, np.nan)).layer is None
    assert ev.progress_only(np.array([[np.nan]*3, [-1]*3, [0]*3])).layer == 1
    a = dict(phi_pos=np.ones((2, 6, 3)), b_pos=np.stack((b, b)), b_pos_subj=np.full((2, 6, 3), np.nan),
             psi_bg=np.tile([1., 2., 3.], (2, 6, 8, 1)), psi_sub=np.full((2, 6, 4), 2.),
             sigma_bg8=np.ones((2, 6)))
    before = ev.native_scores(a, 0)
    expected = .5 * np.maximum(0, b.min(-1)) / np.sqrt(2/3 + 4)
    np.testing.assert_allclose(before[ev.WSUB].nominal, expected)
    np.testing.assert_allclose(before[ev.WSUB].scores, rt.adjacency(expected))
    a["psi_bg"] += 100
    after = ev.native_scores(a, 0)
    np.testing.assert_array_equal(before[ev.WSUB].scores, after[ev.WSUB].scores)
    assert after[ev.TOT].scores[0] < before[ev.TOT].scores[0]
    a["psi_sub"][:] = 0.
    a["psi_bg"][:] = 0.
    assert ev.native_scores(a, 0)[ev.WSUB].layer == 4  # only nonpositive b is valid
    a["b_pos"][:] = 1.
    assert ev.native_scores(a, 0)[ev.WSUB].layer is None
    a["psi_sub"][:] = 1.
    a["psi_sub"][:, 0] = np.nan
    a["b_pos"][:] = -1.
    assert ev.native_scores(a, 0)[ev.WSUB].layer == 1


@pytest.mark.parametrize("tag", run.PHASE7_MODELS)
def test_collect_resume_no_generation(tiny, tmp_path, monkeypatch, tag):
    model, tok, req = tiny
    model = tiny_architecture(tag, model, tok).bfloat16()
    make_cov(tmp_path, tag)
    panel = "fresh20"
    panels = {panel: [req.id]}
    identity = dict(model_tag=tag, checkpoint_identity="a"*64)
    monkeypatch.setattr(old, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(run, "PANELS", panels)
    monkeypatch.setattr(run, "PHASE7_MODELS", {tag: SimpleNamespace(depth=3)})
    monkeypatch.setattr(run, "request", lambda i: req)
    monkeypatch.setattr(run, "R3", tmp_path / "r3")
    monkeypatch.setattr(run, "load_model_bf16", lambda *a, **kw: (model, tok, identity))
    fail = lambda *a, **kw: pytest.fail("unexpected generation, replay or reload")
    monkeypatch.setattr(r2_probes, "generate", fail)
    monkeypatch.setattr(r5_probes, "generate", fail)
    args = ["--model", tag, "--panel", panel, "--device", "cpu", "--out", str(tmp_path)]
    with pytest.raises(FileNotFoundError):
        run.main(args)
    path = tmp_path / panel / tag / f"{req.id}.npz"
    sub = run.R3 / panel / tag / path.name
    probes = [dict(subject=s, prompt=req.prompt.replace(req.subject, s), source="generated")
              for s in ("Madrid", "London", "Paris", "Berlin")]
    meta = dict(run.r3_runner.stamp(tag, panel, False), case_id=req.id, identity=identity,
                quality=dict(probes=probes, collisions=0))
    arrays = dict(phi_pos=np.ones((2, 3, 3)), psi_neg_sub=np.ones((2, 3, 4)),
                  sigma_loo20=np.ones((2, 20, 3)), sigma_loo8=np.ones((2, 8, 3)))
    arrays.update(dict.fromkeys(("sigma_univ20", "sigma_bg8", "sigma_self"), np.ones((2, 3))))
    run.save(sub, arrays, meta)
    monkeypatch.setattr(r5_probes, "generate", lambda m, t, p, s: r5_probes.select(p, s, ""))
    prepared, _ = old.prepare(model, tok, tag, [req])
    full, _ = old.collect_request(model, tok, req, prepared, old.background(model, tok), sub)
    monkeypatch.setattr(old, "third_step", fail)
    monkeypatch.setattr(r5_probes, "generate", fail)
    run.main(args)
    a, meta = run.read(path, run.stamp(tag, panel))
    check_slice(a, full)
    assert meta["probe_backward_count"] == 6 and meta["backward_count"] == 8
    assert meta["quality"]["origin"] == "r3"
    monkeypatch.setattr(run, "load_model_bf16", fail)
    run.main([*args, "--resume"])
    with pytest.raises(FileExistsError):
        run.main(args)
    with pytest.raises(ValueError, match="Stale"):
        run.read(path, dict(run.stamp(tag, panel), identity={}))
    run.save(path, dict(a, phi_pos=a["phi_pos"][..., :2]), meta)
    with pytest.raises(ValueError, match="phi_pos"):
        run.main([*args, "--resume"])


def test_mixed_sources_and_identity(tmp_path, monkeypatch):
    assert [len(set(ev.PANELS[p])) for p in ("rep60", "dev80", "dev100")] == [60, 80, 100]
    # A compact fixture per model exercises the cross-panel join without
    # scoring Rep subjects or opening any endpoint scans.
    ids = tuple(run.PANELS[p][0] for p in ("pilot20", "fresh20", "rep60"))
    monkeypatch.setitem(ev.PANELS, "dev100", ids)
    monkeypatch.setitem(ev.PANELS, "dev80", ids[1:])
    monkeypatch.setattr(ev.data, "load_scans", lambda *_: pytest.fail("early join"))
    for tag in run.PHASE7_MODELS:
        path = old.OUT / "fresh20" / tag / f"{ids[1]}.npz"
        a, meta = run.read_legacy(path, old.stamp(tag, "fresh20"))
        req = run.request(ids[2])
        quality, _ = run.cached_sub4(tag, "rep60", req)
        meta.update(run.stamp(tag, "rep60"), case_id=req.id, subject=req.subject, target=req.target,
                    views=run.views(req), quality=quality, probe_backward_count=3, backward_count=5,
                    native={k: v["k1"] for k, v in meta["native"].items()})
        compact = tmp_path / "rep60" / tag / f"{req.id}.npz"
        run.save(compact, a, meta)
    for panel in ("dev80", "dev100"):
        picks, info = ev.freeze(panel, tmp_path, old.OUT)
        assert all(tuple(picks[c]) == ev.PANELS[panel] for c in ev.data.CELLS)
        assert all(len(v) == 11 for group in info.values() for v in group.values())
    rng = np.random.default_rng(46)
    endpoints = {}
    for c, group in picks.items():
        depth = run.PHASE7_MODELS[c[0]].depth
        for row in group.values():
            row.update(dict.fromkeys(ev.BASELINES, 1), Random=list(range(depth)))
        endpoints[c] = rng.random((len(ids), depth, 5))
        endpoints[c][..., 0] = 1.
    report = ev.analyze(ids, picks, info, endpoints, draws=100)
    assert set(report["swapped"][ev.W]) == {"all-6", "non-LA", "JR", "QR"}
    assert report["tables"]["macro"]["Random"]["H_emp"] == pytest.approx(
        np.mean([y[..., -1].mean() for y in endpoints.values()]))
    for label, table in report["tables"].items():
        for row in table.values():
            assert sum(row["winner_histogram"]) == pytest.approx(18 if label == "macro" else 3)
            assert row["population"] + row["matching"] == pytest.approx(row["contrasts"][ev.SF]["delta_H"])
        for metric in ("Gen", "Loc"):
            assert len({v[metric]["pairs"] for v in report["auc"][label].values()}) == 1
    meta["identity"]["checkpoint_identity"] = "0"*64
    run.save(compact, a, meta)
    with pytest.raises(ValueError, match="Stale"):
        ev.analyze_panel("dev100", tmp_path)
