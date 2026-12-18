"""CPU-only checks. Real data are limited to R3 preflight and Pilot-20 parity."""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test_method_v12 import single_thread, tiny
from test_method_v12_r3 import tiny_architecture
from locweak.editors.rome_editor import ROMEConfig
from locweak.empirical.alphaedit_editor import AlphaEditConfig
from locweak.method_v12 import r6_blind_evaluate as ev, r6_blind_runner as run, r6_runner as pilot
from locweak.method_v12 import r6_surrogate as lds


def test_formula_adjacency_and_ties():
    m0 = np.array([5., -7., 1., 1., 2., 3., 4.])
    x = np.tile(m0, (6, 5, 1))
    x[..., :3] = [0., np.log(3.), -np.log(3.)]  # G = 1/2
    x[3, 1, 3] += 2.
    x[3, 3, 4] -= 2.
    x[3, 4, 3:] += [3., -3., 3., -3.]
    scores = ev.policies(m0, x, np.zeros_like(x))
    nominal = np.array([.5, .25, .5, .25, .125])
    np.testing.assert_allclose(scores["LDS-SFT-Nom-t10"], nominal)
    np.testing.assert_allclose(scores[ev.PRIMARY], np.sqrt(nominal * [.25, .25, .25, .125, .125]))
    np.testing.assert_allclose(scores["LDS-GOnly-t10"], .5)
    np.testing.assert_allclose(scores["LDS-DriftOnly-t10"], 2 * scores[ev.PRIMARY])
    np.testing.assert_allclose(scores["LDS-SFT-K4-t10"], .5 / (1 + np.sqrt(7.5)))
    assert ev.winner(scores[ev.PRIMARY]) == 0
    assert ev.winner(np.zeros(5)) == 0
    x[3, 1, 0] = np.nan
    scores = ev.policies(m0, x, x)
    assert np.isnan(scores[ev.PRIMARY][1])
    assert scores[ev.PRIMARY][0] == 0  # no adjacency across an invalid site
    for invalid in (scores[ev.PRIMARY], np.full(5, np.nan)):
        with pytest.raises(ValueError, match="All-L"):
            ev.winner(invalid)


def quality(req):
    return dict(collisions=0, probes=[
        dict(subject=name, prompt=req.prompt.replace(req.subject, name), source="generated", old_id=j)
        for j, name in enumerate(("Madrid", "London", "red blue", "green"))])


@pytest.mark.parametrize("tag", run.PHASE7_MODELS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_seven_probe_padding_parity(tiny, tag, dtype):
    """On CPU bf16 the wider batch changed m0 by 0 and projected margins by ≤9.78e-6."""
    model, tok, req = tiny
    model = tiny_architecture(tag, model, tok).to(dtype)
    duals = torch.randn(2, 3, 12)
    states = torch.randn(2, 6, 3, 8)
    sub = [p["prompt"] for p in quality(req)["probes"]]
    # Force a wider right-padded reference batch with both positive and contrast rows.
    probes = [dict(prompt="The capital of Spain is " * 6), dict(prompt="Madrid is", y_base="red")]
    shapes = []
    hook = model.register_forward_pre_hook(
        lambda mod, args, kwargs: shapes.append(kwargs["input_ids"].shape), with_kwargs=True)
    m, j = run.deployment(model, tok, req, sub, duals)
    full, jac = pilot.deployment(model, tok, req, probes, sub, duals)
    hook.remove()
    assert len(shapes) == 2 and shapes[0][0] == 7 and shapes[0][1] < shapes[1][1]
    predicted = pilot.project(m, j, states)
    reference = pilot.project(full, jac, states)[..., -7:]
    print(tag, dtype, "max absolute m0 and projection errors",
          float((m-full[-7:]).abs().max()), float((predicted-reference).abs().max()))
    torch.testing.assert_close(m, full[-7:], atol=1e-6, rtol=0)
    torch.testing.assert_close(predicted, reference, atol=1e-5, rtol=0)


def test_real_sub4_preflight():
    for panel, n in (("fresh20", 60), ("rep60", 180)):
        records = [run.preflight(tag, panel) for tag in run.PHASE7_MODELS]
        assert sum(map(len, records)) == n
        for rows in records:
            assert tuple(rows) == run.PANELS[panel]
            assert all(len(q["probes"]) == 4 for q in rows.values())


def test_preflight_before_model_load(monkeypatch, tmp_path):
    tag = next(iter(run.PHASE7_MODELS))
    monkeypatch.setattr(run.r3, "OUT", tmp_path)
    monkeypatch.setattr(run, "load_model_bf16", lambda *a, **kw: pytest.fail("unexpected weight load"))
    with pytest.raises(FileNotFoundError):
        run.collect(tag, "fresh20", "cpu", True, tmp_path)
    with pytest.raises(ValueError):
        run.stamp(tag, "pilot20")


def test_compact_collection_slice_and_resume(tiny, monkeypatch, tmp_path):
    model, tok, req = tiny
    tag, panel = "llama3.1", "fresh20"
    stamp = run.stamp(tag, panel)
    second = replace(req, id=run.PANELS[panel][1])
    requests = {r.id: r for r in (req, second)}
    monkeypatch.setattr(run, "PHASE7_MODELS", {tag: SimpleNamespace(depth=3)})
    monkeypatch.setattr(run, "request", requests.__getitem__)
    monkeypatch.setattr(run, "preflight", lambda *_: {i: quality(r) for i, r in requests.items()})
    monkeypatch.setattr(run, "load_model_bf16", lambda *a, **kw: (model, tok, stamp["identity"]))
    hps = dict(rome=ROMEConfig(), alphaedit=AlphaEditConfig())
    monkeypatch.setattr(run.data, "load_hparams", lambda t, e: hps[e])
    duals = torch.randn(2, 3, 12)

    def prepare(adapter, model, tok, pending):
        e = adapter.editor
        return {r.id: (run.tr.w0_cache(model, tok, r, e, adapter.hp),
                       dict(enumerate(duals[run.EDITORS.index(e)]))) for r in pending}

    monkeypatch.setattr(run.RankOneAdapter, "prepare", prepare)
    monkeypatch.setattr(run.tr, "run_trajectory_checkpoints", lambda *a: pytest.fail("trajectory"))
    args = ["--panel", panel, "--model", tag, "--out", str(tmp_path), "--device", "cpu"]
    run.main(args)
    directory = tmp_path / panel / tag
    first, last = [directory / f"{i}.npz" for i in requests]
    a, m = run.read(first, stamp)
    assert first.stat().st_size < 50_000
    assert m["cold"] and not run.read(last, stamp)[1]["cold"]
    assert m["deploy_backwards"] == 1 and m["backward_count"] == 35
    assert set(a) == {"m0", "margins_k7", "margins_k4", "stop_k7", "stop_k4", "v_norm_k7"}
    assert all(s["parity"] < 1e-4 for s in m["native"].values())
    sub = [p["prompt"] for p in m["quality"]["probes"]]
    base, deriv = run.deployment(model, tok, req, sub, duals)
    # Independent extraction at K=4 checks both the merged tail and the projected rollout.
    states = []
    for j, (e, hp) in enumerate(hps.items()):
        cache = run.tr.w0_cache(model, tok, req, e, hp)
        train = lds.extract(model, tok, req, e, hp, cache, k=7)[0].slice(4)
        direct = lds.extract(model, tok, req, e, hp, cache, k=4)[0]
        for field in ("ids", "jac", "base", "f"):
            torch.testing.assert_close(getattr(train, field), getattr(direct, field), atol=1e-6, rtol=1e-5)
        values, stop = lds.rollout(train, hp, e)
        states.append(values)
        np.testing.assert_array_equal(stop.numpy(), a["stop_k4"][j])
    np.testing.assert_array_equal(a["margins_k4"], pilot.project(base, deriv, torch.stack(states)).numpy())
    last.unlink()
    run.main([*args, "--resume"])
    assert run.read(last, stamp)[1]["cold"]  # audit first pending, even mid-panel
    monkeypatch.setattr(run, "load_model_bf16", lambda *a, **kw: pytest.fail("unexpected reload"))
    run.main([*args, "--resume"])
    for bad in (dict(a, jac=a["m0"]), dict(a, m0=a["m0"].astype(float)),
                dict(a, margins_k4=a["margins_k4"][..., :-1]), dict(a, m0=np.full(7, np.nan, np.float32))):
        pilot.save(first, bad, m)
        with pytest.raises(ValueError):
            run.read(first, stamp)
    pilot.save(first, a, dict(m, signature="wrong"))
    with pytest.raises(ValueError, match="Stale"):
        run.main([*args, "--resume"])


def test_launcher_syntax():
    subprocess.run(["bash", "-n", Path(__file__).resolve().parents[1] / "scripts/run_phase12_r6_blind.sh"],
                   check=True)


def test_blind_panel_joins_with_synthetic_margins_and_outcomes(monkeypatch, tmp_path):
    """Exercise compact archives at full depth without reading any blind outcomes."""
    assert {k: len(v) for k, v in ev.PANELS.items()} == dict(
        pilot20=20, fresh20=20, rep60=60, dev80=80, dev100=100)
    ids = tuple(ev.PANELS[p][0] for p in ("pilot20", "fresh20", "rep60"))
    monkeypatch.setitem(ev.PANELS, "dev100", ids)
    monkeypatch.setitem(ev.PANELS, "dev80", ids[1:])
    rng = np.random.default_rng(42)
    for tag, spec in run.PHASE7_MODELS.items():
        for panel in run.PANELS:
            case = run.PANELS[panel][0]
            req = run.request(case)
            stamp = run.stamp(tag, panel)
            info = dict(jacobian_s=1., rollout_k7_s=.1, rollout_k4_s=.1, audit_s=.1,
                        row_backwards=8, joint_backwards=1, max_target_len=1, raw_row_error=.01,
                        parity=1e-6, audit_backwards=1)
            m = dict(stamp, case_id=case, subject=req.subject, prompt=req.prompt, target=req.target,
                     quality=run.preflight(tag, panel)[case], cold=True, peak_mb=100.,
                     setup=dict(requests=1, load_s=1., rome_s=1., alphaedit_s=1., peak_mb=100.),
                     timing=dict(jacobian_s=2., rollout_k7_s=.2, rollout_k4_s=.2, audit_s=.2,
                                 deploy_s=.1, total_s=3.),
                     native=dict.fromkeys(run.EDITORS, info), backward_count=21, deploy_backwards=1)
            shape = (2, 6, spec.depth)
            a = dict(m0=np.zeros(7, np.float32), v_norm_k7=np.ones(shape, np.float32))
            for k in (7, 4):
                x = rng.normal(size=(*shape, 7)).astype(np.float32)
                x[:, -1] = x[:, -2]
                a[f"margins_k{k}"] = x
                a[f"stop_k{k}"] = np.full((2, spec.depth), 20, np.int32)
            path = tmp_path / panel / tag / f"{case}.npz"
            pilot.save(path, a, m)
            assert path.stat().st_size < 50_000

    monkeypatch.setattr(ev.k1, "freeze", lambda p, *_: ({c: {i: {} for i in ev.PANELS[p]}
                                                        for c in ev.CELLS}, None))
    monkeypatch.setattr(ev.k1, "baselines", lambda c, subjects: {i: {ev.SF: 0} for i in subjects})
    monkeypatch.setattr(ev, "endpoints", lambda subjects: {
        c: rng.random((len(subjects), run.PHASE7_MODELS[c[0]].depth, 5)) for c in ev.CELLS})
    for panel in ("dev80", "dev100"):
        report = ev.analyze(panel, tmp_path, draws=30)
        assert report["endpoints"] == 192 * len(ev.PANELS[panel])
        assert len(report["timing"]) == 3 * len(ev.PANELS[panel])
        for case in ev.PANELS[panel]:
            assert report["picks"]["JA"][case][ev.SWAPS[ev.PRIMARY]] == report["picks"]["JR"][case][ev.PRIMARY]
        json.dumps(report, allow_nan=False)


def test_pilot20_cli(tmp_path):
    ev.main(["--panel", "pilot20", "--out", str(tmp_path)])
    path = tmp_path / "pilot20/report_r6_blind.json"
    r = json.loads(path.read_text())
    assert r["endpoints"] == 3840
    assert r["primary"] == "LDS-SFT-t10"
    assert set(r["tables"]) == {"macro", "non-LA", "JR", "JA", "LR", "LA", "QR", "QA"}
    macro = r["tables"]["macro"]
    assert {*ev.k1.BASELINES, "DROL-Bg8", "Arb-W-k1", "LDS-SFT-K4-t10"} <= macro.keys()
    for name, value in [(ev.PRIMARY, .72611), ("LDS-SFT-t1", .69433), ("LDS-Exp-t10", .72285)]:
        assert round(macro[name]["H_emp"], 5) == value
    assert round(macro[ev.PRIMARY]["matching"], 4) == .0925
    assert round(r["auc"]["macro"][ev.PRIMARY]["H"]["layer_adjusted"], 3) == .593
    assert round(r["swapped"][ev.PRIMARY]["non-LA"]["delta_H"], 4) == .0599
    assert round(r["swapped"]["LDS-SFT-t1"]["all-6"]["delta_H"], 4) == .0855
    assert "0.72611" in path.with_suffix(".md").read_text()
