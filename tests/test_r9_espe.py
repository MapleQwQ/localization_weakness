"""CPU replay, finite differences on tiny real backbones, and journal integrity."""

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.special import expit
from test_dsv_prod import TEMPLATES, small, snapshot, verify

from locweak.dsv_prod import adapters as ds
from locweak.dsv_prod import editors as ed
from locweak.dsv_prod import espe
from locweak.dsv_prod import r9_dev100 as dev
from locweak.dsv_prod import r9_fresh20_evaluate as ev
from locweak.dsv_prod import r9_fresh20_runner as runner
from locweak.dsv_prod import r9_probes as probes
from locweak.dsv_prod.bank import PRESERVATION, WIKIBANK48
from locweak.dsv_prod.registry import FRESH20, OUT, TAGS
from locweak.empirical.journal import merged
from locweak.model_utils import freeze_model

SUB = ("The capital of Madrid is", "London is", "The red capital is", "Spain is blue")


@pytest.fixture(scope="module", autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture(scope="module")
def replay():
    return dev.analyze(include_det=False)


def test_dev100(replay):
    # These data cannot discriminate a sign filter. test_energy exercises a reversal.
    sites = 0
    for tag in TAGS:
        with np.load(dev.PHASE / f"r8/dev100/{tag}.npz") as bank:
            phi = bank["phi_pos"]
        assert not (np.sign(phi[..., :1]) * phi < 0).any()
        sites += phi[..., 0].size
    assert sites == 19200
    result = replay["panels"]["dev100"]
    for arm, h in {"ESPE": 0.671202, espe.SUB: 0.673702, "DSV": 0.670000, espe.INSIDE: 0.668917}.items():
        assert round(result[arm]["h_score"], 6) == h
        assert tuple(result[arm]["cells"]) == dev.CELLS
    assert result[espe.SUB]["cells"]["QR"]["zero_loc"] == 3
    assert round(replay["panels"]["clean95"][espe.SUB]["h_score"], 5) == 0.68415
    assert "0.673702" in dev.markdown(replay)
    json.dumps(replay, allow_nan=False)


def test_overlap(replay):
    audit = replay["overlap"]
    assert set(espe.ENTITIES) <= dict(WIKIBANK48).keys()
    assert audit["DetSub4"] == []
    assert len(audit["paired"]) == 9 and len(audit["clean95"]) == 95
    assert len(audit["global_hits"]) == 32 and len(audit["clean_global"]) == 91
    req = SimpleNamespace(prompt="New York to NEW   YORK", subject="new york")
    assert espe.det_sub4(req) == tuple("New York to " + x for x in espe.ENTITIES)


def test_energy():
    phi = np.array([[-4.0, 2.0, -6.0]] * 9)
    sigma = np.full(9, 3.0)
    a = np.full(9, 2.0)
    m = np.tile([-1.0, 0.0, 2.0], (9, 1))
    d = np.tile([0.0, -2.0, 3.0, 1.0], (9, 1))
    t = np.sqrt(1 + 3 / np.pi**2 * 3.5)
    u = np.mean(expit(m[0]) * [4, 1, 9]) / 1.5
    a[2], a[3], phi[5, 0], sigma[6], d[7, 3] = 0, -1, 0, 1e-12, np.inf
    args = a, phi, sigma, m, d
    r = espe.score_espe(*args)
    assert r.anchor == 0
    np.testing.assert_allclose(r.scores, [u / t, u / t, np.nan, np.nan, 0, np.nan, np.nan, np.nan, 0])
    assert espe.score_espe(*args, ablation="ESPE").U[0] == pytest.approx(u)
    assert espe.score_espe(*args, ablation="Inside-Logistic").U[0] == pytest.approx(
        np.mean(expit(m[0] / t) * [4, 1, 9]) / 1.5
    )
    assert espe.score_espe(*args, ablation="Nom").scores[-1] == pytest.approx(u / t)
    assert espe.score_espe(*args, depth_d2=np.zeros(9)).U[0] == pytest.approx(u)
    with pytest.raises(ValueError):
        espe.score_espe(a, phi, sigma, m.mean(1), d)
    sigma[:] = 0
    assert espe.score_espe(*args).status == "no_valid_placement"


def independent(model, configs, p, contrasts):
    """One backward per row, with the same padding, and an independent margin oracle."""
    with freeze_model(model), ds.trace(model, configs) as (_, outputs):
        logits = model(**p.batch).logits.float()
        expected = []
        for b, last in enumerate(p.batch["attention_mask"].sum(1) - 1):
            if b < 3:
                # Synthetic target is three tokens long in all three contexts.
                cols = torch.arange(last - 3, last)
                y = p.batch["input_ids"][b, cols + 1, None]
                scores = logits[b, cols]
                gap = scores.gather(1, y).flatten() - scores.scatter(1, y, -torch.inf).max(1).values
                expected.append(gap.min(0).values)
            else:
                top = logits[b, last].topk(2).values
                expected.append(top[0] - top[1])
            g = ds.vjp(expected[-1], outputs, retain=b < 10)
            for m, values in g.items():
                torch.testing.assert_close(values[:, b], p.g[m][:, b], atol=0, rtol=0)
                assert not values[:, :b].any() and not values[:, b + 1 :].any()
        torch.testing.assert_close(torch.stack(expected), p.margins, rtol=0, atol=0)
        torch.testing.assert_close(probes.margins(logits, contrasts), p.margins)


@pytest.mark.parametrize("tag", TAGS)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_all_actions(tag, dtype, monkeypatch):
    model, tok, req, configs, moments = small(tag, dtype)
    req = replace(req, target="London red blue")
    before = snapshot(model)
    plan = ed.kn_plan(model, tok, req, configs["KN"])
    bank = ds.capture_bank(model, tok, configs)
    preservation = ed.block_data(model, tok, PRESERVATION, range(4))
    actions, blocks, windows, captured = [], [], {}, []
    original, block, window = ds.Probes.action, ds.block_delta, ds.window_action
    deploy, vjp = probes.deployment, ds.vjp
    calls = []

    def count(value, outputs, retain=False):
        calls.append(len(next(iter(outputs.values()))[0]))
        return vjp(value, outputs, retain)

    def trace(*args):
        result = deploy(*args)
        captured.append(result)
        return result

    def direct(self, m, apply):
        actions.append((m, apply(self.x[m]).detach()))
        return original(self, m, apply)

    def unke(module, data):
        delta = block(module, data)
        if len(delta) == 11:
            blocks.append(delta)
        return delta

    def multi(p, m, d, z, hp, e):
        windows[e] = [probes.window_deltas(p, hp, d, z, e, j) for j in range(5 - hp.width)]
        return window(p, m, d, z, hp, e)

    with monkeypatch.context() as patch:
        patch.setattr(ds, "vjp", count)
        patch.setattr(probes, "deployment", trace)
        patch.setattr(ds.Probes, "action", direct)
        patch.setattr(ds, "block_delta", unke)
        patch.setattr(ds, "window_action", multi)
        row = probes.locate(
            model, tok, req, configs, bank, moments, TEMPLATES, preservation, plan, SUB, audit=True
        )
    assert len(captured) == 1 and len(calls) == 9 and calls[-1] == 11
    p, contrasts = captured[0]
    independent(model, configs, p, contrasts)
    assert len(actions) == 7 and len(blocks) == 4
    directions = {
        **windows,
        "FT": [{(i, m): d[0]} for i, (m, d) in enumerate(actions[:4])],
        "LoRA": [{(i, m): d[i] for m, d in actions[4:6]} for i in range(4)],
        "KN": [{(i, actions[-1][0]): actions[-1][1][i]} for i in range(4)],
        "UnKE-k10": [{(i, ds.BLOCK): v} for i, v in enumerate(blocks)],
    }
    # BF16 rounds 1e-3 perturbations away. Also difference the same rounded weights
    # promoted to FP32 with the original frozen token contrasts and directions.
    ref = copy.deepcopy(model).float() if dtype == torch.bfloat16 else model
    with torch.no_grad():
        p32 = replace(p, margins=probes.margins(ref(**p.batch).logits, contrasts))
    for e in ed.EDITORS:
        result = row["decisions"][e]
        assert set(result["picks"]) == set(espe.ARMS)
        assert None not in result["picks"].values()
        if e in runner.WINDOW:
            assert result["fidelity"]["eps"] == 0.001 and len(result["fidelity"]["fd"]) == 11
        predicted = torch.cat(
            [
                torch.tensor(result["m_pos"]) - p.margins[:3],
                torch.tensor(result["d_sub"]["DetSub4"]),
                torch.tensor(result["d_sub"]["Sub4"]),
            ],
            1,
        )
        for j, changes in enumerate(directions[e]):
            expected = sum(
                ((p.g[m][l] * delta).sum((-1, -2)) for (l, m), delta in changes.items()), torch.zeros(11)
            )
            torch.testing.assert_close(predicted[j], expected, atol=2e-6, rtol=2e-5)
        j = int(predicted.norm(dim=1).argmax())
        changes = directions[e][j]
        native_fd = probes.difference(model, p, contrasts, changes)
        assert native_fd.isfinite().all()
        if e in runner.WINDOW:
            check = result["fidelity"]
            assert check["anchor"] == j
            torch.testing.assert_close(native_fd, torch.tensor(check["fd"]))
            assert check["explicit_contraction_max_error"] < 2e-6
        fd = probes.difference(ref, p32, contrasts, changes)
        assert predicted[j].norm() > 0
        torch.testing.assert_close(
            fd,
            predicted[j],
            rtol=0.02 if dtype == torch.bfloat16 else 0.004,
            atol=3e-4 + (0.015 if dtype == torch.bfloat16 else 0.002) * float(predicted[j].abs().max()),
        )
    verify(model, before)


def test_frozen(tmp_path):
    count = 0
    baseline = []
    for tag in TAGS:
        path = OUT / tag
        before = {f: f.stat().st_mtime_ns for f in path.iterdir()}
        meta, rows, points = runner.frozen(tag)
        assert before == {f: f.stat().st_mtime_ns for f in path.iterdir()}
        assert len(rows) == 140 and all(v["weight_restored"] is True for v in points.values())
        baseline.extend(
            {
                "model": tag,
                "case_id": i,
                "editor": e,
                "outcomes": {a: points[i, e, p] for a, p in r["picks"].items()},
            }
            for (i, e), r in rows.items()
        )
        count += len(points)
        panel = SimpleNamespace(base_correct_indices=meta["panel"])
        live = meta["identity"]["model"], meta["identity"]["cov"], meta["depth"], meta["templates"], panel
        runner.check_live(meta, *live)
        with pytest.raises(ValueError):
            runner.check_live(meta, {}, *live[1:])
        corrupted = tmp_path / tag
        corrupted.mkdir()
        for name in ("endpoints.identity.json", "endpoints.jsonl", "placements.jsonl"):
            (corrupted / name).write_bytes((path / name).read_bytes())
        with (corrupted / "endpoints.jsonl").open("ab") as stream:
            stream.write(b" ")
        with pytest.raises(ValueError, match="Changed frozen"):
            runner.frozen(tag, tmp_path)
    assert count == 1616
    tables = ev.tables(baseline, 100)
    assert round(tables["All 7"]["DSV"]["metrics"]["h_score"], 5) == 0.38585
    for label, n in [("All 7", 420), ("6 excluding FT", 360), ("5 excluding FT and KN", 300)]:
        assert tables[label]["DSV"]["n"] == n
        assert sum(tables[label]["DSV"]["vs"]["Native-Default"]["wtl"]) == 20


def test_resume_and_restore(tmp_path, monkeypatch):
    tag = TAGS[1]
    model, tok, req, configs, moments = small(tag)
    req = replace(req, id=FRESH20[0], target="London red")
    before = snapshot(model)
    requests = [(req, [0])]
    data = [
        {"question": "A", "choices": ["red", "blue", "green", "London"], "answer_idx": i} for i in range(4)
    ]
    panel = runner.native.PreparedMMLUPanel(model, tok, rows=data, batch_size=64)
    clean = replace(req, locality=(), generalization_prompts=())
    records = {req.id: SimpleNamespace(req=clean, sub=SUB)}
    # Make a real, small frozen panel, then withhold FT so there must be new work.
    root = tmp_path / "baseline"
    runner.native.run(
        model, tok, tag, requests, configs, moments, {}, out=root, templates=TEMPLATES, mmlu_rows=data
    )
    base = {(r["case_id"], r["editor"]): r for r in runner.baseline.read_model(root, tag, [req.id])}
    original = merged(root / tag, "endpoints", runner.POINT)
    old = {k: v for k, v in original.items() if k[1] != "FT"}
    path = tmp_path / "new"
    meta = {"tag": tag}
    args = model, tok, requests, records, configs, moments, panel, TEMPLATES, base, old, path, meta
    called = []
    endpoint = runner.native.endpoint

    def track(*args, **kwargs):
        point = endpoint(*args, **kwargs)
        called.append(tuple(point[k] for k in runner.POINT))
        return point

    monkeypatch.setattr(runner.native, "endpoint", track)
    count = runner.execute(*args)
    verify(model, before)
    assert count == len(called) == len(set(called)) > 0
    assert set(called).isdisjoint(old) and any(e == "FT" for _, e, _ in called)
    plans = merged(path, "placements", runner.KEY)
    new = merged(path, "endpoints", runner.POINT)
    assert set(new) == runner.verify_choices(plans, [req.id], configs, 4) - old.keys()
    assert all(p["weight_restored"] for p in new.values())

    def fail(*args, **kwargs):
        pytest.fail("repeated committed work")

    monkeypatch.setattr(probes, "locate", fail)
    monkeypatch.setattr(runner.native, "endpoint", fail)
    for stem in ("endpoints", "placements"):
        with (path / (stem + ".jsonl")).open("ab") as f:
            f.write(b'{"uncommitted":')
    assert runner.execute(*args) == count
    verify(model, before)
    with pytest.raises(ValueError):
        runner.execute(*args[:-1], {"tag": "different"})
    rows = ev.join(tag, base, plans, original | new, new)
    tables = ev.tables(rows, 100)
    assert tables["All 7"][espe.SUB]["n"] == 7
    assert tables["5 excluding FT and KN"][espe.DET]["n"] == 5
    assert sum(tables["6 excluding FT"][espe.SUB]["vs"]["DSV"]["wtl"]) == 1
    gate = ev.gate_audit(plans, original | new)
    assert sum(x["candidates"] for x in gate["counts"].values()) == 3
    checks = {req.id: {e: plans[req.id,]["decisions"][e]["fidelity"] for e in runner.WINDOW}}
    timing = {"wall_s": 1.0, "setup_s": 0.1, "requests": {}, "reused": len(old), "new": count}
    report = {
        "instances": 7,
        "draws": 100,
        "reused": len(old),
        "new": count,
        "tables": tables,
        "models": {tag: {"timing": timing, "nse": gate, "fidelity": checks}},
    }
    assert espe.SUB in ev.markdown(report)
    json.dumps(report, allow_nan=False)


def test_rank_reconstruction(tmp_path):
    model, tok, req, configs, _ = small(TAGS[1], torch.bfloat16)
    req = replace(req, target="London red")
    for i in range(4):
        torch.save(torch.eye(48), tmp_path / f"null_u_layer_{i}.pt")
    config = dev.descriptor(TAGS[1], {})["configs"]
    config["rome"]["mom2_adjustment"] = False
    config["alphaedit"]["cov_cache_dir"] = str(tmp_path)
    r = SimpleNamespace(req=req, sub=SUB, path=tmp_path / "cache.npz", pilot=False)
    before = snapshot(model)
    prepared = dev.prepare(model, tok, {req.id: r}, config)
    vectors, stops = [], []
    for e, (hp, caches, _) in prepared.items():
        training, _ = dev.dynamics.rank_training(model, tok, req, e, hp, caches[req.id])
        states, stop = dev.dynamics.rollout(training, hp, e)
        vectors.append(states)
        stops.append(stop)
    vectors = torch.stack(vectors)
    np.savez(
        r.path,
        v=vectors.numpy(),
        v_norm_k7=vectors.norm(dim=-1).numpy(),
        stop_k7=torch.stack(stops).numpy(),
    )
    d, v = dev.displacement(model, tok, r, prepared)
    r.pilot = True
    d0, v0 = dev.displacement(model, tok, r, dev.prepare(model, tok, {req.id: r}, config))
    assert torch.equal(d, d0) and torch.equal(v, v0)
    m0, shift = dev.deploy_rank(model, tok, r, d, v)
    p, _ = probes.deployment(model, tok, req, configs, SimpleNamespace(keys={}), SUB)
    torch.testing.assert_close(m0, p.margins)
    site = configs["FT"].modules[1]
    ref = torch.einsum("lbti,eli,lbto,elo->elb", p.x[site], d, p.g[site], v)
    torch.testing.assert_close(shift, ref)
    verify(model, before)
