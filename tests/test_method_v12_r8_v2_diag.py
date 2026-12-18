"""CPU references for the Step 6 diagnostic. No model or dataset downloads."""
from dataclasses import replace
import json
import subprocess

import numpy as np
import pytest
import torch

from test_method_v12_r8_step6 import ARCH, TEMPLATES, snapshot, tiny, verify
from locweak.method_v12 import r8_dsv_v2_diag as v2
from locweak.method_v12 import r8_dsv_universal as ds, r8_editors as ed, r8_step6_runner as step6
from locweak.model_utils import get_layer_module
from locweak.phase4_utils import file_sha, fingerprint, read_json


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.mark.parametrize("stop", [.01, 100.])
def test_adam_linearized_multitoken(stop):
    torch.manual_seed(31)
    hp = replace(ed.config("llama3.1", "FT"), ft_stop=stop)
    m = ds.down_name(hp)
    f, x, g = torch.randn(2, 8), torch.randn(3, 4, 7), torch.randn(3, 16, 4, 5)
    origin = ds.Origin(f, {m: x}, {m: g}, {}, None)
    # Identity bank exposes all coordinates of the forecast, including tiny gradients.
    g[:, :, :, 0] *= 1e-8
    probes = ds.Probes({m: torch.randn(3, 3, 6, 7)}, {m: torch.randn(3, 3, 6, 5)},
                       {m: [2, 3, 4]}, {m: torch.eye(7).expand(3, -1, -1)}, torch.zeros(3))
    result = v2.ft_adam_action(origin, probes, hp)
    jac = torch.einsum("lcto,lti->lcoi", g, x)
    weights = torch.zeros(3, 5, 7, requires_grad=True)
    opt = torch.optim.Adam([weights], lr=hp.ft_lr)
    for step in range(hp.ft_steps):
        opt.zero_grad()
        pred = f + torch.einsum("lcoi,loi->lc", jac, weights).view(3, 2, 8)
        loss = -pred.log_softmax(-1)[:, :, 0].mean(-1)
        if (loss < stop).all():
            break
        loss.sum().backward()
        opt.step()
        if step == 0:
            t1 = weights.detach().clone()
    if stop == 100.:
        t1 = torch.zeros_like(weights)
    for delta, got in zip((t1, weights.detach()), result, strict=True):
        expected = probes.action(m, lambda a: (a.flatten(1, -2) @ delta.mT).view(*a.shape[:-1], 5))
        for key in ("bank", "positive", "shift"):
            assert (getattr(got, key) - getattr(expected, key)).abs().max() < 1e-6


def _inputs(tag, dtype):
    model, tok, req, configs, _ = tiny(tag)
    model.to(dtype)
    hp = replace(configs["UnKE"], fit_steps=3)
    req = replace(req, target="London red")
    probes = ds.deployment(model, tok, req, hp, {})
    positive = v2.probe_blocks(model, tok, req, probes, hp)
    wiki = v2.bank_blocks(model, tok)
    bg = ed.block_data(model, tok, ed.BACKGROUND, range(4))
    edit = ed.block_data(model, tok, [req.prompt], range(4))
    z = torch.randn(4, 24)
    return model, tok, req, hp, z, bg, edit, probes, positive, wiki


@pytest.mark.parametrize("tag", ARCH)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_block_fits_match_native_editor(tag, dtype, monkeypatch):
    model, tok, req, hp, z, bg, edit, probes, positive, wiki = _inputs(tag, dtype)
    next(model.parameters()).grad = torch.ones_like(next(model.parameters()))
    get_layer_module(model, 0).requires_grad_(False)
    before = snapshot(model)
    assert len(wiki.positions["SubjectLast"]) == 144
    assert positive.positions["PromptLast"] != positive.positions["SubjectLast"]
    for i in range(4):
        assert torch.equal(positive.data[i][0][0].float(), probes.x[ds.BLOCK][i])
    handle = model.base_model.register_forward_pre_hook(lambda *_: pytest.fail("full model in Stage 2"))
    path = v2.unke_tangent_action(model, hp, z, bg, edit, probes, positive, wiki)
    handle.remove()
    assert set(path) == {1, 3}
    verify(model, before)

    # Give the unmodified native editor the same Stage 1 command, then compare
    # against complete new base-model forwards for deployment and WikiBank.
    monkeypatch.setattr(ed, "optimize_delta",
                        lambda model, i, batch, hp: edit[i][2][0, -1].float() + z[i])
    for step, sites in path.items():
        prompt = v2.profile(sites["PromptLast"], probes.margins)
        subject = v2.profile(sites["SubjectLast"], probes.margins)
        assert subject["A"] == prompt["A"] and subject["G_stop"] == prompt["G_stop"]
        for profile in (prompt, subject):
            for key in ("A", "phi_pos", "sigma_ctx", "G_stop"):
                assert np.isfinite(profile[key]).all()
            expected = ds.score_dsv(*(profile[k] for k in ("A", "phi_pos", "sigma_ctx", "G_stop")))
            np.testing.assert_allclose(np.asarray(profile["scores"], float), expected, equal_nan=True)
        for i in range(4):
            with ed.edit(model, tok, req, "UnKE", i, replace(hp, fit_steps=step), preservation=bg):
                actual = v2.probe_blocks(model, tok, req, probes, hp).data[i][2]
                delta = actual.float() - positive.data[i][2].float()
                noise = v2.bank_blocks(model, tok).data[i][2].float() - wiki.data[i][2].float()
            verify(model, before)
            delivered = delta[0, positive.positions["PromptLast"][0]].double().norm() / z[i].double().norm()
            assert prompt["A"][i] == pytest.approx(delivered.item())
            for site, action in sites.items():
                assert torch.equal(action.positive[i], delta[range(3), positive.positions[site]])
                assert torch.equal(action.bank[i], noise[range(144), wiki.positions[site]])
                assert torch.equal(action.shift[i], (probes.g[ds.BLOCK][i] * delta).sum((-1, -2)))
    no_fit = v2.profile(v2._no_fit(probes, z), probes.margins)
    assert no_fit["pick"] is None and no_fit["S"] == [None]*4


def test_block_readout_exception_restores(monkeypatch):
    model, _, _, hp, *args = _inputs("qwen3-8B", torch.float32)
    block = get_layer_module(model, 0)
    p = next(block.parameters())
    p.grad = torch.randn_like(p)
    before = snapshot(model)

    def interrupt(*args):
        raise RuntimeError("readout interrupted")

    monkeypatch.setattr(v2, "_readout", interrupt)
    with pytest.raises(RuntimeError, match="readout interrupted"):
        v2.unke_tangent_action(model, hp, *args)
    verify(model, before)


def test_dev_only_and_read_only_frozen_reuse():
    # Prove containment in the pinned development set without opening any sealed subjects.
    assert len(set(step6.STEP6_IDS)) == 10
    assert file_sha(step6.data.SPLITS) == step6.data.MANIFEST_SHA
    dev = {r["id"] for r in step6.data.load_splits()["dev100"]}
    assert set(step6.STEP6_IDS) <= dev
    assert (v2.OUT.parent == step6.OUT.parent and v2.OUT.name == "r8_step6_v2_diag")
    for tag in ARCH:
        directory = step6.OUT / tag
        before = {p: p.stat().st_mtime_ns for p in directory.iterdir()}
        meta, cells, points = v2.frozen_panel(tag)
        assert [r.id for r, _ in step6.cases(tag, meta["identity"]["model"])] == list(step6.STEP6_IDS)
        assert len(cells) == 20
        assert points and all(p["fingerprint"] == fingerprint(meta) for p in points.values())
        assert {p: p.stat().st_mtime_ns for p in directory.iterdir()} == before


def test_run_reuse_report_resume_and_identity(tmp_path, monkeypatch):
    tag = "llama3.1"
    model, tok, req, configs, factors = tiny(tag)
    before = snapshot(model)
    panel = [dict(question="A", choices=["red", "blue", "green", "London"], answer_idx=i)
             for i in range(4)]
    frozen, out = tmp_path / "frozen", tmp_path / "v2"
    identity = dict(model={"mock": True}, manifest=step6.data.MANIFEST_SHA)
    requests = [(req, [0])]
    step6.run(model, tok, tag, requests, configs, factors, identity, out=frozen,
              mmlu_rows=panel, templates=TEMPLATES)
    monkeypatch.setattr(step6, "OUT", frozen)
    monkeypatch.setattr(v2, "OUT", out)
    monkeypatch.setattr(step6, "STEP6_IDS", (req.id,))
    monkeypatch.setattr(step6, "cases", lambda *a: requests)
    monkeypatch.setattr(v2, "PHASE7_MODELS", (tag,))
    monkeypatch.setattr(ed, "config", lambda tag, e: configs[e])
    mmlu = tmp_path / "mmlu.json"
    mmlu.write_text(json.dumps(panel, sort_keys=True, separators=(",", ":")))
    monkeypatch.setattr(v2, "MMLU_EVAL_PATH", mmlu)
    prepare = step6.PreparedMMLUPanel
    monkeypatch.setattr(step6, "PreparedMMLUPanel", lambda *a, **kw: prepare(*a, rows=panel, **kw))
    meta_file = frozen / tag / "endpoints.identity.json"
    meta = read_json(meta_file)
    monkeypatch.setitem(v2.FROZEN, tag, fingerprint(meta))
    _, _, frozen_points = v2.frozen_panel(tag)
    seen = []
    original = step6.endpoint

    def check(*a, **kw):
        key = a[2].id, a[4], a[5]
        assert key not in frozen_points and key not in seen
        seen.append(key)
        return original(*a, **kw)

    monkeypatch.setattr(step6, "endpoint", check)
    v2.run(model, tok, tag, identity["model"])
    report = v2.evaluate()
    monkeypatch.setattr(v2, "select", lambda *a: pytest.fail("relocalized"))
    v2.run(model, tok, tag, identity["model"])
    assert v2.evaluate() == report
    verify(model, before)
    assert report["endpoints"][tag]["new"] == len(seen) > 0
    assert report["endpoints"][tag]["reused"] > 0
    assert read_json(out / "report_v2_diag.json") == report
    assert "W/T/L" in (out / "report_v2_diag.md").read_text()
    row = report["cases"][tag][req.id]
    for e, arms in v2.ARMS.items():
        for arm in arms:
            assert row["localization_s"][arm] > 0
            assert set(report["tables"][f"{e} / Macro"][arm]["paired"]) == set(v2.BASELINES)
    for k in (10, 50):
        assert len(row["timing"][f"k{k}"]["layers"]) == 4
        assert 0 < report["timings"][tag][f"k{k}_prefix_s"] < report["timings"][tag][f"k{k}_stage2_s"]
    assert "DSV-UnKE-SubjectLast-k15" in row["profiles"]
    meta_file.write_text(json.dumps(dict(meta, panel=[])))
    with pytest.raises(ValueError, match="identity"):
        v2.frozen_panel(tag)
    meta_file.write_text(json.dumps(meta))
    path = frozen / tag / "endpoints.jsonl"
    path.write_text(path.read_text().replace(fingerprint(meta), "stale", 1))
    with pytest.raises(ValueError, match="Stale record"):
        v2.frozen_panel(tag)


def test_script():
    subprocess.run(["bash", "-n", "scripts/run_phase12_r8_v2_diag.sh"], check=True)
