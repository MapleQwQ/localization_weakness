"""Round 2 CPU tests with synthetic weights, editor duals and terminal outcomes."""
import json
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from test_tiny_e2e import small_tokenizer

from locweak.editors.rome_editor import ROMEConfig
from locweak.empirical.alphaedit_editor import AlphaEditConfig
from locweak.empirical.config import PHASE7_MODELS
from locweak.mech_v10 import analyze_round2 as analysis, round2_observables as obs, run_round2_pilot as run
from locweak.method_v9 import data, replay, trajectory


def test_directions_and_concentration():
    g = torch.tensor([1., -2., 3., -4.])
    b = torch.tensor([0., 2., -3., 4.])
    directions, diag = obs.directions_and_diagnostics(g, b, g.flip(0), g)
    for name, expected in zip(obs.RAYS, (g, g.sign(), b), strict=True):
        torch.testing.assert_close(directions[name], expected / expected.norm())
        assert float(directions[name].norm()) == pytest.approx(1.)
    assert diag["l1_l2_ratio"] == pytest.approx(10 / (2 * 30**.5))
    assert diag["cos_R0_R1"] == pytest.approx(diag["l1_l2_ratio"])
    assert diag["eff_dim"] == pytest.approx(900 / 354)
    assert diag["top1_grad_share"] == diag["top1pct_grad_share"] == pytest.approx(16 / 30)
    assert diag["outlier_act_grad_share"] == pytest.approx(16 / 30)
    assert diag["outlier_act_grad_share_mlp"] == pytest.approx(1 / 30)
    sparse, _ = obs.directions_and_diagnostics(b, b, g, g)
    assert sparse["R1"][0] == 0 and sparse["R1"].norm().item() == pytest.approx(1.)
    last, diag = obs.directions_and_diagnostics(torch.zeros_like(g), b, g, g)
    assert set(last) == {"R2"} and diag["cos_R0_R2"] is None


def test_extended_and_first_bracket():
    assert obs.extended_alphas(2., 16.1) == [16., 32.]
    assert obs.extended_alphas(2., 22.) == [11., 16., 22., 32.]
    assert obs.extended_alphas(2., 4.) == [16., 32.]
    calls = []

    def evaluate(alphas):
        calls.append(alphas)
        return [dict(m_x=a - 14.) for a in alphas]

    ray = obs.calibrate_ray(-14., 2., 22., evaluate)
    assert calls[:2] == [[.0625, .25, 1., 2., 4., 8.], [11., 16., 22., 32.]]
    assert ray["first_bracket"] == [11., 16.] and not ray["base_crossed"]
    assert ray["accepted"] and 14 <= ray["alpha_star"] <= 14.25
    assert len(calls) <= 6
    sharp = obs.calibrate_ray(-1., 1., 1., lambda alphas: [
        dict(m_x=.7 if a < .5 else -.5) for a in alphas])
    assert sharp["base_crossed"] and len(sharp["grid"]) == 6
    assert len(sharp["refinement"]) == 4 and sharp["accepted_loose"] and not sharp["accepted"]


@pytest.fixture
def tiny():
    torch.set_num_threads(1)
    torch.manual_seed(77)
    tok = small_tokenizer()
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                                         num_hidden_layers=2, num_attention_heads=2)).eval()
    with torch.no_grad():
        model.lm_head.weight.mul_(20)
    queries = [dict(kind=k, subject="Spain", prompt=p, target=t) for k, p, t in [
        ("edit", "The capital of Spain", "London"), ("prefix", "please ask Spain", "London"),
        ("para", "Spain is", "Madrid red")]]
    return model, tok, queries


def test_sweep_and_batch_shape(tiny):
    model, tok, queries = tiny
    duals = {layer: torch.randn(32) for layer in range(2)}
    shapes, backwards = [], []

    def track(module, args, kwargs, output):
        shapes.append(tuple(kwargs["input_ids"].shape))
        if output.logits.requires_grad:
            output.logits.register_hook(lambda g: backwards.append(g.abs().sum((1, 2)).tolist()))

    handle = model.register_forward_hook(track, with_kwargs=True)
    result, geometry, batch = obs.extract_rays_and_geometry(*tiny, duals)
    obs.evaluate_ray_calibration(model, result, geometry, batch, [0, 1])
    handle.remove()
    assert len(backwards) == 1 and backwards[0][0] == 2 and not any(backwards[0][1:])
    assert set(shapes) == {(6, max(ids.size(1) for ids, _ in batch.encoded))}
    assert all(p.grad is None and p.requires_grad for p in model.parameters())
    assert obs.ray_names(6, 28, [6], "last_quarter") == obs.RAYS
    assert obs.ray_names(20, 28, [], "last_quarter") == ("R0", "R1")
    assert obs.ray_names(21, 28, [], "last_quarter") == obs.RAYS
    for layer, row in result["layers"].items():
        assert row["h_block"] > 0 and row["h0"] > 0
        for ray in row["rays"].values():
            assert ray["grid"][2]["m_x"] == ray["fixed"]["replay_margin"]
            assert ray["fixed"]["rho_h0"] == .5
            assert ray["grid"][0]["z_target"] - ray["grid"][0]["z_rival"] == pytest.approx(ray["grid"][0]["m_x"])
    ray = result["layers"][1]["rays"]["R1"]
    assert ray["accepted"] and ray["replay_in_band"]
    assert ray["final_margin"] == ray["replay_margin"]
    assert 0 <= ray["replay_margin"] <= .25
    assert ray["rho_res"] == ray["alpha_star"] / geometry[1].h_block
    json.dumps(result, allow_nan=False)


def test_final_layer_all_token_gradient(tiny):
    model, tok, queries = tiny
    queries[0]["prompt"] += " is"
    duals = {layer: torch.randn(32) for layer in range(2)}
    result, geometry, batch = obs.extract_rays_and_geometry(*tiny, duals)
    last = geometry[1]
    assert set(last.directions) == {"R2"}
    eps = 1e-5
    points = obs._grid(model, 1, last, last.directions["R2"], batch, [-eps, eps])
    slope = (points[1]["m_x"] - points[0]["m_x"]) / (2 * eps)
    assert slope == pytest.approx(result["layers"][1]["b_x_norm"], rel=.005)


@pytest.mark.parametrize("editor", ["rome", "alphaedit"])
def test_first_crossing_and_weights(tiny, editor):
    model, tok, queries = tiny
    before = {k: v.clone() for k, v in model.state_dict().items()}
    request = SimpleNamespace(**queries[0])
    options = dict(v_num_grad_steps=8, v_lr=.0025, v_weight_decay=0., clamp_norm_factor=500.)
    rome = editor == "rome"
    hp = (ROMEConfig(context_templates=("{}",), **options) if rome else
          AlphaEditConfig(context_templates=(("{}",),), **options))
    cache = trajectory.w0_cache(model, tok, request, editor, hp)
    duals = {}
    for layer, keys in cache["keys"].items():
        key = keys[0] if rome else keys
        duals[layer] = key / key.square().sum() * (1 if rome else .6)
    result, geometry, batch = obs.extract_rays_and_geometry(*tiny, duals)
    args = model, tok, request, 0, editor, hp, cache
    path = obs.run_first_crossing_benchmark(*args, geometry[0], batch, result["base"])
    ref = trajectory.run_trajectory_checkpoints(*args, checkpoints=tuple(range(1, 9)), run_to_terminal=True)
    assert path["backward_passes"] == path["t_final"] == ref["stopped_step"]
    assert path["t_star"] == (2 if rome else 3) and not path["non_crossing"]
    assert max(path["margins"][:-1]) < 0 <= path["overshoot"]
    assert path["step_ratio"] == path["t_star"] / path["t_final"]
    assert 0 <= path["first_cross_interp"]["replay_margin"] <= .25
    if rome:
        assert 0 < path["interpolation_lambda"] < 1 and 1 <= len(path["refinement"]) <= 4
    t = path["t_star"]
    delta, prev = ref[f"delta_{t}"], ref[f"delta_{t-1}"]
    lam = path["interpolation_lambda"]
    for name, vector in (("first_cross_discrete", delta), ("first_cross_interp", (1-lam)*prev + lam*delta),
                         ("m5", ref["delta_5"]), ("terminal", ref["delta_final"])):
        margins = replay.eval_nonlinear_replay(model, tok, 0, duals[0], vector, batch)
        assert path[name]["replay_margin"] == pytest.approx(margins[0]["min_margin"], abs=1e-5)
    assert path["cos_R1_first"] == pytest.approx(float(geometry[0].directions["R1"] @ delta / delta.norm()))
    assert path["cos_first_final"] == pytest.approx(float(torch.cosine_similarity(delta, ref["delta_final"], dim=0)))
    geometry[0].dual = torch.zeros_like(duals[0])
    miss = obs.run_first_crossing_benchmark(*args, geometry[0], batch, result["base"])
    assert miss["non_crossing"] and miss["t_star"] is miss["first_cross_interp"] is None
    assert len(miss["margins"]) == miss["t_final"] + 1
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert all(p.grad is None and p.requires_grad for p in model.parameters())


def test_six_cell_report(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(data, "identity", lambda *args: {})
    monkeypatch.setattr(data, "calibration", lambda m, e: (list(range(PHASE7_MODELS[m].depth)), []))
    bank = run.probes.load_manifest()
    scans = {}
    for m, e in data.CELLS:
        depth = PHASE7_MODELS[m].depth
        stamp = run.signature(m, e, bank, range(4), "last_quarter")
        rows = []
        for j, i in enumerate(data.PILOT_20_IDS):
            record = dict(**stamp, case_id=i, layers={})
            for layer in range(depth):
                value = (j+1)*(layer+1)/720
                scans[m, e, i, layer] = dict(eff=int(layer % 5 != 4), gen=value, loc=1-value, h_score=value)
                score = dict(T_pmin=value, T_pver=value if j < 16 else None, I_pmin=value,
                             HM=value, strict_accepted=True)
                row = record["layers"][str(layer)] = dict.fromkeys(analysis.DIAGNOSTICS, .5)
                row.update(key_coupling=value, key_coupling_neg=value, h0=1., h_block=12., rays={})
                for name in obs.ray_names(layer, depth, range(4), "last_quarter"):
                    hit = not (name == "R0" and j == layer == 0)
                    row["rays"][name] = dict(degenerate=False, base_crossed=hit and layer != 3,
                                             crossed_on_grid=hit, strict_accepted=hit, loose_accepted=hit,
                                             first_bracket=[4., 6.] if layer == 3 else [0., 1/32],
                                             seconds=.1, fixed=score, calibrated=score if hit else None)
                if layer < 4:
                    row["trajectory"] = {**dict.fromkeys(analysis.TRAJECTORY, 1),
                                         **dict.fromkeys(obs.CHECKPOINTS, score)}
            record["record_sha"] = run.digest(record)
            rows.append(json.dumps(record))
        path = run.cell_path(m, e)
        run.atomic(path, "\n".join(rows) + "\n")
    monkeypatch.setattr(data, "load_scans", lambda **kwargs: scans)
    panel = analysis.load_panel()
    report = analysis.analyze(panel, draws=5, workers=2)
    analysis.write_report(report, tmp_path)
    saved = json.loads((tmp_path / "round2_report.json").read_text())
    assert saved["n_top4"] == 480 and saved["n_endpoints"] == 3840
    assert saved["coverage"]["All"]["R2-lastQ"]["n"] == 960
    assert saved["coverage"]["All"]["R1-base"]["grid_miss"] == 120
    assert saved["coverage"]["All"]["R1-ext"]["extended_rescues"]["0.5 h_block"] == 120
    assert len(saved["trajectory_details"]) == 480
    assert saved["decomposition"]["All"]["grid/R1-only"]["n"] == 6
    assert saved["ladder"]["R0"]["selection"]["T"]["fallback"] == 6
    assert saved["ladder"]["terminal"]["selection"]["HM"]["n"] == 120
    assert saved["ladder"]["terminal"]["common"]["Gen"]["rho"]["estimate"] == pytest.approx(1.)
    assert all(test["status"] == "SUPPORTED" for test in saved["tests"].values())
    verified = saved["matched"]["verified"]["matched"]
    assert all(v["rho"]["n_subjects"] == 16 for v in verified.values())
    assert "CAL-Top4" in (tmp_path / "round2_report.md").read_text()
    with pytest.raises(ValueError, match="stale"):
        run.read_records(path, dict(stamp, r2_scope="all"))


def test_cpu_runner_smoke_and_resume(tiny, tmp_path, monkeypatch, capsys):
    model, tok, qs = tiny
    with torch.no_grad():
        logits = model(**tok("Madrid", return_tensors="pt")).logits[0, -1]
    answer = tok.convert_ids_to_tokens(int(logits.argmax()))
    pos = dict(pmin_prefix=qs[1]["prompt"], pmin_para=qs[2]["prompt"], pmin_neg=[
        dict(prompt="Madrid", subject="Madrid", target=answer, source_id="good"),
        dict(prompt=qs[0]["prompt"], subject="Spain", target=qs[0]["target"], source_id="reject")])
    record = dict(P0=dict(prompt=qs[0]["prompt"], target=qs[0]["target"]), subject="Spain",
                  Pmin=pos, Pverified=None)
    bank = dict(freeze_sha=run.FREEZE_SHA, records={"a": record, "b": dict(record, Pverified="Spain")})
    monkeypatch.setattr(run, "OUT", tmp_path)
    monkeypatch.setattr(run, "PHASE7_MODELS", {"toy": SimpleNamespace(depth=2)})
    monkeypatch.setattr(run.probes, "load_manifest", lambda: bank)
    monkeypatch.setattr(data, "PILOT_20_IDS", ["a", "b"])
    monkeypatch.setattr(data, "calibration", lambda *args: ([1, 0], []))
    meta = dict(checkpoint_identity="toy", dtype="float32", attn_implementation="sdpa")
    monkeypatch.setattr(data, "identity", lambda *args: dict(model=meta))
    hp = ROMEConfig(context_templates=("{}",), v_num_grad_steps=3, v_weight_decay=0.,
                    clamp_norm_factor=500., v_lr=.0025)
    monkeypatch.setattr(data, "load_hparams", lambda *args: hp)
    waits = []
    monkeypatch.setattr(run, "wait_for_gpu_free", lambda min_free_gib: waits.append(min_free_gib))
    monkeypatch.setattr(run, "load_model_bf16", lambda tag: (model, tok, meta))
    cli = ["--model", "toy", "--editor", "rome"]
    run.main(cli)
    assert "Two-subject smoke passed" in capsys.readouterr().out
    path = run.cell_path("toy", "rome")
    before = path.read_bytes()
    run.main(cli)
    assert waits == [35.] and before == path.read_bytes()
    a, b = map(json.loads, before.splitlines())
    assert a["batch_shape"][0] == b["batch_shape"][0] == 6
    assert a["total_backward_passes"] == 7
    assert "neg1" in a["rejected_negatives"]
    for row in (a, b):
        score = row["layers"]["0"]["trajectory"]["terminal"]
        assert score["n_loc"] == 1 and score["I_pmin"] is not None
        assert (score["T_pver"] is not None) == (row is b)
    assert a["layers"]["0"]["trajectory"]["terminal"]["HM"] == b["layers"]["0"]["trajectory"]["terminal"]["HM"]
