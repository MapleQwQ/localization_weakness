"""CPU checks. No model weights or scan endpoints are read."""
import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM
from test_tiny_e2e import small_tokenizer

from locweak.editors import rome_editor
from locweak.empirical.alphaedit_editor import AlphaEditConfig
from locweak.empirical.config import PHASE7_MODELS
from locweak.mech_v10 import analyze_mechanism as analyze, statistics as stats
from locweak.mech_v10 import observables as obs, probes_mech as probes, run_mechanism_pilot as run
from locweak.method_v9 import data, replay, trajectory


def test_manifest():
    bank = probes.build_manifest()
    panel = data.load_splits()
    pool = {r["id"]: r for r in panel["calibration"] + panel["dev100"]
            if r["id"] not in data.PILOT_20_IDS}
    tokenizers = {tag: AutoTokenizer.from_pretrained(spec.path, local_files_only=True)
                  for tag, spec in PHASE7_MODELS.items()}
    assert len(bank["records"]) == 20 and bank["verified_count"] == 16
    for i, r in data.pilot().items():
        rec = bank["records"][i]
        assert rec["P0"] == dict(prompt=r["prompt"], target=r["target"])
        assert rec["Pverified"] == probes.VERIFIED.get(i)
        assert rec["Pmin"]["pmin_prefix"] == "In an encyclopedia entry, " + r["prompt"]
        exclude = set(r["generalization_prompts"]) | {q for q, _ in r["locality"]}
        assert not exclude.intersection(q["prompt"] for q in probes.queries(rec)[1:])
        for tok in tokenizers.values():
            probes.check_alignment(tok, rec["Pmin"]["pmin_para"], r["subject"])
        neg = rec["Pmin"]["pmin_neg"]
        assert len({q["source_id"] for q in neg}) == 2
        for q in neg:
            donor = pool[q["source_id"]]
            assert q["target"] == donor["original_target"]
            assert q["target"].casefold() != r["target"].casefold()
            assert q["prompt"] == donor["prompt"]
            assert q["same_relation"] and donor["metadata"] == r["metadata"]
            assert not probes._tokens(r["subject"], tokenizers) & probes._tokens(q["subject"], tokenizers)


@pytest.fixture(params=["linear", "conv"])
def tiny(request):
    torch.set_num_threads(1)
    torch.manual_seed(77)
    tok = small_tokenizer()
    if request.param == "linear":
        model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                                             num_hidden_layers=2, num_attention_heads=2))
    else:
        model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_embd=16, n_layer=2, n_head=2))
    # End on the subject to have non-degenerate gradients even in the last block.
    qs = [dict(kind=k, subject="Spain", prompt=p, target=t) for k, p, t in [
        ("edit", "The capital of Spain", "London"), ("prefix", "please ask Spain", "London"),
        ("para", "Spain is", "Madrid red")]]
    model.eval()
    duals = {l: torch.randn(max(trajectory.down(model, l).weight.shape)) for l in range(2)}
    return model, tok, qs, duals


def test_fixed_rival():
    z = torch.randn(9, 75).bfloat16()
    p, r = obs.promotion_suppression(z, 4, 7)
    assert p.dtype == r.dtype == torch.float32
    b = z.float()[:, [i for i in range(75) if i not in (4, 7)]].logsumexp(1)
    torch.testing.assert_close(p, z[:, 4].float() - b)
    assert (p + r - (z[:, 4].float() - z[:, 7].float())).abs().max() < 1e-5


def test_tangents_and_scale(tiny):
    model, tok, qs, duals = tiny
    result, rays, batch = obs.compute_tangent_mechanisms(*tiny)
    rescaled, _, _ = obs.compute_tangent_mechanisms(model, tok, qs, {l: 7.3 * d for l, d in duals.items()})
    assert len(rays) == 2
    assert all(p.grad is None for p in model.parameters())
    x = result["base"]["edit"]
    assert x["m0"] < 0
    eps = .001
    for l, ray in rays.items():
        row = result["layers"][l]
        assert row["S3"] == pytest.approx(rescaled["layers"][l]["S3"], abs=1e-5)
        assert row["denom_tan"] == pytest.approx(row["h0"] * row["a_x"], abs=1e-5)
        values, p, r = obs.replay(model, l, ray, batch, [eps] * 3, fixed_ref=x)
        assert (p - x["P0"]) / eps == pytest.approx(row["dP_tan"], abs=1e-3)
        assert (r - x["R0"]) / eps == pytest.approx(row["dR_tan"], abs=1e-3)
        # Also differentiate in absolute displacement units to check a_q without
        # the small h0 factor. Richardson extrapolation limits curvature error.
        def centered(step):
            plus = obs.replay(model, l, ray, batch, [step / ray.h0] * 3)
            minus = obs.replay(model, l, ray, batch, [-step / ray.h0] * 3)
            return (np.array(plus) - minus) / (2 * step)

        derivative = (4 * centered(5e-5) - centered(1e-4)) / 3
        for j, k in enumerate(["edit", "prefix", "para"]):
            a = row["a_x"] if not j else row["probes"][k]["a_q"]
            assert derivative[j] == pytest.approx(a, abs=1e-3)
            assert (values[j] - result["base"][k]["m0"]) / eps == pytest.approx(a * ray.h0, abs=1e-3)
        assert replay.verify_replay_matches_weight_edit(
            model, tok, l, ray.dual, .5 * ray.delta, batch, tolerance=1e-5) < 1e-5
    obs.compute_h1_calibrated_transfer(model, tok, result, rays, batch)
    for row in result["layers"].values():
        assert row["m_x_fixed05"] == pytest.approx(row["grid_margins"][2], abs=1e-5)
    json.dumps(result, allow_nan=False)


def test_nonpositive_negative_rejected(tiny):
    model, tok, qs, duals = tiny
    with pytest.raises(ValueError, match="W0 margin"):
        obs.compute_tangent_mechanisms(model, tok, qs + [dict(qs[0], kind="neg0", source_id="n")], duals)


def test_degenerate(tiny):
    model, tok, qs, duals = tiny
    duals[1].zero_()
    result, rays, batch = obs.compute_tangent_mechanisms(model, tok, qs, duals)
    assert 1 not in rays and result["layers"][1]["degenerate"]
    assert result["layers"][1]["S3"] is None


def test_boundary():
    def f(d):
        return 2*d - 1.5
    result = obs.calibrate(f(0), list(map(f, obs.GRID)), f)
    assert 0 <= f(result["rho_star"]) <= .25
    assert result["accepted"] and result["monotone_on_grid"]
    assert not obs.calibrate(-1, [-1]*5, lambda _: pytest.fail())["accepted"]
    sharp = obs.calibrate(-1, [-1, .7, -1, .1, .2], lambda _: .7)
    assert sharp["first_bracket"][1][0] == 1/8
    assert sharp["accepted_loose"] and not sharp["accepted"] and not sharp["monotone_on_grid"]
    assert len(sharp["refinement"]) == 3 and sharp["rho_star"] is None


def test_loso_identity_and_bootstrap():
    x = np.array([[5, 7], [9, np.nan], [11, 3.]])
    np.testing.assert_allclose(stats.loso(x), [[-5, 4], [1, np.nan], [4, -4]])
    counts = np.array([[2, 0, 1], [1, 2, 0]])
    res = stats.loso(x, counts)
    np.testing.assert_allclose(res[0, 0], [-6, 4])
    np.testing.assert_allclose(res[1, 0], [-4, np.nan])
    # Duplicates of subject zero are never allowed to be its own donors.
    assert np.isnan(stats.loso(x, [[3, 0, 0]])[0, 0]).all()


def test_request_concordance_and_midranks():
    x = np.array([[[1., 2, 3, 4], [2, 1, np.nan, np.nan]]])
    y = np.array([[[1., 2, 3, 4], [1, 2, np.nan, np.nan]]])
    report, _ = stats.association({"x": x}, y, np.ones((2, 1)))
    assert report["x"]["raw_concordance"]["estimate"] == .5  # not 6/7
    assert report["x"]["rho"]["n_informative"] == 0
    rho, con = stats.row_stats(np.array([[1, 1, 3]]), np.array([[1, 2, 3]]))
    assert rho[0] == pytest.approx(np.sqrt(.75))
    assert con[0] == pytest.approx(2.5/3)


def test_bootstrap_refits_and_paired_support():
    rng = np.random.default_rng(55)
    x, y = rng.normal(size=(2, 5, 2, 6))
    y[1, 0] = 1.
    draws = stats.bootstrap_counts(5, 9)
    summaries, boots = stats.association({"x": x}, y, draws)
    assert summaries["x"]["rho"]["n_informative"] == 9
    for counts, estimate in zip(draws, boots["x"][0], strict=True):
        # Independent reference, explicitly redraw full blocks and filter by original ID.
        ids = np.repeat(np.arange(5), counts)
        if len(set(ids)) < 2:
            assert np.isnan(estimate)
            continue
        rows = []
        for i in ids:
            others = ids[ids != i]
            rho, _ = stats.row_stats(x[i] - x[others].mean(0), y[i] - y[others].mean(0))
            if i == 1:
                rho[0] = np.nan
            rows.append(np.nanmean(rho))
        assert estimate == pytest.approx(np.mean(rows))
    masked = x.copy()
    masked[0, :, 0] = np.nan
    comparison = stats.paired(dict(a=x, b=masked), y, draws)
    assert comparison["differences"]["a - b"]["rho"]["ci95"] == [0., 0.]


def test_holm_and_gates():
    p = stats.holm(dict(a=.02, b=.001, c=.04, d=.03))
    assert p == pytest.approx(dict(a=.06, b=.004, c=.06, d=.06))
    assert stats.sign_flip(np.ones(6)) == 2/64
    row = dict(rho=dict(estimate=.2, ci95=[.001, .4], per_cell=[1]*4 + [-1, None]),
               concordance=dict(estimate=.58), leave_three_out=.001)
    assert analyze.verdict(row, .049)["status"] == "SUPPORTED"
    assert analyze.verdict(row, .05)["status"] == "INCONCLUSIVE"
    assert analyze.verdict(row, .01, interaction={"ci95": None})["status"] == "INCONCLUSIVE"
    row["leave_three_out"] = 0
    assert analyze.verdict(row, .01)["status"] == "INCONCLUSIVE"
    row["rho"].update(estimate=-.2, ci95=[-.3, -.1])
    assert analyze.verdict(row, .01)["status"] == "FALSIFIED"


def test_join_requires_complete_observables(monkeypatch):
    monkeypatch.setattr(probes, "load_manifest", lambda: {})
    monkeypatch.setattr(run, "signature", lambda *a: {})
    monkeypatch.setattr(run, "read_records", lambda *a: {})
    monkeypatch.setattr(data, "load_scans", lambda: pytest.fail("premature endpoint access"))
    with pytest.raises(ValueError, match="Incomplete pre-edit"):
        analyze.load_panel()


def test_synthetic_report(monkeypatch):
    def records(path, stamp):
        m, e = stamp
        return {i: dict(base={k: dict(rival_changed=(j % 2 == 1)) for k in ("prefix", "para", "pver")},
                        layers={str(l): dict(accepted=True, accepted_loose=True, degenerate=False,
                                             **{s.lstrip("-"): (j+1) * (l+1) for s in analyze.SIGNALS})
                                for l in range(PHASE7_MODELS[m].depth)})
                for j, i in enumerate(data.PILOT_20_IDS)}

    monkeypatch.setattr(probes, "load_manifest", lambda: {})
    monkeypatch.setattr(run, "signature", lambda m, e, bank: (m, e))
    monkeypatch.setattr(run, "read_records", records)
    monkeypatch.setattr(data, "calibration", lambda m, e, scans: (range(PHASE7_MODELS[m].depth), []))
    monkeypatch.setattr(data, "load_scans", lambda: {
        (m, e, i, l): dict(eff=int(l % 3 != 0), gen=float((j+1)*(l+1))/720, loc=.8, h_score=.2, kr=.6)
        for j, i in enumerate(data.PILOT_20_IDS) for m, e in data.CELLS for l in range(PHASE7_MODELS[m].depth)})
    panel = analyze.load_panel()
    report = analyze.analyze(panel, draws=3)
    assert report["n_endpoints"] == 3840
    assert report["interaction"]["Pmin"]["changed"]["subjects_with_probe"] == 10
    assert report["tests"]["H1"]["rho"]["estimate"] == pytest.approx(1.)
    assert report["tests"]["H1/Loc"]["status"] == "INCONCLUSIVE"
    assert report["tests"]["H4"]["status"] == "INCONCLUSIVE"
    assert "CAL-Top4" in analyze.markdown(report)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("editor", ["rome", "alphaedit"])
def test_layer_major_duals(tiny, editor, monkeypatch):
    model, tok, qs, duals = tiny
    width = duals[0].numel()
    loads = []

    # Supply synthetic factors and their file timestamps entirely in memory.
    def factor(path, device, mtime):
        loads.append(path.name)
        return torch.eye(width, device=device)

    hp = (rome_editor.ROMEConfig(mom2_adjustment=True, proxy_mom2_cache="mock") if editor == "rome"
          else AlphaEditConfig(cov_cache_dir="mock"))
    monkeypatch.setattr(rome_editor, "_load_proxy_factor", lru_cache(1)(factor))
    monkeypatch.setattr(trajectory, "_basis", lru_cache(1)(factor))
    requests = {i: SimpleNamespace(**q) for i, q in enumerate(qs)}
    original = Path.stat

    def synthetic_stat(self, *a, **kw):
        return SimpleNamespace(st_mtime_ns=1) if str(self.parent) == "mock" else original(self, *a, **kw)

    with patch.object(Path, "stat", synthetic_stat):
        directions = run.preload_duals(model, tok, requests, editor, hp)
    assert len(loads) == 2 and len(directions) == 3
    result, rays, _ = obs.compute_tangent_mechanisms(model, tok, qs, directions[0])
    assert len(rays) == 2 and result["layers"][0]["S3"] > 0


def test_resume_integrity(monkeypatch):
    tag, editor = data.CELLS[0]
    stamp = run.signature(tag, editor, {"mock": True})
    row = dict(**stamp, case_id=data.PILOT_20_IDS[0], audits={"0": .1, "1": .2},
               layers={str(l): {} for l in range(PHASE7_MODELS[tag].depth)})
    row["record_sha"] = run.digest(row)
    monkeypatch.setattr(data, "jsonl", lambda paths: [row])
    assert run.read_records(None, stamp)[row["case_id"]] == row
    with pytest.raises(ValueError, match="stale"):
        run.read_records(None, dict(stamp, version=-1))
    row["audits"]["1"] = .5
    del row["record_sha"]
    row["record_sha"] = run.digest(row)
    with pytest.raises(ValueError, match="stale"):
        run.read_records(None, stamp)


def test_transfer_damage_and_fixed_rival():
    base = dict(edit=dict(m0=-2.), prefix=dict(m0=-1., rival_changed=True),
                para=dict(m0=-2., rival_changed=False), neg0=dict(m0=1.), neg1=dict(m0=.5))
    record = obs.transfer(base, [0., 1., 0., -.5, .9])
    assert record["T_pmin"] == 1 and record["I_pmin"] == .375
    assert record["probes"]["neg0"] == dict(m=-.5, drop=1.5, flip=1, I=.75)
    assert record["probes"]["para"]["flip"] == 0
    assert record["probes"]["prefix"]["rival_changed"]
    assert obs.transfer(base, [-2., 1., 0., -.5, .9])["I_pmin"] is None


def test_one_valid_negative_retained(tiny):
    model, tok, qs, duals = tiny
    with torch.no_grad():
        logits = model(**tok("Madrid", return_tensors="pt")).logits[0, -1]
    answer = tok.convert_ids_to_tokens(int(logits.argmax()))
    queries = qs + [dict(qs[0], kind="neg0", source_id="bad"),
                    dict(kind="neg1", prompt="Madrid", subject="Madrid", target=answer, source_id="valid")]
    result, rays, batch = obs.compute_tangent_mechanisms(model, tok, queries, duals)
    assert result["rejected_negatives"]["neg0"]["m0"] < 0
    assert result["base"]["neg1"]["m0"] > 0
    assert len(batch.pairs) == 4
    obs.compute_h1_calibrated_transfer(model, tok, result, rays, batch)
    for row in result["layers"].values():
        assert "neg1" in row["fixed"]["probes"] and "neg0" not in row["probes"]


def test_calibrated_batches_and_finite_h4(tiny, monkeypatch):
    model, tok, qs, duals = tiny
    result, rays, batch = obs.compute_tangent_mechanisms(*tiny)
    ref = result["base"]["edit"]
    ref["m0"] = -1.5
    calls = []

    def simulate(model, layer, ray, batch, doses, *, fixed_ref=None):
        calls.append((layer, len(batch.pairs), tuple(doses)))
        m = [2*d - 1.5 for d in doses]
        if fixed_ref is None:
            return m
        if layer == 1:
            m[0] = .26
        return m, ref["P0"] + 1., ref["R0"] + .5

    monkeypatch.setattr(obs, "replay", simulate)
    obs.compute_h1_calibrated_transfer(model, tok, result, rays, batch)
    hit, missed = result["layers"][0], result["layers"][1]
    assert hit["rho_star"] == .75 and hit["S4_finite"] == pytest.approx(2/3)
    assert hit["inv_effort"] * hit["E_param"] == pytest.approx(1.)
    assert not missed["accepted"] and missed["accepted_loose"] and "T_pmin" not in missed
    for l in rays:
        assert [n for layer, n, _ in calls if layer == l] == [5, 1, 3, 3]
