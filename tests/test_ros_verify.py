"""CPU-only checks for Phase 11 Round 2. No model weights or development outcomes."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from locweak.empirical import covariance
from locweak.method_v11 import ros_verify as rv


def test_frozen_contexts_and_overlap():
    assert rv.GENERIC_PREFIX_1 == rv.probes_v11.PREFIX == "In an encyclopedia entry, "
    assert rv.GENERIC_PREFIX_2 == "According to published records, "
    assert len(rv.DEV100) == 100 and set(rv.DEV100).isdisjoint(rv.CAL_20_IDS)
    assert set(rv.FACTS) == set(rv.DEV100 + rv.CAL_20_IDS)
    for fact in rv.FACTS.values():
        ctx = rv.contexts(fact)
        assert list(ctx) == ["bare", "gp1", "gp2", "para"]
        assert [ctx[k] for k in ("bare", "gp1", "para")] == list(rv.probes_v11.contexts(fact).values())
        assert ctx["gp2"] == rv.GENERIC_PREFIX_2 + fact.prompt
    assert rv.audit_overlap() == {k: dict(n=120, exact=[], substring=[]) for k in ("gp1", "gp2")}


@pytest.mark.parametrize("contexts", [2, 3])
def test_covariance_controls_and_cal_resampling(contexts):
    rng = torch.Generator().manual_seed(11)
    keys = torch.randn(20, contexts, 9, generator=rng, dtype=torch.float64)
    d = torch.randn(9, generator=rng, dtype=torch.float64)
    factor = rv.Factor.build(keys)
    variance, s = factor.variance(d)
    iso, diag = factor.controls(d)
    x = (keys - keys.mean(1, keepdim=True)).flatten(0, 1)
    sample = x.T @ x / len(x)
    isotropic = torch.eye(9, dtype=d.dtype) * sample.trace() / 9
    shrunk = .9 * sample + .1 * isotropic
    torch.testing.assert_close(variance, d @ shrunk @ d)
    torch.testing.assert_close(iso, (d @ isotropic @ d).sqrt())
    torch.testing.assert_close(diag, (d @ shrunk.diag().diag() @ d).sqrt())
    torch.testing.assert_close(s, (x @ d).view(20, contexts).square().mean(1))
    torch.testing.assert_close(factor.per_cal, x.view_as(keys).square().mean((1, 2)))
    weights = np.vstack([np.ones(20), 1 - np.eye(20), rv.stats.bootstrap_counts(20, 5)])
    variances = rv.cal_variance(s, factor.per_cal, d.norm(), weights)
    assert variances[0] == pytest.approx(float(variance), rel=1e-12)
    for w, actual in zip(weights, variances, strict=True):
        ix = np.repeat(np.arange(20), w.astype(int))
        direct = rv.scores.variance(rv.scores.covariance_factor(keys[ix]), d)
        assert actual == pytest.approx(float(direct), rel=1e-12)
    batch_var, batch_s = factor.variance(torch.stack((d, -2*d)))
    torch.testing.assert_close(batch_var, torch.stack((variance, 4*variance)))
    torch.testing.assert_close(batch_s, torch.stack((s, 4*s)))


def test_rome_regularized_factor_is_not_inverse_or_unregularized(tmp_path):
    c = torch.tensor([[2., .4, .2], [.4, 1., -.1], [.2, -.1, 3.]])
    ridge = .01
    chol, _ = covariance._factor(c.clone(), ridge)
    path = tmp_path / "layer_0.pt"
    torch.save(chol, path)
    cached = rv._load_proxy_factor(path, torch.device("cpu"), path.stat().st_mtime_ns)
    torch.testing.assert_close(cached @ cached.T, c + ridge * torch.eye(3))
    ds = torch.tensor([[1., 2., -1.], [2., 0., .2], [0., 0., 0.]])
    actual = rv.sigma_bg(cached, ds, ridge)
    expected = (ds.double() @ c.double() @ ds.double().T).diag().sqrt()
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-8)
    assert rv.sigma_bg(cached, ds[0], ridge) == pytest.approx(expected[0].item(), rel=1e-6)
    assert not torch.allclose(actual, (ds @ cached).norm(dim=-1).double())
    for tag in rv.PHASE7_MODELS:
        hp = rv.data.load_hparams(tag, "rome")
        meta = json.loads((Path(hp.proxy_mom2_cache) / "metadata.json").read_text())
        assert rv.fingerprint(meta) == rv.data.identity(tag, "rome")["cov_sha256"]
        assert meta["ridge"] == hp.mom2_ridge == .01


def test_random_negatives_are_relation_free_and_well_spread(monkeypatch):
    before = rv.random_negatives(rv.DEV100[0], 0)
    monkeypatch.setattr(rv, "FACTS", {})
    monkeypatch.setattr(rv.probes_v11, "FACTS", {})
    assert rv.random_negatives(rv.DEV100[0], 0) == before
    counts = Counter()
    for i in rv.DEV100:
        for seed in range(5):
            pair = rv.random_negatives(i, seed)
            assert pair == rv.random_negatives(i, seed)
            assert len(set(pair)) == len(pair) == 2
            assert set(pair) <= set(rv.CAL_20_IDS)
            counts.update(pair)
    assert set(counts) == set(rv.CAL_20_IDS)
    assert max(counts.values()) < 85 and min(counts.values()) > 20


def test_signed_radius_and_unit():
    p = [1., .8, .9]
    assert rv.radius(p, .2, .1) == pytest.approx(1.75)
    assert rv.radius(p, .2) == pytest.approx(4)
    assert rv.radius(p, .2, .4, unit=True) == pytest.approx(.5)
    assert rv.radius(p, .2, unit=True) == pytest.approx(1.5)
    assert rv.radius(p, .2, .7, unit=True) == pytest.approx(-1.)
    assert rv.radius([1., .4], .2, .1, unit=True) == pytest.approx(-.5)
    assert rv.radius([1., .5], .2, unit=True) == 0
    assert rv.radius(p, 0., .1, unit=True) is None
    assert rv.radius(p, float("inf")) is None
    assert rv.radius([-1., -.8], .2) is None
    assert rv.orient([-1., -.8, .2]) == [1., .8, -.2]
    assert rv.best([2, 0, 1], {0: -.2, 1: -.2, 2: None}) == 0
    assert rv.best([2, 0], {0: None, 2: None}) == 2


def test_projection_and_shuffle_orientations():
    rng = torch.Generator().manual_seed(41)
    d = torch.arange(1., 8.)
    cal = torch.randn(20, 4, 7, generator=rng)
    keys = -torch.rand(4, 7, generator=rng)
    factors = {k: rv.Factor.build(cal[:, ix]) for k, ix in rv.CONTEXTS.items()}
    m, e, i, l = "llama3.1", "rome", rv.DEV100[0], 2
    ds = rv.shuffled_duals(d, m, e, i, l)
    assert torch.equal(ds, rv.shuffled_duals(d, m, e, i, l))
    assert len(ds.unique(dim=0)) == 5
    donors = [7, 11]
    row = rv.layer_record(keys, cal[:, 0], d, factors, donors, 3., ds)
    assert row["neg_all20_abs"] == pytest.approx((cal[:, 0] @ d).abs().tolist())
    expected, diag = rv.scores.ros(keys[[0, 1, 3]], cal[donors, 0], d,
                                   rv.scores.covariance_factor(cal[:, [0, 1, 3]]))
    assert rv.original(row["pos"]) == pytest.approx(diag["positive"])
    assert rv.radius(rv.original(row["pos"]), row["sigma_ctx"], row["neg_orig2_max"]) == pytest.approx(
        expected["ROS"], rel=1e-5)
    for seed, control in enumerate(row["shuffled"]):
        digest = sha256(f"{m}|{e}|{i}|{l}|shuffle|{seed}".encode()).digest()
        gen = torch.Generator().manual_seed(int.from_bytes(digest[:8], "big"))
        shuffled = d[torch.randperm(len(d), generator=gen)]
        assert torch.equal(ds[seed], shuffled)
        assert control["pos_shuf"] == pytest.approx((keys @ shuffled).tolist())
        assert control["physical"] == dict(ros_ctx=None, ros_gen3_noneg=None)
        assert control["abs"]["ros_gen3_noneg"] > 0
        assert control["abs"]["ros_ctx"] is not None


def test_capture_only_last_subject_key_no_grad(monkeypatch):
    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity(), torch.nn.Identity()])
            self.calls = 0

        def forward(self, input_ids, use_cache):
            self.calls += 1
            assert not torch.is_grad_enabled() and not use_cache
            x = torch.arange(12.).reshape(1, 4, 3)
            for layer in self.layers:
                x = layer(x) + 10
            return SimpleNamespace(logits=torch.tensor([[[0., 2., 1.]] * 4]))

    model = Stub()
    monkeypatch.setattr(rv, "get_num_layers", lambda m: len(m.layers))
    monkeypatch.setattr(rv.tr, "down", lambda m, l: m.layers[l])
    monkeypatch.setattr(rv.tr, "clock", lambda m: 0)
    monkeypatch.setattr(rv, "subject_tokens", lambda *args: (0, 1))
    monkeypatch.setattr(rv, "encode_completion", lambda *args: (torch.ones(1, 5, dtype=torch.long), 3))
    keys, times, margin = rv.capture(model, None, rv.CAL_20_IDS[0])
    assert model.calls == 4 and margin == 1
    assert list(keys) == list(times) == ["bare", "gp1", "gp2", "para"]
    for k in keys.values():
        torch.testing.assert_close(k, torch.tensor([[3., 4., 5.], [13., 14., 15.]]))
    assert not any(m._forward_pre_hooks for m in model.layers)
    assert rv.capture(model, None, rv.DEV100[0])[2] is None


def test_seed_endpoints_averaged_before_inference():
    truth = {("a", l): dict.fromkeys(rv.METRICS.values(), float(l**2)) for l in range(3)}
    assert np.allclose(rv.endpoint(truth, "a", (0, 0, 2, 2, 1)), 9 / 5)


def test_synthetic_collect_and_analyze_cli(tmp_path, monkeypatch):
    """Real I/O, six cells and all 120 authorized IDs. Stub the model, duals and outcomes."""
    depth = 9
    registry = {m: SimpleNamespace(depth=depth) for m in rv.PHASE7_MODELS}
    monkeypatch.setattr(rv, "OUT", tmp_path)
    monkeypatch.setattr(rv, "PHASE7_MODELS", registry)
    monkeypatch.setattr(rv.tr, "clock", lambda m: 0.)
    rank = list(range(depth))
    monkeypatch.setattr(rv.data, "calibration", lambda *args: (rank, []))
    metadata = dict(checkpoint_identity="stub", dtype="bfloat16", attn_implementation="stub")
    monkeypatch.setattr(rv.data, "identity", lambda *args: dict(model=metadata))
    loads, preloads = [], []

    def load(tag, device_map):
        assert not torch.is_grad_enabled() and device_map[""].type == "cpu"
        loads.append(tag)
        return tag, None, metadata

    def capture(tag, tok, i):
        assert not torch.is_grad_enabled()
        rng = torch.Generator().manual_seed(int(i))
        keys = torch.rand(4, depth, 4, generator=rng) + .1
        if tag == "gpt-j-6b":
            keys[:, 0] = 1.
        return dict(zip(rv.contexts(rv.FACTS[i]), keys)), dict.fromkeys(("bare", "gp1", "gp2", "para"), .1), 1.

    def preload(model, tok, tag, e, ids):
        preloads.append((tag, e))
        d = torch.tensor([1., 0., 0., 0.] if e == "rome" else [0., -1., 0., 0.])
        return {i: dict.fromkeys(rank, d) for i in ids}, None

    monkeypatch.setattr(rv, "load_model_bf16", load)
    monkeypatch.setattr(rv.observables_v11, "preload", preload)
    monkeypatch.setattr(rv, "capture", capture)
    monkeypatch.setattr(rv, "background", lambda tag, duals, n: (
        {i: dict.fromkeys(rank, .2) for i in duals}, .01))
    for tag in registry:
        rv.main(["--mode", "collect", "--model", tag, "--device", "cpu"])
    assert loads == list(registry) and preloads == list(rv.data.CELLS)
    records, meta, ranks = rv.load_records()
    assert all(len(v) == 100 for v in records.values())
    cell, i = ("gpt-j-6b", "rome"), rv.DEV100[0]
    layers = records[cell][i]["layers"]
    ae = records["gpt-j-6b", "alphaedit"][i]["layers"]
    assert layers["0"]["sigma_ctx"] == 0
    assert layers["1"]["swapped"]["pos"] == ae["1"]["pos"]
    assert ae["1"]["sigma_bg"] is None
    assert "cal_loo_ctx_s" not in layers["8"] and len(layers["7"]["cal_loo_gen3_s"]) == 20
    assert np.shape(meta[cell[0]]["trace_mean_ctx_per_cal"]) == (depth, 20)
    baseline = {j: {"Dev-Modal Static": 1, "OpRank-AllL": 2, "OpRank-Top2": 0} for j in rv.DEV100}
    monkeypatch.setattr(rv.data, "load_baselines", lambda *args: baseline)
    frozen = {c: {j: row["timings"]["ROS"]["pick"] for j, row in rows.items()}
              for c, rows in records.items()}
    monkeypatch.setattr(rv, "round1_picks", lambda ranks: frozen)
    scans = {(*c, j, l): dict.fromkeys(rv.METRICS.values(), ((int(j) + l) % 10) / 10)
             for c in records for j in rv.DEV100 for l in rank}
    monkeypatch.setattr(rv.data, "load_scans", lambda *args: scans)
    analyze = rv.analyze
    monkeypatch.setattr(rv, "analyze", lambda: analyze(draws=25, cal_draws=1000))
    rv.main(["--mode", "analyze"])
    report = json.loads((tmp_path / "report_ros_verify.json").read_text())
    md = (tmp_path / "report_ros_verify.md").read_text()
    assert "480/480" in md and "600/600" in md and "llama3.1/alphaedit" in md
    assert report["reproduction"]["dev100"] == 600
    assert set(report["panels"]) == set(rv.PANELS)
    for panel, part in report["panels"].items():
        n = 4 if panel == "non_gptj_dev80" else 6
        assert len(part["tables"]) == n + 1
        assert set(part["hypotheses"]) == {f"H{x}" for x in range(1, 7)}
        assert set(part["swaps"]) == {"global_swap", "within_relation"}
        assert part["tables"]["macro"][rv.BG]["n_cells"] == n // 2
        assert part["timing_seconds"]["macro"][rv.GEN]["total"] == pytest.approx(.3)
    dev = report["panels"]["dev80"]
    table = dev["tables"]["gpt-j-6b/rome"]
    assert table[rv.SF]["layers"] == {"0": 80} and table[rv.FINITE]["layers"] == {"1": 80}
    for name in (*rv.COV_CONTROLS, "ROS", *rv.UNIT, "ROS-Shuffled-5-physical", "ROS-Shuffled-5-abs"):
        assert "0" not in table[name]["layers"]
    for name in rv.UNIT:
        assert 0 <= table[name]["infeasible"] <= 1
    assert sum(table["ROS-Shuffled-5-physical"]["layers"].values()) == 400
    assert dev["hypotheses"]["H4"][rv.GEN + " vs ROS"]["noninferiority"]["threshold"] == -.005
    for row in report["cal_dev80"].values():
        assert row["bootstrap"]["draws"] == 1000
        assert set(row["jackknife"]["folds"]) == set(rv.CAL_20_IDS)
        assert 0 <= row["bootstrap"]["unchanged_pct"]["mean"] <= 100
    frozen[cell][i] = -1
    with pytest.raises(AssertionError, match="Round 1 mismatch"):
        rv.freeze(records, ranks, dict.fromkeys(records, baseline), frozen)
    with rv.cell_path(*cell).open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError, match="damaged"):
        rv.load_records()


def test_frozen_inputs_round1_score_compatibility():
    """Check the authorized pre-edit records without looking up any Dev endpoints."""
    ranks = {c: rv.data.calibration(*c)[0] for c in rv.data.CELLS}
    frozen = rv.round1_picks(ranks)
    assert sum(map(len, frozen.values())) == 600
    for c, rank in ranks.items():
        for panel in ("fresh20", "rep60", "pilot20"):
            for row in rv.data.jsonl([rv.run_v11.cell_path(panel, *c)]):
                assert all(v > 0 for v in row["cal_margins"].values())
                values = {}
                for l in rank[:4]:
                    diag = row["layers"][str(l)]["ros"]
                    values[l] = rv.radius(diag["positive"], diag["sigma"], max(diag["negative_abs"]))
                assert rv.best(rank[:4], values) == frozen[c][row["case_id"]]


def test_portable_scores_ignore_paraphrase_and_no_neg_ignores_bank():
    shuf = {key: dict(ros_ctx=None, ros_gen3_noneg=None) for key in ("physical", "abs")}
    row = dict(pos=[1., .8, .6, .2], neg_orig2_max=.1, neg_all20_abs=[.1] * 20,
               sigma_ctx=.2, sigma_gen3=.4, sigma_gen2=.5, sigma_iso_ctx=.3,
               sigma_diag_ctx=.25, dual_norm=.5, sigma_bg=.6, shuffled=[shuf] * 5)
    row["swapped"] = row.copy()
    pairs = [[s, s + 1] for s in rv.SEEDS]
    base = rv.layer_scores(row, pairs, True)
    assert base["ROS"] == pytest.approx(.25)
    assert base["ROS-GenericCov"] == pytest.approx(.125)
    assert base[rv.GEN] == pytest.approx(1.5)
    assert base["ROS-Gen2-NoNeg"] == pytest.approx(1.6)
    assert base["ROS-Gen3-RandomNeg"] == pytest.approx([1.25] * 5)
    row.update(pos=[1., .8, .6, -5.], neg_orig2_max=.9)
    changed = rv.layer_scores(row, pairs, True)
    assert changed["ROS"] < 0
    assert changed["ROS-Gen3-RandomNeg"] == base["ROS-Gen3-RandomNeg"]
    row["neg_all20_abs"] = [10.] * 20
    changed = rv.layer_scores(row, pairs, True)
    assert max(changed["ROS-Gen3-RandomNeg"]) < 0
    for name in (rv.GEN, "ROS-Gen2-NoNeg", "ROS-Unit-Gen3-NoNeg"):
        assert changed[name] == base[name]
