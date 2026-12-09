"""CPU regressions for the two Phase 5 drivers, including journal replay."""
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_phase5_p51_fidal as p51
import run_phase5_p52_adjusted_scans as p52
from phase15_cpu_audit import multi_permutation_delta_swap
from locweak.locators import FiDALLocator
from locweak.types import EditRequest
from test_tiny_e2e import small_tokenizer


@pytest.mark.parametrize("lr", [1e-4, .1])
@pytest.mark.parametrize("arch", ["llama", "gpt2"])
def test_trajectory_matches_independent_sgd_and_cost(arch, lr):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    tok = small_tokenizer()
    if arch == "llama":
        model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=24,
                                             num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2))
    else:
        model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_layer=2, n_head=2, n_embd=16, n_positions=32))
    model.eval()
    req = EditRequest("x", "factual", "The capital of Spain is", "London red", "Madrid", "Spain")
    original = {k: v.detach().clone() for k, v in model.named_parameters()}
    trajectory = FiDALLocator().locate_trajectory(model, tok, req, checkpoints=(10, 5, 5), lr=lr)
    assert list(trajectory) == [5, 10]
    assert trajectory[5]["time_s"] <= trajectory[10]["time_s"]
    for t, row in trajectory.items():
        standalone = FiDALLocator(steps=t, lr=lr, formula="eq4").locate(model, tok, req)
        p51.check_parity(row, standalone.metadata)
        assert row["finite"] and row["backward_passes"] == row["forward_passes"] == t+1
        assert row["peak_vram_bytes"] == 0
        for key, s in row["module_stats"].items():
            layer, name = key.split(".", 1)
            mlp = model.model.layers[int(layer)].mlp if arch == "llama" else model.transformer.h[int(layer)].mlp
            weight = mlp.get_submodule(name).weight
            assert (s["M"], s["N"]) == tuple(weight.shape if arch == "llama" else weight.T.shape)
            assert s["eq4_score"] == pytest.approx(s["A"] + s["M"]/s["N"]*s["B"])
            assert s["legacy_score"] == pytest.approx((s["A"]+s["B"])/s["N"], rel=1e-6)
        for name in ("all@1", "down@1"):
            l = row["eq4_picks"][name]
            m = row["selected_modules"][name]
            assert row["module_stats"][f"{l}.{m}"]["eq4_score"] == row["eq4_layer_scores"][name][l]
        assert row["selected_modules"]["layer-sum"] == "mlp"
    for k, v in model.named_parameters():
        assert v.requires_grad and v.grad is None and torch.equal(original[k], v)


def test_derangements_match_archive_and_valid_donor_inference():
    ids = list(range(20))
    picks = {i: i if i != 17 else None for i in ids}
    # Only the first 16 recipients have W0-correct locality. An abstaining
    # donor carries its zero/no-edit outcome on a valid recipient.
    h = {i: {l: float(i == l) if i < 16 else None for l in [*ids, None]} for i in ids}
    d = p52.matching_matrix(ids, picks, h)
    actual = p52.matching(d)
    expected = multi_permutation_delta_swap(ids, picks, h)
    assert actual["coverage"] == expected["coverage"] == .8
    assert actual["mean_delta_swap"] == expected["mean_delta_swap"] == 1.
    assert actual["permutation_range95"] == [expected["ci_low"], expected["ci_high"]]
    valid = p52.matching(d[:16, :16])
    assert valid["analytic"] == 1. and valid["n"] == 16
    assert valid["p"] == .0001 and valid["null_draws_including_identity"] == 10000
    assert 0 < valid["ci95"][0] < 1 and not valid["equivalent"]
    fixed = p52.matching(p52.matching_matrix(ids, dict.fromkeys(ids, 0), h))
    assert fixed["mean_delta_swap"] == fixed["analytic"] == 0
    assert fixed["ci95"] == fixed["ci90"] == [0, 0] and fixed["p"] == 1 and fixed["equivalent"]
    # Nonconstant gains also check the exact shuffle stream and order statistics.
    rng = np.random.default_rng(9)
    h = {i: {l: float(rng.random()) if i < 16 else None for l in [*ids, None]} for i in ids}
    d = p52.matching_matrix(ids, picks, h)
    assert np.isclose(d[0, 17], h[0][0] - h[0][None])
    actual = p52.matching(d)
    ref = multi_permutation_delta_swap(ids, picks, h)
    assert actual["mean_delta_swap"] == pytest.approx(ref["mean_delta_swap"])
    assert actual["permutation_range95"] == pytest.approx([ref["ci_low"], ref["ci_high"]])
    analytic = sum(h[i][picks[i]] - h[i][picks[j]] for i in ids[:16] for j in ids[:16] if i != j)/(16*15)
    assert p52.matching(d[:16, :16])["analytic"] == pytest.approx(analytic)
    paired = p52.paired_editor(d, d)
    assert paired["delta_swap"] == 0 and paired["ci95"] == [0, 0]


def test_bootstrap_recomputes_recipient_and_donor_multiplicity():
    d = np.array([[0., 1., .2], [.4, 0., .8], [.6, .3, 0.]])
    samples = np.random.default_rng(42).integers(3, size=(10000, 3))
    exact = [sum(d[row[i], row[j]] for i in range(3) for j in range(3) if i != j)/6 for row in samples]
    np.testing.assert_allclose(p52.boot_donors(d), exact, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("filename", ["endpoints.jsonl", "layer_profiles.jsonl"])
def test_journal_exact_key_restore_and_torn_write(tmp_path, filename):
    file = tmp_path / filename
    def journal(rev="m", mode="adjusted", mask=True, limit=160, request="p"):
        return p51.EndpointJournal(file, rev, {"solver": mode},
                                   {"i": {"mask": [mask], "limit": limit, "request": request}})
    value = dict(metrics={p51.H: .8}, weight_restored=True)
    journal().get("i", 3, lambda: value)
    with file.open("ab") as f:
        f.write(b'{"partial":')
    replay = journal()
    assert replay.get("i", 3, lambda: pytest.fail("Duplicate full edit")) == value
    assert file.read_bytes().endswith(b"\n")
    for stale in (journal(rev="other"), journal(mode="plain"), journal(mask=False),
                  journal(limit=600), journal(request="q")):
        with pytest.raises(ValueError, match="Missing endpoint"):
            stale.get("i", 3)
    with pytest.raises(ValueError, match="restoration"):
        replay.get("i", 4, lambda: dict(value, weight_restored=False))
    assert len(file.read_text().splitlines()) == 1
    assert journal().get("i", 4, lambda: value) == value


def test_interrupted_all_layer_scan_only_fills_missing(tmp_path, monkeypatch):
    req = EditRequest("i", "factual", "The capital of Spain is", "London", "Madrid", "Spain")
    c = SimpleNamespace(depth=4, requests={"i": req})
    cache = lambda: p51.EndpointJournal(tmp_path / "layer_profiles.jsonl", "model", {}, {"i": {}})
    layers, snapshots = [], []
    def snapshot(net, tok, r, missing):
        snapshots.append(missing)
        return {}
    runner = SimpleNamespace(editor=SimpleNamespace(w0_cache=snapshot), model=None, tokenizer=None)
    def edit(runner, req, layer):
        if len(layers) == 2:
            layers.append("interrupt")
            raise RuntimeError("interrupted")
        layers.append(layer)
        return dict(metrics={p51.H: layer/4}, weight_restored=True)
    monkeypatch.setattr(p51, "adjusted_endpoint", edit)
    with pytest.raises(RuntimeError, match="interrupted"):
        p52.scan(c, runner, ["i"], cache())
    p52.scan(c, runner, ["i"], cache())
    p52.scan(c, runner, ["i"], cache())
    assert layers == [0, 1, "interrupt", 2, 3]
    assert snapshots == [[0, 1, 2, 3], [2, 3]]


def test_question_sign_flip_and_holm():
    tests = [p51.contrast(x, "safety") for x in ([1]*5, [0]*5, [-1]*5)]
    assert [t["p"] for t in tests] == [.0625, 1., .0625]
    p51.holm(tests)
    assert [t["p_holm"] for t in tests] == [.1875, 1., .1875]


def test_probe_eval_analyze_replay_uses_distinct_endpoints(tmp_path, monkeypatch):
    """Exercise all six cells, archived parity, publication and a full resume."""
    from dataclasses import asdict
    tok = small_tokenizer()
    torch.set_num_threads(1)
    torch.manual_seed(71)
    net = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=24,
                                       num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2)).eval()
    tag = p51.TAGS[1]
    ids = ["first", "second"]
    reqs = {i: EditRequest(i, "factual", f"The capital of {s} is", "Madrid red", "London", s)
            for i, s in zip(ids, ("Spain", "London"))}
    opts = p51.StudyOptions("controlled", "factual", tag, 2)
    base = dict(settings=asdict(opts), requests={i: asdict(r) for i, r in reqs.items()}, cases=dict.fromkeys(ids, {}),
                knowledge=[dict(id="k", correct=True)], general_code=[dict(id="c", correct=True)])
    c = p51.Cohort(tmp_path, tag, "dev_factual", base, ids, reqs)
    monkeypatch.setitem(p51.DEPTH, tag, 2)
    monkeypatch.setitem(p51.P3_FIXED, c.group, 1)
    monkeypatch.setattr(p51, "cohort", lambda *args: c)
    monkeypatch.setattr(p51, "use_archive", lambda path: path)
    old = {i: FiDALLocator(formula="eq4").locate(net, tok, r).metadata for i, r in reqs.items()}
    monkeypatch.setattr(p51, "prior_fidal", lambda c: old)
    monkeypatch.setattr(p51, "load_net", lambda *args: (net, tok))
    calls = []
    def endpoint(l):
        return dict(metrics=dict.fromkeys(p51.METRICS, float(l)), weight_restored=True)
    def edit(req, l):
        assert (req.id, l) not in calls
        calls.append((req.id, l))
        return endpoint(l)
    monkeypatch.setattr(p51, "make_runner", lambda *args: SimpleNamespace(_layer_edit=edit))
    monkeypatch.setattr(p51, "archived_endpoints", lambda c, log: {log.key("first", 1): endpoint(1)})
    monkeypatch.setattr(sys, "argv", ["p51", "--model", tag, "--cohorts", c.name, "--output-dir", str(tmp_path)])
    p51.main()
    report = p51.assets.read_json(tmp_path / "summary.json")["reports"][f"{c.name}/{tag}"]
    assert len(report["cells"]) == 18
    assert report["cells"]["5/0.1/down@1"]["agreement"] == 1
    assert report["cells"]["60/0.0001/down@1"]["vs_fixed"]["p_holm"] is not None
    assert calls and ("first", 1) not in calls
    folder = tmp_path / c.name / tag
    assert len(list(p51.read_rows(folder.parent / "endpoints.jsonl"))) == len(calls) + 1
    assert len(list(p51.read_rows(folder / "trajectories.jsonl"))) == 4
    monkeypatch.setattr(p51, "load_net", lambda *args: pytest.fail("GPU loaded on complete resume"))
    p51.main()
    assert "Published-budget FiDAL" in (tmp_path / "summary.md").read_text()


def test_adjusted_analysis_complete_cohort_and_sensitivity_rows(tmp_path):
    ids = [f"s{i}" for i in range(20)]
    tag = p51.TAGS[1]
    base = {"cases": {i: {"locality": [{"correct": j < 16}]} for j, i in enumerate(ids)}}
    c = SimpleNamespace(tag=tag, ids=ids, depth=36, base=base)
    journal = p51.EndpointJournal(tmp_path / "layer_profiles.jsonl", "model", {}, dict.fromkeys(ids, {}))
    choices = p51.Journal(tmp_path / "selectors.jsonl", "case_id", "solver")
    wlog = p51.Journal(tmp_path / "wilke_adjusted.jsonl", "case_id")
    for j, i in enumerate(ids):
        picks = dict.fromkeys((*p52.PRIMARY, "FiDAL (60, 1e-4) all@1", "FiDAL (60, 1e-4) layer-sum"), j)
        picks.update(Fixed=5)
        if j == 0:
            picks[p52.WITNESS] = None
        choices.put(dict(case_id=i, solver="adjusted", picks=picks))
        align = {str(l): (0.01 if l == j else 0.1 + 0.001 * l) for l in range(36)}
        wlog.put(dict(case_id=i, wilke=j, wilke_half=min(range(18), key=lambda l: (align[str(l)], l)),
                      per_layer_alignment=align,
                      trial_rome_config=dict(mom2_adjustment=True, mom2_ridge=0.01, v_num_grad_steps=5),
                      trial_weights_restored=True))
        for l in range(36):
            metrics = dict.fromkeys(p51.METRICS, float(j == l))
            if j >= 16:
                metrics.update({p51.H: None, "Loc-Reg": None})
            journal.get(i, l, lambda: dict(weight_restored=True, metrics=metrics))
    report = p52.analyze(c, ids, journal, tmp_path)
    primary = report["selectors"][p52.SMOOTH]
    assert primary["complete"]["p_holm"] < .05
    assert primary["complete"]["donor_mean_H"] == dict(n=16, mean=0.)
    assert primary["historical"]["coverage"] == .8 and primary["outcomes"][p51.H]["n"] == 16
    assert report["selectors"]["Fixed"]["historical"]["mean_delta_swap"] == 0
    assert "p_holm" not in report["selectors"]["Oracle"]["complete"]
    assert report["selectors"][p52.WITNESS]["abstained"] == 1
    p51.publish(tmp_path, tag, report, None, p52.markdown)
    assert "Derangement range" in (tmp_path / "summary.md").read_text()
    # Missing, partial, or invalid adjusted WilKE journals must fail loudly (never fall back silently).
    wpath = tmp_path / "wilke_adjusted.jsonl"
    saved_lines = wpath.read_text().splitlines()
    wpath.write_text("\n".join(saved_lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="Missing adjusted WilKE"):
        p52.analyze(c, ids, journal, tmp_path)
    wpath.unlink()
    with pytest.raises(ValueError, match="Missing required solver-matched adjusted WilKE"):
        p52.analyze(c, ids, journal, tmp_path)
    import json as _json
    bad = [_json.loads(line) for line in saved_lines]
    bad[0]["trial_rome_config"]["mom2_adjustment"] = False
    wpath.write_text("\n".join(_json.dumps(r) for r in bad) + "\n")
    with pytest.raises(ValueError, match="solver config mismatch"):
        p52.analyze(c, ids, journal, tmp_path)
    bad[0]["trial_rome_config"]["mom2_adjustment"] = True
    bad[0]["trial_rome_config"]["v_num_grad_steps"] = 25
    wpath.write_text("\n".join(_json.dumps(r) for r in bad) + "\n")
    with pytest.raises(ValueError, match="solver config mismatch"):
        p52.analyze(c, ids, journal, tmp_path)
    bad[0]["trial_rome_config"]["v_num_grad_steps"] = 5
    bad[0]["trial_weights_restored"] = "false"
    wpath.write_text("\n".join(_json.dumps(r) for r in bad) + "\n")
    with pytest.raises(ValueError, match="did not restore weights"):
        p52.analyze(c, ids, journal, tmp_path)
    bad[0]["trial_weights_restored"] = True
    bad[0]["wilke"] = float(bad[0]["wilke"]) + 0.5
    wpath.write_text("\n".join(_json.dumps(r) for r in bad) + "\n")
    with pytest.raises(ValueError, match="disagrees with alignment profile"):
        p52.analyze(c, ids, journal, tmp_path)


def test_shared_cohort_journal_survives_other_model_interruption(tmp_path):
    path = tmp_path / "endpoints.jsonl"
    panels = {"c": {"correct": [True]}}
    workers = [p51.EndpointJournal(path, tag, {}, panels) for tag in p51.TAGS]
    value = dict(weight_restored=True, metrics={p51.H: 0.})
    workers[0].get("c", 1, lambda: value)
    with path.open("ab") as f:
        f.write(b'{"model_revision":')
    # Worker 2 has already loaded its index when worker 1 dies mid-write.
    workers[1].get("c", 1, lambda: value)
    rows = list(p51.read_rows(path))
    assert [r["key"][0] for r in rows] == list(p51.TAGS)
    for tag in p51.TAGS:
        assert p51.EndpointJournal(path, tag, {}, panels).get("c", 1) == value
