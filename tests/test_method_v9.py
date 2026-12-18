"""CPU-only pilot tests. All models are randomly initialized in memory."""
import inspect
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import pytest
import torch
from transformers import (GPT2Config, GPT2LMHeadModel, GPTJConfig, GPTJForCausalLM,
                          LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM)
from test_tiny_e2e import small_tokenizer

from locweak.editors.rome_editor import ROMEConfig, ROMEEditor, rewrite_key
from locweak.empirical.alphaedit_editor import AlphaEditConfig, SingleLayerAlphaEditEditor
from locweak.method_v9 import data, probes, replay, selectors, trajectory as tr, pilot_runner as runner
from locweak.model_utils import module_hook
from locweak.types import CostRecord

PAIRS = [("The capital of Spain is", "Madrid red"), ("Spain is", "London")]


@pytest.fixture
def tiny():
    torch.set_num_threads(1)
    torch.manual_seed(17)
    tok = small_tokenizer()

    def make(name="llama"):
        shared = dict(vocab_size=len(tok), hidden_size=16, intermediate_size=24,
                      num_attention_heads=2, num_key_value_heads=2, num_hidden_layers=2)
        if name == "conv":
            model = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_embd=16, n_layer=2, n_head=2))
        elif name == "gptj":
            model = GPTJForCausalLM(GPTJConfig(vocab_size=len(tok), n_layer=2, n_embd=16,
                                               n_head=2, rotary_dim=8, n_positions=64))
        elif name == "qwen":
            model = Qwen3ForCausalLM(Qwen3Config(**shared, head_dim=8))
        else:
            model = LlamaForCausalLM(LlamaConfig(**shared))
        return model.eval(), tok, SimpleNamespace(id="mock", prompt=PAIRS[0][0], subject="Spain",
                                                  target="London", metadata={})
    return make


def test_manifest_boundary(monkeypatch):
    opened = []
    original = Path.open

    def check(path, *a, **kw):
        opened.append(path)
        assert path == data.SPLITS
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, "open", check)
    panels = data.load_splits()
    ids = "677 13923 20805 14055 7005 15960 3052 10743 10832 21835 5098 6353 14877 15684 19026 11046 7275 13416 13488 21351".split()
    assert data.PILOT_20_IDS == list(data.pilot()) == ids
    assert not set(ids).intersection(r["id"] for r in panels["calibration"])
    assert panels["dev100"] == panels["empirical"] + panels["historical_holdout"]
    assert set(opened) == {data.SPLITS}


def test_frozen_scans_baselines_and_config():
    scans = data.load_scans()
    assert len(scans) == 23040
    scores = []
    for m, e in data.CELLS:
        hp = data.load_hparams(m, e)
        if m == "gpt-j-6b":
            assert hp.v_lr == hp.v_weight_decay == 0.5
        rank, stride = data.calibration(m, e, scans)
        assert stride == list(range(0, len(rank), 4))
        picks = data.load_baselines(m, e, rank)
        for i in data.PILOT_20_IDS:
            assert len(picks[i]) == 8
            scores.append({k: scans[m, e, i, l]["h_score"] for k, l in picks[i].items()})
    for k, value in {"Strong-Fixed": .6796, "OpRank-Top2": .6905, "Dev-Modal Static": .7041}.items():
        assert round(mean(row[k] for row in scores), 4) == value


@pytest.mark.parametrize("name", ["llama", "conv", "gptj", "qwen"])
def test_replay_and_derivatives(tiny, name):
    m, tok, r = tiny(name)
    base = replay.score_probes(m, tok, PAIRS)
    batch = replay.ProbeBatch(m, tok, PAIRS)
    with torch.no_grad():
        logits = m(**batch.inputs).logits
        for i, (ids, _) in enumerate(batch.encoded):
            single = m(ids, use_cache=False).logits
            torch.testing.assert_close(logits[i, :ids.size(1)], single[0], atol=1e-6, rtol=0)
    for pair, row in zip(PAIRS, base):
        single = replay.score_probes(m, tok, [pair])[0]
        assert row["token_margins"] == pytest.approx(single["token_margins"], abs=1e-6)
        assert row["mean_logp"] == pytest.approx(single["mean_logp"], abs=1e-6)
        assert row["exact_tf_match"] == (min(row["token_margins"]) > 0)
    duals, ds = {}, {}
    for l in (0, 1):
        w = tr.down(m, l).weight
        duals[l] = torch.randn(max(w.shape)) * .25
        ds[l] = torch.randn(16) * .025
        before = w.clone()
        err = replay.verify_replay_matches_weight_edit(m, tok, l, duals[l], ds[l], PAIRS)
        assert err < 1e-5 and torch.equal(before, w)
        with pytest.raises(AssertionError):
            replay.verify_replay_matches_weight_edit(m, tok, l, duals[l], ds[l], PAIRS, tolerance=0)
        assert torch.equal(before, w)
    calls = []
    with module_hook(m, lambda *_: calls.append(1)):
        pred = replay.eval_first_order_linear(m, tok, PAIRS, duals, ds, base=base)
    assert len(calls) == len(PAIRS)
    eps = .001
    for l in duals:
        small = replay.eval_nonlinear_replay(m, tok, l, duals[l], eps * ds[l], PAIRS)
        for i in range(2):
            for key in ("min_margin", "first_margin"):
                approx = (small[i][key] - base[i][key]) / eps
                assert pred[l][i][key] - base[i][key] == pytest.approx(approx, abs=1e-3)
    ablate = replay.eval_causal_decomposition
    sites = ablate(m, tok, 0, duals[0], eps * ds[0], PAIRS, r.subject, 0.1)
    twice = ablate(m, tok, 0, duals[0], eps * ds[0], PAIRS, r.subject, 0.2)
    for i in range(2):
        def diff(d, site):
            return (d[site][i]["min_margin"] - base[i]["min_margin"]) / eps
        assert diff(sites, "all_token") == pytest.approx(
            diff(sites, "subject_only") + diff(sites, "non_subject_only"), abs=1e-3)
        assert diff(twice, "bare_key_restored") == pytest.approx(
            2 * diff(sites, "bare_key_restored"), abs=1e-3)


@pytest.mark.parametrize("editor", data.EDITORS)
@pytest.mark.parametrize("stop", [-1, 100])
def test_exact_trajectory(tiny, tmp_path, editor, stop):
    m, tok, r = tiny()
    settings = dict(v_stop_loss=stop, v_num_grad_steps=6, clamp_norm_factor=.5)
    if editor == "rome":
        hp = ROMEConfig(**settings)
        ref = ROMEEditor(hp)
    else:
        hp = AlphaEditConfig(**settings, cov_cache_dir=str(tmp_path))
        ref = SingleLayerAlphaEditEditor(hp)
        for l in range(2):
            torch.save(torch.eye(24), tmp_path / f"null_u_layer_{l}.pt")
    cache = tr.w0_cache(m, tok, r, editor, hp)
    r.metadata[f"_w0_{editor}_cache"] = cache
    calls = []
    with module_hook(m, lambda *_: calls.append(1)):
        joint = tr.extract_all_layer_first_step(m, tok, r, editor, hp, cache)
    assert len(calls) == 1
    for l in (0, 1):
        traj = tr.run_trajectory_checkpoints(m, tok, r, l, editor, hp, cache, run_to_terminal=True)
        for k in ("g0", "delta_1"):
            torch.testing.assert_close(joint[l][k], traj[k], atol=0, rtol=0)
        cost = CostRecord()
        if editor == "rome":
            _, key, value = ref.rank_one(m, tok, r, l, cost)
            _, denom = rewrite_key(torch.stack(cache["keys"][l]), l, hp)
            torch.testing.assert_close(traj["delta_final"] / denom, value, atol=0, rtol=0)
            torch.testing.assert_close(joint[l]["d_l"], key / denom)
        else:
            _, key, value = ref.compute_delta(m, tok, r, l, cost)
            torch.testing.assert_close(traj["delta_final"], value, atol=0, rtol=0)
            torch.testing.assert_close(joint[l]["d_l"], key / (hp.l2 + key.dot(key)))
        assert traj["stopped_step"] == cost.backward_passes == (1 if stop > 0 else 6 - (editor == "alphaedit"))
        if stop > 0:
            assert torch.equal(traj["delta_5"], traj["delta_1"])
            assert traj["diagnostics"]["3"]["stopped_step"] == 1


def test_blind_generator(tiny):
    _, tok, r = tiny()
    prompt, sub = r.prompt, r.subject
    good = "The capital of Spain is called"
    assert probes.validate_matched_prefix(prompt, sub, good)
    for bad in [prompt, "The Capital of Spain is called", "The capital of Spain", good+" London",
                good+" [MASK]", good+"...", good+"\nAnswer is", "The capital of Spainish is"]:
        assert not probes.validate_matched_prefix(prompt, sub, bad)
    def suggest(*args):
        assert args == (prompt, sub)
        return {probes.P1: [good, prompt, good], probes.MOVE: [good, "Spain's capital is"],
                probes.NEG: ["Spain", "Spain Republic", "Italy", "ITALY", "France"]}
    gen = probes.ProbeGenerator(suggest, [tok] * 3)
    assert list(inspect.signature(gen.generate).parameters) == ["prompt", "subject"]
    bank = gen.generate(prompt, sub)
    assert len(bank["positives"]) == 8
    assert [p["subject"] for p in bank["candidates"]] == ["Italy", "France"]
    assert bank["positives"][5]["prompt"] == probes.PREFIXES["c0_enc"] + good


def test_selectors():
    kinds = ["edit", "c0_enc", "s_move", "contrasts"]
    def score(e, g, l):
        rows = [{"min_margin": x} for x in (e, g, g, l)]
        return selectors.summarize(kinds, rows, [{"min_margin": 3}] * 4)
    a, better, harm = score(1, 0, 2), score(1, 1, 3), score(1, 6, -5)
    assert a["U_G"] == pytest.approx(.65)
    picks = selectors.select({1: a, 0: better, 2: harm}, [1, 0, 2])
    assert picks.pop("R3") == 2
    assert set(picks.values()) == {0}
    tied = selectors.select({1: a, 0: a}, [1, 0])
    assert tied == dict(R1=1, R1_hard=1, R2=0, R2b=0, R3=0, R4=1)
    assert selectors.R1_Constrained_UG({1: a, 2: harm}, 1) == 1
    assert selectors.R4_Margin_Drop_Constrained({1: a, 2: score(2, 2, 1)}, 1) == 1


def test_behavioral_contrasts(tiny):
    m, tok, _ = tiny()
    frozen = {"candidates": [dict(kind="contrasts", prompt="Spain is", subject="Spain")]}

    def stub(*, input_ids, use_cache):
        logits = torch.zeros(1, 1, len(tok))
        word = "London" if input_ids.size(1) == 2 else "[EOS]"
        logits[..., tok.convert_tokens_to_ids(word)] = 10
        return SimpleNamespace(logits=logits)

    m.forward = stub
    m.generation_config.eos_token_id = tok.eos_token_id
    result = probes.score_contrasts(m, tok, frozen, "Madrid")
    assert result["kept"][0]["y_base"] == "London"
    assert result["kept"][0]["m_base"] == 10
    assert not probes.score_contrasts(m, tok, frozen, "lonDON")["kept"]
    m.forward = lambda **kw: SimpleNamespace(logits=torch.zeros(1, 1, len(tok)))
    assert not probes.score_contrasts(m, tok, frozen, "Madrid")["kept"]


def test_low_precision_audit_restores_after_threshold_failure(tiny):
    model, tok, _ = tiny()
    model.bfloat16()
    w = tr.down(model, 0).weight
    original = w.detach().clone()
    dual, delta = torch.randn(24), torch.randn(16) * .01
    error = replay.verify_replay_matches_weight_edit(model, tok, 0, dual, delta, PAIRS)
    assert error < .05 and torch.equal(original, w)
    with pytest.raises(AssertionError, match="token margin"):
        replay.verify_replay_matches_weight_edit(model, tok, 0, dual, delta, PAIRS, tolerance=error)
    assert torch.equal(original, w)


@pytest.mark.parametrize("restored", [True, False])
def test_reject_invalid_scan(monkeypatch, restored):
    row = dict(case_id=data.EMP10[0], layer=0, weight_restored=restored)
    monkeypatch.setattr(data, "jsonl", lambda _: [row, row])
    with pytest.raises(ValueError, match="Duplicate, invalid or unrestored"):
        data.load_scans(data.CELLS[:1], ["empirical"])


def test_wait_for_gpu_placeholder(monkeypatch):
    calls = []
    free = iter([20, 40])
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch, "empty", lambda n, device: calls.append((n, device)))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda i: (next(free) * 2**30, 0))
    monkeypatch.setattr(runner, "sleep", lambda _: None)
    assert runner.wait_for_gpu_free() == 40
    assert calls == [(1, "cuda:0")]


def test_association_and_audit():
    from locweak.method_v9.analyze_pilot import association
    from locweak.method_v9.audit import audit_probe_overlap
    stats = association([[1, 2], [2, 1]], [[0, 1], [1, 0]])
    assert stats["rho"] == stats["residual_rho"] == stats["concordance"] == 1
    empty = association([[None, None]], [[1, 0]])
    assert empty["n_pairs"] == 0 and empty["rho"] is None
    r = dict(subject="X", generalization_prompts=["X was born in."], locality=[("Z was born in", "Y")])
    a = audit_probe_overlap([dict(prompt="X was born in", subject="X", kind="test")], r)
    assert a["generalization_prompts"]["exact"] == a["locality"]["subject_masked"] == 1
    assert a["locality"]["substring"] == 0


def test_synthetic_pilot_cli(tiny, tmp_path, monkeypatch):
    from locweak.method_v9 import analyze_pilot as analysis
    m, tok, request = tiny()
    ids = ["a", "b"]
    tag = "mock"
    panel = {i: dict(subject="Spain", metadata=dict(relation_id="R"),
                     generalization_prompts=["Spain's capital is"], locality=[("Italy is", "London")])
             for i in ids}
    bank_part = probes.ProbeGenerator(lambda *_: {
        probes.P1: ["The capital of Spain is called"], probes.MOVE: ["Spain's capital is"],
        probes.NEG: ["Italy"]}, [tok]).generate(request.prompt, request.subject)
    kept = [dict(**bank_part["candidates"][0], y_base="London")]
    bank = dict(identity=dict(version=runner.VERSION, manifest=data.MANIFEST_SHA),
                records={i: bank_part for i in ids}, backbones={tag: {
                    i: dict(kept=kept, diagnostics=[{"p_base": .9}]) for i in ids}})
    bank["freeze_sha"] = runner.digest(bank["records"])
    bank_path = tmp_path / "bank.json"
    runner.atomic(bank_path, json.dumps(bank))
    cells = [(tag, e) for e in data.EDITORS]
    scans = {}
    for l in range(2):
        torch.save(torch.eye(24), tmp_path / f"null_u_layer_{l}.pt")
    for _, editor in cells:
        hp = (ROMEConfig(v_num_grad_steps=6) if editor == "rome" else
              AlphaEditConfig(v_num_grad_steps=6, cov_cache_dir=str(tmp_path)))
        result = runner.run_case(m, tok, request, editor, hp, [0, 1], [0],
                                 bank_part["positives"] + kept, audit=True)
        assert len(result["audits"]) == 2
        file = f"{tag}_{editor}.jsonl"
        rows = []
        for j, i in enumerate(ids):
            rows.append(dict(result, case_id=i, model=tag, editor=editor,
                             version=runner.VERSION, bank_sha=runner.digest(bank)))
            for l in (0, 1):
                scans[tag, editor, i, l] = dict(eff=1, gen=int(l == j), loc=1, kr=1,
                                                 h_score=float(l == j), edit_time_s=1)
        path = tmp_path / "pilot" / file
        runner.atomic(path, "".join(json.dumps(r)+"\n" for r in rows))
        runner.atomic(tmp_path / "efficiency" / file, "")
        with pytest.raises(ValueError):
            runner.load_records(path, tag, editor, "wrong hash")
    for k, v in dict(OUT=tmp_path, P8=tmp_path, BANK=bank_path, CELLS=cells, PILOT_20_IDS=ids,
                     load_scans=lambda: scans, pilot=lambda: panel,
                     calibration=lambda *a: ([0, 1], [0]),
                     load_baselines=lambda *a: {i: {"Strong-Fixed": 0} for i in ids}).items():
        monkeypatch.setattr(data, k, v)
    monkeypatch.setattr(runner, "PHASE7_MODELS", {tag: None})
    analysis.main([])
    report = json.loads((tmp_path / "pilot/pilot_report.json").read_text())
    assert len(report["stage_II"]["macro"]["associations"]) == 4 * 2 * 6 * 4
    assert report["stage_II"]["macro"]["crossed"]
    assert report["stage_II"]["macro"]["causal"]
    macro = report["stage_III"]["macro"]
    assert macro["Strong-Fixed"]["H_emp"] == .5
    assert macro["All-L Oracle"]["H_emp"] == 1
    assert macro["All-L Oracle"]["within_relation"] == 1
    assert report["stage_III"]["matched_editor_swaps"]["macro"]["All-L/m1/Linear/combined/R2"]["n"] == 4
    assert len(macro["CAL-Top2/mfinal/Nonlinear/combined/R1"]["loso"]) == 2
    assert "Stage IV" in (tmp_path / "pilot/pilot_report.md").read_text()
    spec = [dict(name="mock", path=["stage_III", "macro", "Strong-Fixed", "H_emp"],
                 op=">", threshold=.1)]
    assert analysis.evaluate_criteria(report, spec)["decision"] == "GO"
    spec[0]["threshold"] = .6
    assert analysis.evaluate_criteria(report, spec)["decision"] == "KILL"


def test_freeze_before_scoring(monkeypatch, tmp_path):
    ids = ["a", "b"]
    panel = {i: dict(prompt=f"{i} is", subject=i, target="London", original_target="Madrid",
                     generalization_prompts=["private"], metadata={"relation_id": "R"}, locality=[])
             for i in ids}
    bank_path = tmp_path / "pilot20_probes.json"
    monkeypatch.setattr(data, "BANK", bank_path)
    monkeypatch.setattr(data, "PILOT_20_IDS", ids)
    monkeypatch.setattr(data, "pilot", lambda: panel)
    monkeypatch.setattr(runner, "_target", lambda tag: (tag, None))
    monkeypatch.setattr(runner, "checkpoint_identity", lambda path: "frozen")
    calls = []

    def generate(aux, inputs):
        calls.append(inputs)
        assert inputs == [("a is", "a"), ("b is", "b")]
        return [dict(candidates=[], positives=[]) for _ in inputs]

    def score(model, tok, frozen, target):
        saved = json.loads((tmp_path / "pilot20_frozen.json").read_text())
        assert frozen in saved["records"].values() and target == "London"
        assert "London" not in json.dumps(saved)
        return dict(kept=[], diagnostics=[])

    monkeypatch.setattr(runner, "_generate", generate)
    monkeypatch.setattr(probes, "score_contrasts", score)
    runner.build_bank(tmp_path)
    runner.build_bank(tmp_path)
    assert len(calls) == 1
    assert set(runner.load_bank(bank_path)["backbones"]) == set(data.PHASE7_MODELS)
