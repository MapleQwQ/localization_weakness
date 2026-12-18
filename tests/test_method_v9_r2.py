"""CPU-only confirmation tests. No external models, scan caches or evaluator assets."""
import inspect
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from test_tiny_e2e import small_tokenizer
from locweak.editors.rome_editor import ROMEConfig
from locweak.empirical.alphaedit_editor import AlphaEditConfig
from locweak.method_v9 import (analyze_dev100 as analysis, data, dev100_runner as runner,
                               lora_poc as lora, probes, probes_v2 as v2, r2_stats as stats,
                               timing_bench as bench, trajectory as tr)
from locweak.weight_guard import WeightGuard

PROMPT = "The capital of Spain is"
SUBJECT = "Spain"


@pytest.fixture
def tiny():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    tok = small_tokenizer()
    model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=24,
                                        num_hidden_layers=5, num_attention_heads=2, num_key_value_heads=2,
                                        eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)).eval()
    request = SimpleNamespace(id=data.EMP10[0], prompt=PROMPT, subject=SUBJECT, target="London")
    return model, tok, request


def frozen():
    def suggest(prompt, subject):
        assert (prompt, subject) == (PROMPT, SUBJECT)
        return {v2.P1: [], v2.MOVE: [], v2.NEG: ["Italy"],
                "timing": {k: dict(seconds=.12, generated_tokens=3) for k in v2.CALLS.values()}}
    return v2.ProbeGenerator(suggest, []).generate(PROMPT, SUBJECT)


def test_blind_abstention_templates_and_alignment(monkeypatch):
    instructions = v2.instructions(PROMPT, SUBJECT)
    assert "starting EXACTLY with The capital of Spain." in instructions[v2.P1]
    assert "NEVER change the relation" in instructions[v2.P1]
    assert "EXACT SAME fact and answer type" in instructions[v2.MOVE]
    assert "other countries, NOT cities" in instructions[v2.NEG]
    assert "broader peers" in instructions[v2.NEG]
    assert v2.parse_array("<think>bad [1]</think>\n[]") == []
    for bad in ("[null]", "[] extra", "junk []", "{}", "no array"):
        assert v2.parse_array(bad) is None
    assert list(inspect.signature(v2.ProbeGenerator.generate).parameters) == ["self", "prompt", "subject"]
    assert len(frozen()["positives"]) == 4
    monkeypatch.setattr(probes, "subject_tokens", lambda *_: (_ for _ in ()).throw(ValueError()))
    assert not v2._aligned([None], PROMPT, SUBJECT)


@pytest.mark.parametrize("fallback", [True, False])
def test_auxiliary_telemetry(tiny, monkeypatch, fallback):
    model, tok, _ = tiny
    calls = []

    def template(messages, **kw):
        calls.append(kw)
        if fallback and "enable_thinking" in kw:
            raise TypeError()
        return "Spain"

    monkeypatch.setattr(tok, "apply_chat_template", template)
    monkeypatch.setattr(tok, "decode", lambda *a, **kw: "<think>ignore</think>[]")
    monkeypatch.setattr(v2, "generate_tokens", lambda *a, **kw: torch.zeros((1, 7)))
    row = v2.ProbeGenerator(v2.Auxiliary(model, tok), [tok]).generate(PROMPT, SUBJECT)
    assert sum(kw.get("enable_thinking") is False for kw in calls) == 3
    assert len(calls) == 3 + 3 * fallback
    assert set(row["timing"]) == {"p1", "move", "neg"}
    for call in row["timing"].values():
        assert call["seconds"] >= 0 and call["generated_tokens"] == 7
        assert call["valid_json"] and call["abstained"]


def test_validation_boundary(tiny):
    model, tok, _ = tiny

    def predict(input_ids, use_cache):
        logits = torch.zeros((1, 1, len(tok)))
        logits[0, 0, tok.convert_tokens_to_ids("London" if input_ids.size(1) == 5 else ".")] = 12
        return SimpleNamespace(logits=logits)
    model.forward = predict
    row = v2.score_contrasts(model, tok, frozen(), "Madrid")
    assert row["validation_seconds"] >= 0 and row["kept"][0]["y_base"] == "London"
    assert not v2.score_contrasts(model, tok, frozen(), "lONDON")["kept"]


def test_freeze_reuse_and_integrity(monkeypatch, tmp_path):
    monkeypatch.setattr(v2, "OUT", tmp_path)
    monkeypatch.setattr(v2, "checkpoint_identity", lambda _: "abc")
    monkeypatch.setattr(v2, "_target", lambda tag: (tag, None))
    generated, validated = [], []

    def generate(aux, pairs):
        generated.append(len(pairs))
        assert all(len(pair) == 2 for pair in pairs)
        return [frozen() for _ in pairs]

    def score(tag, tok, record, target):
        split = "pilot20" if len(generated) == 1 else "dev100"
        assert v2.bank_path(split).with_suffix(".frozen.json").is_file()
        assert set(record) == set(frozen())
        validated.append(tag)
        return dict(kept=[], validation_seconds=.2)

    monkeypatch.setattr(v2, "_generate", generate)
    monkeypatch.setattr(v2, "score_contrasts", score)
    pilot = v2.build_bank("pilot20", tmp_path)
    dev = v2.build_bank("dev100", tmp_path)
    assert v2.load_bank("dev100") == dev
    assert generated == [20, 80] and len(validated) == 300
    assert all(dev["records"][i] == r for i, r in pilot["records"].items())
    dev["identity"]["version"] = 1
    with pytest.raises(ValueError):
        v2.validate(dev, "dev100")
    dev["identity"]["version"] = 2
    dev["records"].pop(data.EMP10[0])
    dev["freeze_sha"] = v2.digest(dev["records"])
    with pytest.raises(ValueError):
        v2.validate(dev, "dev100")


@pytest.mark.parametrize("a,b,n", [([0, 1, 2, 3], [3, 2, 1, 0], 4),
                                   ([0, 2, 3, 24], [16, 21, 22, 23], 8),
                                   ([4, 5, 6, 8], [5, 6, 7, 12], 6)])
def test_union(a, b, n):
    support = runner.candidate_union(a + [99], b + [99])
    assert len(support) == n and support == sorted(set(a + b))


def test_bf16_selection_signs():
    def batch(x):
        return [dict(min_margin=x, token_margins=[x, 3])] * 2
    result = runner.bf16_audit(["edit", "c0_enc"], batch(0),
                                {0: batch(-.1), 1: batch(.15)}, {0: batch(.2), 1: batch(.15)})
    assert not result["winner_matches_bf16"]
    assert result["sign_flip_count"] == 2
    assert result["max_token_margin_error"] == pytest.approx(.3)


def test_full_dev_and_calibration_free_case(tiny, monkeypatch):
    model, tok, req = tiny
    hp = ROMEConfig(v_num_grad_steps=2)
    bank = frozen()
    before = [p.clone() for p in model.parameters()]
    calls = []
    original = tr.run_trajectory_checkpoints

    def observe(*args, **kwargs):
        assert kwargs == dict(checkpoints=(5,), run_to_terminal=True)
        calls.append(args[3])
        return original(*args, **kwargs)

    monkeypatch.setattr(tr, "run_trajectory_checkpoints", observe)
    args = model, tok, req, "rome", hp, bank["positives"]
    dev = runner.run_case(*args, rank=[0, 1, 2, 3, 4], donor_rank=[1, 2, 3, 4, 0], audit=True)
    assert calls == list(range(5))
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
    assert dev["audit"]["max_token_margin_error"] < 1e-4
    for l, item in dev["layers"].items():
        assert ("linear" in item) == (int(l) < 4)
        assert ("causal" in item) == (int(l) < 2)
        assert item["m5"] == item["final"]
    monkeypatch.setattr(data, "calibration", lambda *_: pytest.fail("CAL20 touched"))
    calls.clear()
    free = runner.run_case(*args, frozen=bank, reuse=dev)
    assert not calls
    assert set(free["reused"]) == set(free["oprank_top4"]) | {0, 4}
    req.target = "Madrid"
    again = runner.run_case(*args, frozen=bank)
    assert again["oprank_top4"] == free["oprank_top4"]
    assert again["transfer"] == free["transfer"] and again["spillover"] == free["spillover"]
    assert calls == free["reused"] and len(again["transfer"]) == 5
    assert runner.oprank_top4([1, 2, 3, 4, 5], [0] * 5) == [4, 3, 2, 1]


def test_strata_and_holm():
    splits = data.load_splits()
    ids = analysis.split_ids(splits)
    assert [len(ids[k]) for k in ("DEV-80", "DEV-100", "EMP-40", "HIST-40")] == [80, 100, 40, 40]
    assert not set(ids["DEV-80"]) & set(ids["Pilot-20"])
    assert runner.audit_ids() == set(ids["EMP-50"][:3] + ids["HIST-50"][:3])
    assert stats.holm(dict(a=.01, b=.011, c=.2)) == dict(a=.03, b=.03, c=.2)
    effects = {i: (1 if i in ids["EMP-40"] else -1) for i in ids["DEV-80"]}
    assert stats.paired(effects, ids["EMP-40"], 100)["ci95"] == [0, 0]
    assert stats.paired(effects, ids["EMP-40"], 100, interaction=True)["ci95"] == [2, 2]
    tests = analysis.family_tests({k: effects for k in analysis.FAMILY}, ids["EMP-40"], .001, 99)
    assert len(tests) == 6 and tests[analysis.WR]["p_holm"] == .006


def test_relation_derangements_and_singletons():
    rng = np.random.default_rng(42)
    for n in (2, 3, 13):
        donors = stats.derangements(n, 1000, rng)
        assert (donors != np.arange(n)).all()
        assert (np.sort(donors, axis=1) == np.arange(n)).all()
    cell = "test", "rome"
    relations = dict(a="R", b="R", c="S", d="S", e="S", f="singleton")
    picks = dict(a=0, b=1, c=0, d=0, e=0, f=1)
    truth = {(i, l): dict(h_score=float(l == p)) for i, p in picks.items() for l in [0, 1]}
    swap, effects = stats.relation_swap(relations, relations, {cell: picks}, {cell: truth}, draws=100)
    assert effects == dict(a=1, b=1, c=0, d=0, e=0)
    assert swap["relation_balanced"] == .5
    assert swap["recipient_equal"] == swap["layer_change_rate"] == .4
    assert swap["leave_one_relation_out"] == {"R": 0, "S": 1}


def test_matched_editor_recipient_support():
    cells = [("model", e) for e in data.EDITORS]
    ranks = dict(zip(cells, [list(range(4)), list(range(4, 8))], strict=True))
    scores, truth = {}, {}
    for j, c in enumerate(cells):
        scores[c] = {"i": {l: dict(H=l if j else -l) for l in range(8)}}
        truth[c] = {("i", l): dict(h_score=float(l == (7 if j else 0))) for l in ranks[c]}
    report, effects = analysis.matched_editor_swaps(["i"], scores, ranks, truth)
    assert effects == {"i": 1.} and report["n_instances"] == 2 and report["layer_change_rate"] == 1


def test_lora_forward_rank_and_restoration(tiny):
    model, tok, request = tiny
    proj = tr.down(model, 1)
    before = [p.detach().clone() for p in model.parameters()]
    adapter, steps = lora.train(model, tok, request, 1, ROMEConfig(), max_steps=2, stop_loss=-1)
    assert steps == 2 and adapter.A.shape == (8, 24) and adapter.B.shape == (16, 8)
    assert 1 < adapter.effective_rank() <= 8
    x = torch.randn(3, 5, 24)
    with adapter.attach(proj):
        expected = torch.nn.functional.linear(x, proj.weight + 2 * adapter.B @ adapter.A)
        torch.testing.assert_close(proj(x), expected)
    assert not proj._forward_hooks
    for a, b in zip(before, model.parameters(), strict=True):
        assert torch.equal(a, b) and b.grad is None and b.requires_grad


@pytest.mark.parametrize("editor", data.EDITORS)
def test_terminal_parity(tiny, editor):
    model, tok, req = tiny
    hp = (ROMEConfig if editor == "rome" else AlphaEditConfig)(v_num_grad_steps=6)
    cache = runner.w0_cache(model, tok, req, editor, hp, [2])
    args = model, tok, req, 2, editor, hp, cache
    ref = tr.run_trajectory_checkpoints(*args, checkpoints=(5,), run_to_terminal=True)
    torch.testing.assert_close(bench.opt_final(*args), ref["delta_final"], atol=0, rtol=0)


@pytest.mark.parametrize("k", [1, 2, 4])
def test_production_only_k(tiny, monkeypatch, k):
    model, tok, req = tiny
    hp = ROMEConfig(v_num_grad_steps=2)
    layers = [2, 4, 1, 3][:k]
    calls = {}
    for module, name, arg in [(runner, "w0_cache", 5), (tr, "extract_editor_dual", 3),
                              (bench, "opt_final", 3), (runner.replay, "eval_nonlinear_replay", 2)]:
        fn = getattr(module, name)
        calls[name] = []

        def count(*a, fn=fn, name=name, arg=arg, **kw):
            calls[name].append(a[arg])
            return fn(*a, **kw)
        monkeypatch.setattr(module, name, count)
    for func in ("eval_first_order_linear", "eval_causal_decomposition"):
        monkeypatch.setattr(runner.replay, func, lambda *_: pytest.fail("diagnostic"))
    names = [bench.get_mlp_down_proj_name(model, l) + ".weight" for l in layers]
    with WeightGuard(model, names):
        winner = bench.production_edit(model, tok, req, "rome", hp, layers, frozen()["positives"])
    assert winner in layers
    assert calls["w0_cache"] == [layers]
    assert calls["extract_editor_dual"] == calls["opt_final"] == layers
    assert calls["eval_nonlinear_replay"] == (layers if k > 1 else [])


def test_synthetic_confirmation_report():
    splits = data.load_splits()
    ids = [r["id"] for r in splits["dev100"]]
    # Only synthetic evaluator labels are joined to these proxy records.
    splits["dev100"] = [dict(id=r["id"], subject="Spain", metadata=r["metadata"],
                              generalization_prompts=["Spain is"] if j == 0 else [], locality=[])
                        for j, r in enumerate(splits["dev100"])]
    records, scans, ranks, baselines, free = {}, {}, {}, {}, {}
    audited = runner.audit_ids()
    bank = dict(records={i: {"positives": [dict(kind="c0_enc", prompt="Spain is", subject="Spain")]}
                         for i in ids},
                backbones={"mock": {i: dict(kept=[]) for i in ids}})
    kinds = ["edit", "c0_enc", probes.P1, probes.NEG]

    def margins(v):
        return [dict(min_margin=float(v)) for _ in kinds]

    for cell in data.CELLS:
        ranks[cell] = list(range(4))
        baselines[cell] = {}
        rows = records[cell] = {}
        free[cell] = {}
        for j, i in enumerate(ids):
            baselines[cell][i] = {k: 0 for k in [analysis.SF, "Dev-Modal Static", "CT", "WilKE",
                                                  "FiDAL out@1", "OpRank-AllL", "OpRank-Top2", "LGA"]}
            row = rows[i] = dict(kinds=kinds, layers={}, base=margins(0))
            if i in audited:
                row["audit"] = dict(winner_matches_bf16=True, max_token_margin_error=.1, sign_flip_count=1)
            for l in ranks[cell]:
                v = int(l == j % 4)
                scans[(*cell, i, l)] = dict(eff=v, gen=v, loc=1, kr=1, h_score=v)
                row["layers"][str(l)] = dict(final=margins(v), linear=margins(-v), m5=margins(0),
                                               causal={s: margins(v) for s in runner.replay.SITES[1:]})
            if i in data.PILOT_20_IDS:
                free[cell][i] = dict(row, oprank_top4=[0, 1, 2, 3], stride_4=[0])
    report = analysis.analyze(bank, splits, records, scans, ranks, baselines, free, draws=100)
    assert report["bf16"]["n"] == report["bf16"]["sign_flip_count"] == 36
    assert report["causal"]["subject_only"]["C1_matched_pred"]["n"] == 240
    assert report["calfree_pilot"]["macro"]["OpRank-Top4 mfinal"]["n"] == 120
    assert report["overlap"]["mock"]["same_request"]["generalization_prompts"]["exact"] == 1
    assert report["overlap"]["mock"]["panel_wide"]["generalization_prompts"]["exact"] == 100
    for name, n, eligible in [("DEV-80", 480, 77), ("DEV-100", 600, 97)]:
        part = report["splits"][name]
        assert part["matched_editor"]["n_instances"] == n
        assert part["within_relation"]["n_subjects"] == eligible
        assert part["macro"][analysis.CORE]["H_emp"] == 1
        assert part["macro"][analysis.LINEAR]["H_emp"] == 0
    assert "DEV-80 Holm family" in analysis.markdown(json.loads(json.dumps(report, allow_nan=False)))


def test_timing_online_and_macro(monkeypatch, tmp_path):
    tag, editor = data.CELLS[0]
    monkeypatch.setattr(v2, "OUT", tmp_path)
    monkeypatch.setattr(data, "calibration", lambda *_: ([0, 1, 2, 3], []))
    monkeypatch.setattr(data, "load_hparams", lambda *_: None)
    monkeypatch.setattr(bench, "_target", lambda *_: (None, None))
    calls = []

    def measure(*args):
        calls.append(args[2].id)
        return dict(winner=0, warm_s=1, peak_vram_bytes=1000)

    monkeypatch.setattr(bench, "measure", measure)
    bank = dict(records={i: frozen() for i in data.PILOT_20_IDS},
                backbones={tag: {i: dict(kept=[], validation_seconds=.1) for i in data.PILOT_20_IDS}})
    report = bench.benchmark(tag, editor, bank)
    assert len(calls) == 36 and len(report["samples"]) == 10
    assert report["summary"]["Strong-Fixed"]["online_s"]["mean"] == 1
    assert report["summary"]["CORE-Loc-Top4"]["online_s"]["p95"] == pytest.approx(1.46)
    bench.publish(report)
    assert json.loads((tmp_path / "timing/macro.json").read_text())["n"] == 10


def test_lora_real_evaluator_synthetic_inputs(tiny):
    model, tok, request = tiny
    questions = [dict(question="Spain is", choices=["red", "green", "blue", "London"], answer_idx=j)
                 for j in range(4)]
    panel = lora.PreparedMMLUPanel(model, tok, rows=questions)
    assert len(panel.base_correct_indices) == 1
    panel.prepare_layer(model, 1)
    row = dict(vars(request), generalization_prompts=["Spain is"], locality=[("Madrid is", "London")],
               base_correct_loc_indices={lora.TAG: [0]})
    result = lora.endpoint(model, tok, row, 1, ROMEConfig(), frozen()["positives"], panel)
    assert result["weight_restored"] and not tr.down(model, 1)._forward_hooks
    assert result["rank"] > 1 and result["n_mmlu_base_correct"] == result["n_loc_base_correct"] == 1
    assert result["h_score"] == lora.compute_empirical_h(*(result[k] for k in ["eff", "gen", "loc", "kr"]))


def test_resumable_records_bind_probe_slice_and_support(tiny, monkeypatch, tmp_path):
    model, tok, request = tiny
    i = request.id
    tag, editor = data.CELLS[0]
    monkeypatch.setattr(v2, "OUT", tmp_path)
    bank = dict(identity={"version": 2}, records={i: frozen()}, backbones={tag: {i: dict(kept=[])}})
    rank, donor = [0, 1, 2, 3, 4], [1, 2, 3, 4, 0]
    row = runner.run_case(model, tok, request, editor, ROMEConfig(v_num_grad_steps=2),
                          v2.queries(bank, tag, i), rank=rank, donor_rank=donor, audit=i in runner.audit_ids())
    row.update(runner.record_identity(runner.DEV, tag, editor, bank, i))
    path = runner.result_path(runner.DEV, tag, editor)
    runner.atomic(path, json.dumps(row) + "\n")
    args = runner.DEV, tag, editor, bank, rank, donor
    assert runner.load_records(*args, complete=True)[i] == row
    assert runner.reusable_dev(tag, editor, bank)[i] == row
    with pytest.raises(ValueError, match="calibration"):
        runner.load_records(*args[:-1], rank)
    bank["backbones"][tag][i]["validation_seconds"] = 100
    assert not runner.reusable_dev(tag, editor, bank)
    with pytest.raises(ValueError, match="resume"):
        runner.load_records(*args)
