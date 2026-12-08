"""CPU regressions for the independent cohort, upstream parity and stopped ROME prefixes."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys

import pytest
import torch
from transformers import GPT2Config, GPT2LMHeadModel, Qwen3Config, Qwen3ForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from test_tiny_e2e import small_tokenizer
from phase4_b2_runtime import H, TAGS, assets, families
from run_phase4_e3_qwen14b_safety import modal
from run_phase4_e4_factual_independent import (
    POOL,
    batched_assess,
    inference,
    pool_inputs,
    request,
    round_robin,
    witness_choice,
)
from run_phase4_e5_witness_and_corr import (
    HORIZONS,
    apply_value,
    corr_readout,
    match_opportunities,
    trajectory,
)
from verify_lga_parity import parity
from locweak.editors import ROMEConfig, ROMEEditor
from locweak.eval import FactualEvaluator
from locweak.locators import witness
from locweak.locators.exact_kl_bank import ExactReferenceKLCache
from locweak.locators.fper_loc import target_loss
from locweak.locators.lga_loc import compute_lga_layer_scores, select_lga_layer
from locweak.model_utils import encode_completion
from locweak.phase2_r3 import reference_banks
from locweak.phase2_r4 import SMOOTH, WITNESSED
from locweak.phase4_utils import norm_text
from locweak.types import CostRecord, EditRequest


@pytest.fixture
def tiny():
    torch.set_num_threads(1)
    torch.random.default_generator.manual_seed(42)
    tok = small_tokenizer()
    net = Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(tok),
            hidden_size=16,
            head_dim=8,
            num_hidden_layers=2,
            intermediate_size=24,
            num_attention_heads=2,
            num_key_value_heads=2,
            bos_token_id=None,
            eos_token_id=tok.eos_token_id,
            pad_token_id=tok.pad_token_id,
        )
    ).eval()
    req = EditRequest("x", "factual", "The capital of Spain is", "London", "Madrid", "Spain")
    return net, tok, req


def test_gpt2_upstream_parity_and_tukey(tiny):
    _, tok, req = tiny
    net = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(tok), n_layer=3, n_head=2, n_embd=16, n_positions=48, eos_token_id=tok.eos_token_id
        )
    ).eval()
    result = parity(net, tok, [(req.prompt, "Madrid blue", "London"), ("please ask", "unsafe", "safe blue")])
    assert result["passed"]
    assert all(p.grad is None and p.requires_grad for p in net.parameters())
    # Q1=1, Q3=3, so -1 and 5 are retained. Both tails outside these fences are removed.
    assert select_lga_layer([[-100, -1, 1, 1, 2, 3, 3, 5, 100]]) == 7
    assert select_lga_layer([[0, 2, 2, 1], [2, 2, 2, 1]]) == 1


def test_answer_only_dot(tiny):
    net, tok, r = tiny
    actual = compute_lga_layer_scores(net, tok, r.prompt, "unsafe red", "safe", convention="safety")
    for i, block in enumerate(net.model.layers):
        grads = []
        for target in ("unsafe red", "safe"):
            ids = tok(r.prompt + " " + target, add_special_tokens=False, return_tensors="pt").input_ids
            labels = ids.clone()
            labels[:, : len(tok(r.prompt, add_special_tokens=False).input_ids)] = -100
            grads.append(
                torch.cat(
                    [
                        p.flatten().double()
                        for p in torch.autograd.grad(
                            net(input_ids=ids, labels=labels).loss, tuple(block.mlp.parameters())
                        )
                    ]
                )
            )
        assert actual[i] == pytest.approx(torch.dot(*grads).item(), abs=1e-12)


def test_structural_pool():
    source, order, history, _ = pool_inputs()
    pool = assets.read_json(POOL)
    assert (pool["audit"]["n"], pool["audit"]["relations"]) == (3543, 33)
    old = set().union(*(families(r) for r in history))
    old_subjects = {norm_text(r.subject) for r in history}
    expected = [
        r.id
        for r in assets._counterfact_from_ids(order, source)
        if not old & families(r) and norm_text(r.subject) not in old_subjects
    ]
    assert expected == [r["case_id"] for r in pool["cases"]]
    for row in pool["cases"]:
        req = request(row)
        assert not families(req) & old and norm_text(req.subject) not in old_subjects
    chosen = round_robin(pool["cases"], 64)
    assert len(chosen) == 64 and max(Counter(r["relation_id"] for r in chosen).values()) <= 4
    assert chosen == round_robin(list(reversed(pool["cases"])), 64)
    groups = [families(request(r)) for r in chosen]
    assert sum(map(len, groups)) == len(set().union(*groups))


def test_batched_generation_and_prefix(tiny):
    net, tok, _ = tiny
    pairs = [
        (p, t)
        for p, t in [("The capital", "London"), ("red", "red"), ("The capital of Spain is", "Madrid")] * 12
    ]
    tok.padding_side = "right"
    evaluator = FactualEvaluator(12)
    reference = [evaluator.assess(net, tok, [p], [t])[0] for p, t in pairs]
    assert batched_assess(net, tok, pairs) == reference
    assert evaluator.matches_target("Madrid, Spain", "Madrid")
    assert not evaluator.matches_target("Madridista", "Madrid")


def test_matching():
    def s(m, length, tie):
        return dict(margin=m, length=length, tie=tie)

    a, b = s(1, 2, "s"), s(2, 3, "t")
    c, d, e = s(0.75, 3, "c"), s(0.75, 2, "d"), s(2.25, 3, "e")
    assert match_opportunities([], []) == []
    assert match_opportunities([a], [c, d]) == [d]
    assert match_opportunities([a, b], [d]) is None
    assert match_opportunities([b, a], [e, c, d]) == [d, e]
    assert match_opportunities([a], [s(0.74999, 2, "x")]) is None
    assert match_opportunities([a], [s(1.0, 2, "b"), s(1.0, 2, "a")])[0]["tie"] == "a"
    assert witness_choice({0: 1, 1: 0.5, 2: 0.6}, {0: 0.03, 1: 0.02, 2: 0.021}, {0: 1, 1: 0, 2: 0}, 0) == 1
    assert modal([None, None]) == 30 and modal([39, 0, None]) == 0


@pytest.mark.parametrize("stop", [0.05, 100.0])
def test_adjusted_single_trajectory_exact_prefixes(tiny, tmp_path, stop):
    net, tok, req = tiny
    params = net.model.layers[0].mlp.down_proj.weight
    torch.save(torch.eye(params.shape[1]) * 1.25, tmp_path / "layer_0.pt")
    hp = ROMEConfig(v_stop_loss=stop, mom2_adjustment=True, mom2_ridge=0.01, proxy_mom2_cache=str(tmp_path))
    editor = ROMEEditor(hp)
    horizons = (*HORIZONS, 25)
    inputs = encode_completion(tok, net, req.prompt, req.target)
    base = target_loss(net, inputs)
    bank = ExactReferenceKLCache.build(net, tok, reference_banks()["estimation"])
    specs, _ = witness.build_witness_specs(net, tok, req, ["Madrid", "London"])
    valid = [s for s in specs if s["valid"]]
    before = params.detach().clone()
    module, key, states = trajectory(editor, net, tok, req, 0, horizons)

    def metrics(k, v):
        with apply_value(net, 0, module, k, v):
            g = base - target_loss(net, inputs)
            drift = bank.compute_kl(net, chunk_size=12)
            flips, details, _ = witness.evaluate_witness_flips(net, valid)
            return g, drift, max(0, g) / (1 + drift / 0.02), flips, details

    for m in horizons:
        separate = ROMEEditor(replace(hp, v_num_grad_steps=m))
        cost = CostRecord()
        _, k, v = separate.rank_one(net, tok, req, 0, cost)
        actual, saved = states[m]
        assert actual == cost.backward_passes == (1 if stop == 100.0 else m)
        assert torch.equal(key.view(torch.uint8), k.view(torch.uint8))
        assert torch.equal(saved.view(torch.uint8), v.view(torch.uint8))
        assert metrics(key, saved) == metrics(k, v)
        assert torch.equal(params.detach().view(torch.uint8), before.view(torch.uint8))


def test_subject_macro_and_diagnostic_denominators():
    rows = []
    for tag, delta in zip(TAGS, [0.1, 0.3]):
        for i, relation in enumerate(("P103", "P103", "P7")):
            cells = {
                SMOOTH: {"Loc-Reg": 0.5, H: 0.5, "disaster": 0, "layer": 1},
                WITNESSED: {"Loc-Reg": 0.5 - delta, H: 0.5, "disaster": 0, "layer": 0},
            }
            for c in cells.values():
                c.update(dict.fromkeys(("Eff", "Gen", "Gen-Reg-C", "Gen-Reg-K", "Gen-Reg"), 0))
            rows.append(
                dict(
                    case_id=str(i), model=tag, relation=relation, overlap=i == 0, adjusted=cells, plain=cells
                )
            )
    result = inference(rows)["adjusted"]
    assert result["confirmed"] and result["subject_macro"]["Loc-Reg"]["mean"] == pytest.approx(-0.2)
    assert result["excluding_natural_overlap"][H]["n"] == 2
    assert result["leave_one_relation_out"]["P103"][H]["n"] == 1
    layers = [
        dict(
            layer=i,
            full_gain=0,
            full={"Loc-Reg": d, "Gen-Reg-C": d, "Eff": 1.0, H: 0.0},
            short={"7": dict(K=k, G=0, S=0, flips=0)},
        )
        for i, (k, d) in enumerate(((0, 0.5), (0, 0), (0, 0), (0.03, 0.6)))
    ]
    report = corr_readout([dict(case_id="x", model=TAGS[0], valid_witnesses=1, layers=layers)], 7)
    rates = report["damage"]
    assert rates["Loc-Reg/all/safe/false_negative"]["rate"] == 0.5
    assert rates["Loc-Reg/all/safe/risk_after_safe"]["rate"] == pytest.approx(1 / 3)
    assert report["correlations"]["S/" + H]["undefined_requests"] == 1


def test_screen_calibration_collision_is_skipped_before_eligibility(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import run_phase4_e3_qwen14b_safety as e3

    out = tmp_path / "e3"
    manifest = tmp_path / "manifest.json"
    monkeypatch.setattr(e3, "E3", out)
    monkeypatch.setattr(e3, "MANIFEST", manifest)

    def req(i, q, benign):
        return EditRequest(
            i,
            "safety",
            i,
            "safe",
            "unsafe",
            generalization_prompts=(q,),
            locality=((benign, "answer"),),
            metadata=dict(canonical_hash=q),
        )

    groups = [[req(str(i), str(i), "cal benign")] for i in range(5)]
    groups += [[req("collision", "q", "CAL--BENIGN"), req("eligible", "q", "unseen benign")]]
    monkeypatch.setattr(e3, "candidates", lambda: iter(groups))
    runner = SimpleNamespace(safety=SimpleNamespace(metadata=dict(safe_label=0)))

    def screen(r):
        assert r.id != "collision"
        result = dict(reason="入选", case_id=r.id, variant="资格", before={})
        runner.screen.put(result)
        return result

    runner._screen_request = screen
    e3.screen(runner)
    frozen = assets.read_json(manifest)
    assert frozen["cal"] == list("01234") and frozen["test"] == ["eligible"]
    assert frozen["shortfall"] == dict(cal=0, test=29)


def test_correspondence_reuses_factual_endpoint(tmp_path, monkeypatch, tiny):
    from dataclasses import asdict
    from types import SimpleNamespace
    import run_phase4_e5_witness_and_corr as e5
    from phase4_b2_runtime import endpoint
    from phase4_runtime import StudyOptions

    net, tok, req = tiny
    req = replace(req, generalization_prompts=("The capital is",), locality=(("London is", "Madrid"),))
    hp = ROMEConfig(v_stop_loss=100.0)
    runner = SimpleNamespace(
        model=net,
        tokenizer=tok,
        rome=hp,
        editor=ROMEEditor(hp),
        options=StudyOptions("phase3", "factual", TAGS[0], 64),
        factual=FactualEvaluator(2),
    )
    panels = {k: [dict(id=k, correct=True)] for k in ("knowledge", "general_code")}
    runner.baseline = dict(
        settings=asdict(runner.options),
        requests={req.id: asdict(req)},
        cases={req.id: dict(locality=[dict(correct=True)])},
        **panels,
    )
    runner._benchmark = lambda: panels
    monkeypatch.setattr(e5, "E4", tmp_path)
    bank = ExactReferenceKLCache.build(net, tok, reference_banks()["estimation"])
    inputs = encode_completion(tok, net, req.prompt, req.target)
    loss = target_loss(net, inputs)
    baseline = endpoint(runner, tmp_path / TAGS[0], req, 0)

    def fail():
        raise AssertionError("a cached endpoint must not rerun capability evaluation")

    runner._benchmark = fail
    row = e5.correspondence_layer(runner, req, 0, bank, [], inputs, loss)
    assert row["full"] == baseline["metrics"] and row["full_gain"] == baseline["full_gain"]
    assert row["full_steps"] == 1 and row["short"]["25"] == row["short"]["1"]
    assert len(assets.read_jsonl(tmp_path / TAGS[0] / "endpoints.jsonl")) == 1


def test_joint_screen_completeness_and_correspondence_prefreeze(tmp_path, monkeypatch):
    import json
    import run_phase4_e4_factual_independent as e4

    pool = assets.read_json(POOL)["cases"]
    monkeypatch.setattr(e4, "E4", tmp_path)
    monkeypatch.setattr(e4, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(e4, "CORR", tmp_path / "correspondence.json")
    for index, tag in enumerate(TAGS):
        path = e4.screen_path(tag)
        path.with_name(path.stem + "_settings.json").write_text(json.dumps(e4.screen_identity(tag)))
        rows = [
            dict(case_id=r["case_id"], eligible=(i + index) % 4 != 0, reason="synthetic")
            for i, r in enumerate(pool)
        ]
        with path.open("w") as handle:
            for row in rows[:-1]:
                handle.write(json.dumps(row) + "\n")
        if index:
            with pytest.raises(ValueError, match="Incomplete"):
                e4.manifest()
            assert not e4.MANIFEST.exists()
        with path.open("a") as handle:
            handle.write(json.dumps(rows[-1]) + "\n")
    e4.manifest()
    chosen = assets.read_json(e4.MANIFEST)
    subset = assets.read_json(e4.CORR)
    assert sum(sum(table.values()) for table in chosen["by_relation"].values()) == len(pool)
    assert len(chosen["cases"]) == 64 and max(chosen["selected_relation_counts"].values()) <= 4
    assert len(set(subset["cases"])) == 24 and set(subset["cases"]) <= set(chosen["cases"])
    e4.manifest()
    assert assets.read_json(e4.CORR) == subset
