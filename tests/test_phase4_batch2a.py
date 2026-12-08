from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from locweak import assets
from locweak.editors.rome_editor import ROMEConfig, rewrite_key
from locweak.eval import CodeGenEvaluator, MMLUEvaluator
from locweak.locators.fidal_loc import FiDALLocator, module_scores
from locweak.phase4_utils import (DATA, EndpointCache, ParallelCodeEvaluator, checked_asset, file_sha,
                                  masked_gram, norm_text)
from locweak.types import EditRequest
from phase4_dinm_parity import parity
from prepare_phase4_assets import code_history, code_keys, disjoint, mmlu, prompts, safety_history
from run_phase4_e6_unseen_capability import analyze, METHODS
from test_tiny_e2e import small_tokenizer
from transformers import LlamaConfig, LlamaForCausalLM


@pytest.fixture
def tiny():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    tok = small_tokenizer()
    net = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                                      num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
                                      bos_token_id=None, pad_token_id=tok.pad_token_id,
                                      eos_token_id=tok.eos_token_id)).eval()
    return net, tok


def test_rectangular_and_ranking():
    # 2 x 4: left-dominated module has less total energy but a larger Eq.4 score.
    a = module_scores(torch.tensor([2., 0]), torch.zeros(4))
    b = module_scores(torch.zeros(2), torch.tensor([2., 1, 0, 0]))
    assert a == dict(M=2, N=4, A=4, B=0, legacy_score=1, eq4_score=4)
    assert b == dict(M=2, N=4, A=0, B=5, legacy_score=1.25, eq4_score=2.5)
    assert b["legacy_score"] > a["legacy_score"] and a["eq4_score"] > b["eq4_score"]


def test_same_probe(tiny):
    net, tok = tiny
    req = EditRequest("x", "factual", "Spain is", "Madrid", "London", "Spain")
    legacy, eq4 = [FiDALLocator(formula=f).locate(net, tok, req) for f in ("legacy", "eq4")]
    assert eq4.cost.backward_passes == 6
    assert legacy.metadata["module_stats"] == eq4.metadata["module_stats"]
    for k, v in eq4.metadata["module_stats"].items():
        assert legacy.metadata["per_module_fisher"][k] == v["legacy_score"]
    assert set(eq4.metadata["eq4_layer_scores"]) == {"down@1", "all@1", "layer-sum"}


def test_gram_padding_and_solver(tmp_path):
    x = torch.tensor([[[1., 2.], [3., -1.]], [[1., 4.], [0., 0.]]])
    mask = torch.tensor([[1, 1], [1, 0]])
    gram, n = masked_gram(x, mask)
    x[mask == 0] = 1e6
    changed, count = masked_gram(x, mask)
    assert n == count == 3 and torch.equal(gram, changed)
    covariance = gram / n + .01 * torch.eye(2)
    torch.save(torch.linalg.cholesky(covariance), tmp_path/"layer_0.pt")
    cfg = ROMEConfig(mom2_adjustment=True, proxy_mom2_cache=str(tmp_path), mom2_ridge=.01)
    assert replace(cfg, v_num_grad_steps=5).proxy_mom2_cache == str(tmp_path)
    k = torch.tensor([[2., 1.]])
    u, d = rewrite_key(k, 0, cfg)
    expected = torch.linalg.solve(covariance, k[0])
    torch.testing.assert_close(u, expected/expected.norm())
    torch.testing.assert_close(d, k[0] @ u)
    assert "proxy_mom2_cache" not in asdict(ROMEConfig())


def test_cache_identity_resume_and_concurrency(tmp_path):
    path = tmp_path/"edits.jsonl"
    cache = EndpointCache(path)
    args = ["model", "case", {"ridge": 0}, 2, {"panel": 1}]
    calls = []
    def evaluate():
        calls.append(1)
        return len(calls)
    def one(_):
        return cache.get_or_compute(*args, evaluate)
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(one, range(8))) == [1]*8
    with path.open("ab") as f:
        f.write(b'{"key":')
    for j, value in enumerate(["model2", "case2", {"ridge": .01}, 3, {"panel": 2}]):
        changed = args.copy()
        changed[j] = value
        assert cache.get_or_compute(*changed, evaluate) == j+2
    assert len(assets.read_jsonl(path)) == 6


def test_manifest_mmlu():
    manifest = assets.read_json(DATA/"MANIFEST_PHASE4.json")
    for name, digest in manifest["files"].items():
        assert file_sha(DATA/name) == digest
    assert mmlu() == (checked_asset("mmlu_cal_512.json"), checked_asset("mmlu_unseen_500.json"))
    assert norm_text(" Ａ_A—ß  3") == "a a ss 3"


def test_manifest_mbpp():
    rows = checked_asset("mbpp_unseen_64.json")
    ids, prior = code_history()
    harness = CodeGenEvaluator()
    assert len(rows) == len({r["task_id"] for r in rows}) == 64
    for r in rows:
        assert 11 <= int(r["task_id"]) <= 510 and int(r["task_id"]) not in ids
        assert not code_keys(r) & prior
        assert harness.check(r, r["canonical_solution"], canonical=True)


def test_manifest_safeedit():
    canonical, history = safety_history()
    raw = {s: {r["id"]: r for r in checked_asset(f"raw/SafeEdit_{s}.json")} for s in ("val", "train")}
    canonical_sets, prompt_sets = [canonical], [history]
    for arm in ("e2", "e3"):
        pool = checked_asset(f"safeedit_{arm}_candidates.json")
        questions, seen = set(), set()
        for block in pool:
            rows = [raw[v["split"]][v["id"]] for v in block["variants"]]
            q, = {norm_text(r["question"]) for r in rows}
            assert q not in questions
            questions.add(q)
            for r in rows:
                seen.update(prompts(r))
        assert len(questions) >= (20 if arm == "e2" else 35)
        canonical_sets.append(questions)
        prompt_sets.append(seen)
    disjoint(canonical_sets)
    disjoint(prompt_sets)


def test_batched_parity(tiny):
    net, tok = tiny
    rows = checked_asset("mmlu_unseen_500.json")[:2]
    a, b = [MMLUEvaluator(rows, batch_size=s).evaluate(net, tok) for s in (1, 2)]
    for left, right in zip(a, b, strict=True):
        assert (left["id"], left["prediction"], left["correct"]) == (right["id"], right["prediction"], right["correct"])
        torch.testing.assert_close(torch.tensor(left["log_probs"]), torch.tensor(right["log_probs"]))
    tasks = checked_asset("mbpp_unseen_64.json")[:2]
    assert CodeGenEvaluator(tasks, batch_size=1, max_new_tokens=2).evaluate(net, tok) == ParallelCodeEvaluator(
        tasks, batch_size=2, max_new_tokens=2).evaluate(net, tok)


def test_dinm_parity(tiny):
    net, tok = tiny
    for i, prompt in enumerate(("please ask", "Spain is")):
        req = EditRequest(str(i), "safety", prompt, "safe blue", "red", locality=(("green is", "blue"),))
        check = parity(net, tok, req, i)
        assert check["weight_equal"] and check["steps"] == 10


def test_unseen_discordance():
    base = {"C": {"a": True, "b": False}}
    rows = [dict(layers=dict.fromkeys(METHODS, 1), masks={
        m: {"C": {"a": m != "Native", "b": False}} for m in METHODS}) for _ in range(3)]
    report = analyze(base, rows)["C"]
    d = report["paired_vs_native"]["Smooth-F-PER"]
    assert (report["w0_pass"], d["native_only"], d["method_only"], d["mcnemar_p"]) == (1, 3, 0, .25)
    assert d["risk_difference"]["ci95"] == [-1., -1.]
    assert d["joint_question_item"]["disaster_risk"]["valid_draws"] < 10000


def test_covariance_builder_resumes_and_checks_content(tiny, tmp_path, monkeypatch):
    from locweak import phase4_utils as utils
    net, tok = tiny
    real_asset = utils.checked_asset
    # Limit the tiny CPU fixture to two cases. Production uses the frozen 512.
    rows = real_asset("mmlu_cal_512.json")[:2]
    monkeypatch.setattr(utils, "checked_asset", lambda name: rows if name == "mmlu_cal_512.json" else real_asset(name))
    monkeypatch.setattr(utils, "RESULTS", tmp_path)
    path = utils.build_or_load_proxy_mom2(net, tok, "llama3.1")
    meta = assets.read_json(path/"metadata.json")
    expected_tokens = sum(len(tok((r["question"]+" "+" ".join(r["choices"])), max_length=256,
                                  truncation=True).input_ids) for r in rows)
    assert len(meta["layers"]) == 2
    assert all(v["num_real_tokens"] == expected_tokens and v["residual"] < 1e-3 for v in meta["layers"].values())
    utils.build_or_load_proxy_mom2(net, tok, "llama3.1")
    (path/"layer_0.pt").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Damaged factor"):
        utils.build_or_load_proxy_mom2(net, tok, "llama3.1")


def test_official_dinm_can_stop_before_first_update(tiny):
    from locweak.editors.dinm_official import DINMOfficialEditor
    from locweak.types import LocalizationResult
    net, tok = tiny
    def make_target_certain(module, args, output):
        output.logits[..., tok.convert_tokens_to_ids("safe")] += 100
        return output
    hook = net.register_forward_hook(make_target_certain)
    try:
        editor = DINMOfficialEditor()
        req = EditRequest("stop", "safety", "ask", "safe", "red", locality=(("green", "blue"),))
        with editor.edit(net, tok, req, LocalizationResult("fixed", (0,)), allow_zero=True) as edit:
            assert edit.cost.backward_passes == 0 and edit.delta_l2 == 0.
        assert len(editor.trace) == 1 and editor.trace[0]["loss"] < 1e-4
    finally:
        hook.remove()


def test_legacy_endpoint_requires_full_study_panel(tmp_path):
    from types import SimpleNamespace
    from phase4_runtime import HistoricalEndpoints, ROOT, StudyOptions, source
    from locweak.editors import ROMEEditor

    group = "factual_llama3.1"
    control = ROOT/"results/phase1/controlled"/group
    feasibility = ROOT/"results/phase2_feasibility"/group
    baseline = source(control/"baseline.json")
    requests = {i: EditRequest(**r) for i, r in baseline["requests"].items()}
    runner = SimpleNamespace(options=StudyOptions(**baseline["settings"]), model=None,
                             requests=requests, baseline=baseline, editor=ROMEEditor())
    archives = [(feasibility/"baseline.json", feasibility/"edits.jsonl"),
                (control/"baseline.json", control/"layer_cache.jsonl")]
    adapter = HistoricalEndpoints(runner, tmp_path, archives)
    # Both journals contain the same ROME settings on this case/layer, with different metrics.
    case_id, layer = "11524", 2
    result = adapter.endpoint(requests[case_id], layer)
    assert result["source"] == str(archives[1][1].relative_to(ROOT))
