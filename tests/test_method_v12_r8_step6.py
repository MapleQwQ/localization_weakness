"""CPU-only Step 6 acceptance with random backbones and synthetic labels."""
from dataclasses import replace
import json
import subprocess

import numpy as np
import pytest
import torch
from transformers import (GPTJConfig, GPTJForCausalLM, LlamaConfig, LlamaForCausalLM,
                          Qwen3Config, Qwen3ForCausalLM)

from test_tiny_e2e import small_tokenizer
from locweak.empirical.fast_eval import compute_target_nll
from locweak.method_v12 import (r8_dsv_universal as ds, r8_editors as ed,
                                r8_fidal_universal as fi, r8_step6_runner as run,
                                r8_step6_evaluate as ev)
from locweak.model_utils import get_layer_module
from locweak.types import EditRequest

ARCH = {"llama3.1": (LlamaConfig, LlamaForCausalLM), "gpt-j-6b": (GPTJConfig, GPTJForCausalLM),
        "qwen3-8B": (Qwen3Config, Qwen3ForCausalLM)}
TEMPLATES = ("{}", "The {}")


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    prev = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(prev)


def tiny(tag):
    torch.manual_seed(42)
    tok = small_tokenizer()
    config, cls = ARCH[tag]
    opts = (dict(n_embd=24, n_head=3, n_layer=4, n_inner=48, rotary_dim=8) if tag == "gpt-j-6b"
            else dict(hidden_size=24, num_hidden_layers=4, num_attention_heads=3,
                      num_key_value_heads=1, intermediate_size=48, head_dim=8))
    model = cls(config(vocab_size=len(tok), bos_token_id=None, eos_token_id=2, pad_token_id=1, **opts)).eval()
    req = EditRequest(run.STEP6_IDS[0], "factual", "The capital of Spain is", "London", subject="Spain",
                      generalization_prompts=("Spain capital is",), locality=(("The capital is", "Madrid"),))
    configs = {e: replace(ed.config(tag, e), width=2, memit_start=0, ft_layer=1, unke_layer=1)
               for e in ed.EDITORS}
    return model, tok, req, configs, [torch.eye(48)*.001]*4


def snapshot(model):
    return ({n: (p.detach().contiguous().view(torch.uint8).clone(), p.requires_grad, p.grad)
             for n, p in model.named_parameters()},
            [(len(m._forward_hooks), len(m._forward_pre_hooks)) for m in model.modules()])


def verify(model, before):
    after, hooks = snapshot(model)
    assert hooks == before[1] and after.keys() == before[0].keys()
    for n, (value, flag, grad) in before[0].items():
        assert torch.equal(value, after[n][0]) and flag == after[n][1] and grad is after[n][2]


@pytest.mark.parametrize("tag", ARCH)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_real_edits_restore(tag, dtype):
    model, tok, req, configs, factors = tiny(tag)
    model.to(dtype)
    bg = ed.block_data(model, tok, ed.BACKGROUND, range(4))
    assert len(ed.BACKGROUND) == 20 and req.locality[0][0] not in ed.BACKGROUND
    before = snapshot(model)
    old = compute_target_nll(model, tok, req.prompt, req.target)
    for e, hp in configs.items():
        with ed.edit(model, tok, req, e, 1, hp, factors=factors, contexts=TEMPLATES, preservation=bg) as guard:
            assert guard.delta_l2 > 0
            assert compute_target_nll(model, tok, req.prompt, req.target) < old
            changed = {n for n, p in model.named_parameters()
                       if not torch.equal(p.detach().view(torch.uint8), before[0][n][0])}
            assert changed and changed <= set(guard.param_names)
            if e == "LoRA":
                assert changed == set(guard.param_names) and len(changed) == 2
            if e == "MEMIT":
                assert len(changed) == 2
            if e == "UnKE":
                assert len(guard.param_names) == len(list(get_layer_module(model, 1).parameters()))
        assert guard.weight_restored
        verify(model, before)


@pytest.mark.parametrize("tag", ARCH)
def test_all_placements(tag, monkeypatch):
    model, tok, req, configs, factors = tiny(tag)
    before = snapshot(model)
    bg = ed.block_data(model, tok, ed.BACKGROUND, range(4))
    bank = ds.capture_bank(model, tok, configs["FT"])
    assert all(x.shape[:2] == (4, 144) for x in bank.values())
    calls = []
    vjp = ds.vjp

    def count(*args, **kwargs):
        calls.append(1)
        return vjp(*args, **kwargs)
    monkeypatch.setattr(ds, "vjp", count)
    req = replace(req, target="London red")
    local = ds.locate(model, tok, req, configs, bank, factors, TEMPLATES, bg)
    assert len(calls) == 9
    verify(model, before)
    forwards = []
    hook = model.register_forward_hook(lambda *_: forwards.append(1))
    fisher = fi.scores(model, tok, req, configs["FT"])
    hook.remove()
    assert len(forwards) == 61
    verify(model, before)
    for e, row in local.items():
        length = 3 if e == "MEMIT" else 4
        assert len(fisher[e]) == len(row["scores"]) == length and np.isfinite(fisher[e]).all()
        for field in ("A", "phi_pos", "G_stop", "sigma_ctx"):
            assert np.isfinite(row[field]).all()
        assert all(0 <= g <= 1 for g in row["G_stop"])
        assert all(0 <= p < length for p in row["picks"].values())
        chosen = row["picks"]["DSV"]
        assert np.isfinite(row["scores"][chosen]) and row["sigma_ctx"][chosen] > ds.EPS
        assert all(score is None for score, sigma in zip(row["scores"], row["sigma_ctx"]) if sigma <= ds.EPS)
        if e in ("LoRA", "FT"):
            assert row["A"] == [1.]*4
    assert local["LoRA"]["scores"][0] is None
    assert local["UnKE"]["scores"][0] is None
    assert fisher["MEMIT"] == [sum(fisher["FT"][j:j+2]) for j in range(3)]


def test_projection_exclusion_and_physical_adjacency():
    phi = np.ones((6, 3))
    phi[0, 1] = .2
    scores = ds.score_dsv([2, 1, 3, 4, 2, 1], phi, [1, 0, 1, 1, 1e-12, 1], np.ones(6))
    np.testing.assert_allclose(scores, [0, np.nan, 3, np.sqrt(12), np.nan, 0])
    with pytest.raises(ValueError):
        ds.winner(scores[[1, 4]])


def test_dense_gram_and_ft_rollout():
    torch.manual_seed(123)
    x = {m: torch.randn(2, 4, d) for m, d in (("q", 8), ("v", 6))}
    g = {m: torch.randn(2, 16, 4, d) for m, d in (("q", 5), ("v", 3))}
    dense = {m: torch.einsum("lcto,lti->lcoi", g[m], x[m]).flatten(2) for m in g}
    torch.testing.assert_close(ds.weight_gram(x, g), sum(t @ t.mT for t in dense.values()), rtol=1e-5, atol=1e-4)
    hp = ed.config("llama3.1", "FT")
    m = ds.down_name(hp)
    f = torch.randn(2, 8)
    origin = ds.Origin(f, {m: x["q"]}, {m: g["q"]}, {}, None)
    v = torch.randn(2, 3, 4, 8)
    probes = ds.Probes({m: v}, {m: g["q"][:, :3]}, {m: [0]*3}, {m: v[:, :, 0]}, torch.zeros(3))
    actions = list(ds.ft_actions(origin, probes, hp))
    delta = torch.zeros(2, 40, requires_grad=True)
    opt = torch.optim.SGD([delta], lr=hp.ft_lr)
    for step in range(hp.ft_steps):
        opt.zero_grad()
        logits = f + (dense["q"] @ delta[..., None]).view(2, 2, 8)
        (-logits.log_softmax(-1)[:, :, 0].mean(-1).sum()).backward()
        opt.step()
        if step in (0, hp.ft_steps-1):
            expected = v[:, :, 0] @ delta.view(2, 5, 8).mT
            torch.testing.assert_close(actions[int(step > 0)].positive, expected, atol=1e-6, rtol=1e-5)
    assert logits.abs().max() < 10


def test_covariance_solve():
    torch.manual_seed(51)
    k = torch.randn(12, dtype=torch.double)
    matrix = torch.randn(12, 12, dtype=torch.double)
    cov = matrix @ matrix.T + torch.eye(12)*.01
    result = ed.dual(torch.linalg.cholesky(cov), k, 15000)
    torch.testing.assert_close(result, torch.linalg.solve(15000*cov + k.outer(k), k).float())


def test_two_subject_run_and_resume(tmp_path, monkeypatch):
    tag = "llama3.1"
    model, tok, req, configs, factors = tiny(tag)
    before = snapshot(model)
    second = replace(req, id=run.STEP6_IDS[1], subject="Madrid", prompt="The capital of Madrid is")
    configs = {e: replace(hp, fit_steps=3, ft_steps=3, lora_steps=3, v_num_grad_steps=4)
               for e, hp in configs.items()}
    panel = [dict(question="A", choices=["red", "blue", "green", "London"], answer_idx=i) for i in range(4)]
    args = (model, tok, tag, [(req, [0]), (second, [0])], configs, factors, {"mock": True})
    options = dict(out=tmp_path, mmlu_rows=panel, templates=TEMPLATES)
    original = run.endpoint
    calls = []

    def interrupt(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError("interrupt")
        return original(*args, **kwargs)

    monkeypatch.setattr(run, "endpoint", interrupt)
    with pytest.raises(RuntimeError, match="interrupt"):
        run.run(*args, **options)
    verify(model, before)
    monkeypatch.setattr(run, "select", lambda *a: pytest.fail("relocalized"))
    run.run(*args, **options, resume=True)
    report = ev.evaluate(tmp_path, [tag], run.STEP6_IDS[:2])
    assert len(calls)-1 == report["unique_edits"] < 32
    assert len((tmp_path / tag / "endpoints.jsonl").read_text().splitlines()) == report["unique_edits"]
    assert json.loads((tmp_path / "report_step6.json").read_text()) == report
    assert "W/T/L" in (tmp_path / "report_step6.md").read_text()
    assert report["tables"]["Macro / Macro"]["DSV"]["ties"] == 8
    for e in ed.EDITORS:
        rows = [json.loads(line) for line in (tmp_path / tag / f"{e}.jsonl").read_text().splitlines()]
        assert len(rows) == 2
        for row in rows:
            assert len(row["outcomes"]) == len({row["picks"][a] for a in run.ARMS})
            assert all(p["weight_restored"] and p["n_mmlu_base_correct"] == 1 for p in row["outcomes"].values())
    run.run(*args, **options, resume=True)
    assert len(calls)-1 == report["unique_edits"]
    verify(model, before)


def test_launch_script():
    subprocess.run(["bash", "-n", "scripts/run_phase12_r8_step6_4editors.sh"], check=True)


def test_config_and_native_windows():
    for tag, depth, ft, start, width, steps in (
            ("gpt-j-6b", 28, 21, 3, 6, 50), ("llama3.1", 32, 21, 4, 5, 50),
            ("qwen3-8B", 36, 27, 4, 5, 60)):
        hp = ed.config(tag, "MEMIT")
        assert hp.native(depth) == dict(FT=ft, LoRA=depth//2, MEMIT=start, UnKE=7)
        assert hp.lora_steps == steps and (hp.rank, hp.alpha) == (8, 32)
        assert hp.layers("MEMIT", start, depth) == tuple(range(start, 9))
        assert hp.layers("MEMIT", depth-width, depth)[-1] == depth-1
        with pytest.raises(ValueError):
            hp.layers("MEMIT", depth-width+1, depth)


def test_exception_after_lora_merge():
    model, tok, req, configs, _ = tiny("qwen3-8B")
    before = snapshot(model)
    with pytest.raises(RuntimeError, match="during evaluation"):
        with ed.edit(model, tok, req, "LoRA", 1, replace(configs["LoRA"], lora_steps=1)) as guard:
            assert guard.delta_l2 > 0
            raise RuntimeError("during evaluation")
    assert guard.weight_restored
    verify(model, before)


def test_nontrivial_paired_report():
    rows = []
    for dsv, baseline in [(1., 0.), (.25, .25), (0., .5)]:
        points = {str(i): dict.fromkeys(ev.METRICS, h) | dict(layers=[i], edit_time_s=1.)
                  for i, h in enumerate((baseline, dsv))}
        rows.append(dict(picks={a: int(a == "DSV") for a in run.ARMS}, outcomes=points,
                         localization_s=dict.fromkeys(run.ARMS, 2.)))
    result = ev.summarize(rows)["FiDAL"]
    assert result["delta_h"] == pytest.approx(1/6)
    assert (result["wins"], result["ties"], result["losses"]) == (1, 1, 1)
