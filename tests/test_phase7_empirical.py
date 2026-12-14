"""CPU regressions for projection geometry, cache identity, and complete Phase 7 panels."""

import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import (
    GPT2Config,
    GPT2LMHeadModel,
    GPTJConfig,
    GPTJForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
)
from transformers.pytorch_utils import Conv1D

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from test_tiny_e2e import small_tokenizer

from locweak.empirical import analysis, covariance, fast_eval
from locweak.empirical.alphaedit_editor import (
    AlphaEditConfig,
    SingleLayerAlphaEditEditor,
    apply_projected_update,
)
from locweak.empirical.config import (
    PHASE7_MODELS,
    alphaedit_config_for,
    rome_config_for,
)
from locweak.empirical.journal import journal, merged
from locweak.empirical.metrics_v7 import compute_empirical_h, retention_rate
from locweak.empirical.splits import _allocate, identities
from locweak.empirical.statistics import conditional_swap, holm, row_rho
from locweak.eval.mmlu_eval import MMLUEvaluator
from locweak.locators.fidal_loc import FiDALLocator
from locweak.model_utils import (
    get_layer_module,
    get_mlp_down_proj_name,
    hidden,
    module_hook,
    subject_tokens,
    tokenize,
)
from locweak.phase4_utils import file_sha, fingerprint
from locweak.types import EditRequest, LocalizationResult


@pytest.fixture
def tiny():
    torch.manual_seed(14)
    torch.set_num_threads(2)
    tok = small_tokenizer()
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(tok),
            hidden_size=16,
            intermediate_size=24,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
        )
    ).eval()
    req = EditRequest(
        "test",
        "factual",
        "The capital of Spain is",
        "London",
        "Madrid",
        "Spain",
        ("Spain is",),
        (("Madrid is", "red"),),
    )
    return model, tok, req


def test_projection_and_gptj_fidal(tiny):
    llama, tok, req = tiny
    gptj = GPTJForCausalLM(
        GPTJConfig(vocab_size=len(tok), n_layer=2, n_embd=16, n_head=2, n_positions=64, rotary_dim=8)
    ).eval()
    gpt2 = GPT2LMHeadModel(GPT2Config(vocab_size=len(tok), n_layer=1, n_embd=16, n_head=2))
    for m, suffix, cls in [
        (llama, "down_proj", torch.nn.Linear),
        (gptj, "fc_out", torch.nn.Linear),
        (gpt2, "c_proj", Conv1D),
    ]:
        name = get_mlp_down_proj_name(m, 0)
        assert name.endswith("mlp." + suffix)
        assert isinstance(m.get_submodule(name), cls)
    r = FiDALLocator(steps=2, lr=1e-4, formula="eq4").locate(gptj, tok, req)
    scores = r.metadata["per_module_fisher"]
    key = max(scores, key=scores.get)
    assert all(r.per_layer_scores[l] == scores[f"{l}.fc_out"] for l in range(2))
    assert r.metadata["selected_modules"]["down@1"] == "fc_out"
    assert key == f"{r.metadata['eq4_picks']['all@1']}.{r.metadata['selected_modules']['all@1']}"


def dense_alphaedit_update(k, delta, P, l2):
    k = k[:, None]
    return torch.linalg.solve(P @ (k @ k.T) + l2 * torch.eye(len(k)), P @ k @ delta[None]).T


@pytest.mark.parametrize("rank", [0, 3, 8])
@pytest.mark.parametrize("conv", [False, True])
def test_woodbury(rank, conv):
    torch.manual_seed(3)
    U = torch.linalg.qr(torch.randn(8, 8)).Q[:, :rank]
    k, delta = torch.randn(8), torch.randn(5)
    module = Conv1D(5, 8) if conv else torch.nn.Linear(8, 5)
    original = module.weight.detach().clone()
    apply_projected_update(module, k, delta, U, 10.0)
    update = module.weight - original
    expected = dense_alphaedit_update(k, delta, U @ U.T, 10)
    error = ((update.T if conv else update) - expected).norm()
    if rank:
        assert error / expected.norm() < 1e-5
    else:
        assert torch.equal(module.weight, original)


def test_metrics():
    assert compute_empirical_h(1, 0.5, 1, 1) == 0.8
    assert compute_empirical_h(2, 1, 1, 1) == 1
    assert compute_empirical_h(1, -0.1, 1, 1) == 0
    for missing in (None, np.nan, np.inf):
        assert compute_empirical_h(0, 0, missing, 1) is None
    endpoints = [(1, 0, 1, 1), (0, 1, 1, 1)]
    assert (
        np.mean([compute_empirical_h(*v) for v in endpoints])
        == 0
        < compute_empirical_h(*np.mean(endpoints, 0))
    )
    assert retention_rate([True, False, True], [False, True, True]) == 0.5
    assert retention_rate([], []) is None
    with pytest.raises(ValueError):
        retention_rate([True], [])


def test_alpha_cache_and_edit(tiny, tmp_path):
    m, t, r = tiny
    editor = SingleLayerAlphaEditEditor(AlphaEditConfig(cov_cache_dir=str(tmp_path), v_num_grad_steps=2))
    calls = []
    with module_hook(m, lambda *_: calls.append(1)):
        cache = editor.w0_cache(m, t, r, [0, 1])
    assert len(calls) == 1
    for layer in (0, 1):
        keys, outputs = [], []
        module = m.get_submodule(get_mlp_down_proj_name(m, layer))
        for prompt in cache["prompts"]:
            pos = subject_tokens(t, prompt, r.subject)[-1]
            with (
                module_hook(module, lambda m, a, o: keys.append(a[0][0, pos].detach())),
                module_hook(
                    get_layer_module(m, layer), lambda m, a, o: outputs.append(hidden(o)[0, pos].detach())
                ),
            ):
                m(**tokenize(t, m, prompt))
        torch.testing.assert_close(cache["keys"][layer], (keys[0] + torch.stack(keys[1:]).mean(0)) / 2)
        torch.testing.assert_close(cache["layer_outputs"][layer], outputs[0])
    torch.save(torch.eye(24), tmp_path / "null_u_layer_0.pt")
    r = replace(r, metadata={"_w0_alphaedit_cache": cache})
    old = m.get_submodule(get_mlp_down_proj_name(m, 0)).weight.detach().clone()
    with editor.edit(m, t, r, LocalizationResult("test", (0,))) as record:
        assert record.delta_l2 > 0 and record.cost.backward_passes == 1
    assert record.weight_restored and torch.equal(m.get_submodule(get_mlp_down_proj_name(m, 0)).weight, old)
    assert record.config["adaptation"] == "single_layer_independent"


def test_covariance_mask_resume_and_integrity(tiny, tmp_path, monkeypatch):
    m, t, _ = tiny
    rows = [{"question": q, "choices": ["A", "B", "C", "D"]} for q in ("Spain", "The capital of Spain")]
    corpus = tmp_path / "corpus.json"
    corpus.write_text(json.dumps(rows))
    monkeypatch.setattr(covariance, "MMLU_CAL_PATH", corpus)
    path = covariance.build_or_load_cov_and_nullspace(m, t, "tiny", tmp_path, batch_size=2)
    captured = []
    with module_hook(
        m.get_submodule(get_mlp_down_proj_name(m, 0)), lambda m, a, o: captured.append(a[0].detach())
    ):
        for row in rows:
            m(**tokenize(t, m, row["question"] + " A B C D"))
    x = torch.cat([a[0] for a in captured])
    C = x.T @ x / len(x)
    chol = torch.load(path / "layer_0.pt")
    torch.testing.assert_close(chol @ chol.T, C + 0.01 * torch.eye(24))
    s = torch.load(path / "svd_s_layer_0.pt")
    torch.testing.assert_close(s, torch.linalg.svdvals(C))
    meta = json.loads((path / "metadata.json").read_text())["layers"]["0"]
    assert meta["num_real_tokens"] == len(x)
    assert meta["r_null"] == torch.load(path / "null_u_layer_0.pt").shape[1]
    with module_hook(m, lambda *_: pytest.fail("resume ran model")):
        covariance.build_or_load_cov_and_nullspace(m, t, "tiny", tmp_path, batch_size=2)
    (path / "svd_s_layer_0.pt").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Damaged"):
        covariance.build_or_load_cov_and_nullspace(m, t, "tiny", tmp_path, batch_size=2)


def test_prepared_panel_predictions(tiny):
    m, t, _ = tiny
    rows = [
        dict(id=str(i), question="Spain " * i + "is", choices=list("ABCD"), answer_idx=0) for i in range(8)
    ]
    baseline = MMLUEvaluator(rows, batch_size=1).evaluate(m, t)
    for i, r in enumerate(rows):
        r["answer_idx"] = (baseline[i]["prediction"] + i % 2) % 4
    panel = fast_eval.PreparedMMLUPanel(m, t, rows, batch_size=3)
    assert panel.base_correct_indices == [0, 2, 4, 6]
    with torch.no_grad():
        m.lm_head.weight.normal_()
    sequential = MMLUEvaluator(rows, batch_size=1).evaluate(m, t)
    predictions = {}
    for inputs, _, indices in panel.batches:
        scores = m(**inputs).logits[:, -1].float().log_softmax(-1)[:, panel.labels]
        predictions.update(zip(indices, scores.argmax(-1).tolist()))
    assert predictions == {i: sequential[i]["prediction"] for i in panel.base_correct_indices}
    retained = sum(sequential[i]["correct"] for i in panel.base_correct_indices)
    assert panel.evaluate_kr(m) == (retained / 4, 4, retained)


def test_factual_batched(tiny, monkeypatch):
    model, tok, req = tiny
    calls = []

    def generate(m, t, p, n, **opts):
        calls.append((p, n, opts))
        return ["London, England", "Londoner", "RED!"]

    monkeypatch.setattr(fast_eval, "generate_text", generate)
    result = fast_eval.evaluate_factual_batched(model, tok, req, [0])
    assert calls == [([req.prompt, "Spain is", "Madrid is"], 12, {"use_cache": True})]
    assert result == dict(eff=1, gen=0.0, loc=1.0, n_gen=1, n_loc_base_correct=1, n_loc_retained=1)


def test_journal_recovers_uncommitted_tail_and_rejects_stale_identity(tmp_path):
    identity = {"config": "fixed"}
    with journal(tmp_path, "scan", identity, ("id",), shard=0, shards=2) as (_, append):
        append({"id": 1})
    with (tmp_path / "scan_shard0of2.jsonl").open("ab") as f:
        f.write(b'{"id":')
    with journal(tmp_path, "scan", identity, ("id",), shard=0, shards=2) as (seen, append):
        assert seen == {(1,)}
        append({"id": 2})
    with journal(tmp_path, "scan", identity, ("id",), shard=1, shards=2) as (_, append):
        append({"id": 3})
    assert set(merged(tmp_path, "scan", ("id",))) == {(1,), (2,), (3,)}
    with pytest.raises(ValueError, match="Frozen"):
        with journal(tmp_path, "scan", {}, ("id",)):
            pass


def test_split_feasibility():
    reqs = {
        str(i): EditRequest(
            str(i),
            "factual",
            f"subject {i}?",
            subject=f"subject {i}",
            locality=((f"shared {i // 2}", "X"),),
            metadata={"relation_id": f"rel{i % 10}"},
        )
        for i in range(130)
    }
    ident = {i: identities(r) for i, r in reqs.items()}
    panels, audit = _allocate(list(reqs), ident, reqs)
    assert audit["distinct_subjects"] == 130
    assert {s: len(ids) for s, ids in panels.items()} == {
        "calibration": 20,
        "empirical": 50,
        "independent_eval": 50,
    }
    from collections import Counter

    assert set(Counter(reqs[i].metadata["relation_id"] for i in panels["empirical"]).values()) == {5}
    seen = set()
    for ids in panels.values():
        prompts = set.union(*(set(ident[i][1]) for i in ids))
        assert not (seen & prompts)
        seen.update(prompts)


def test_frozen_configs_and_swap(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"v_lr": 0.125}')
    assert alphaedit_config_for("llama3.1", tmp_path, path).v_lr == 0.125
    assert rome_config_for("gpt-j-6b", tmp_path).proxy_mom2_cache == str(tmp_path)
    y = np.eye(4)
    for g, n in [(np.zeros(4), 12), (np.array([1, 1, 2, 2]), 4)]:
        row = conditional_swap(y, np.arange(4), g, 500)
        assert row["delta_match"] == 1 and row["valid_swaps"] == n
    rows = [dict(p=p) for p in (0.05, 0.01, None)]
    holm(rows, "holm")
    assert [r["holm"] for r in rows] == [0.1, 0.03, None]
    assert np.isnan(row_rho(np.ones(4), np.arange(4)))


def _synthetic(root, monkeypatch):
    registry = PHASE7_MODELS
    monkeypatch.setattr(analysis, "PHASE7_MODELS", registry)
    splits = {
        s: [dict(id=f"{s}{i}", metadata={"relation_id": f"R{i // 5}"}) for i in range(n)]
        for s, n in (("empirical", 50), ("calibration", 20))
    }
    path = root / "splits.json"
    path.write_text(json.dumps(splits))

    # Simulate independent producers with real descriptor fingerprints and shard names.
    def publish(directory, stem, identity, rows, shards):
        directory.mkdir(exist_ok=True)
        (directory / (stem + ".identity.json")).write_text(json.dumps(identity))
        digest = fingerprint(identity)
        for j in range(shards):
            suffix = f"_shard{j}of{shards}" if shards > 1 else ""
            (directory / (stem + suffix + ".jsonl")).write_text(
                "".join(json.dumps(dict(**r, fingerprint=digest)) + "\n" for r in rows[j::shards])
            )

    base = dict(
        splits_sha256=file_sha(path),
        model={"checkpoint_identity": "synthetic"},
        cov_sha256="test",
        config_json_sha256=None,
    )
    for tag in registry:
        for name in ("ct", "wilke", "fidal", "lga"):
            rows = []
            for i, case in enumerate(splits["empirical"]):
                n = registry[tag].wilke_ceiling if name == "wilke" else registry[tag].depth
                p = i % n if name != "lga" else 1
                rows.append(
                    dict(
                        case_id=case["id"],
                        layer=p,
                        scores={l: -abs(l - p) for l in range(n)},
                        metadata=dict(
                            eq4_picks={"all@1": (p + i % 2) % 4}, selected_modules={"all@1": "fc_in"}
                        ),
                    )
                )
            publish(root / "locators", f"{tag}_empirical_{name}", base, rows, 2)
        for e, editor in enumerate(("rome", "alphaedit")):
            for split, cases in splits.items():
                rows = []
                for i, case in enumerate(cases):
                    for l in range(registry[tag].depth):
                        eff = int((i + l) % 5 != 0)
                        gen, loc, kr = (
                            0.4 + 0.2 * l / (registry[tag].depth - 1) + 0.1 * ((i + l + e) % 4),
                            1 - 0.25 * ((i - l - e) % 4),
                            1 - 0.05 * ((l + i) % 3),
                        )
                        rows.append(
                            dict(
                                case_id=case["id"],
                                layer=l,
                                relation_id=case["metadata"]["relation_id"],
                                weight_restored=True,
                                eff=eff,
                                gen=gen,
                                loc=loc,
                                kr=kr,
                                h_score=compute_empirical_h(eff, gen, loc, kr),
                                nll_gain=gen + loc,
                                kl_global=0.01 * (l + 1),
                                param_update_norm=float(l),
                            )
                        )
                publish(root / "scans", f"{tag}_{editor}_{split}", dict(**base, split=split), rows, 2)
                if split == "empirical" and editor == "rome" and tag == "gpt-j-6b":
                    probes = [
                        dict(
                            case_id=r["case_id"],
                            layer=r["layer"],
                            short_nll_gain=r["nll_gain"],
                            short_kl_global=r["kl_global"],
                            weight_restored=True,
                        )
                        for r in rows
                        if int(r["case_id"].removeprefix("empirical")) % 5 == 0
                    ]
                    publish(
                        root / "short_probes",
                        f"short_probe_{tag}_{editor}",
                        dict(**base, probe_steps=7),
                        probes,
                        1,
                    )
    return path


def test_analysis_end_to_end(tmp_path, monkeypatch):
    split = _synthetic(tmp_path, monkeypatch)
    one, two, three = analysis.analyze(tmp_path, split, draws=128)
    assert len(one["panels"]) == 6
    for key, r in one["panels"].items():
        assert len(r["policies"]) == 7
        regret = r["policies"]["wilke"]["regret"]
        assert (
            abs(regret["total"]["mean"] - regret["search_space"]["mean"] - regret["ranking"]["mean"]) < 1e-12
        )
        assert regret["search_space"]["mean"] > 0
        h = two["panels"][key]["headroom"]
        assert (
            h["model"]["h_score"]["mean"]
            <= h["relation"]["h_score"]["mean"]
            <= h["request"]["h_score"]["mean"]
        )
        swaps = two["panels"][key]["swaps"]
        for mode, n in (("global", 2450), ("within_relation", 200)):
            x = swaps[mode]["ct"]["h_score"]
            assert x["valid_swaps"] == n
            assert x["p"] <= x["p_holm_panel"] <= x["p_holm_family"] <= 1
        signal = three["panels"][key]
        assert signal["raw"]["ct"]["loc"]["n"] == 50
        assert signal["residualized"]["param_update_norm"]["loc"]["n"] == 0
        assert signal["drift"]["all"]["low_kl_high_local_damage"]["absolute_0.5"]["joint"]["count"] > 0
        assert signal["gain"]["successful"]["eff"]["within"]["mean"] is None
    assert three["panels"]["gpt-j-6b/rome"]["short_probe"]["short_nll_gain"]["loc"]["n"] == 10
    for d in three["editor_dependence"].values():
        assert d["transfer"]["rome_to_alphaedit"]["request"]["mean"] > 0
    for stem in ("fig_layer_profiles_and_picks", "fig_signal_correlations", "fig_editor_dependence"):
        assert (tmp_path / "figures" / (stem + ".pdf")).read_bytes().startswith(b"%PDF")
        assert (tmp_path / "figures" / (stem + ".png")).stat().st_size > 1000
    assert all(
        (tmp_path / name).stat().st_size
        for name in ("study1_summary.md", "study2_summary.md", "study3_summary.md", "master_summary.md")
    )


def test_loader_only_falls_back_for_unsupported_sdpa(tiny, monkeypatch, tmp_path):
    from locweak.empirical import config

    model, tok, _ = tiny
    spec = replace(PHASE7_MODELS["llama3.1"], depth=2, path=tmp_path)
    monkeypatch.setattr(config, "PHASE7_MODELS", {"tiny": spec})
    calls = []

    def load(path, **kwargs):
        assert path == tmp_path and kwargs["local_files_only"]
        assert kwargs["device_map"] == {"": 0} and kwargs["dtype"] == torch.bfloat16
        calls.append(kwargs["attn_implementation"])
        if calls[-1] == "sdpa":
            raise ValueError("model does not support SDPA")
        return model

    monkeypatch.setattr(config.AutoTokenizer, "from_pretrained", lambda *a, **kwargs: tok)
    monkeypatch.setattr(config.AutoModelForCausalLM, "from_pretrained", load)
    tok.pad_token = None
    loaded, tokenizer, meta = config.load_model_bf16("tiny")
    assert calls == ["sdpa", "eager"] and not loaded.training
    assert tokenizer.pad_token == tokenizer.eos_token
    assert meta["fallback_reason"] == "model does not support SDPA"

    def broken(*args, **kwargs):
        raise ValueError("invalid weight shape")

    monkeypatch.setattr(config.AutoModelForCausalLM, "from_pretrained", broken)
    with pytest.raises(ValueError, match="invalid weight shape"):
        config.load_model_bf16("tiny")


def test_screen_reasons_and_frozen_join(tiny, tmp_path, monkeypatch):
    from locweak.empirical import splits

    model, tok, _ = tiny
    raw = []
    for i in range(145):
        raw.append(
            dict(
                case_id=i,
                requested_rewrite=dict(
                    prompt="{} is",
                    relation_id=f"R{i % 10}",
                    subject=f"person {i}",
                    target_new={"str": "London"},
                    target_true={"str": "Madrid"},
                ),
                paraphrase_prompts=[f"another prompt {i}"],
                neighborhood_prompts=[f"neighbor {i}"],
            )
        )
    source = tmp_path / "source.json"
    source.write_text(json.dumps(raw))
    history = {}
    for k in splits.HISTORY:
        path = tmp_path / (k + ".json")
        # All subjects touched by the historical test. Dev excludes one, leaving fallback feasible.
        path.write_text(json.dumps({"ids": list(range(145)) if k == "test" else [0]}))
        history[k] = path
    monkeypatch.setattr(splits, "DATA_DIR", tmp_path / "phase7")
    monkeypatch.setattr(splits, "COUNTERFACT_PATH", source)
    monkeypatch.setattr(splits, "HISTORY", history)
    monkeypatch.setattr(splits, "load_model_bf16", lambda tag: (model, tok, dict(model_tag=tag)))
    monkeypatch.setattr(splits, "generate_text", lambda m, t, p, n, **opts: ["Madrid, Spain"] * len(p))
    with pytest.raises(ValueError, match="No feasible panels"):
        splits.prepare(list(PHASE7_MODELS), max_scan_candidates=100)
    assert json.loads((splits.DATA_DIR / "split_audit.json").read_text())["status"] == "insufficient_coverage"
    splits.prepare(list(PHASE7_MODELS))
    audit = json.loads((splits.DATA_DIR / "split_audit.json").read_text())
    assert audit["policy"] == "dev_only" and audit["attempts"]["all_history"]["distinct_subjects"] == 0
    assert audit["common_valid"] == 145 and audit["overlaps"]["empirical"]["test"]["subjects"] == 50
    assert not any(any(overlap.values()) for overlap in audit["between_splits"].values())
    reqs = splits.load_requests("empirical", "gpt-j-6b")
    assert len(reqs) == 50 and all(neighbors == [0] for _, neighbors in reqs)
    with pytest.raises(ValueError, match="only"):
        splits.load_requests("independent_eval", "gpt-j-6b")
    monkeypatch.setattr(splits, "load_model_bf16", lambda *_: pytest.fail("reloaded frozen split"))
    splits.prepare(list(PHASE7_MODELS))


@pytest.mark.parametrize("editor", ["rome", "alphaedit"])
def test_scan_resume_and_fixed_probe(tiny, tmp_path, monkeypatch, editor):
    from locweak.empirical import runner
    from locweak.locators.exact_kl_bank import (
        ExactReferenceKLCache,
        generate_r2_reference_bank,
    )

    m, t, r = tiny
    tag = "llama3.1"
    spec = replace(PHASE7_MODELS[tag], depth=2)
    monkeypatch.setattr(runner, "PHASE7_MODELS", {tag: spec})
    monkeypatch.setattr(runner, "DATA_DIR", tmp_path)
    monkeypatch.setattr(runner, "RESULTS_DIR", tmp_path)
    (tmp_path / "splits.json").write_text("{}")
    panel_path = tmp_path / "mmlu.json"
    rows = [dict(id=str(i), question="Spain is", choices=list("ABCD"), answer_idx=i) for i in range(4)]
    panel_path.write_text(json.dumps(rows))
    monkeypatch.setattr(runner, "MMLU_EVAL_PATH", panel_path)
    monkeypatch.setattr(fast_eval, "MMLU_EVAL_PATH", panel_path)
    r = replace(r, metadata={"relation_id": "r"})
    monkeypatch.setattr(runner, "load_requests", lambda *args: [(r, [0])])
    cov_dir = tmp_path / "cov_cache" / tag
    cov_dir.mkdir(parents=True)
    meta = dict(model=tag, layers={}, ridge=0.01, nullspace_threshold=0.02)
    for l in (0, 1):
        hashes = {}
        for prefix in ("layer", "null_u_layer"):
            path = cov_dir / f"{prefix}_{l}.pt"
            torch.save(torch.eye(24), path)
            hashes[path.name] = file_sha(path)
        meta["layers"][str(l)] = {"sha256": hashes}
    (cov_dir / "metadata.json").write_text(json.dumps(meta))
    cfg = tmp_path / "config.json"
    cfg.write_text('{"v_num_grad_steps": 2}')
    # Real 24-sequence bank and full-vocabulary KL; bypass the unrelated historical asset audit.
    bank = generate_r2_reference_bank("estimation_r2", 42)
    from locweak.locators.anchor_bank import bank_metadata

    bank.r2_hash = bank_metadata(bank, 42)["sha256"]
    bank.r2_audit = {"passed": True}
    monkeypatch.setattr(
        runner,
        "reference_cache",
        lambda m, t: ExactReferenceKLCache.build(m, t, bank, batch_size=24, keep_on_device=True),
    )
    args = (m, t, dict(model_tag=tag), editor, "empirical")
    runner.scan(*args, config_json=cfg)
    with module_hook(m, lambda *_: pytest.fail("completed scan recomputed a forward")):
        runner.scan(*args, config_json=cfg, shard_id=0, num_shards=2)
    data = merged(tmp_path / "scans", f"{tag}_{editor}_empirical", ("case_id", "layer"))
    assert len(data) == 2 and all(row["weight_restored"] for row in data.values())
    assert all(row["n_mmlu_base_correct"] == 1 for row in data.values())
    runner.scan(*args, config_json=cfg, probe_steps=7, n_cases=1)
    probes = merged(tmp_path / "short_probes", f"short_probe_{tag}_{editor}", ("case_id", "layer"))
    assert all(row["probe_steps"] == 7 and row["weight_restored"] for row in probes.values())
    cfg.write_text('{"v_num_grad_steps": 3}')
    with pytest.raises(ValueError, match="Frozen"):
        runner.scan(*args, config_json=cfg)
