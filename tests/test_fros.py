import pytest
import torch
from transformers import (
    GPTJConfig,
    GPTJForCausalLM,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from locweak.fros import response
from locweak.method_v9.trajectory import down
from locweak.weight_guard import WeightGuard


def tiny(arch):
    args = {"vocab_size": 53, "pad_token_id": 0}
    if arch == "gptj":
        return GPTJForCausalLM(
            GPTJConfig(
                n_embd=32,
                n_layer=3,
                n_head=4,
                rotary_dim=8,
                n_positions=64,
                attn_implementation="eager",
                **args,
            )
        )
    cls, config = (
        (LlamaForCausalLM, LlamaConfig)
        if arch == "llama"
        else (Qwen3ForCausalLM, Qwen3Config)
    )
    return cls(
        config(
            hidden_size=32,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=48,
            num_hidden_layers=3,
            max_position_embeddings=64,
            attn_implementation="sdpa",
            **args,
        )
    )


@pytest.mark.parametrize("arch", ["gptj", "llama", "qwen"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_full_jvp(arch, dtype):
    torch.manual_seed(114)
    model = tiny(arch).to(dtype).eval()
    native = model.config._attn_implementation
    ids = torch.tensor([[4, 8, 10, 14, 3, 0], [6, 2, 1, 0, 0, 0], [5, 4, 3, 2, 1, 6]])
    batch = response.Batch(
        {"input_ids": ids, "attention_mask": ids.ne(0), "use_cache": False},
        [0, 0, 1, 2, 2],
        [2, 3, 2, 3, 4],
        [2, 1, 2],
        torch.tensor([14, 3]),
    )
    module = down(model, 0)
    name = next(k for k, p in model.named_parameters() if p is module.weight)
    v = torch.randn(module.out_features, dtype=dtype)
    d = torch.randn(module.in_features, dtype=dtype)
    update = torch.outer(v, d)
    original = module.weight.detach().clone()
    primal, tangent = response.jvp(model, batch, 0, (v, d))
    _, dense = response.jvp(model, batch, 0, update)
    torch.testing.assert_close(tangent, dense, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(primal, response.logits(model, batch))
    assert tangent.shape == (5, 53)

    def central(h):
        with torch.no_grad(), WeightGuard(model, [name]) as guard:
            module.weight.copy_(original + h * update)
            z1 = response.logits(model, batch)
            module.weight.copy_(original - h * update)
            z2 = response.logits(model, batch)
        assert guard.weight_restored and torch.equal(
            original.view(torch.uint8), module.weight.view(torch.uint8)
        )
        return (z1 - z2) / (2 * h)

    # Richardson central differences; HF RMSNorm internally uses fp32 even in fp64.
    h = 0.01 * float(primal.norm() / tangent.norm())
    fd = (4 * central(h) - central(2 * h)) / 3
    error = float((fd - tangent).norm() / tangent.norm())
    assert error < 1e-4, error
    assert model.config._attn_implementation == native


def test_gptj_layer_norm_promoted_tangent():
    from torch.autograd import forward_ad

    from locweak.model_utils import module_hook

    torch.manual_seed(42)
    model = tiny("gptj").bfloat16().eval()
    batch = response.Batch(
        {"input_ids": torch.tensor([[1, 2, 3]]), "use_cache": False},
        [0],
        [2],
        [1],
        torch.tensor([4]),
    )
    base = response.logits(model, batch).float()
    delta = torch.randn_like(down(model, 0).weight).float()
    _, expected = response.jvp(model, batch, 0, delta)
    norms = [m for m in model.modules() if isinstance(m, torch.nn.LayerNorm)]
    promoted = []

    def simulate_cuda(module, args, out):
        p, t = forward_ad.unpack_dual(out)
        if t is not None:
            promoted.append(module)
            return forward_ad.make_dual(p, t.float())
        return out

    # Simulate the CUDA promotion before the JVP post-hook at both the
    # attention input and the final normalization before the LM head.
    with module_hook(norms[1], simulate_cuda), module_hook(norms[-1], simulate_cuda):
        primal, tangent = response.jvp(model, batch, 0, delta)
    assert promoted == [norms[1], norms[-1]]
    assert torch.equal(primal.float(), base)
    assert torch.equal(tangent, expected) and tangent.dtype == torch.bfloat16
    assert all(not m._forward_hooks for m in norms)


def example():
    from locweak.fros import probes, scores

    lengths = [2, 2, 2, 1, 1, 1, 1]
    panels = {k: [3, 4, 5, 6] for k in probes.PANELS}
    base = torch.zeros((sum(lengths), 40), dtype=torch.float64)
    base[:, 0] = 4
    base[0, 0] = 3
    base[6, 0] = 1
    y = torch.zeros(len(base), dtype=torch.long)
    actual = base.clone()
    actual[1, 39] = 10
    actual[-1, 1] = 5
    result = scores.measure(base, actual, actual, base, y, lengths, panels)
    return result, actual


def test_signed_formula_and_rival_reselection():
    from locweak.fros import probes, scores

    for x in (4.0, 0.0, -8.0):
        assert scores.radius(torch.tensor([9.0, x])) == x / 2
    assert scores.winner([8, 0, 4], [-2, -5, -2]) == 4
    with pytest.raises(FloatingPointError):
        scores.winner([0, 1], [0, float("nan")])
    result, real = example()
    row = result["step4"][probes.PRIMARY]
    assert row["R_real"] == result["proxy"]["FROS_Exact"] == -3
    assert row["no_bare"] == -0.5
    assert not row["negative_bottleneck"]
    assert result["proxy"]["FROS_Top32"] == -0.5
    assert result["proxy"]["FROS_FixedW0"] == -0.5
    assert result["rivals"]["max_missed"] == 10
    assert result["rivals"]["recall32"] == 9
    assert result["rivals"]["hit"] == 10
    assert result["errors"]["action"]["linf"] == 10
    assert result["errors"]["action"]["half_range"] == 5
    lp = real.log_softmax(-1)[:, 0]
    for name, val in (("MeanNegCE_real", lp), ("MeanProb_real", lp.exp())):
        expected = (val[:6].sum() / 2 + val[6:].sum()) / 7
        assert row[name] == pytest.approx(float(expected))
    b = real[-1].clone()
    b[1] = 0
    kl = (b.softmax(0) * (b.log_softmax(0) - real[-1].log_softmax(0))).sum()
    assert row["NegKL_real"] == pytest.approx(-float(kl) / 4)
    assert row["NegRMSDrift_real"] == -2.5
    e = scores.decomposition(*torch.randn(3, 7, 21))
    torch.testing.assert_close(e["action"] + e["propagation"], e["total"])


def test_boolean_gate():
    from types import SimpleNamespace

    from locweak.fros.probes import Audit, Probe, conflicts

    tok = SimpleNamespace(
        encode=lambda s, **kwargs: (
            [7]
            if s in ("Original phrase", "different token alias")
            else list(s.encode())
        )
    )
    a = Audit(
        tok,
        [
            {
                "id": "1",
                "subject": "Author",
                "generalization_prompts": ["Original phrase"],
                "locality": [("Other person created", "answer")],
                "metadata": {"relation_id": "P1"},
            }
        ],
    )
    for text, k in (
        ("ORIGINAL PHRASE!!", "string"),
        ("different token alias", "token"),
        ("A longer original phrase", "substring"),
    ):
        flags = a.flags(Probe(text, "X", "P2"))
        assert flags[k] and conflicts(flags)
        assert all(type(f) is bool for f in flags.values())
    for subject in ("Author", "Other Person"):
        assert a.flags(Probe("New wording", subject, "P1"))["entity_relation"]
    flags = a.flags(Probe("Original phrase", "Author", "P1"), "1")
    assert flags["own_fact"] and conflicts(flags, allow_target_fact=True)


@pytest.mark.parametrize("tag", ["gpt-j-6b", "llama3.1", "qwen3-8B"])
def test_pilot_audit_and_completion(tag):
    from transformers import AutoTokenizer

    from locweak.empirical.config import PHASE7_MODELS
    from locweak.fros import probes, protocol
    from locweak.model_utils import encode_completion

    tok = AutoTokenizer.from_pretrained(PHASE7_MODELS[tag].path, local_files_only=True)
    model = tiny("llama")
    audit = probes.Audit.full(tok)
    requests = probes.requests()
    assert tuple(r.id for r in requests) == protocol.PILOT20
    for req in requests:
        assert not req.generalization_prompts and not req.locality
        with pytest.raises(ValueError, match="insufficient audited"):
            probes.screened(req, audit)
        pos, rel, generic, info = probes.screened(req, audit, allow_positive_fact=True)
        assert len(pos) == len(set(pos)) == 3 and req.prompt == pos[0]
        assert info["official_prompts"] == 1440
        assert info["prohibited_overlap"] == 0
        for name, pool in info["pools"].items():
            selected = pool["selected_flags"]
            assert not any(selected[k] for k in ("string", "token", "substring"))
            if name == "eq":
                assert selected["own_fact"] == 2
            else:
                assert not any(selected.values())
        # Synthetic margins exercise order and threshold only. Both complete
        # candidate pools have passed the real tokenizer audit above.
        margins = {
            q: float(i % 2) for pool in (rel, generic) for i, q in enumerate(pool)
        }
        panels = probes.select(rel, generic, margins)
        for k, group in panels.items():
            pool = rel if k.startswith("RelMatch") else generic
            assert group == (pool[1:8:2] if k.endswith("Conf1") else pool[:4])
        batch = response.Batch.build(model, tok, req, pos, panels[probes.PRIMARY])
        ids, start = encode_completion(tok, model, req.prompt, req.target)
        n = ids.size(1) - start
        assert batch.cols[:n] == list(range(start - 1, ids.size(1) - 1))
        assert torch.equal(batch.positive_ids[:n], ids[0, start:])
        assert batch.lengths == [n] * 3 + [1] * 4


def test_stats_and_cluster_inference():
    import numpy as np

    from locweak.fros.statistics import association, auc, holm, loso, paired

    x = np.array([[1, 2, 3], [2, 1, 4], [4, 5, 6]], float)
    np.testing.assert_allclose(loso(x)[0], x[0] - x[1:].mean(0))
    assert association(loso(x), -loso(x))["rho"][0] == pytest.approx(-1)
    assert association(x, -x)["tau_b"][0] == pytest.approx(-1)
    assert auc([1, 1, 0], [0, 1, 0]) == 0.75
    assert np.isnan(auc([0, 1], [1, 1]))
    assert holm({"x": 0.01, "y": 0.04, "z": 0.03}) == {"x": 0.03, "y": 0.06, "z": 0.06}
    a = paired(x)
    assert a == paired(x)
    np.testing.assert_allclose(paired([x[0], -x[0]])["ci95"], [0, 0])


def test_pairing_and_resume(tmp_path, monkeypatch):
    from locweak.fros import protocol as p

    monkeypatch.setattr(p, "OUT", tmp_path)
    assert sum(len(p.canonical(t)) for t in p.TAGS) == 1080
    tag = p.TAGS[0]
    key = ("rome", "677", 0)
    ref = p.canonical(tag)[key]
    row = dict(
        tag=tag,
        editor=key[0],
        case_id=key[1],
        layer=key[2],
        signature=p.signature(tag),
        source=ref["fingerprint"],
        **p.identity(tag, key[0], 0),
        **{k: ref[k] for k in ("weight_restored", "nll_after", "param_update_norm")},
    )
    assert not p.mismatches(row, ref)
    for k, v in (
        ("model", {}),
        ("config", "bad"),
        ("source", "bad"),
        ("weight_restored", False),
        ("nll_after", 99),
        ("param_update_norm", 0),
    ):
        assert p.mismatches({**row, k: v}, ref) == [k]
    p.commit(tag, {key: row})
    assert p.read(tag) == {key: row}
    p.commit(tag, {key: dict(row, signature="bad")})
    with pytest.raises(ValueError, match="stale"):
        p.read(tag)


@pytest.mark.parametrize("tag", ["gpt-j-6b", "llama3.1", "qwen3-8B"])
def test_r6_bare_reprojection(tag):
    import json

    import numpy as np

    from locweak.method_v9 import data
    from locweak.method_v12 import r6_runner as r6
    from locweak.method_v12 import r6_surrogate as lds

    with np.load(r6.OUT / tag / "677.npz", allow_pickle=False) as a:
        meta = json.loads(str(a["meta"]))
        assert all(meta[k] == v for k, v in r6.stamp(tag).items())
        assert meta["kinds"][0] == "edit"
        for i, e in enumerate(data.EDITORS):
            train = lds.Training(
                **{
                    k.split(".")[1]: torch.from_numpy(a[k])
                    for k in a.files
                    if k.startswith(e + ".")
                }
            )
            v, s = lds.rollout(train, data.load_hparams(tag, e), e, horizon=20)
            assert np.array_equal(s.numpy(), a["stop"][i])
            expected = torch.from_numpy(a["margins"][i, :, :, 0])
            deriv = torch.from_numpy(a["deriv"][i, :, 0])
            for values, tol in ((torch.from_numpy(a["v"][i]), 1e-5), (v, 1e-4)):
                projected = torch.from_numpy(a["m0"])[0] + torch.einsum(
                    "ld,tld->tl", deriv, values
                )
                assert lds.relative_error(projected, expected) < tol


def test_report_synthetic_panel():
    import json

    import numpy as np

    from locweak.fros import evaluate as ev

    rng = np.random.default_rng(42)
    row, _ = example()
    cells = {}
    for cell in ev.CELLS:
        grid = []
        for i in ev.PILOT20:
            group = []
            for layer in ev.layers(cell[0]):
                score = float(rng.normal())
                row4 = {
                    name: dict(
                        s, R_real=score, MeanProb_real=score, MeanNegCE_real=score
                    )
                    for name, s in row["step4"].items()
                }
                group.append(
                    dict(
                        row,
                        case_id=i,
                        layer=layer,
                        probe={"audit": {}},
                        step4=row4,
                        timing=dict.fromkeys(
                            ["forecast", "base", "proxy", "edit", "diagnosis"], 1.0
                        ),
                        proxy=dict.fromkeys(ev.PROXIES, score),
                        v_norm=rng.random(),
                        relative_norm=rng.random(),
                        Eff=int(score > 0),
                        Gen=rng.random(),
                        Loc=rng.random(),
                        KR=1.0,
                        H=rng.random(),
                    )
                )
            grid.append(group)
        cells[cell] = grid
    doc = ev.clean(ev.report(cells))
    assert doc["paired"] == 1080 and "Step 5" in ev.markdown(doc)
    assert doc["tables"]["Macro"]["fidelity"][ev.EXACT]["loso_rho"] == pytest.approx(
        1.0
    )
    assert len(doc["swap"]) == 8
    assert len(json.dumps(doc, allow_nan=False)) < 2_000_000
    # Reproduce the observed missingness on the complete synthetic grid.
    diagnostic = "RelMatch-Conf1"
    for (tag, _), grid in cells.items():
        for group in grid:
            case = group[0]["case_id"]
            if case == "19026" or (
                tag == "gpt-j-6b"
                and case in {"13923", "20805", "14055", "14877", "11046"}
            ):
                for r in group:
                    r["step4"][diagnostic] = None
    partial = ev.clean(ev.report(cells))
    assert partial["paired"] == 1080
    assert partial["coverage"]["Macro"][ev.PRIMARY]["n_instances"] == 120
    assert partial["coverage"]["Macro"][diagnostic]["n_instances"] == 104
    assert partial["coverage"]["Macro"][diagnostic]["n_subjects"] == 19
    assert partial["coverage"]["Macro"][diagnostic]["n_subjects_all_cells"] == 14
    assert partial["top_H"][diagnostic]["n"] == [14, 14, 19, 19, 19, 19]
    assert "14/20" in ev.markdown(partial)
    assert partial["gates"] == doc["gates"]
    assert partial["tables"]["Macro"]["fidelity"] == doc["tables"]["Macro"]["fidelity"]
    # LOSO must agree with running on the valid subset alone.
    cell = ev.CELLS[0]
    subset = [g for g in cells[cell] if g[0]["step4"][diagnostic] is not None]
    expected = ev.cell_stats(cell, subset, subset)["selection"][diagnostic]
    actual = partial["tables"]["/".join(cell)]["selection"][diagnostic]
    for metric in ("H", "H_loso_rho", "H_loso_auc"):
        assert actual[metric] == pytest.approx(np.nanmean(expected[metric]))


@pytest.mark.parametrize("arch", ["gptj", "llama", "qwen"])
@pytest.mark.parametrize("name", ["rome", "alphaedit"])
def test_native_edit_bf16_pipeline(tmp_path, arch, name):
    """Tiny native BF16 editors, multi-token synthetic target and both JVPs."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    from locweak.editors.rome_editor import ROMEConfig, ROMEEditor
    from locweak.empirical.alphaedit_editor import (
        AlphaEditConfig,
        SingleLayerAlphaEditEditor,
    )
    from locweak.fros import probes, runner, scores
    from locweak.method_v9.trajectory import extract_editor_dual
    from locweak.types import EditRequest

    torch.manual_seed(42)
    m = tiny(arch).bfloat16().eval()
    vocab = {
        w: i
        for i, w in enumerate(
            [
                "PAD",
                "UNK",
                "The",
                "city",
                "of",
                "Test",
                "is",
                "in",
                "New",
                "York",
                "a",
                "place",
            ]
        )
    }
    backend = Tokenizer(WordLevel(vocab, unk_token="UNK"))
    backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend, pad_token="PAD", unk_token="UNK"
    )
    req = EditRequest("mock", "counterfact", "Test is in", "New York", subject="Test")
    batch = response.Batch.build(
        m,
        tok,
        req,
        [req.prompt, "The city of Test is in", "Test city is in"],
        ["a", "The city", "New", "York"],
    )
    assert batch.lengths == [2, 2, 2, 1, 1, 1, 1]
    assert batch.positive_ids.tolist() == [8, 9] * 3
    assert batch.cols[:2] == [2, 3]
    w = down(m, 0).weight
    before = w.detach().clone()
    base = response.logits(m, batch).float()
    if name == "rome":
        torch.save(torch.eye(w.size(1)), tmp_path / "layer_0.pt")
        editor = ROMEEditor(
            ROMEConfig(mom2_adjustment=True, proxy_mom2_cache=str(tmp_path))
        )
    else:
        torch.save(torch.eye(w.size(1)), tmp_path / "null_u_layer_0.pt")
        editor = SingleLayerAlphaEditEditor(
            AlphaEditConfig(cov_cache_dir=str(tmp_path))
        )
    cache, v, stops = runner.forecast(m, tok, req, name, editor.hparams)
    assert 0 <= int(stops[0]) <= 20
    d = extract_editor_dual(m, tok, req, 0, name, editor.hparams, cache)
    _, forecast = response.jvp(m, batch, 0, (v[0], d))
    real, delta, info = runner.replay(m, tok, req, editor, 0, batch)
    assert info["weight_restored"] and torch.equal(
        w.view(torch.uint8), before.view(torch.uint8)
    )
    assert info["param_update_norm"] == pytest.approx(float(delta.norm()), rel=1e-5)
    primal, linear = response.jvp(m, batch, 0, delta)
    assert torch.equal(primal.float(), base)
    labels = torch.cat([batch.positive_ids, base[-4:].argmax(-1)])
    results = scores.measure(
        base,
        real,
        base + forecast,
        base + linear,
        labels,
        batch.lengths,
        {k: [3, 4, 5, 6] for k in probes.PANELS},
    )
    assert results["rivals"]["n"] == 10


def test_failure_report_blocks_join(monkeypatch, tmp_path):
    import json

    from locweak.fros import evaluate as ev
    from locweak.fros import protocol

    monkeypatch.setattr(protocol, "OUT", tmp_path)
    monkeypatch.setattr(ev, "OUT", tmp_path)
    tag = ev.TAGS[0]
    key = ("rome", "677", 0)
    bad = {
        "tag": tag,
        "case_id": "677",
        "editor": "rome",
        "layer": 0,
        "failure": "pairing",
        "fields": ["nll_after"],
        "signature": protocol.signature(tag),
    }
    protocol.commit(tag, {key: bad})
    with pytest.raises(SystemExit, match="Quarantined"):
        ev.main()
    doc = json.loads((tmp_path / "report_step4_5.json").read_text())
    assert len(doc["failures"]) == 1080 and "tables" not in doc
    assert sum(f["reason"] == "pairing" for f in doc["failures"]) == 1


def test_nonfinite_failure():
    from locweak.fros import scores

    z = torch.zeros(7, 40)
    pred = z.clone()
    pred[0, 2] = torch.nan
    with pytest.raises(FloatingPointError):
        scores.measure(z, z, pred, z, torch.zeros(7, dtype=torch.long), [1] * 7, {})


def test_optional_confidence_panels(monkeypatch):
    from locweak.fros import probes, scores

    rel, generic = list("abcde"), list("fghij")
    margins = dict.fromkeys(rel + generic, 0.999)
    for left, right in ((rel[:3], generic), (rel, generic[:3])):
        with pytest.raises(ValueError, match="Unfiltered"):
            probes.select(left, right, margins)
    empty = probes.select(rel, generic, margins)
    assert empty["RelMatch-Conf1"] is empty["Generic-Conf1"] is None
    margins.update(dict.fromkeys("abcfghij", 1.0))

    def build(model, tok, req, positive, negative):
        return response.Batch(
            {"negative": negative},
            [],
            [],
            [1] * (3 + len(negative)),
            torch.tensor([0, 0, 0]),
        )

    def logits(model, batch):
        z = torch.zeros(len(batch.lengths), 40)
        z[3:, 2] = torch.tensor([margins[q] for q in batch.inputs["negative"]])
        return z

    monkeypatch.setattr(response.Batch, "build", build)
    monkeypatch.setattr(response, "logits", logits)
    _, base, y, meta = response.prepare(
        None, None, None, (["bare", "eq1", "eq2"], rel, generic, {})
    )
    assert meta["n_avail"]["RelMatch-Conf1"] == 3
    assert meta["n_avail"]["Generic-Conf1"] == 5
    assert meta["panels"]["RelMatch-Conf1"] is None
    assert meta["panels"]["Generic-Conf1"] == meta["panels"]["Generic-Unfiltered"]
    assert meta["prompts"][3:] == rel[:4] + generic[:4]
    assert y[3:].tolist() == [2] * 8
    result = scores.measure(base, base, base, base, y, meta["lengths"], meta["panels"])
    assert result["step4"]["RelMatch-Conf1"] is None
    for name in (probes.PRIMARY, "Generic-Unfiltered", "Generic-Conf1"):
        assert result["step4"][name]["no_bare"] == 0
    assert result["proxy"]["FROS_Exact"] == result["pos_only"] == 0
    assert result["rivals"]["n"] == 7 and result["errors"]["total"]["linf"] == 0


@pytest.mark.parametrize("arch", ["gptj", "llama", "qwen"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_nonlinear_injection(arch, dtype):
    from locweak.fros import nonlinear as nl
    from locweak.fros import scores

    torch.manual_seed(114)
    model = tiny(arch).to(dtype).eval()
    native = model.config._attn_implementation
    ids = torch.tensor([[4, 8, 10, 14, 3, 0], [6, 2, 1, 0, 0, 0], [5, 4, 3, 2, 1, 6]])
    batch = response.Batch(
        {"input_ids": ids, "attention_mask": ids.ne(0), "use_cache": False},
        [0, 0, 1, 2, 2],
        [2, 3, 2, 3, 4],
        [2, 1, 1],
        torch.tensor([14, 3]),
        [0, 1, 4, 2],
    )
    module = down(model, 0)
    v = torch.randn(module.out_features) * 0.25
    d = torch.randn(module.in_features) * 0.25
    before = module.weight.detach().clone()
    base = response.logits(model, batch).float()
    y = base.argmax(-1)
    injected = nl.inject(model, batch, 0, v, d).float()
    assert not torch.equal(base, injected)
    margins = scores.margins(injected, y)[0]
    diff = nl.explicit_check(model, batch, 0, v, d, y, margins)
    assert not module._forward_hooks and model.config._attn_implementation == native
    assert torch.equal(before, module.weight)
    with torch.no_grad(), WeightGuard(module, ["weight"]) as guard:
        module.weight.copy_(before.float() + torch.outer(v, d))
        dense = response.logits(model, batch).float()
    assert guard.weight_restored
    assert diff == float((scores.margins(dense, y)[0] - margins).abs().max())
    # BF16 rounds the dense sum before the matmul and the replay after it.
    tol = 0.01 if dtype == torch.bfloat16 else 1e-6
    torch.testing.assert_close(injected, dense, rtol=0, atol=tol)
    assert torch.equal(base, response.logits(model, batch).float())


def test_nonlinear_frozen_inputs_and_panels():
    from locweak.fros import nonlinear as nl

    result, logits = example()
    labels = torch.zeros(len(logits), dtype=torch.long)
    lengths = [2, 2, 2, 1, 1, 1, 1]
    meta = {
        "labels": labels.tolist(),
        "compact": False,
        "lengths": lengths,
        "panels": {k: [3, 4, 5, 6] for k in nl.PANELS},
    }
    meta["panels"]["RelMatch-Conf1"] = None
    batch = response.Batch({}, [], [], lengths, labels[:6], list(range(len(logits))))
    saved = dict(result, probe=meta, v_norm=3.0, stop=4, case_id="test", layer=0)
    base = torch.zeros_like(logits)
    base[:, 0] = torch.tensor(result["tokens"]["m0"])
    nl.check_base(batch, base, labels, meta, saved)
    base[1, 0] += 1e-9
    with pytest.raises(ValueError, match="m0"):
        nl.check_base(batch, base, labels, meta, saved)
    batch.take = None
    with pytest.raises(ValueError, match="Padded"):
        nl.check_base(batch, base, labels, meta, saved)
    nl.check_forecast(saved, 3.0, 4)
    for norm, stop in ((3.00000001, 4), (3.0, 5)):
        with pytest.raises(ValueError, match="forecast"):
            nl.check_forecast(saved, norm, stop)

    margins = result["tokens"]["real"]
    values = nl.panel_scores(margins, meta)
    assert values[nl.NL] == values[nl.POS] == -3
    assert values[nl.NO_BARE] == -0.5
    assert values["FROS_NL_RelMatch-Conf1"] is None
    margins[-1] = -12
    values = nl.panel_scores(margins, meta)
    assert values[nl.POS] == -3
    assert values[nl.NL] == values[nl.NO_BARE] == -6


def test_nonlinear_offline_join_and_report(tmp_path, monkeypatch):
    """An identity proxy on the frozen token grid must recover every R_real pick."""
    import json

    from locweak.fros import nonlinear as nl
    from locweak.fros import protocol

    monkeypatch.setattr(nl, "OUT", tmp_path)
    for tag in nl.TAGS:
        (tmp_path / f"{tag}.jsonl").symlink_to(protocol.OUT / f"{tag}.jsonl")
        stamp = nl.stamp(tag)
        sampled = nl.sample(tag)
        with (tmp_path / f"nl_{tag}.jsonl").open("w") as stream:
            for key, r in protocol.read(tag).items():
                row = {
                    k: r[k]
                    for k in ("tag", "case_id", "layer", "editor", "stop", "v_norm")
                }
                margins = r["tokens"]["real"]
                row.update(
                    margins=margins,
                    rivals=r["tokens"]["rr"],
                    signature=stamp,
                    proxy=nl.panel_scores(margins, r["probe"]),
                    timing={"base": 1, "setup": 2, "dual": 3, "nl_forward": 4},
                )
                if key == sampled:
                    row["max_abs_margin_diff"] = 0.0
                stream.write(json.dumps(row) + "\n")
    doc = nl.report(*nl.load())
    assert (doc["paired"], doc["instances"]) == (1080, 120)
    assert set(doc["explicit_checks"]) == set(nl.TAGS)
    macro = doc["tables"]["Macro"]
    table = macro["selection"]
    assert table[nl.NL] == table["R_real"]
    assert table["FROS_NL_RelMatch-Conf1"]["n"] == 104
    assert table["FROS_Exact"]["H"] == pytest.approx(0.59025, abs=1e-5)
    assert macro["fidelity"]["FROS_Exact"]["loso_rho"] == pytest.approx(
        0.048561, abs=1e-6
    )
    assert macro["fidelity"][nl.NL]["loso_rho"] == pytest.approx(1)
    assert macro["fidelity"][nl.NL]["margin_regret"] == 0
    assert doc["comparisons"]["H"][nl.NL]["R_real"]["ci95"] == [0, 0]
    assert doc["comparisons"]["H"]["FROS_NL_RelMatch-Conf1"][nl.FIXED]["n"] == [
        14,
        14,
        19,
        19,
        19,
        19,
    ]
    assert doc["negative"][nl.NL] == doc["negative"]["R_real"]
    assert doc["picks"][nl.NL]["Q1"] == 59
    assert doc["picks"][nl.NL]["Loc=0"] == 8
    assert doc["pooled_errors"]["FROS_Exact Q1"]["mae"] == pytest.approx(
        34.1, abs=0.001
    )
    assert doc["pooled_errors"]["FROS_NL Q1"]["mae"] == 0
    assert doc["rival_switching"][nl.NL]["switch_hit"] == 1
    assert doc["timing"]["JR"] == {
        "base": 1,
        "forecast": 23,
        "nl_forward": 28,
        "total_pre_edit": 52,
    }
    assert len(doc["swap"]["excl_LA"]["H"]["n"]) == 5
    assert "Advance F-ROS-NL" in nl.markdown(doc)
    json.dumps(doc, allow_nan=False)
    tests = doc["decision"]["tests"]
    tests["gain_over_linear"]["ci95"][0] = 0
    assert "retire" in nl.decision(table, tests)["verdict"]
    with (tmp_path / f"nl_{nl.TAGS[0]}.jsonl").open("w") as stream:
        stream.write("")
    with pytest.raises(ValueError, match="endpoint set"):
        nl.load()
