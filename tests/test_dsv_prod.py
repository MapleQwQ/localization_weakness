"""Exercise the isolated selector, real tiny writes, offline reconstruction and restart path."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from test_method_v12_r8_step6 import ARCH, TEMPLATES, snapshot, tiny, verify

from locweak.dsv_prod import adapters as ds
from locweak.dsv_prod import core, rank_one
from locweak.dsv_prod import covariance as cov
from locweak.dsv_prod import editors as ed
from locweak.dsv_prod.bank import PRESERVATION
from locweak.dsv_prod.registry import FRESH20, PHASE, TAGS, development
from locweak.dsv_prod.verify_dev100 import analyze


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def small(tag, dtype=torch.float32):
    model, tok, req, _, _ = tiny(tag)
    model.to(dtype)
    # Scale the absolute NSE gate to the residual norms of a 24-dimensional random backbone.
    configs = {
        e: replace(
            ed.config(tag, e),
            start=1,
            width=2 if e in ("NSE", "PMET", "MEMIT") else 1,
            lower_bound=0.0,
            fit_steps=4,
            v_num_grad_steps=5,
        )
        for e in ed.EDITORS
    }
    moments = [cov.Moment.build(torch.eye(48) * 1e-6, keep=True)] * 4
    return model, tok, req, configs, moments


@pytest.mark.parametrize("tag", ARCH)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("target", ["London red", "London red blue"])
def test_multitoken(tag, dtype, target):
    model, tok, req, configs, moments = small(tag, dtype)
    req = replace(req, target=target)
    before = snapshot(model)
    bg = ed.block_data(model, tok, PRESERVATION, range(4))
    bank = ds.capture_bank(model, tok, configs)
    plan = ed.kn_plan(model, tok, req, configs["KN"])
    ids, start = ed.encode_completion(tok, model, req.prompt, req.target)
    w = model.get_input_embeddings().weight.float()
    assert len(plan["original_tokens"]) == len(target.split()) == ids.size(1) - start
    torch.testing.assert_close(
        ed.kn_vector(model, tok, req, plan), w[ids[0, start:]].sum(0) - w[plan["original_tokens"]].sum(0)
    )
    rows = ds.locate(model, tok, req, configs, bank, moments, TEMPLATES, bg, plan)
    verify(model, before)
    for e, hp in configs.items():
        row = rows[e]
        assert row["status"] == "ok", (tag, dtype, e, row)
        p = row["anchor"]
        assert np.isfinite(row["scores"][p]) and len(row["scores"]) == 5 - hp.width
        assert set(row["ablations"]) == set(core.ABLATIONS)
        with ed.edit(
            model, tok, req, e, p, hp, moments=moments, plan=plan, contexts=TEMPLATES, preservation=bg
        ) as guard:
            assert guard.delta_l2 > 0, e
        assert guard.weight_restored
        verify(model, before)


def test_contract_and_physical_order():
    phi = np.ones((11, 3))
    phi[0] = [-4, -3, -2]
    phi[2, 0] = np.nan
    phi[4, 1] = -1
    a, sigma, g = np.ones((3, len(phi)))
    a[3], a[5], a[9] = 100, np.inf, 100
    sigma[6:8] = [1e-12, 0]
    g[8] = -np.inf
    sigma[10] = -2
    result = core.score_dsv(a, phi, sigma, g)
    np.testing.assert_allclose(
        result.scores, [np.sqrt(2), 1, np.nan, 0, np.nan, np.nan, np.nan, np.nan, np.nan, 0, np.nan]
    )
    assert result.anchor == 0 and result.S[0] == 2
    assert np.isnan(result.R[4])
    assert core.score_dsv([2, 2], phi[:2], [1, 1], [1, 0.5]).scores[1] == 1
    assert core.score_dsv([1, 1], phi[1:2].repeat(2, 0), [1, 1], [1, 1]).anchor == 0
    assert core.score_dsv([1], phi[1:2], [1], [1]).scores[0] == 0
    assert core.score_dsv([], np.empty((0, 3)), [], []).anchor is None
    row = core.profile(a, phi, sigma * 0, g)
    assert row["status"] == "no_valid_placement" and row["anchor"] is None
    assert row["scores"] == [None] * 11 and "null" in json.dumps(row, allow_nan=False)
    with pytest.raises(ValueError):
        core.score_dsv(a, phi[:, :2], sigma, g)


def test_registered_parity():
    from locweak.method_v12.r5_rtep import adjacency
    from locweak.method_v12.r8_evaluate import dsv

    report = analyze()
    for k, ids in report["ids"].items():
        registered = json.loads((PHASE / f"r6_blind/{k}/report_r6_blind.json").read_text())["ids"]
        assert list(ids) == registered
    assert set(FRESH20) < set(report["ids"]["dev100"])
    summary = report["panels"]["dev100"]
    assert summary["macro"]["DSV"]["h_score"] == 0.6700000506543989
    assert summary["macro"]["DSV"]["vs_sf"]["delta_H"] == 0.025846633365164958
    assert [round(summary[e]["DSV"]["h_score"], 5) for e in ("ROME", "AlphaEdit")] == [0.68038, 0.65962]
    for k, expected in zip(("pilot20", "fresh20", "rep60"), (0.03411, 0.01843, 0.02557), strict=True):
        assert round(report["panels"][k]["macro"]["DSV"]["vs_sf"]["delta_H"], 5) == expected
    rng = np.random.default_rng(82)
    for n in range(1, 45):
        phi, sigma = rng.normal(size=(n, 3)), rng.random(n)
        g = rng.random(n)
        sigma[::4] = 0
        result = core.score_dsv(abs(phi[:, 0]), phi, sigma, g)
        np.testing.assert_array_equal(result.scores, dsv(phi, sigma, g))
        np.testing.assert_array_equal(result.scores, adjacency(result.R))


def test_missing_and_normalized_subject():
    model, tok, req, configs, moments = small(TAGS[0])
    assert core.locate_subject_last(tok, "Capital   OF Spain", "capital of") == 1
    assert core.locate_subject_last(tok, "Spain is Spain", "Spain") == 2
    req = replace(req, subject="missing")
    assert core.locate_subject_last(tok, req.prompt, req.subject) is None
    rows = ds.locate(model, tok, req, configs, None, moments, TEMPLATES, None)
    assert all(r == {"anchor": None, "status": "unsupported_missing_subject"} for r in rows.values())


@pytest.mark.parametrize("name", ["ROME", "AlphaEdit"])
def test_rank_one_live(tmp_path, name):
    from locweak.editors.rome_editor import ROMEConfig
    from locweak.empirical.alphaedit_editor import AlphaEditConfig

    model, tok, req, _, _ = small(TAGS[1], torch.bfloat16)
    for i in range(4):
        torch.save(torch.eye(48), tmp_path / f"null_u_layer_{i}.pt")
    hp = ROMEConfig() if name == "ROME" else AlphaEditConfig(cov_cache_dir=str(tmp_path))
    before = snapshot(model)
    row = rank_one.locate(model, tok, replace(req, target="London red blue"), name, hp)
    assert row["status"] == "ok" and len(row["scores"]) == 4
    verify(model, before)


def test_ragged_offsets_and_pmet_means():
    batch = [(torch.arange(n + 3)[None], 3) for n in (2, 3, 1)]
    lengths, owners, cols, first, weights = ds.layout(batch)
    assert owners == [0, 0, 1, 1, 1, 2] and cols == [2, 3, 2, 3, 4, 2] and first == [0, 2, 5]
    np.testing.assert_allclose(weights, [1 / 6, 1 / 6, 1 / 9, 1 / 9, 1 / 9, 1 / 3])
    lp = torch.randn(4, 7, 8)
    lp[..., -1] = 1000
    nll, best = ds.prompt_means(lp, lengths)
    for b, (j, n) in enumerate(zip(first, lengths, strict=True)):
        torch.testing.assert_close(nll[:, b], -lp[:, j : j + n, 0].mean(-1))
        torch.testing.assert_close(best[:, b], lp[:, j : j + n, :-1].max(-1).values.mean(-1))


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires explicit GPU run"),
        ),
    ],
)
def test_inverse_parity(device):
    torch.manual_seed(44)
    hp = ed.config(TAGS[0], "MEMIT")
    raw = torch.randn(64, 64)
    raw = raw @ raw.T + torch.eye(64) * 0.1
    moment = cov.Moment.build(raw.to(device), keep=True)
    assert moment.inverse.device.type == device and moment.inverse.dtype == torch.float32
    c = raw.double() + torch.eye(64, dtype=torch.double) * moment.accepted_jitter
    for mass in (1.0, 0.8):
        for _ in range(10):
            values, refs = [], []
            for k in torch.randn(8, 64):
                d, q = cov.dual(moment, k.to(device), replace(hp, mass=mass))
                mask = cov.nse_mask(k, mass)
                v = torch.zeros_like(k, dtype=torch.double)
                v[mask] = torch.cholesky_solve(
                    k[mask, None].double(), torch.linalg.cholesky(c[mask][:, mask])
                )[:, 0]
                q0 = v @ k.double()
                d0 = v / (hp.mom2 + q0)
                assert abs(q.cpu() / q0 - 1) < 1e-4
                assert (d.cpu() - d0).norm() / d0.norm() < 1e-4
                values.append(d.cpu().double())
                refs.append(d0)
            x = torch.randn(8, 3, 64).double() * 0.1 + torch.randn(8, 1, 64).double()

            def pick(vectors, x=x):
                phi = torch.einsum("lqd,ld->lq", x, torch.stack(vectors)).numpy()
                return core.score_dsv(abs(phi[:, 0]), phi, np.ones(8), np.ones(8)).anchor

            assert pick(values) == pick(refs) is not None


def test_accepted_jitter_persistence(tmp_path):
    tag = TAGS[0]
    model, _, _, _, _ = small(tag)
    root = tmp_path / tag
    root.mkdir()
    meta = {
        "version": 1,
        "model": tag,
        "checkpoint": {},
        "dtype": str(model.dtype),
        "depth": 4,
        "corpus_sha256": cov.CORPUS_HASH,
        "batch_size": 16,
        "max_length": 256,
        "layers": {},
    }
    raw = torch.eye(48)
    raw[0, 0] = -5e-5
    for i in range(4):
        path = root / f"layer_{i}.pt"
        torch.save(raw[tuple(torch.tril_indices(48, 48))], path)
        meta["layers"][str(i)] = {"sha256": cov.checksum(path), "jitter": 0.0}
    (root / "metadata.json").write_text(json.dumps(meta))
    moments, record = cov.load_moments(model, tag, {}, tmp_path, tmp_path / "cov_meta")
    assert json.loads((tmp_path / f"cov_meta/{tag}.json").read_text()) == record
    for i, moment in enumerate(moments):
        layer = record["layers"][str(i)]
        assert layer["accepted_jitter_ratio"] == 1e-4
        assert layer["accepted_jitter"] == raw.diagonal().double().mean().item() * 1e-4
        torch.testing.assert_close(moment.raw, raw)


@pytest.mark.parametrize("tag", TAGS)
def test_lora_budget(tag):
    _, tok, req, configs, _ = small(tag)
    hp = configs["LoRA"]
    assert (hp.rank, hp.alpha, hp.lora_lr, hp.lora_steps, hp.ft_stop) == (8, 16, 0.0005, 25, 0.01)
    cfg, cls = ARCH[tag]
    # Two layers, wide enough for a rank-eight adapter to be low rank.
    h = 512
    opts = (
        {"n_embd": h, "n_head": 4, "n_layer": 2, "n_inner": 4 * h, "rotary_dim": 8}
        if tag == "gpt-j-6b"
        else {
            "hidden_size": h,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "intermediate_size": 3 * h,
            "head_dim": h // 4,
        }
    )
    model = cls(cfg(vocab_size=len(tok), **opts)).eval()
    norm = sum(p.detach().square().sum() for p in ed.get_layer_module(model, 0).parameters()).sqrt()
    with ed.edit(model, tok, replace(req, target="London red blue"), "LoRA", 0, hp) as guard:
        ratio = guard.delta_l2 / norm
        assert 0.01 <= ratio <= 0.1
        assert guard.delta_l2 / sum(w.square().sum() for w in guard.originals.values()).sqrt() < 0.11


def test_two_subject_resume(tmp_path, monkeypatch):
    from locweak.dsv_prod import step6_v3_evaluate as ev
    from locweak.dsv_prod import step6_v3_runner as run

    tag = TAGS[1]
    model, tok, req, configs, moments = small(tag)
    before = snapshot(model)
    second = replace(
        req, id=FRESH20[1], subject="Madrid", prompt="The capital of Madrid is", target="London red"
    )
    panel = [
        {"question": "A", "choices": ["red", "blue", "green", "London"], "answer_idx": i} for i in range(4)
    ]
    args = (model, tok, tag, [(req, [0]), (second, [0])], configs, moments, {"mock": True})
    options = {"out": tmp_path, "templates": TEMPLATES, "mmlu_rows": panel, "resume": True}
    run.run(*args, **options)
    verify(model, before)

    def fail(*args, **kwargs):
        pytest.fail("replayed committed work")

    monkeypatch.setattr(run, "select", fail)
    monkeypatch.setattr(run, "endpoint", fail)
    path = tmp_path / tag / "FT.jsonl"
    with path.open("rb") as f:
        first = f.readline()
    path.write_bytes(first + b'{"torn":')
    run.run(*args, **options)
    run.run(*args, **options)
    report = ev.evaluate(tmp_path, (tag,), FRESH20[:2])
    assert report["instances"] == 14
    for e in ed.EDITORS:
        table = report["tables"][e + " / Macro"]
        assert set(table) == set(run.arms(e))
        assert table["DSV"]["subjects"] == 2
        assert sum(table["FiDAL-FFN"]["comparison"]["wtl"]) == 2
    assert (tmp_path / "report_fresh20.md").is_file()
    assert json.loads((tmp_path / "report_fresh20.json").read_text()) == report
    verify(model, before)


def test_isolation_and_registered_fresh():
    from locweak.dsv_prod.step6_v3_runner import cases

    panels, _, models = development()
    for tag in TAGS:
        assert tuple(r.id for r, _ in cases(tag, models[tag])) == panels["fresh20"]
    root = Path(core.__file__).parent
    for path in root.glob("*.py"):
        code = path.read_text().lower()
        for forbidden in ("cal20", "cal_20", "gen3", "ros_verify", "sealed", "counterfact", "method_v1"):
            assert forbidden not in code
        if path.stem not in ("step6_v3_runner", "step6_v3_evaluate", "verify_dev100", "registry"):
            for forbidden in (
                "h_score",
                "generalization_prompts",
                "original_target",
                "fast_eval",
                "metrics_v7",
            ):
                assert forbidden not in code


def test_ragged_extract_uses_first_row_per_prompt(monkeypatch):
    model, tok, req, configs, _ = small(TAGS[1])
    encode = ed.encode_completion
    prompts = ("{}", "The {}", "A {}")
    lengths = (2, 3, 1)
    targets = dict(
        zip((s.format(req.prompt) for s in prompts), ("London red", "London red blue", "London"), strict=True)
    )
    monkeypatch.setattr(ed, "encode_completion", lambda t, m, p, y: encode(t, m, p, targets[p]))
    origin = ds.extract(model, tok, req, configs, prompts)
    assert origin.lengths == lengths and origin.joint.shape[1:4] == (7, 8, 2)
    torch.testing.assert_close(
        origin.residual["window"].weights, torch.tensor([1 / 6, 1 / 6, 1 / 9, 1 / 9, 1 / 9, 1 / 3])
    )
    batch = ed.training_batch(model, tok, req, prompts)
    values = []
    with torch.no_grad(), ds.trace(model, configs) as (inputs, _):
        model(**batch.inputs)
        for layer in inputs["mlp.down_proj"]:
            values.append(ed.pooled(layer[range(3), batch.positions[:-1]]))
    torch.testing.assert_close(origin.keys, torch.stack(values))
    assert ds.pmet_command(origin, configs["PMET"]).isfinite().all()


def test_unsupported_journal_and_authorization(tmp_path):
    from locweak.dsv_prod import step6_v3_evaluate as ev
    from locweak.dsv_prod import step6_v3_runner as run

    tag = TAGS[1]
    model, tok, req, configs, moments = small(tag)
    panel = [
        {"question": "A", "choices": ["red", "blue", "green", "London"], "answer_idx": i} for i in range(4)
    ]

    def submit(request):
        run.run(
            model,
            tok,
            tag,
            [(request, [0])],
            configs,
            moments,
            {},
            out=tmp_path,
            templates=TEMPLATES,
            mmlu_rows=panel,
        )

    with pytest.raises(AssertionError):
        submit(replace(req, id="unregistered"))
    with pytest.raises(ValueError):
        submit(replace(req, id=development()[0]["pilot20"][0]))
    submit(replace(req, subject="missing"))
    report = ev.evaluate(tmp_path, (tag,), (req.id,))
    assert report["instances"] == 7 and report["unique_edits"] == 0
    assert all(r["status"] == "unsupported_missing_subject" for r in report["requests"])


def test_clustered_subjects():
    from locweak.dsv_prod.step6_v3_evaluate import summarize

    rows = []
    for i, deltas in enumerate(((0.5, -0.2, -0.3), (0.5, 0.5, 0.5))):
        for delta in deltas:

            def point(h):
                return {
                    "h_score": h,
                    "eff": 1,
                    "gen": 1,
                    "loc": 1,
                    "kr": 1,
                    "edit_time_s": 1,
                    "update_ratio": None,
                    "block_ratio": None,
                }

            rows.append(
                {
                    "case_id": str(i),
                    "picks": {"DSV": 0, "Random": 1},
                    "localization_s": {"Random": 0},
                    "outcomes": {"0": point(0.5 + delta), "1": point(0.5)},
                }
            )
    row = summarize(rows, "Random", 10000)
    assert row["subjects"] == 2 and row["paired_instances"] == 6
    assert row["comparison"]["wtl"] == [1, 1, 0]
    np.testing.assert_allclose(row["comparison"]["ci95"], [0, 0.5], atol=1e-15)
