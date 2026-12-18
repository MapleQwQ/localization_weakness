"""CPU acceptance for Phase 14 Stage 2. No pretrained model loading."""

import json
import math
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_dsv_prod import small
from test_method_v12_r8_step6 import TEMPLATES, snapshot, verify

from locweak.dsv_prod import adapters as ds
from locweak.dsv_prod import covariance
from locweak.dsv_prod import editors as ed
from locweak.dsv_prod.bank import EXAMPLES, PRESERVATION
from locweak.dsv_prod.registry import FRESH20, TAGS
from locweak.editors.rome_editor import ROMEEditor
from locweak.empirical.alphaedit_editor import (
    AlphaEditConfig,
    SingleLayerAlphaEditEditor,
)
from locweak.phase14 import fidelity_and_kn as f
from locweak.phase14 import forecast
from locweak.phase14 import kn_diagnosis as kn
from locweak.phase14 import m5_multilayer as m5
from locweak.phase14 import raw_fresh20 as raw
from locweak.phase14 import stage2 as st
from locweak.phase14.common import loso
from locweak.phase14.m3_smoothing import geo


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


@pytest.fixture
def scratch():
    st.DEST.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=st.DEST) as folder:
        yield Path(folder)


@pytest.mark.parametrize(("depth", "w"), [(28, 6), (32, 5), (36, 5)])
def test_disjoint_continuity(depth, w):
    zones = m5.zones(depth, w)
    assert zones["near"] == list(range(w, 10))
    assert zones["far"] == list(range(10, 16))
    assert zones["overlap"] == list(range(1, w))
    assert zones["ge_2w"] == list(range(2 * w, depth - w + 1))
    rng = np.random.default_rng(0)
    x = rng.normal(size=(8, depth - w + 1))
    result = m5.continuity(loso(x), w)
    z = x - x.mean(0) - x.mean(1, keepdims=True) + x.mean()
    den = np.square(z).mean()
    c = np.array([(z[:, :-k] * z[:, k:]).mean() / den for k in range(1, 16)])
    np.testing.assert_allclose(result["C"], c)
    assert result["D5"] == pytest.approx(c[w - 1 : 9].mean() - c[9:].mean())
    assert result["lag_permutation"]["count"] == math.comb(16 - w, 10 - w)
    assert result["lag_permutation"]["mean"] == pytest.approx(0)
    assert result["subject_zone_swaps"]["count"] == 256
    for gap, name in ((w, "disjoint_pair_null"), (2 * w, "lag_ge_2w")):
        i, j = np.triu_indices(x.shape[1], gap)
        assert result[name]["C"] == pytest.approx((z[:, i] * z[:, j]).mean() / den)
    assert np.isnan(m5.continuity(np.zeros_like(x), w)["D5"])


@pytest.mark.parametrize("w", [5, 6])
def test_graph_masks(w):
    rng = np.random.default_rng(12)
    s = rng.normal(size=24)
    s[[0, 13]] = np.nan
    valid = np.isfinite(s)
    np.testing.assert_allclose(m5.smooth(s, m5.neighbor_indices(valid, 1)), geo(s))
    direct = m5.neighbor_indices(valid, w)
    for i, row in enumerate(direct):
        assert list(row[row >= 0]) == [
            j for j in range(len(s)) if valid[i] and valid[j] and abs(i - j) == w
        ]
    for _ in range(10):
        other = m5.neighbor_indices(valid, w, w, rng)
        np.testing.assert_array_equal(other >= 0, direct >= 0)
        for i, row in enumerate(other):
            js = row[row >= 0]
            assert (
                np.all(abs(js - i) >= w) and len(set(js)) == len(js) and valid[js].all()
            )
    scores = rng.normal(size=(8, 24))
    y = rng.random((8, 24, 5))
    result = m5.decisions(scores, y, w)
    assert result["Disjoint-Shuffled-100"]["draws"] == 100
    fit = m5.conditional(scores, y, np.arange(8), w)
    assert fit["valid"] == 8 * (24 - 2 * w) and np.isfinite(
        fit["percentile"]["H"]["slope"]
    )


def test_parameter_algebra():
    x = {"a": torch.tensor([3.0]), "b": torch.tensor([4.0])}
    y = {"b": torch.zeros(1), "a": torch.tensor([-2.0])}
    z = {k: torch.zeros_like(v) for k, v in x.items()}
    r = f.parameter_metrics(x, y)
    assert r["c_W"] == pytest.approx(-0.6)
    assert r["r_W"] == 2.5
    assert r["E_W"] == pytest.approx(math.sqrt(41) / 2)
    assert r["abs_log2_r_W"] == pytest.approx(math.log2(2.5))
    for a, b, status in (
        (x, z, "action_mismatch"),
        (z, y, "action_mismatch"),
        (z, z, "exact_zero"),
    ):
        r = f.parameter_metrics(a, b)
        assert r["status"] == status and r["c_W"] is None
    assert f.parameter_metrics(z, y)["E_W"] == 1
    with pytest.raises(ValueError):
        f.parameter_metrics(x, {"b": y["b"]})


def test_transformer_fp32_vjp_and_guard():
    model, tok, req, _, _ = small(TAGS[1])
    before = snapshot(model)
    probes = f.Probes(model, tok, req)
    name = forecast.down_name(model, 1)
    d = torch.randn_like(model.get_parameter(name))
    d /= d.norm()
    directions = [{name: d}, {name: -100 * d}]
    v = f.analytic(model, probes, directions)
    torch.testing.assert_close(v[1], -100 * v[0], rtol=1e-5, atol=1e-6)
    for j, delta in enumerate(directions):
        audit = f.audit_fd(model, probes, delta, v[j], (1, 100)[j])
        assert audit["passed"] and audit["steps"][1]["relative_l2"] < 1e-3
        assert audit["rescale"] == (1, 100)[j]
    z = {name: torch.zeros_like(d)}
    report = f.functional(model, probes, z, z, f.parameter_metrics(z, z))
    assert report["F2"]["proxy"]["near_zero"] and report["F2"]["real"]["passed"] is None
    for group, n in (("target", 5), ("preservation", 8)):
        assert len(report["F3"][group]["vectors"]["F_real"]) == n
        assert report["F3"][group]["comparisons"]["L_proxy_vs_L_real"]["cosine"] is None
    with pytest.raises(ZeroDivisionError):
        f.shifted(model, lambda: 1 / 0, directions[0], 1.0)
    verify(model, before)
    with pytest.raises(ValueError, match="FP32"):
        f.shifted(model.bfloat16(), probes, directions[0], 1.0)


def test_kn_single_factor():
    attr = torch.arange(1.0, 33.0).view(2, 16)
    gt = attr.flip(1)
    new, old = torch.randn(2, 4)
    arms = kn.arms(attr, gt, 0, 0.4, new, old, 11, 22)
    base = arms["A0"]
    assert tuple(arms) == kn.ARMS
    assert base.columns == {0: list(range(6, 16))}
    assert arms["A1"].columns == {0: list(range(10))}
    assert arms["Global-GT"].columns == {0: list(range(4)), 1: list(range(16))}
    assert arms["A4"].columns == {0: [15, 14, 13, 12]}
    assert (
        arms["A6"].columns == kn.arms(attr, gt, 0, 0.4, new, old, 11, 22)["A6"].columns
    )
    assert len(set(arms["A6"].columns[0])) == base.count
    for k, a in arms.items():
        assert a.label == (22 if k in ("A1", "Global-GT") else 11)
        if k in ("A2", "A3", "A5"):
            assert a.columns == base.columns
        else:
            torch.testing.assert_close(a.vector, new - 2 * old)
    torch.testing.assert_close(arms["A2"].vector, new - old)
    torch.testing.assert_close(arms["A3"].vector, 8 * new - old)
    torch.testing.assert_close(
        arms["A5"].vector.norm() * base.count**0.5, base.vector.norm()
    )


def test_kn_real_diagnostics():
    model, tok, req, cfg, _ = small(TAGS[0])
    req = replace(req, original_target="Madrid")
    hp = replace(cfg["KN"], steps=4)
    before = snapshot(model)
    attr, greedy = ed.kn_ig(model, tok, req.prompt, hp)
    torch.testing.assert_close(attr, kn.labelled_ig(model, tok, req.prompt, hp, greedy))
    plan = ed.kn_plan(model, tok, req, hp)
    arms = kn.prepare(model, tok, req, hp, 1, plan)
    gradient = kn.target_gradient(model, tok, req, list(range(4)))
    panel = SimpleNamespace(
        prepare_layer=lambda *args: None, evaluate_kr=lambda *args, **kw: (1.0, 1, 1)
    )
    for k, a in arms.items():
        row = kn.measure(model, tok, req, [0], panel, a, gradient)
        assert row["weight_restored"] and row["n_cols"] == a.count
        assert isinstance(row["completion"], str) and row["kr"] == 1
        assert row["update_norm"] == pytest.approx(
            float(a.vector.norm()) * math.sqrt(a.count), rel=1e-5
        )
        if k == "A0":
            delta, _ = forecast.real(model, tok, req, "KN", 1, hp, plan=plan)
            batch = ed.training_batch(model, tok, req)
            loss = -kn.rewrite_nll(model(**batch.inputs).logits, batch.rewriting)
            name = forecast.down_name(model, 1)
            g = torch.autograd.grad(loss, model.get_parameter(name))[0]
            assert row["directional_derivative"] == pytest.approx(
                float((g * delta[name]).sum()), abs=1e-6
            )
        verify(model, before)


@pytest.mark.parametrize("tag", TAGS)
def test_production_actions(tag):
    model, tok, req, cfg, moments = small(tag, torch.bfloat16)
    before = snapshot(model)
    origin = ds.extract(model, tok, req, cfg, TEMPLATES)
    bg = ed.block_data(model, tok, PRESERVATION, range(4))
    plan = ed.kn_plan(model, tok, req, cfg["KN"])
    probes = ds.deployment(model, tok, req, cfg, ds.capture_bank(model, tok, cfg))
    p = 1
    for e, hp in cfg.items():
        proxy, pg = forecast.proxy(
            model, tok, req, e, p, hp, origin, probes, moments, plan, bg
        )
        real, rg = forecast.real(
            model,
            tok,
            req,
            e,
            p,
            hp,
            moments=moments,
            contexts=TEMPLATES,
            plan=plan,
            preservation=bg,
        )
        assert f.parameter_metrics(proxy, real)["status"] == "active"
        verify(model, before)
        if e == "UnKE-k10":
            assert len(real) == len(list(ed.get_layer_module(model, p).parameters()))
            continue
        m = hp.modules[-1]
        if e == "FT":
            ref = ds.ft_adam_action(origin, probes, hp)
        elif e == "LoRA":
            ref = ds.lora_action(origin, probes, hp, req.id)
        elif e == "KN":
            ref = ds.kn_action(probes, m, plan, ed.kn_vector(model, tok, req, plan))
        else:
            z = (
                ds.pmet_command(origin, hp)
                if e == "PMET"
                else ds.command(origin.residual["window"], hp)
            )
            duals = torch.stack(
                [
                    covariance.dual(moment, key, hp)[0]
                    for moment, key in zip(moments, origin.keys, strict=True)
                ]
            )
            ref = ds.window_action(probes, m, duals, z, hp, e)
            if e == "NSE":
                assert len(pg) == 2 and rg
                audit = forecast.nse_audit(proxy, real, pg, rg)
                assert 0 <= audit["jaccard"] <= 1
        total = 0
        for name, d in proxy.items():
            layer = next(
                i
                for i in range(4)
                if name.startswith(ed.get_layer_name(model, i) + ".")
            )
            module = name.removeprefix(
                ed.get_layer_name(model, layer) + "."
            ).removesuffix(".weight")
            total += ((probes.x[module][layer] @ d.T) * probes.g[module][layer]).sum(
                (-1, -2)
            )
        torch.testing.assert_close(total, ref.shift[p], atol=2e-6, rtol=1e-4)


def test_rank_actions(scratch):
    model, tok, req, _, _ = small(TAGS[1], torch.bfloat16)
    torch.save(torch.eye(48), scratch / "null_u_layer_1.pt")
    before = snapshot(model)
    for editor in (
        ROMEEditor(),
        SingleLayerAlphaEditEditor(AlphaEditConfig(cov_cache_dir=str(scratch))),
    ):
        x, y = forecast.rank_pair(model, tok, req, editor, 1)
        assert f.parameter_metrics(x, y)["status"] == "active"
        assert torch.linalg.matrix_rank(next(iter(x.values()))) == 1
        verify(model, before)


def test_coverage_and_scope():
    rows = {}
    raw_total = 0
    for tag, count, new in zip(TAGS, (317, 394, 459), (32, 22, 28), strict=True):
        src = st.source(tag)
        graph = m5.grid(src)
        assert len(graph - src.points.keys()) == count
        d = raw.choices(src)
        raw_total += len(
            {(i, e, v[raw.RAW]) for (i, e), v in d.items()} - src.points.keys()
        )
        missing = raw.missing(d, src.points) - graph
        assert len(missing) == new
        points = src.points | {
            k: dict.fromkeys(st.METRICS, 0.25) for k in graph | missing
        }
        assert not raw.missing(d, points)
        rows.update(raw.rows_for(tag, d, points))
        for (i, e), v in d.items():
            assert v[raw.SCOPE] == v[raw.FB if e in raw.BLOCK else raw.FFN]
        for i in f.IDS:
            target, keep = f.prompts(src.records[i].req)
            assert (
                len(target) == 5
                and len(keep) == 8
                and not set(keep) & {q for _, q in EXAMPLES}
            )
    assert len(rows) == 420 and raw_total == 86
    rows.update(raw.rank_rows())
    groups = raw.tables(rows, combined=True)
    assert [g[raw.SIGNED]["n"] for g in groups.values()] == [
        420,
        360,
        360,
        240,
        300,
        540,
        420,
        360,
    ]
    assert groups["All 7"][raw.FB]["n"] == 120
    assert all(r["missing"] == 0 for g in groups.values() for r in g.values())
    rows.pop((TAGS[0], "FT", FRESH20[0]))
    with pytest.raises(KeyError):
        raw.tables(rows)


def test_restart_and_identity(scratch, monkeypatch):
    src = st.source(TAGS[0])
    monkeypatch.setattr(st, "DEST", scratch)
    key = next(iter(m5.grid(src) - src.points.keys()))
    i, e, p = key
    with st.journal(scratch / "m5", src.tag, src.identity("m5"), st.r9.POINT) as (
        _,
        append,
    ):
        append({"case_id": i, "editor": e, "anchor": p})
    path = scratch / "m5" / (src.tag + ".jsonl")
    with path.open("ab") as stream:
        stream.write(b'{"case_id":')
    monkeypatch.setattr(
        st, "live", lambda *args: pytest.fail("restarted a committed edit")
    )
    st.complete(src, "m5", {key}, SimpleNamespace(shard=0, shards=1))
    assert path.read_bytes().endswith(b"\n") and set(st.read(src, "m5")) == {key}
    identity = path.with_suffix(".identity.json")
    identity.write_text(json.dumps({"stale": True}))
    with pytest.raises(ValueError, match="Stale"):
        st.read(src, "m5")


def test_synthetic_reports(scratch, monkeypatch):
    """End-to-end writer/reader checks with a disposable, explicitly synthetic grid."""
    monkeypatch.setattr(st, "DEST", scratch)
    src = st.source(TAGS[0])
    monkeypatch.setattr(st, "source", lambda tag: src)
    # One model suffices to exercise M5 reporting.
    monkeypatch.setattr(m5, "TAGS", TAGS[:1])
    n = len(src.meta["panel"])
    for task, keys in (
        ("m5", m5.grid(src) - src.points.keys()),
        ("raw", raw.missing(raw.choices(src), src.points) - m5.grid(src)),
    ):
        with st.journal(scratch / task, src.tag, src.identity(task), st.r9.POINT) as (
            _,
            append,
        ):
            for i, e, p in keys:
                append(
                    {
                        "case_id": i,
                        "editor": e,
                        "anchor": p,
                        "layers": src.configs[e].layers(p, src.depth),
                        "weight_restored": True,
                        "n_mmlu_base_correct": n,
                        "n_mmlu_retained": n,
                        "n_loc_base_correct": 1,
                        "n_loc_retained": 1,
                        "eff": 1,
                        "gen": 1,
                        "loc": 1,
                        "kr": 1,
                        "h_score": 1,
                    }
                )
    m5.evaluate()
    assert len(json.loads((scratch / "report_m5.json").read_text())["cells"]) == 2
    monkeypatch.setattr(
        raw,
        "rank_rows",
        lambda: {
            (t, e, i): dict.fromkeys(
                (
                    raw.HYBRID,
                    "Random",
                    raw.FFN,
                    raw.SCOPE,
                    raw.RAW,
                    raw.SIGNED,
                    raw.SMOOTH,
                    raw.FAIR,
                    raw.ESPE,
                ),
                [0.5] * 5,
            )
            for t in TAGS
            for e in st.RANK
            for i in FRESH20
        },
    )
    raw.evaluate()
    raw_table = json.loads((scratch / "report_fresh20_complete.json").read_text())
    assert raw_table["tables"]["All 7"][raw.RAW]["n"] == 420
    model, tok, req, _, _ = small(TAGS[1])
    probes = f.Probes(model, tok, req)
    name = forecast.down_name(model, 1)
    d = {name: torch.randn_like(model.get_parameter(name)) * 0.01}
    result = f.functional(model, probes, d, d, f.parameter_metrics(d, d))
    monkeypatch.setattr(
        f, "anchors", lambda src: {(i, e): 1 for i in f.IDS for e in f.EDITORS}
    )
    with st.journal(scratch / "fidelity", src.tag, src.identity("fidelity"), f.KEY) as (
        _,
        append,
    ):
        for i, k, a in f.expected():
            r = {
                "name": a,
                "case_id": i,
                "kind": k,
                "anchor": ed.GLOBAL if a == "Global-GT" else 1,
                "weight_restored": True,
            }
            if k == "pair":
                r.update(result)
                if a == "NSE":
                    r["NSE"] = forecast.nse_audit(d, d, [True], [True])
            else:
                r.update(
                    dict.fromkeys(
                        (
                            *st.METRICS,
                            "greedy",
                            "truth",
                            "n_cols",
                            "update_norm",
                            "nll_before",
                            "nll_after",
                            "directional_derivative",
                            "activation_sum",
                        ),
                        1,
                    )
                )
            append(r)
    f.evaluate()
    final = json.loads((scratch / "report_fidelity_kn.json").read_text())
    assert len(final["pairs"]) == 135 and len(final["arms"]) == 120
    assert len(list(scratch.glob("report_*.md"))) == 3
