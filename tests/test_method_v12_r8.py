"""R8-A CPU acceptance. Real tokenizers, tiny weights, synthetic endpoints only."""
from dataclasses import replace
from itertools import combinations
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import AutoTokenizer

from test_method_v12 import single_thread, tiny
from locweak.editors.rome_editor import ROMEConfig
from locweak.empirical.alphaedit_editor import AlphaEditConfig
from locweak.method_v11.panels import CAL_20_IDS, FACTS
from locweak.method_v12 import r3_bank, r8_banks as banks, r8_evaluate as ev, r8_runner as run
from locweak.method_v12.r2_probes import BACKGROUND, subject_span
from locweak.model_utils import subject_tokens


def test_independent_banks(monkeypatch):
    banks.audit_overlap()
    assert run.IDS == ev.PANELS["dev100"]
    assert list(map(len, ev.PANELS.values())) == [20, 20, 60, 80, 100]
    assert set(run.IDS) == set().union(*(ev.PANELS[p] for p in ("pilot20", "fresh20", "rep60")))
    old = [FACTS[i].subject.casefold() for i in (*CAL_20_IDS, *run.IDS)]
    old.extend(s.casefold() for s, _ in r3_bank.UNIV20)
    assert set(BACKGROUND) <= set(r3_bank.UNIV20)
    assert len(set(old)) == 140
    new = []
    for bank in (banks.WIKIBANK24_A, banks.WIKIBANK24_B):
        assert len(bank) == 24 and sum(q.startswith(s) for s, q in bank) == 18
        assert len(set(banks.pairs(bank))) == 72
        for subject, bare in bank:
            assert r3_bank.contexts(bare) == (bare, "In an encyclopedia entry, " + bare,
                                              "According to published records, " + bare)
            for q in r3_bank.contexts(bare):
                start, end = subject_span(q, subject)
                assert q[start:end] == subject
            new.append(subject.casefold())
    assert len(set(new)) == 48
    assert all(a not in b and b not in a for a, b in combinations(new, 2))
    assert all(a not in b and b not in a for a in new for b in old)
    for bad in ("GOLDen bridge", "jupi", "LaKe Titicaca", old[0], old[20]):
        monkeypatch.setitem(banks.BANKS, "A", ((bad, bad), *banks.WIKIBANK24_A[1:]))
        with pytest.raises(AssertionError, match="overlap"):
            banks.audit_overlap()


@pytest.mark.parametrize("tag", run.PHASE7_MODELS)
def test_real_subject_last_alignment(tag):
    tok = AutoTokenizer.from_pretrained(run.PHASE7_MODELS[tag].path, local_files_only=True, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    assert tok.is_fast
    for bank in banks.BANKS.values():
        ids = banks.validate_tokens(tok, bank)
        assert len(ids) == 72
        for (s, q), token_id in zip(banks.pairs(bank), ids, strict=True):
            encoded = tok(q, return_offsets_mapping=True)
            ix = subject_tokens(tok, q, s)
            assert encoded.input_ids[ix[-1]] == token_id
            assert encoded.offset_mapping[ix[-1]][1] == subject_span(q, s)[1]
            assert tok.decode([encoded.input_ids[j] for j in ix]).strip() == s
        assert ids[::3] == ids[1::3] == ids[2::3]
    if tag == "gpt-j-6b":
        ids = banks.validate_tokens(tok, BACKGROUND)
        assert [s for j, (s, _) in enumerate(BACKGROUND)
                if len(set(ids[3*j:3*j+3])) > 1] == ["Jupiter"]


def test_double_projection_and_sparse_outlier():
    gen = torch.Generator().manual_seed(8)
    keys = torch.randn(4, 24, 3, 7, generator=gen, dtype=torch.double)
    d = torch.randn(5, 2, 4, 7, generator=gen, dtype=torch.double)
    keys[:2] = keys[:2, :, :1].clone()
    keys[1, 9, 0, 3] += 1
    d[0, 1, 1, 3] = 0  # one dual cannot see the single outlier
    bank = r3_bank.Bank.from_keys(keys - keys[:, :, :1])
    raw, shrunk, first = run.project(bank, d)
    z = torch.einsum("lmqd,neld->nelmq", keys, d)
    per_entity = z.var(-1, unbiased=False)
    torch.testing.assert_close(first, per_entity[0])
    torch.testing.assert_close(raw.square(), per_entity.mean(-1))
    torch.testing.assert_close(shrunk[0].square(), bank.entity_variances(d[0]).mean(1))
    assert not raw[..., 0].any() and not shrunk[..., 0].any()
    assert (first[:, 1] > run.EPS).sum(-1).tolist() == [1, 0]
    assert raw[0, 1, 1] == 0 < shrunk[0, 1, 1]


def test_tiny_collector_resume_and_validation(tiny, monkeypatch, tmp_path):
    model, tok, req = tiny
    tag = "llama3.1"
    reqs = [req, replace(req, id="second", prompt="Madrid is red", subject="Madrid")]
    monkeypatch.setattr(run, "IDS", tuple(r.id for r in reqs))
    monkeypatch.setattr(run, "request", {r.id: r for r in reqs}.__getitem__)
    monkeypatch.setattr(run, "PHASE7_MODELS", {tag: SimpleNamespace(depth=3)})
    for layer in range(3):
        torch.save(torch.eye(12)[:, :9], tmp_path / f"null_u_layer_{layer}.pt")
    configs = dict(rome=ROMEConfig(context_templates=("{}",), mom2_adjustment=False),
                   alphaedit=AlphaEditConfig(cov_cache_dir=str(tmp_path)))
    monkeypatch.setattr(run.data, "load_hparams", lambda t, e: configs[e])
    loads, batches, calls = [], [], []
    identity = run.stamp(tag)["identity"]

    def load(*args, **kwargs):
        loads.append(1)
        return model.bfloat16(), tok, identity

    original = run.RankOneAdapter.prepare

    def prepare(self, m, t, requests):
        calls.append((self.editor, len(requests)))
        return original(self, m, t, requests)

    monkeypatch.setattr(run, "load_model_bf16", load)
    monkeypatch.setattr(run.RankOneAdapter, "prepare", prepare)
    hook = model.base_model.register_forward_pre_hook(
        lambda m, args, kwargs: batches.append(kwargs["input_ids"].shape[0]), with_kwargs=True)
    run.collect(tag, "cpu", tmp_path)
    hook.remove()
    path = tmp_path / "dev100" / f"{tag}.npz"
    a = run.read(path, tag)
    run.collect(tag, "cpu", tmp_path, resume=True)
    assert loads == [1] and batches[:2] == [72, 72] and batches.count(72) == 2
    assert batches[-2:] == [3, 3] and calls == [("rome", 2), ("alphaedit", 2)]
    assert a["phi_pos"].shape == (2, 2, 3, 3)
    assert all(np.isfinite(x).all() for x in a.values())
    for name in banks.BANKS:
        for kind in ev.KINDS:
            x = a[f"sigma_{name}_{kind}"]
            assert x.shape == (2, 2, 3) and x.dtype == np.float64
        assert a[f"bank_{name}_nonzero_entities"].shape == (2, 3)
    with pytest.raises(ValueError):
        run.validate(dict(a, sigma_A_raw=a["sigma_A_raw"].astype(np.float32)), tag)
    run.pilot.save(path, a, dict(run.stamp(tag), ids=list(reversed(run.IDS))))
    with pytest.raises(ValueError, match="Stale"):
        run.collect(tag, "cpu", tmp_path, resume=True)


def test_signed_formula_exclusion_and_controls():
    phi = np.array([[2., 1., 3.], [-4., -2., -3.], [2., 1., 1.], [4., 4., 4.]])
    sigma = np.array([2., 1., 1e-12, 1.])
    g = np.full(4, .5)
    np.testing.assert_allclose(ev.dsv(phi, sigma, g, smooth=False), [.5, 4., np.nan, 8.])
    np.testing.assert_allclose(ev.dsv(phi, sigma, g), [.5, np.sqrt(2), np.nan, 0.])
    for bad in (0., 1e-14, 1e-12, np.nan, np.inf, -np.inf):
        s = sigma.copy()
        s[0] = bad
        scores = ev.dsv(phi, s, g)
        np.testing.assert_allclose(scores, [np.nan, 0., np.nan, 0.])
        assert ev.winner(scores) == 1
    with pytest.raises(ValueError, match="No valid"):
        ev.winner(ev.dsv(phi, np.zeros(4), g))
    m = np.zeros((6, 4, 7))
    m[:, :, 3:] = 100  # no drift term
    m[0, :, :3] = np.log(3)
    scales = {f"Wiki{b}-{k}": sigma for b in "AB" for k in ev.KINDS}
    rows = ev.policies(phi, scales, np.zeros(7), m, np.full_like(m, -np.log(3)))
    expected = ev.dsv(phi, sigma, g)
    np.testing.assert_allclose(rows[ev.PRIMARY], expected)
    np.testing.assert_allclose(rows["DSV-WikiA-t1"], 1.5 * expected)
    np.testing.assert_allclose(rows["DSV-WikiA-t10"], expected)
    np.testing.assert_allclose(rows["DSV-WikiA-K4-t10"], .5 * expected)
    np.testing.assert_allclose(rows["DSV-WikiA-NoG"], 2 * expected)
    np.testing.assert_allclose(rows["DSV-WikiB-NoDel"], [.25, .5, np.nan, 0.])
    assert ev.winner(rows["DSV-WikiA-Nom"]) == 3


def test_all_panels_synthetic_end_to_end(monkeypatch, tmp_path):
    """Use full shapes and shuffled panel order, with a known ±1 agreement rate."""
    arch = {}
    for tag, spec in run.PHASE7_MODELS.items():
        depth = spec.depth
        shape = (100, 2, depth)
        a = dict(phi_pos=np.ones((*shape, 3)))
        for name in "AB":
            # Sigma minima at different layers for each operator. Adjacent
            # unit-scale neighbors keep these minima as the unique winners.
            sigma = np.ones(shape)
            sigma[:, :, 0] = 0
            for row in range(100):
                for e in range(2):
                    layer = 3 + 5*e + row % 2 + (row % 3 if name == "B" else 0)
                    sigma[row, e, layer] = .25
            a[f"sigma_{name}_raw"] = sigma
            a[f"sigma_{name}_shrunk"] = sigma.copy()
            first = np.repeat(sigma[0, :, :, None]**2, 24, axis=-1)
            a[f"bank_{name}_variance0"] = first
            a[f"bank_{name}_nonzero_entities"] = (first > run.EPS).sum(-1)
            a[f"bank_{name}_varying_keys"] = first[0] > 0
        path = tmp_path / "dev100" / f"{tag}.npz"
        run.pilot.save(path, a, run.stamp(tag))
        arch[tag] = dict(phi_pos=np.ones((2, depth, 3)), b_pos=np.ones((2, depth, 3)),
                         b_pos_subj=np.ones((2, depth, 3)), sigma_bg8=np.ones((2, depth)),
                         psi_bg=np.ones((2, depth, 8, 3)), psi_sub=np.ones((2, depth, 4)))
        arch[tag]["psi_bg"][:, 0, 5, 0] = 2
    freeze_calls, joins = [], []

    def margins(tag, ids):
        freeze_calls.append(tag)
        x = np.zeros((2, 6, run.PHASE7_MODELS[tag].depth, 7))
        return dict.fromkeys(ids, dict(m0=np.zeros(7), margins_k7=x, margins_k4=x))

    def refs(cell, ids):
        layers = list(range(run.PHASE7_MODELS[cell[0]].depth))
        return {i: {k: layers if k == "Random" else 0 for k in ev.k1.BASELINES} for i in ids}

    def endpoints(ids):
        assert freeze_calls == list(run.PHASE7_MODELS)
        joins.append(len(ids))
        rng = np.random.default_rng(72)
        return {c: rng.random((len(ids), run.PHASE7_MODELS[c[0]].depth, 5)) for c in ev.CELLS}

    monkeypatch.setattr(ev, "margins", margins)
    monkeypatch.setattr(ev, "archived", lambda t, ids: ((i, arch[t], arch[t]["sigma_bg8"]) for i in ids))
    monkeypatch.setattr(ev, "gen3_scales", lambda c, ids: dict.fromkeys(ids, arch[c[0]]["sigma_bg8"][0]))
    monkeypatch.setattr(ev.k1, "baselines", refs)
    monkeypatch.setattr(ev.blind, "endpoints", endpoints)
    analyze = ev.analyze
    monkeypatch.setattr(ev, "analyze", lambda p, f: analyze(p, f, draws=19))
    ev.main(["--out", str(tmp_path)])
    assert joins == [20, 20, 60, 80, 100]
    deltas = {}
    for panel, ids in ev.PANELS.items():
        path = tmp_path / panel / "report_r8.json"
        md = path.with_suffix(".md").read_text()
        report = json.loads(path.read_text())
        assert report["ids"] == list(ids)
        assert set(report["tables"]) == {"macro", "non-LA", "JR", "JA", "LR", "LA", "QR", "QA"}
        assert report["endpoints"] == len(ids) * 2 * (28+32+36)
        assert report["agreement"]["raw"]["n"] == 6 * len(ids)
        assert report["gptj_l0_picks"][ev.PRIMARY] == {"JR": 0, "JA": 0}
        assert report["bg8_gptj_l0_nonzero_requests"]["Jupiter"] == [len(ids)] * 2
        assert set(report["swapped"][ev.PRIMARY]) == {"all-6", "non-LA", "JR", "QR"}
        assert report["bank_diagnostics"]["gpt-j-6b"]["A"]["l0_excluded"]["raw"] == [len(ids)]*2
        for i in ids:
            jr, ja = (report["picks"][label][i] for label in ("JR", "JA"))
            assert jr[ev.PRIMARY] == 3 + run.IDS.index(i) % 2
            assert jr["DSV-WikiA-Swapped"] == ja[ev.PRIMARY] == jr[ev.PRIMARY] + 5
            assert jr["DSV-WikiB-Swapped"] == ja["DSV-WikiB-raw"]
        macro = report["tables"]["macro"]
        deltas[panel] = macro[ev.PRIMARY]["contrasts"][ev.SF]["delta_H"]
        assert {*ev.k1.BASELINES, ev.k1.W, ev.k1.DROL, "DSV-WikiA-K4-t10", "DSV-Gen3",
                "DSV-Bg8-raw", "DSV-Bg8-shrunk", *ev.SWAPS, *ev.SWAPS.values()} <= macro.keys()
        for key, row in macro.items():
            assert key in md
            assert sum(row["winner_histogram"]) == pytest.approx(6 * len(ids))
            assert row["matching"] + row["population"] == pytest.approx(row["contrasts"][ev.SF]["delta_H"])
    assert report["agreement"]["raw"] == dict(n=600, exact=204, within_one=402,
                                               exact_pct=34., within_one_pct=67.)
    splits = report["split_delta_sf"][ev.PRIMARY]
    assert .2 * splits["pilot20"] + .2 * splits["fresh20"] + .6 * splits["rep60"] == pytest.approx(deltas["dev100"])


def test_launcher_syntax():
    path = Path(__file__).resolve().parents[1] / "scripts/run_phase12_r8_wikibank.sh"
    subprocess.run(["bash", "-n", path], check=True)
