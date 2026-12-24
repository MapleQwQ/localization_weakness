"""CPU-only tests for the isolated pilot."""

from collections import Counter
from copy import deepcopy
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from locweak.empirical.config import alphaedit_config_for, rome_config_for
from locweak.empirical.metrics_v7 import compute_empirical_h
from locweak.phase21_oprank.oprank_frozen import (
    compute_transfer_spillover_single_layer,
    select_oprank_static_from_bank,
)
from locweak.phase34_pilot import analyze, editors, prepare
from locweak.phase34_pilot import datasets as data
from locweak.phase34_pilot import registry as reg
from locweak.phase34_pilot import run_locators as loc
from locweak.phase34_pilot import screening as w0
from locweak.phase34_pilot.run_endpoints import load_done, metrics, required_pairs


def test_frozen_hash(monkeypatch):
    assert (
        reg.verify_frozen_oprank()
        == "6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5"
    )
    monkeypatch.setattr(reg, "file_sha", lambda _: "invalid")
    with pytest.raises(ValueError):
        reg.verify_frozen_oprank()


@pytest.mark.parametrize("tag", reg.PILOT_MODELS)
def test_registry(tag):
    reference = "llama3.1" if tag == reg.DEEPSEEK else tag
    assert editors.pilot_rome_config(tag, "x") == rome_config_for(reference, "x")
    assert editors.pilot_rome_config(tag, "x").proxy_mom2_cache == "x"
    assert editors.pilot_alphaedit_config(tag, "x") == alphaedit_config_for(
        reference, "x"
    )
    assert [reg.FIXED_LAYERS[tag, ed] for ed in reg.EDITORS] == [
        5,
        5 if tag == "gpt-j-6b" else 6,
    ]
    assert reg.cov_dir_for(tag).parent == (
        reg.P34_COV_ROOT if tag == reg.DEEPSEEK else reg.RESULTS_DIR / "cov_cache"
    )
    if tag in ("qwen3-8B", "llama3.1"):
        for fn in (editors.pilot_alphaedit_config, editors.pilot_rome_config):
            assert fn(reg.DEEPSEEK, "x") == fn(tag, "x")


class Tokenizer:
    bos_token_id = 100000
    eos_token_id = 100001
    eos_token = "end"
    pad_token = None

    @property
    def pad_token_id(self):
        return 100001 if self.pad_token == "end" else None

    def __call__(self, text, **kwargs):
        return {
            "input_ids": [self.bos_token_id, 42],
            "offset_mapping": [(0, 0), (0, len(text))],
        }


def test_special_tokens():
    tok = Tokenizer()
    model = SimpleNamespace(
        config=SimpleNamespace(),
        generation_config=SimpleNamespace(bos_token_id=1, eos_token_id=2),
    )
    reg.sync_deepseek_tokens(model, tok)
    for cfg in (model.config, model.generation_config):
        assert cfg.bos_token_id == 100000
        assert cfg.eos_token_id == cfg.pad_token_id == 100001
    tok.bos_token_id = 1
    with pytest.raises(ValueError):
        reg.sync_deepseek_tokens(model, tok)


@pytest.mark.parametrize(
    "name",
    ["cf_confirm", "zsre_confirm", "CF_CONFIRM.json", "x/zsre_confirm/test.json"],
)
def test_guard(name):
    with pytest.raises(ValueError):
        data.guard_path(name)


@pytest.mark.parametrize(
    "bad", ["where ____?", "where ____ now ____", "____", "where", "where _____", None]
)
def test_blank(bad):
    assert data.clean_blank(bad) is None
    assert data.clean_blank("When is it  ____   ") == "When is it"


def wfd(i):
    def neighbor(sid, label, answer):
        return {
            "subject": {"id": sid, "label": label},
            "objects": [{"prompt": "Other lives in ____", "object": {"label": answer}}],
        }

    name = f"Person {i}"
    return {
        "is_replace": True,
        "subject": {"id": f"Q{i}", "label": name},
        "update_prompt": name + " lives in ____",
        "objects": [
            {"decision": k, "label": l, "id": l}
            for k, l in (("new", "London"), ("obsolete", "Paris"))
        ],
        "generalization_prompts": [
            "Bad ____ example",
            name + " lives in ____",
            "Where ____",
            "Where ____",
        ],
        "neighborhood": [
            neighbor(f"Q{i}", "Other", "self"),
            neighbor("X", name.upper(), "self"),
            neighbor("X", "Other", "Rome"),
            neighbor("X", "Other", "Roma"),
        ],
    }


def test_wfd_filters():
    raw = wfd(1)
    row = data.normalize_wfd(raw, 1, Counter())
    assert row["locality"] == [
        {"prompt": "Other lives in", "targets": ["Rome", "Roma"]}
    ]
    assert row["generalization_prompts"] == ["Where"]
    for key in ("id", "label"):
        bad = deepcopy(raw)
        bad["objects"][0][key] = bad["objects"][1][key]
        assert data.normalize_wfd(bad, 1, Counter()) is None
    raw["update_prompt"] += " here"
    assert data.normalize_wfd(raw, 1, Counter()) is None


def test_wfd_parquet(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    p = tmp_path / "sample.parquet"
    pq.write_table(pa.Table.from_pylist([wfd(i) for i in range(500)] + [wfd(0)]), p)
    monkeypatch.setattr(
        data, "load_forbidden_historical_subjects", lambda: {"person 0", "person 5"}
    )
    pool = data.parse_wikifactdiff_raw(p)
    assert pool["audit"]["unique"] == 500
    assert pool["bank"] == data.parse_wikifactdiff_raw(p)["bank"]
    assert len(pool["bank"]) == 20
    assert all(set(r) == {"subject", "case_id", "prompt"} for r in pool["bank"])
    a, b = data.subjects(pool["bank_pool"]), data.subjects(pool["test"])
    assert not a & b and len(a | b) == 498
    for name in a | b:
        assert (name in a) == (
            int(sha256(f"Phase34-WFD-Part-v1|{name}".encode()).hexdigest(), 16) % 10
            == 0
        )


def hop(head="Q1", prop="P1", tail="Q2"):
    return {
        "path": ["h_e", "r_e", "t_e"],
        "subject": "Ada",
        "head_entity": {"id": head, "label": "Ada", "aliases": ["A"]},
        "property": {"id": prop},
        "tail_entity": {
            "datatype": "wikibase-item",
            "value": {"id": tail, "label": "UK", "aliases": ["Britain", "uk", ""]},
        },
        "target": "UK",
        "prompt": "Ada lives in",
    }


def ue(s="SS"):
    def query(h, p):
        return {
            "path_type": "single",
            "paths": [h["path"] + ["f", "s"]],
            "one_hops": [h],
            "prompt": p,
            "target": h["target"],
        }

    lh = hop("Q1", "P2", "Q4") if s == "SS" else hop("Q3", "P1", "Q4")
    lh["path"] = ["h_l", "r_l", "t_l"]
    return {
        "edit": {**hop(), "target": "UK (Britain)"},
        "generality": {"0": query(hop(), "Home of Ada")},
        "locality": {"0": query(lh, "Other")},
    }


@pytest.mark.parametrize("s", ["SS", "RS"])
def test_strata(s):
    raw = ue(s)
    row = data.normalize_uniedit(raw, "a", Counter())
    assert row["stratum"] == s
    assert row["target"] == "UK" and row["target_aliases"] == ["UK", "Britain"]
    assert row["locality"][0]["targets"] == ["UK", "Britain"]
    assert data.canonical(
        {"target": "1984 AD", "tail_entity": {"datatype": "time"}}
    ) == ("1984 AD", ["1984 AD"])


@pytest.mark.parametrize(
    "failure",
    [
        "MH",
        "RR",
        "SER",
        "SA",
        "OA",
        "OS",
        "1-NF",
        "loc_reverse",
        "loc_mh",
        "tail_ss",
        "mismatch",
        "dup",
        "missing",
    ],
)
def test_strict_rejections(failure):
    raw = ue("RS")
    g, lq = raw["generality"]["0"], raw["locality"]["0"]
    gh, lh = g["one_hops"][0], lq["one_hops"][0]
    if failure == "MH":
        g["paths"] *= 2
    elif failure == "RR":
        g["paths"] = [["t_e", "r_e", "h_e", "b", "s"]]
    elif failure == "SER":
        raw["generality"]["0"] = {
            "path_type": "double",
            "single_path1": g,
            "single_path2": g,
        }
    elif failure == "SA":
        gh["subject"] = "A"
    elif failure == "OA":
        gh["target"] = "Britain"
    elif failure == "OS":
        lh["head_entity"]["id"] = "Q2"
    elif failure == "1-NF":
        lh["head_entity"]["id"] = "Q1"
    elif failure == "loc_reverse":
        lq["paths"][0][3] = "b"
    elif failure == "loc_mh":
        lq["paths"] *= 2
    elif failure == "tail_ss":
        lh["tail_entity"]["value"]["id"] = "Q1"
    elif failure == "mismatch":
        gh["property"]["id"] = "P5"
    elif failure == "dup":
        g["prompt"] = lq["prompt"]
    else:
        del raw["locality"]["0"]
    assert data.normalize_uniedit(raw, "a", Counter()) is None


def test_w0(monkeypatch):
    row = data.normalize_wfd(wfd(1), 1, Counter())
    monkeypatch.setattr(w0, "generate_text", lambda *a, **k: ["Paris", " ROMA city"])
    rec = w0.screen_batch(None, Tokenizer(), [row])[0]
    assert rec["base_loc_outputs"] == {"0": "roma"} and rec[
        "base_correct_loc_indices"
    ] == [0]
    assert rec["base_knows_old"] and w0.eligible(rec, "cf_sealed")
    rec["base_knows_old"] = False
    assert not w0.eligible(rec, "cf_sealed") and w0.eligible(rec, "wikifactdiff")
    monkeypatch.setattr(w0, "generate_text", lambda *a, **k: ["London", "berlin"])
    rec = w0.screen_batch(None, Tokenizer(), [row])[0]
    assert not w0.eligible(rec, "wikifactdiff") and rec["base_loc_outputs"] == {
        "0": "berlin"
    }


def test_loc_separation():
    row = data.normalize_uniedit(ue(), "a", Counter())
    row.update(
        base_correct_loc_indices={"m": [0]}, base_loc_outputs={"m": {"0": "britain"}}
    )
    outputs = ["UK", "Britain", "UK"]
    factual = metrics(row, "m", outputs, 1)
    assert (
        factual["loc_base_preserved"] == 0 and factual["loc"] == factual["h_score"] == 1
    )
    fallback = metrics(row, "m", outputs, 1, True)
    assert fallback["h_score"] == 0 and fallback["loc_factual"] == 1
    with pytest.raises(ValueError):
        analyze.summarize([factual, fallback])


def test_balancing_and_shortfalls():
    rows = [
        {"case_id": str(i), "subject": str(i), "stratum": "SS" if i < 23 else "RS"}
        for i in range(35)
    ]
    used = set()
    assert Counter(r["stratum"] for r in prepare.select(rows, used)) == {
        "SS": 10,
        "RS": 10,
    }
    assert len(prepare.select(rows, used)) == 15
    assert Counter(r["stratum"] for r in prepare.select(rows[:25], set())) == {
        "SS": 18,
        "RS": 2,
    }


def test_harmonic():
    for i in range(4):
        values = [1] * 4
        values[i] = 0
        assert compute_empirical_h(*values) == 0
    assert compute_empirical_h(1, 0.5, 0.25, 0.8) == pytest.approx(
        4 / (1 + 2 + 4 + 1.25)
    )


def test_dedup_and_resume(tmp_path):
    cases = {"a": {"picks": dict(zip(loc.METHODS, [3, 5, 5, 3]))}}
    pairs = required_pairs(cases)
    assert pairs == {("a", 3), ("a", 5)}
    path = tmp_path / "journal.jsonl"
    for cid, layer in pairs:
        w0.append_records(
            path,
            [
                {
                    "case_id": cid,
                    "layer": layer,
                    "manifest_hash": "abc",
                    "weight_restored": True,
                }
            ],
        )
    done = load_done(path, "abc")
    assert not required_pairs(cases, done=done)
    assert required_pairs(cases, True, done) == {
        ("a", i) for i in range(30) if i not in (3, 5)
    }
    with pytest.raises(ValueError):
        load_done(path, "stale")


def test_frozen_loo(monkeypatch):
    depth = 28
    gen = torch.Generator().manual_seed(17)
    keys = torch.randn((21, 3, depth, 4), generator=gen)
    duals = torch.randn((21, depth, 4), generator=gen)
    cache = [(SimpleNamespace(id=str(i)), {"rome": duals[i]}) for i in range(21)]
    monkeypatch.setattr(loc, "capture", lambda *a: (keys[:20], cache[:20]))
    monkeypatch.setattr(
        loc.trajectory, "extract_editor_dual", lambda m, t, r, l, e, h, c: c[l]
    )
    got = loc.score_bank(
        None,
        None,
        "wikifactdiff",
        "gpt-j-6b",
        {"rome": SimpleNamespace(hparams=None)},
        [{"case_id": str(i)} for i in range(20)],
        (keys[20:], cache[20:]),
    )["editors"]["rome"]
    arrays = np.array(
        [
            [
                compute_transfer_spillover_single_layer(
                    keys[i, 1:, l],
                    keys[[j for j in range(20) if j != i], 0, l],
                    duals[i, l],
                )
                for l in range(depth)
            ]
            for i in range(20)
        ]
    )
    layer, picks, means = select_oprank_static_from_bank(
        arrays[:, :, 0], arrays[:, :, 1]
    )
    assert got["static"]["bank_picks"] == picks
    assert got["static"]["bank_mean_scores"] == pytest.approx(means)
    assert got["cases"]["20"]["picks"]["OpRank-Static"] == layer


def test_freeze_synthetic_prefix(tmp_path, monkeypatch):
    monkeypatch.setattr(w0, "SCREEN", tmp_path / "screen")
    monkeypatch.setattr(prepare, "PREP", tmp_path / "prepared")
    monkeypatch.setattr(prepare, "load_forbidden_historical_subjects", set)
    rows = []
    for i in range(50):
        row = data.normalize_uniedit(ue(("SS", "RS")[i % 2]), str(i), Counter())
        rows.append(
            {
                **row,
                "subject": f"Person {i}",
                "subject_id": f"Q{i}",
                "prompt": f"Person {i} lives in",
            }
        )
    bank = [
        {
            "case_id": f"b{i}",
            "subject": f"Bank {i}",
            "subject_id": f"B{i}",
            "prompt": f"Bank {i} is",
        }
        for i in range(40)
    ]
    pool = data._pool(rows, bank, Counter(), "UE", set())
    monkeypatch.setattr(prepare, "load_pools", lambda ds: {ds: pool})
    for tag in reg.PILOT_MODELS:
        path = w0.screen_path("uniedit", tag)
        recs = [
            {
                "case_id": r["case_id"],
                "row_hash": w0.fingerprint(r),
                "stratum": r["stratum"],
                "aligned": True,
                "already_target_new": False,
                "base_knows_old": None,
                "base_loc_outputs": {"0": "uk"},
                "base_correct_loc_indices": [0] if i < 8 or tag != reg.DEEPSEEK else [],
                "checkpoint_identity": tag,
            }
            for i, r in enumerate(rows)
        ]
        w0.append_records(path, recs)
        w0.save(
            path.with_suffix(".json"),
            {
                "w0": w0.funnel(recs, "uniedit"),
                "structural": pool["audit"],
                "bank_hash": w0.fingerprint(pool["bank"]),
                "model": {"checkpoint_identity": tag},
            },
        )
    prepare.prepare(["uniedit"])
    frozen = data.read(prepare.manifest_path("uniedit"))
    assert frozen["audit"]["joint"]["factual"] == 8
    assert frozen["audit"]["joint"]["preservation"] == 50
    assert len(frozen["test"]) == 8
    assert len(frozen["preservation_fallback"]) == 20
    assert not data.subjects(frozen["test"]) & data.subjects(
        frozen["preservation_fallback"]
    )
    assert all(len(r) == 3 for r in frozen["bank"] + frozen["extra_bank_pool"])
    prepare.prepare(["uniedit"])
    assert data.read(prepare.manifest_path("uniedit")) == frozen


def test_full_scan_reporting(tmp_path, monkeypatch):
    from locweak.phase34_pilot import run_endpoints as ep

    for module in (ep, analyze, loc):
        monkeypatch.setattr(module, "P34_RESULTS_DIR", tmp_path)
    monkeypatch.setattr(prepare, "PREP", tmp_path)
    ds = "cf_sealed"
    rows = [{"case_id": str(i), "dataset": ds} for i in range(20)]
    manifest = {
        "dataset": ds,
        "test": rows,
        "preservation_fallback": [],
        "oprank_sha256": reg.SHA,
    }
    w0.save(prepare.manifest_path(ds), manifest)
    plan = {"manifest_hash": w0.fingerprint(manifest), "editors": {}, "extra_banks": []}
    for ed in reg.EDITORS:
        fixed = reg.FIXED_LAYERS[reg.DEEPSEEK, ed]
        plan["editors"][ed] = {
            "static": {"layer": 4, "bank_pick_counts": {"4": 20}},
            "cases": {
                r["case_id"]: {"picks": dict(zip(loc.METHODS, [1, fixed, 4, 7]))}
                for r in rows
            },
        }
        records = [
            {
                "case_id": r["case_id"],
                "layer": i,
                "manifest_hash": plan["manifest_hash"],
                "weight_restored": True,
                "eff": 1,
                "gen": 1,
                "loc": 1,
                "kr": i / 30,
                "h_score": compute_empirical_h(1, 1, 1, i / 30),
                "loc_protocol": "factual",
                "loc_base_preserved": 0,
            }
            for i in range(30)
            for r in rows
        ]
        w0.append_records(ep.endpoint_path(ds, reg.DEEPSEEK, ed), records)
    w0.save(loc.locator_path(ds, reg.DEEPSEEK), plan)
    analyze.run()
    result = data.read(tmp_path / "phase34_summary.json")
    assert result["correlations"]["spearman"] == pytest.approx(1)
    assert result["pilot_b"]["rome"]["best_layer"] == 29
    assert len(result["panels"]) == 2
    assert "EAMET Ref L4" in (tmp_path / "phase34_summary.md").read_text()
    assert (tmp_path / "fig_deepseek_full_scan.pdf").read_bytes().startswith(b"%PDF")
    assert (tmp_path / "fig_deepseek_full_scan.png").read_bytes().startswith(b"\x89PNG")
