"""CPU checks for Phase 35, including a read-only replay of the archived evaluation."""

import functools
import json
import operator
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from locweak.empirical.config import alphaedit_config_for, rome_config_for
from locweak.phase4_utils import fingerprint, norm_text
from locweak.phase16_eval.run_endpoints import deterministic_random_layer as random16
from locweak.phase16_eval.stats import holm_bonferroni
from locweak.phase21_oprank.run_m1_m2_endpoints import (
    deterministic_random_layer as random21,
)
from locweak.phase28_fixed import analyze_fixed_revision as ref
from locweak.phase28_fixed.common import DYNAMIC, STATIC, read, rows
from locweak.phase34_pilot import registry
from locweak.phase35_deepseek import analyze
from locweak.phase35_deepseek import config as c
from locweak.phase35_deepseek import run_endpoints as ep
from locweak.phase35_deepseek import run_external_locators as ext
from locweak.phase35_deepseek import run_lga as lga
from locweak.phase35_deepseek import run_oprank_ros_multibank as op
from locweak.phase35_deepseek import screen_confirm as screen
from locweak.phase35_deepseek import statistics as stats


def test_frozen_hash_and_identity(monkeypatch):
    assert (
        c.verify_frozen_oprank()
        == "6a9e9e040e17423d1d1fba7c453016cfb68cbb06e0afae81a5397c779c42f1d5"
    )
    assert c.checked_cov(c.MODEL, c.CHECKPOINT) == c.DEEPSEEK_COV_DIR
    monkeypatch.setattr(registry, "file_sha", lambda _: "wrong")
    with pytest.raises(ValueError, match="SHA"):
        c.verify_frozen_oprank()


@pytest.mark.parametrize("ds", c.ALL_DATASETS)
def test_random_exact_all_candidates(ds):
    old = random16 if ds in c.PRIMARY_DATASETS else random21
    for r in c.load_dataset_payload(ds)["test"]:
        for ed in c.EDITORS:
            cid = r["case_id"]
            assert c.deterministic_random_layer(ds, ed, cid) == old(
                ds, c.MODEL, ed, cid, 30
            )


def test_hyperparameters_and_locators():
    assert c.FIXED_LAYERS == {"rome": 5, "alphaedit": 6}
    wilke = ext.make_locator("wilke")
    assert wilke.scanning_ceiling == c.WILKE_CEILING == c.DEPTH // 2 == 15
    for tag in ("llama3.1", "qwen3-8B"):
        assert wilke.rome.hparams == rome_config_for(tag, c.DEEPSEEK_COV_DIR)
        assert c.pilot_alphaedit_config(
            c.MODEL, c.DEEPSEEK_COV_DIR
        ) == alphaedit_config_for(tag, c.DEEPSEEK_COV_DIR)
    ct, fidal = ext.make_locator("ct"), ext.make_locator("fidal")
    assert (ct.samples, ct.window, ct.seed) == (10, 10, 42)
    assert (fidal.steps, fidal.lr, fidal.seed, fidal.top_k, fidal.formula) == (
        60,
        1e-4,
        42,
        1,
        "eq4",
    )


def test_primary_hashes_validity_and_pilots(monkeypatch):
    for ds, n in zip(c.PRIMARY_DATASETS, [127, 78, 75, 80], strict=True):
        split = screen.build_split(ds)
        assert len(split["valid"]) == n + 20
        assert sum(r["pilot_a"] for r in split["screening"].values()) == 20
        assert sum(r["pilot_b"] for r in split["screening"].values()) == (
            20 if ds == "cf_sealed" else 0
        )
    first = list(rows(screen.screen_path("zsre")))
    first[0]["row_hash"] = "stale"
    monkeypatch.setattr(screen, "rows", lambda _: first)
    with pytest.raises(ValueError, match="W0"):
        screen.build_split("zsre")


def test_confirmation_screens():
    row = {
        "aligned": True,
        "already_target_new": False,
        "base_knows_old": True,
        "base_loc_outputs": {"0": "a b"},
        "base_correct_loc_indices": [1],
    }
    assert not screen.exclusion_reasons(row, "cf_confirm")
    for change in ({"base_knows_old": False}, {"base_correct_loc_indices": []}):
        assert screen.exclusion_reasons(row | change, "cf_confirm")
        assert not screen.exclusion_reasons(row | change, "zsre_confirm")
    assert screen.exclusion_reasons(row | {"base_loc_outputs": {}}, "zsre_confirm")
    for ds in c.CONFIRM_DATASETS:
        for change in ({"aligned": False}, {"already_target_new": True}):
            assert screen.exclusion_reasons(row | change, ds)


def test_confirmation_resume_and_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(screen, "P35_DATA_DIR", tmp_path)
    monkeypatch.setattr(screen, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(screen, "load_model", lambda _: (None, None))
    batches = []

    def fake_screen(model, tok, items):
        batches.append(len(items))
        return [
            {
                "case_id": r["case_id"],
                "row_hash": fingerprint(r),
                "aligned": True,
                "already_target_new": False,
                "base_knows_old": True,
                "base_loc_outputs": {"0": "first"},
                "base_correct_loc_indices": [0],
            }
            for r in items
        ]

    monkeypatch.setattr(screen, "screen_batch", fake_screen)
    screen.run("cpu")
    assert sum(batches) == 400
    out = read(screen.MANIFEST)
    assert (
        sum(
            r["screening_overlap_10"]
            for r in out["datasets"]["cf_confirm"]["screening"].values()
        )
        == 10
    )
    monkeypatch.setattr(
        screen, "load_model", lambda _: pytest.fail("resumed model load")
    )
    screen.run("cpu")
    assert read(screen.MANIFEST) == out


def test_unified_remap_restoration_and_journal(tmp_path, monkeypatch):
    ds = "zsre_confirm"
    row = {
        "dataset": ds,
        "base_correct_loc_indices": [],
        "base_loc_outputs": {"0": "yes"},
    }
    job = (ds, "rome", "cid", 5)
    edit = SimpleNamespace(
        weight_restored=True, delta_l2=1.0, cost=SimpleNamespace(time_s=1.0)
    )
    editor = SimpleNamespace(edit=lambda *a, **k: nullcontext(edit))
    panel = SimpleNamespace(evaluate_kr=lambda *a, **k: (1.0, 204, 204))

    def unified(model, tok, r, indices, *, base_loc_outputs):
        assert (
            r["dataset"] == "zsre"
            and indices == []
            and base_loc_outputs == {"0": "yes"}
        )
        return {"eff": 1, "gen": 1, "loc": 1}

    monkeypatch.setattr(ep, "evaluate_post_edit_unified", unified)
    expected = {"manifest_hash": "pin"}
    args = (job, row, None, None, editor, panel, None, expected)
    result = ep.evaluate_one(*args)
    assert result["dataset"] == row["dataset"] == ds and result["h_score"] == 1
    monkeypatch.setattr(ep, "EP", tmp_path)
    path = tmp_path / "ep_s0of1.jsonl"
    ep.checkpoint(path, result)
    assert ep.read_done({"jobs": [job]}, {"rome": expected}) == {job: result}
    ep.checkpoint(path, result)
    with pytest.raises(ValueError, match="duplicate"):
        ep.read_done({"jobs": [job]}, {"rome": expected})
    for change in (
        {"weight_restored": False},
        {"delta_l2": float("nan")},
        {"h_score": float("inf")},
        {"manifest_hash": "other"},
    ):
        with pytest.raises(ValueError):
            ep.validate_record(result | change, expected)
    edit.weight_restored = False
    with pytest.raises(ValueError):
        ep.evaluate_one(*args)


def test_lga_and_isolated_banks():
    assert all(len(lga.calibration(ds)) == 20 for ds in c.PRIMARY_DATASETS)
    profiles = np.tile(np.arange(30, dtype=float), (20, 1))
    profiles[-1, 0] = 10000
    picks = lga.summarize(profiles)
    assert picks["lga_layer"] == picks["within_layer_iqr_layer"] == 29
    assert picks["unfiltered_layer"] == 0
    extra = [
        norm_text(r["subject"])
        for banks in op.extra_banks().values()
        for bank in banks.values()
        for r in bank
    ]
    blocked = {
        norm_text(r["subject"])
        for ds in c.ALL_DATASETS
        for field in ("bank", "test")
        for r in c.load_dataset_payload(ds)[field]
    }
    blocked.update(
        norm_text(r["subject"])
        for ds in c.PRIMARY_DATASETS
        for r in lga.calibration(ds)
    )
    assert len(set(extra)) == 400 and not blocked.intersection(extra)
    assert c.ORIGINAL not in c.BANK_IDS


def test_cpu_duals_loo_and_matched_bank(monkeypatch):
    monkeypatch.setattr(op, "DEPTH", 3)
    generator = torch.Generator().manual_seed(42)

    def capture(model, tok, records, editors):
        probes = torch.rand(len(records), 3, 3, 5, generator=generator)
        return probes, [
            {"rome": [[p[0, i]] * 3 for i in range(3)], "alphaedit": p[0]}
            for p in probes
        ]

    monkeypatch.setattr(op, "capture", capture)
    editors = {"alphaedit": SimpleNamespace(hparams=SimpleNamespace(l2=10.0))}
    factors = [(torch.eye(5), torch.eye(5))] * 3
    bank = [{"case_id": str(i)} for i in range(20)]
    summary, bare, contexts = op.score_bank(None, None, bank, editors, factors, True)
    for ed in c.EDITORS:
        assert len(summary["editors"][ed]["bank_picks"]) == 20
        assert (
            summary["mechanism"][ed]["Static-SwappedRaw"]["selected_layer"]
            == summary["editors"][op.opposite(ed)]["selected_layer"]
        )
    negatives = {bid: bare for bid in (c.ORIGINAL, *c.BANK_IDS)}
    picks, matched = op.score_requests(
        None, None, bank[:2], editors, factors, contexts, negatives
    )
    for ed in c.EDITORS:
        assert set(matched[ed]) == set(c.BANK_IDS)
        assert all(
            by_id["0"] == picks[ed]["0"]["OpRank-AllL"]
            for by_id in matched[ed].values()
        )


def test_fidal_one_pass_and_resume(monkeypatch, tmp_path):
    ds = "cf_sealed"
    calls = []

    def locate(*args):
        calls.append(1)
        return SimpleNamespace(
            metadata={
                "eq4_picks": {"down@1": 4, "all@1": 7},
                "selected_modules": {"all@1": "up_proj"},
            }
        )

    monkeypatch.setattr(ext, "LOC", tmp_path)
    monkeypatch.setattr(ext, "make_locator", lambda _: SimpleNamespace(locate=locate))
    monkeypatch.setattr(ext, "load_model", lambda _: (None, None))
    monkeypatch.setattr(ext, "load_manifest", dict)
    monkeypatch.setattr(
        ext, "valid_rows", lambda *_: c.load_dataset_payload(ds)["test"][:3]
    )
    for _ in range(2):
        ext.run("fidal", 0, 2, "cpu", [ds])
    assert len(calls) == 2
    path = next(tmp_path.glob("*.jsonl"))
    assert read(path.with_suffix(".done"))["n"] == 2
    r = next(rows(path))
    assert (r["FiDAL-down@1"], r["FiDAL-all@1"], r["selected_modules"]["all@1"]) == (
        4,
        7,
        "up_proj",
    )


def test_policy_union_and_balanced_shards():
    picks = {
        ed: {
            "x": {
                **dict.fromkeys(ref.DYNAMIC_KEYS.values(), 4),
                "ROS-Unit-AllL": 9,
                "OpRank-AllL": 4,
            }
        }
        for ed in c.EDITORS
    }
    votes = {"rome": {"selected_layer": 2}, "alphaedit": {"selected_layer": 7}}
    static = {
        ed: {
            STATIC: votes[ed],
            **{"Static-" + k: votes[op.opposite(ed)] for k in ref.CONTROLS},
        }
        for ed in c.EDITORS
    }
    loc = {"picks": picks, "original": {"editors": votes, "mechanism": static}}
    mb = {
        "banks": {bid: {"editors": votes} for bid in c.BANK_IDS},
        "same_bank_alll": {
            ed: {bid: {"x": i} for i, bid in enumerate(c.BANK_IDS)} for ed in c.EDITORS
        },
    }
    policy = ep.policies(
        "cf_confirm",
        "rome",
        "x",
        {"CT": 5, "WilKE": 3, "FiDAL-all@1": 8, "FiDAL-down@1": 8},
        {"lga_layer": 1, "unfiltered_layer": 2},
        loc,
        mb,
    )
    assert policy["Static-SwappedRaw"] == 7 and policy[STATIC] == 2
    assert len([k for k in policy if "/" in k]) == 20
    assert all(c.ORIGINAL not in k for k in policy)
    choices = {
        "cf_confirm": {"rome": {str(i): policy | {"Random": i % 30} for i in range(43)}}
    }
    jobs = ep.union_jobs(choices)
    assert len(jobs) == len(set(jobs)) < 43 * len(policy)
    shards = ep.balanced_shards(jobs, 4, jobs[:5])
    assert shards == ep.balanced_shards(reversed(jobs), 4, jobs[:5])
    assert sorted(functools.reduce(operator.iadd, shards, [])) == jobs[5:]
    assert max(map(len, shards)) - min(map(len, shards)) <= 11
    assert sum(len({j[:3] for j in s}) for s in shards) == 43


def test_statistics_against_phase28():
    keys = [("wiki_cf", "2"), ("wiki_recent", "1"), ("zsre", "a"), ("wiki_cf", "10")]
    x = np.array([1.0, 0.0, 0.0, 1.0])
    y = np.zeros(4)
    got = stats.paired_inference(keys, x, y)
    assert got == ref.infer(keys, x, y) and got["mean_a"] == pytest.approx(1 / 3)
    assert stats.metrics(keys, np.broadcast_to(x[:, None, None], (4, 2, 5)))[
        "H"
    ] == pytest.approx(1 / 3)
    raw = {"x": 0.1, "y": 0.001, "z": 0.05}
    adjusted = ref.adjust({k: {"p_two_sided": v} for k, v in raw.items()})
    assert {k: d["p_holm"] for k, d in adjusted.items()} == holm_bonferroni(raw)
    values = {m: np.zeros((4, 2, 5)) for m in ref.METHODS}
    banks = {m: np.zeros((10, 4, 2, 5)) for m in ref.FOCAL}
    banks[DYNAMIC][0] = 1
    table = stats.bank_summary(keys, values, banks)
    assert table["dynamic_minus_static"] == ref.infer(keys, np.full(4, 0.1), y, 202705)
    assert table["means"][DYNAMIC]["H=0%"] == 90
    assert (
        table["bank_tests"]["D>S"]["tests"]["1"]["p_two_sided"]
        == ref.infer(keys, np.ones(4), y, 202706)["p_two_sided"]
    )


def test_shared_id_ragged_inference():
    keys = [("ds", str(i).zfill(2)) for i in range(20)]
    a = np.arange(40, dtype=float).reshape(20, 2) / 40
    a[0, 1] = np.nan
    b = a * 0
    result = stats.paired_inference(keys, a, b)
    assert stats.paired_inference(keys[::-1], a[::-1], b[::-1]) == result
    assert result["delta"] == pytest.approx(np.nanmean(a, 0).mean())
    rng = np.random.default_rng(2027)
    ix = rng.integers(0, 20, size=(10000, 20))
    boot = np.nanmean(a[ix], axis=1).mean(1)
    signs = rng.choice((-1.0, 1.0), size=(10000, 20))
    flips = np.nanmean(signs[:, :, None] * a, axis=1).mean(1)
    np.testing.assert_allclose(result["ci95"], np.percentile(boot, [2.5, 97.5]))
    assert (
        result["p_two_sided"]
        == (1 + (abs(flips) >= abs(result["delta"]) - 1e-12).sum()) / 10001
    )


def test_exact_archived_plan_a_and_common_intersection():
    panels, actual = analyze.historical()
    archive = read(ref.P28_OUT_DIR / "fixed_revision_report.json")["evaluation"]
    assert actual == {k: archive[k] for k in ("original", "matched_10")}
    ds = "cf_sealed"
    h = panels[ds]
    d = analyze.Panel(
        h.keys[1:],
        {m: v[1:, :2] for m, v in h.values.items()},
        {m: v[:, 1:, :2] for m, v in h.banks.items()},
    )
    full = analyze.combined({ds: h}, {ds: d}, False)[ds]
    common = analyze.combined({ds: h}, {ds: d}, True)[ds]
    assert len(full.keys) == 150 and len(common.keys) == 149
    assert np.isnan(full.values[STATIC][0, 6:]).all()
    np.testing.assert_equal(common.banks[STATIC], full.banks[STATIC][:, 1:])
    json.dumps(actual, allow_nan=False)


def test_cpu_shards_to_report(tmp_path, monkeypatch):
    """Run planning, four sequential workers, resume and both reports in temporary storage."""
    for module in (ep, analyze):
        monkeypatch.setattr(module, "LOC", tmp_path)
        monkeypatch.setattr(module, "PLAN", tmp_path / "endpoint_plan.json")
        monkeypatch.setattr(module, "MULTIBANK", tmp_path / "multibank.json")
    monkeypatch.setattr(ep, "LGA", tmp_path / "lga.json")
    monkeypatch.setattr(ep, "EP", tmp_path / "endpoints")
    monkeypatch.setattr(ep, "SCHEDULE", ep.EP / "assignment.json")
    monkeypatch.setattr(analyze, "P35_RESULTS_DIR", tmp_path)
    manifest = {**c.provenance(), "overlap_audit_available": True, "datasets": {}}
    for ds in c.ALL_DATASETS:
        ids = [r["case_id"] for r in c.load_dataset_payload(ds)["test"][:3]]
        rec = {
            "pilot_a": False,
            "screening_overlap_10": False,
            "base_correct_loc_indices": [0],
            "base_loc_outputs": {"0": "abc"},
        }
        manifest["datasets"][ds] = {
            "valid": ids,
            "screening": dict.fromkeys(ids, rec),
            "excluded": {},
        }
    for module in (ep, analyze):
        monkeypatch.setattr(module, "load_manifest", lambda: manifest)
    digest = fingerprint(manifest)
    votes = {
        ed: {
            "selected_layer": layer,
            "bank_pick_counts": {"2": 10, "7": 10},
            "had_modal_tie": True,
        }
        for ed, layer in zip(c.EDITORS, (2, 7), strict=True)
    }
    mechanism = {
        ed: {
            STATIC: votes[ed],
            **{"Static-" + k: votes[op.opposite(ed)] for k in ref.CONTROLS},
        }
        for ed in c.EDITORS
    }
    mb = {}
    for ds, split in manifest["datasets"].items():
        ids = split["valid"]
        picks = {
            ed: {
                key: {
                    **dict.fromkeys(ref.DYNAMIC_KEYS.values(), 3),
                    "OpRank-AllL": 3,
                    "ROS-Unit-AllL": 6,
                }
                for key in ids
            }
            for ed in c.EDITORS
        }
        ep.save(
            ep.LOC / f"oprank_ros_{ds}.json",
            {
                "dataset": ds,
                "manifest_hash": digest,
                "picks": picks,
                "original": {"editors": votes, "mechanism": mechanism},
            },
        )
        for name, fields in ext.FIELDS.items():
            path = ep.LOC / f"ext_{ds}_{name}_s0of1.jsonl"
            for cid in ids:
                ep.checkpoint(
                    path,
                    {
                        "manifest_hash": digest,
                        "dataset": ds,
                        "model": c.MODEL,
                        "case_id": cid,
                        **dict.fromkeys(fields, 4),
                    },
                )
            ep.save(path.with_suffix(".done"), {"n": len(ids), "manifest_hash": digest})
        if ds in c.MULTIBANK_DATASETS:
            mb[ds] = {
                "banks": {key: {"editors": votes} for key in c.BANK_IDS},
                "bank0_parity_checked": 6,
                "bank0_parity_mismatches": 0,
                "same_bank_alll": {
                    ed: dict.fromkeys(c.BANK_IDS, dict.fromkeys(ids, 4))
                    for ed in c.EDITORS
                },
            }
    ep.save(
        ep.LGA,
        {
            "manifest_hash": digest,
            "datasets": {
                key: {"lga_layer": 3, "unfiltered_layer": 7} for key in c.ALL_DATASETS
            },
        },
    )
    ep.save(ep.MULTIBANK, {"manifest_hash": digest, "datasets": mb})
    ep.run(True, 0, 4, "cpu")
    plan = read(ep.PLAN)
    edit = SimpleNamespace(
        weight_restored=True, delta_l2=1.0, cost=SimpleNamespace(time_s=0.0)
    )
    editor = SimpleNamespace(
        edit=lambda *a, **kw: nullcontext(edit), w0_cache=lambda *a: {}
    )
    monkeypatch.setattr(ep, "make_editors", lambda: dict.fromkeys(c.EDITORS, editor))
    monkeypatch.setattr(ep, "load_model", lambda _: (None, None))
    monkeypatch.setattr(
        ep,
        "evaluate_post_edit_unified",
        lambda *a, **k: {"eff": 1, "gen": 1, "loc": 0.5},
    )
    panel = SimpleNamespace(
        base_correct_indices=range(204),
        prepare_layer=lambda *a: None,
        evaluate_kr=lambda *a, **k: (1.0, 204, 204),
    )
    monkeypatch.setattr(ep, "PreparedMMLUPanel", lambda *a: panel)
    for shard in range(4):
        ep.run(False, shard, 4, "cpu")
    monkeypatch.setattr(ep, "load_model", lambda _: pytest.fail("Unexpected resume"))
    ep.run(False, 0, 4, "cpu")
    assert len(ep.read_done(plan, ep.pins(manifest, plan))) == plan["total"]
    deep = analyze.deepseek_panels(manifest, plan)
    history = {
        ds: analyze.Panel(
            p.keys,
            {m: np.tile(v, (1, 3, 1)) for m, v in p.values.items()},
            {m: np.tile(v, (1, 1, 3, 1)) for m, v in p.banks.items()},
        )
        for ds, p in deep.items()
    }
    monkeypatch.setattr(ref, "DRAWS", 10)
    monkeypatch.setattr(
        analyze,
        "historical",
        lambda: (history, analyze.tables(history, list(range(6)))),
    )
    analyze.run()
    report = read(tmp_path / "phase35_report.json")
    assert set(report["comparison"]["full_valid"]["plans"]) == {"A", "B", "C"}
    assert (
        report["comparison"]["common_valid"]["plans"]["B"]["original"]["CF-Conf"]["n"]
        == 3
    )
    assert (
        report["rq2"]["cf_confirm"]["rome"]["layers"]["Static-SwappedRaw"]["layer"] == 7
    )
    assert "Plan C without Llama" in (tmp_path / "phase35_tables.md").read_text()
