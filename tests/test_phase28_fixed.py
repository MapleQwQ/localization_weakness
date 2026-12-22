"""CPU checks for the isolated Fixed revision and mocked GPU entry points."""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from locweak.phase16_eval.run_cal import NATIVE_LAYER
from locweak.phase21_oprank.oprank_frozen import select_oprank_static_from_bank
from locweak.phase28_fixed import analyze_fixed_revision as analysis
from locweak.phase28_fixed import common
from locweak.phase28_fixed import run_lga_wikicf_efficiency as timing
from locweak.phase28_fixed import run_missing_endpoints as endpoint
from locweak.phase28_fixed import run_static_ablations_locate as replay


def test_hash_and_preset(monkeypatch: pytest.MonkeyPatch) -> None:
    common.verify_frozen_oprank_hash()
    assert common.FIXED_LAYERS == NATIVE_LAYER
    monkeypatch.setattr(common, "FROZEN_OPRANK_SHA256", "0" * 64)
    with pytest.raises(RuntimeError, match="mismatch"):
        common.verify_frozen_oprank_hash()


def test_cache_precedence_and_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("P16", "P21", "P28_OUT_DIR"):
        monkeypatch.setattr(common, name, tmp_path / name)
    paths = [
        common.P16 / "endpoints/ep_ds_m_e_s0of1.jsonl",
        common.P21 / "endpoints/ep_ds_m_e_s0of1.jsonl",
        common.P21 / "multibank/endpoints/ds_m_e.jsonl",
        common.P21 / "controls/endpoints/ep_ds_m_e.jsonl",
        common.P28_OUT_DIR / "endpoints/ds_m_e.jsonl",
    ]
    for i, p in enumerate(paths):
        endpoint.checkpoint(p, {"case_id": 1, "layer": 2, "h_score": 0.5 + i * 1e-7, "source": i})
        endpoint.checkpoint(p, {"case_id": str(i + 2), "layer": 3, "h_score": 0.4})
    merged = common.load_merged_primary_endpoints("ds", "m", "e")
    assert len(merged) == 6 and merged["1", 2]["source"] == 0
    for h, err in ((float("nan"), "Nonfinite"), (0.501, "Conflicting"), (None, "Nonfinite")):
        paths[-1].write_text(json.dumps({"case_id": 1, "layer": 2, "h_score": h}))
        with pytest.raises(ValueError, match=err):
            common.load_merged_primary_endpoints("ds", "m", "e")


def test_modal_ties_and_masks() -> None:
    pick = replay.select_static_modal_layer([[0.8, 0.7, None], [0.2, 0.9, None]])
    assert pick["selected_layer"] == 1 and pick["vote_margin"] == 0
    assert pick["modal_ties"] == [0, 1] and not pick["available"][0][2]
    assert replay.select_static_modal_layer([[1.0, 0.0], [0.0, 1.0]])["selected_layer"] == 0
    with pytest.raises(ValueError):
        replay.select_static_modal_layer([[None, None]])


def test_frozen_selector_parity() -> None:
    rng = np.random.default_rng(8)
    data = {k: rng.random((20, 12, 2)) for k in ("own", "plain_key_unit", "swapped_unit", "swapped_raw")}
    data["own"][0, 3] = np.nan
    results = replay.summarize_components(data)
    for key, label in (
        ("own", common.STATIC),
        ("swapped_raw", "Static-SwappedRaw"),
        ("swapped_unit", "Static-SwappedUnit"),
        ("plain_key_unit", "Static-PlainKeyUnit"),
    ):
        layer, picks, means = select_oprank_static_from_bank(data[key][:, :, 0], data[key][:, :, 1])
        assert results[label]["selected_layer"] == layer
        assert results[label]["bank_picks"] == picks
        assert results[label]["bank_mean_scores"] == means
    assert results["Static-TransferOnly"]["bank_picks"] == np.nanargmax(data["own"][:, :, 0], 1).tolist()
    assert results["Static-SpilloverOnly"]["bank_picks"] == np.nanargmin(data["own"][:, :, 1], 1).tolist()
    json.dumps(results, allow_nan=False)


def test_bank_replay_excludes_self(monkeypatch: pytest.MonkeyPatch) -> None:
    bank = [{"subject": str(i), "prompt": f"subject {i}", "case_id": i} for i in range(20)]
    monkeypatch.setattr(replay, "load_dataset_payload", lambda ds: {"bank": bank})
    monkeypatch.setattr(replay, "get_num_layers", lambda model: 2)
    monkeypatch.setattr(replay, "_cov", lambda tag: (None, None))
    hp = SimpleNamespace(l2=1.0, proxy_mom2_cache=".", cov_cache_dir=".")
    for attr in ("rome_config_for", "alphaedit_config_for"):
        monkeypatch.setattr(replay, attr, lambda *args: hp)
    monkeypatch.setattr(replay.tr, "w0_cache", lambda *args: {"keys": [None, None]})
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: torch.eye(2))
    monkeypatch.setattr(
        replay, "_extract_duals_at_layer", lambda *args: {"rome": torch.ones(2), "alphaedit": torch.ones(2)}
    )
    bare = torch.arange(20).float()[:, None].repeat(1, 2)
    monkeypatch.setattr(
        replay, "build_dataset_bank_factors", lambda *args: [SimpleNamespace(bare_neg=bare)] * 2
    )
    monkeypatch.setattr(
        replay,
        "capture_keys_all_layers",
        lambda m, t, p, d: torch.stack([bare[int(s)] for s, _ in p])[:, None, :].repeat(1, d, 1),
    )
    original = replay.compute_oprank_controls_single_layer
    seen = []

    def checked(
        pos: torch.Tensor, neg: torch.Tensor, own: torch.Tensor, other: torch.Tensor
    ) -> common.Record:
        assert len(neg) == 19 and not (neg[:, 0] == pos[0, 0]).any()
        seen.append(int(pos[0, 0]))
        return original(pos, neg, own, other)

    monkeypatch.setattr(replay, "compute_oprank_controls_single_layer", checked)
    result = replay.replay_bank(None, None, "gpt-j-6b", "zsre")
    assert len(seen) == 80
    assert result["rome"]["Static-SharedAE"] == result["alphaedit"][common.STATIC]


def test_manifest_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tag = common.MODELS[0]
    monkeypatch.setattr(replay, "P28_OUT_DIR", tmp_path)
    monkeypatch.setattr(replay, "MODELS", (tag,))
    monkeypatch.setattr(replay, "load_dataset_payload", lambda ds: {"test": [{"case_id": "c"}]})
    picks = {
        f"Static-{name}": {"selected_layer": i % 2 + 5}
        for i, name in enumerate((*common.CONTROLS, "SharedROME", "SharedAE"))
    }
    monkeypatch.setattr(
        replay, "read_replay", lambda tag: {ds: {ed: picks for ed in common.EDITORS} for ds in common.PRIMARY}
    )
    monkeypatch.setattr(replay, "load_merged_primary_endpoints", lambda *args: {})
    replay.summarize_missing()
    manifest = common.read(tmp_path / "missing_endpoints_manifest.json")
    assert manifest["counts"] == {
        "uniform_l5": 12,
        "uniform_l6": 12,
        "unfiltered_lga_cf": 4,
        "static_shared_raw": 24,
        "static_ablations_confirm": 8,
        "static_ablations_primary": 16,
    }
    assert manifest["union_count"] == 28
    monkeypatch.setattr(endpoint, "load_merged_primary_endpoints", lambda *args: {("c", 5): {}})
    jobs = endpoint.pending_jobs(manifest, tag, {"uniform_l5", "uniform_l6", "static_shared_raw"})
    assert len(jobs) == 12 and all(job[-1] == 6 for job in jobs)
    with pytest.raises(ValueError):
        endpoint.pending_jobs(manifest, tag, {"unknown"})


def test_restoration_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(endpoint, "to_edit_request", lambda r: SimpleNamespace(metadata={}))
    monkeypatch.setattr(
        endpoint,
        "evaluate_post_edit_unified",
        lambda m, t, r, *args, **kwargs: {"eff": 1, "gen": 1, "loc": float(r["dataset"] == "zsre")},
    )
    edit = SimpleNamespace(weight_restored=False, cost=SimpleNamespace(time_s=1.0), delta_l2=0.0)
    editor = SimpleNamespace(w0_cache=lambda *args: {}, edit=lambda *args, **kwargs: nullcontext(edit))
    panel = SimpleNamespace(evaluate_kr=lambda *args, **kwargs: (1.0, 1, 1))
    args = (
        ("zsre_confirm", "tag", "rome", "id", 5),
        {"base_correct_loc_indices": {"tag": []}},
        None,
        None,
        editor,
        panel,
        endpoint.prepare_request({}, None, None, editor, "rome", [5]),
    )
    with pytest.raises(AssertionError, match="restoration"):
        endpoint.evaluate_one(*args)
    edit.weight_restored = True
    assert endpoint.evaluate_one(*args)["h_score"] == 1.0


def test_wikicf_timing_mock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(timing, "P28_OUT_DIR", tmp_path)
    monkeypatch.setattr(timing, "check_exclusive", lambda d: None)
    monkeypatch.setattr(timing, "ensure_gpu_ready", lambda *args, **kwargs: None)
    monkeypatch.setattr(timing, "load_model_bf16", lambda *args, **kwargs: (None, None, None))
    for name in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated", "get_device_name"):
        monkeypatch.setattr(torch.cuda, name, lambda d: 0)
    calls = []

    def profile(*args: object, convention: str) -> list[float]:
        calls.append(convention)
        return [1.0, 0.0]

    monkeypatch.setattr(timing, "compute_lga_layer_scores", profile)
    timing.run("gpt-j-6b", "cuda:4")
    timing.run("gpt-j-6b", "cuda:4")
    assert calls == ["upstream"] * 21
    assert common.read(tmp_path / "efficiency/lga_wikicf_gpt-j-6b.json")["selected_layer"] == 0


def test_donors_and_factorization() -> None:
    gain, pairs = analysis.donor_gain(np.eye(5), np.array([0, 0, 1, 1, 2]))
    assert gain == 1 and pairs == 4
    arr = np.ones((2, 5))
    arr[0, [2, 4]] = 0
    f = analysis.factorization(arr)
    assert f["mean_H"] == f["p_positive"] * f["conditional_mean"] == 0.5
    assert f["H_no_Loc"] == 1.0


def test_optional_coverage_and_holm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(analysis, "DRAWS", 100)
    keys = [("d", str(i)) for i in range(8)]
    values = {m: np.ones((8, 6, 5)) for m in analysis.METHODS}
    values["Uniform L6"] = np.ones((8, 6, 5))
    values["Uniform L6"][0, 0] = np.nan
    assert analysis.sensitivity(keys, values, "Uniform L6") == {"complete": False, "missing_endpoints": 1}
    values["Uniform L6"][0, 0] = 1.0
    assert analysis.sensitivity(keys, values, "Uniform L6")["complete"]
    table = analysis.comparison_table(keys, values, analysis.MAIN)
    for method in analysis.FOCAL:
        assert len(table["paired"][method]) == 7
        assert all(t["family_size"] == 7 and t["p_holm"] == 1 for t in table["paired"][method].values())


def test_empirical_reference() -> None:
    # Keep the original 10k protocol for the empirical headline regression.
    result = analysis.empirical()
    assert result["audit"]["unique_edits"] == 9600
    assert result["finding1"]["localizer_counts"]["Fixed"] == {
        "n": 24,
        "positive": 2,
        "wins": 0,
        "deficits": 8,
    }
    assert result["fixed_endpoints"]["zero_H"] == 96
    assert result["low_KL"]["loc_le_half"] == 2077
    assert result["finding2"]["macro_ordinary_including_self"]["matching"] == pytest.approx(0.003857085)
    interaction = result["finding3"]["quarters"]["llama3.1"]["interactions"]["Early-Middle"]
    assert interaction["mean"] == pytest.approx(0.243592614)
    assert interaction["p_holm"] == pytest.approx(0.0009)
    assert interaction["relation_exact_p"] == 12 / 1024


def test_run_groups_by_editor_layer_and_resumes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    tag = "gpt-j-6b"
    jobs = [(ds, tag, "rome", "id", layer) for ds in ("zsre", "cf_confirm") for layer in (5, 6)]
    for module in (endpoint, common):
        monkeypatch.setattr(module, "P28_OUT_DIR", tmp_path)
    monkeypatch.setattr(common, "P16", tmp_path / "p16")
    monkeypatch.setattr(common, "P21", tmp_path / "p21")
    manifest = {
        "sha256": common.FROZEN_OPRANK_SHA256,
        "bundles": {"uniform_l5": jobs[::2], "uniform_l6": jobs[1::2]},
    }
    (tmp_path / "missing_endpoints_manifest.json").write_text(json.dumps(manifest))
    prepared = []
    calls = []
    monkeypatch.setattr(endpoint, "ensure_gpu_ready", lambda *a, **kw: None)
    monkeypatch.setattr(endpoint, "load_model_bf16", lambda *a, **kw: (None, None, None))
    monkeypatch.setattr(endpoint, "load_dataset_payload", lambda ds: {"test": [{"case_id": "id"}]})
    monkeypatch.setattr(endpoint, "_make_editor", lambda *a: None)
    monkeypatch.setattr(
        endpoint,
        "PreparedMMLUPanel",
        lambda *a: SimpleNamespace(prepare_layer=lambda m, l: prepared.append(l)),
    )
    monkeypatch.setattr(endpoint, "prepare_request", lambda *a: calls.append(a[-1]))
    monkeypatch.setattr(
        endpoint, "evaluate_one", lambda job, *a: {"case_id": job[3], "layer": job[4], "h_score": 0.5}
    )
    for _ in range(2):
        endpoint.run(tag, "cuda:4", {"uniform_l5", "uniform_l6"})
    assert prepared == [5, 6]
    assert calls == [[5, 6], [5, 6]]


def test_historical_parity_gate() -> None:
    saved = common.read(common.P21 / "oprank_complete_report.json")["oprank_static_layers"]
    tag, ds = "llama3.1", "zsre"
    records = {
        ed: {common.STATIC: {**row, "selected_layer": row["oprank_static_layer"]}}
        for ed, row in saved[tag][ds].items()
    }
    replay.check_parity(tag, ds, records, saved)
    records["rome"][common.STATIC]["selected_layer"] += 1
    with pytest.raises(AssertionError):
        replay.check_parity(tag, ds, records, saved)


def test_cf_original_and_ten_bank_fixed_comparisons() -> None:
    multibank = {m: common.read(common.P21 / f"multibank/static_banks_{m}.json") for m in common.MODELS}
    controls = {m: common.read(common.P21 / f"controls/targeted_controls_{m}.json") for m in common.MODELS}
    p = analysis.load_panel("cf_sealed", multibank, controls, {m: {} for m in common.MODELS})
    for matched, expected in ((False, (0.0044, 0.0198)), (True, (0.0038, 0.0204))):
        cubes = p.values.copy()
        if matched:
            cubes.update({m: a.mean(0) for m, a in p.banks.items()})
        table = analysis.comparison_table(p.keys, cubes, analysis.MAIN, 202705 if matched else 2027)
        assert [round(table["paired"][m]["Fixed"]["p_holm"], 4) for m in analysis.FOCAL] == list(expected)
        assert all(set(table["paired"][m]) == set(analysis.BASES) for m in analysis.FOCAL)
