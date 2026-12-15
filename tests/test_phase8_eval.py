"""Post-freeze evaluation regressions. All inputs and all outputs are synthetic."""

import builtins
import io
import itertools
import json
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import test_phase7_empirical
from locweak.assets import read_json
from locweak.editors.rome_editor import ROMEConfig, ROMEEditor
from locweak.empirical.alphaedit_editor import (
    AlphaEditConfig,
    SingleLayerAlphaEditEditor,
)
from locweak.empirical.journal import journal
from locweak.empirical.metrics_v7 import compute_empirical_h
from locweak.eval_v8 import analyze_eval as analysis
from locweak.eval_v8 import (
    efficiency,
    inference,
    oprank_runner as op,
    protocol as p,
    scan_runner as scan,
)
from locweak.method_v8.data import SelectorInput
from locweak.phase4_utils import file_sha, fingerprint, save

tiny = test_phase7_empirical.tiny


@pytest.fixture(autouse=True)
def data_boundary(monkeypatch):
    roots = [p.ROOT / "data", p.ROOT / "results"]

    def guarded(original):
        def open_file(name, *args, **kwargs):
            if not isinstance(name, int) and any(
                Path(name).resolve().is_relative_to(root) for root in roots
            ):
                pytest.fail("Official data access in a synthetic test")
            return original(name, *args, **kwargs)

        return open_file

    for module in (io, builtins):
        monkeypatch.setattr(module, "open", guarded(module.open))


def records(count, prefix="subject"):
    return [
        dict(
            id=f"{prefix}{i}",
            subject=f"{prefix} {i}",
            prompt=f"{prefix} {i} is",
            task="factual",
            original_target="old",
            target="secret-new",
            generalization_prompts=[f"para {i}"],
            locality=[[f"near {prefix} {i}", "old"]],
            metadata={"relation_id": f"r{i % 3}"},
            base_correct_loc_indices={tag: [0] for tag in p.TOP2},
        )
        for i in range(count)
    ]


def test_protocol_and_selector_boundary(tmp_path):
    path = tmp_path / "protocol.md"
    path.write_text("frozen")
    expected = {path.name: file_sha(path)}
    assert p.verify_hashes(tmp_path, expected) == expected
    path.write_text("changed")
    with pytest.raises(ValueError, match="hash mismatch"):
        p.verify_hashes(tmp_path, expected)
    rows = records(50)
    full, selectors = p.strip_panel(rows)
    assert full is rows and all(type(r) is SelectorInput for r in selectors)
    assert set(asdict(selectors[0])) == {
        "id",
        "prompt",
        "subject",
        "target",
        "original_target",
    }
    rows[0]["subject"] = rows[1]["subject"].upper()
    with pytest.raises(ValueError, match="duplicate"):
        p.strip_panel(rows)
    with pytest.raises(ValueError, match="size"):
        p.strip_panel(rows[:10])


def test_holm_arithmetic_and_subject_alignment():
    raw = [0.03, 0.007, 0.001, 0.02, 0.5, 0.9, 0.04, 0.003, 0.05]
    result = inference.holm_family([dict(p=v) for v in raw])
    np.testing.assert_allclose(
        [r["p_holm"] for r in result],
        [0.15, 0.049, 0.009, 0.12, 1, 1, 0.16, 0.024, 0.16],
    )
    assert sum(r["decision"] == "PASS" for r in result) == 3
    with pytest.raises(ValueError):
        inference.holm_family(result[:-1])
    effects = np.array([[1.0, 2.0], [-1.0, -2.0]] * 3)
    test = inference.paired("paired", effects, list("ABCDEF"), 20)
    assert test["p"] == 1 and test["n"] == 2 and test["ci95"] == [0, 0]


def test_exact_aligned_swap(monkeypatch):
    # Enumerate all five nonidentity permutations, including the three transpositions.
    real = np.random.default_rng

    class Enumeration:
        def __init__(self, seed):
            self.rng = real(seed)

        def integers(self, *args, **kwargs):
            return self.rng.integers(*args, **kwargs)

        def permuted(self, base, axis):
            assert base.shape == (5, 3) and axis == 1
            return np.array(list(itertools.permutations(range(3)))[1:])

    monkeypatch.setattr(np.random, "default_rng", Enumeration)
    y = np.eye(4)
    picks = [[0, 1, 2, 0]] * 6
    args = (picks, ["a", "a", "a", "b"], list("1234"), list("ABCDEF"), 6)
    result = inference.aligned_swap([y] * 6, *args)
    assert result["n"] == 3 and result["eligible_ids"] == list("123")
    assert result["relation_sizes"] == {"a": 3, "b": 1}
    assert result["ordered_donor_pairs"] == result["changed_layer_pairs"]["A"] == 6
    assert result["distinct_picks"]["A"] == 3
    assert result["mean"] == 1 and result["p"] == 1 / 6
    neutral = inference.aligned_swap([y, 1 - y] * 3, *args)
    assert neutral["mean"] == 0 and neutral["p"] == 1 and neutral["degenerate_null"]
    assert neutral["cells"]["A"]["p"] == 1 / 6 and neutral["cells"]["B"]["p"] == 1
    empty = inference.aligned_swap(
        [y] * 6, picks, list("abcd"), list("1234"), list("ABCDEF"), 6
    )
    assert empty["n"] == 0 and empty["p"] == 1 and empty["ci95"] is None


def test_calibration_only_relation_fixed_and_overlap():
    cal = records(3, "cal")
    picks, mask, lookup = analysis.relation_fixed(
        cal, np.array([[1, 0], [0, 1], [0, 0]]), ["r1", "missing"], 0
    )
    assert (
        picks.tolist() == [1, 0]
        and mask.tolist() == [True, False]
        and "missing" not in lookup
    )
    rows = records(3)
    candidates = [
        dict(prompt=s, logp=i)
        for i, s in enumerate(("Near subject 2!", "near subject 1 today", "clean"))
    ]
    audit = analysis.overlap(
        {rows[0]["id"]: {"cotarget": {"accepted": candidates}}}, rows
    )
    assert audit["all_accepted"]["excluded_ids"] == ["subject0"]
    assert audit["all_accepted"]["matches"][0]["evaluator_id"] == "subject2"
    assert (
        audit["selected_top2"]["excluded_ids"] == []
        and audit["selected_top2"]["n_substring_only"] == 1
    )


def test_duplicate_journals_and_gpu_wait(tmp_path, monkeypatch):
    with journal(tmp_path, "mock", {"lock": "a"}, ("id",), shard=0, shards=2) as (
        _,
        append,
    ):
        append({"id": 1})
    (tmp_path / "mock_shard1of2.jsonl").write_bytes(
        (tmp_path / "mock_shard0of2.jsonl").read_bytes()
    )
    with pytest.raises(ValueError, match="Duplicate"):
        p.strict_records(tmp_path, "mock", ("id",))
    with pytest.raises(ValueError, match="identity"):
        p.strict_records(tmp_path, "mock", ("id",), {"lock": "b"})
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (0, 0))
    with pytest.raises(TimeoutError):
        scan.wait_for_gpu(timeout_s=0)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _: (36 * 2**30, 80 * 2**30))
    scan.wait_for_gpu(timeout_s=0)


def test_forward_only_primary_online_matches_sealed(tiny, tmp_path, monkeypatch):
    model, tok, raw = tiny
    r = SelectorInput.strip(asdict(raw))
    layers = range(2)
    editors = {
        "rome": ROMEEditor(
            ROMEConfig(mom2_adjustment=True, proxy_mom2_cache=str(tmp_path))
        ),
        "alphaedit": SingleLayerAlphaEditEditor(
            AlphaEditConfig(cov_cache_dir=str(tmp_path))
        ),
    }
    factors = {name: {l: torch.eye(24) for l in layers} for name in editors}
    for l in layers:
        (tmp_path / f"null_u_layer_{l}.pt").touch()
    accepted = [
        dict(prompt=f"{s} is", subject=s, subject_last_pos=0)
        for s in ["London", "Madrid", "red"]
    ]
    monkeypatch.setattr(
        op,
        "generate",
        lambda m, t, prompt, s, old, b: {"accepted": [dict(c) for c in accepted]},
    )
    monkeypatch.setattr(efficiency, "measure", lambda f: (f(), 1.0, 2.0))
    record = {}
    for bank in ("cotarget", "category"):
        record[bank] = op.generate(
            model, tok, r.prompt, r.subject, r.original_target, bank
        )
        op.rerank(model, tok, record[bank]["accepted"], r.original_target)
    for name in editors:
        row = op.scored_request(
            model, tok, r, record, name, editors, factors, layers, (1, 0)
        )
        assert set(row["picks"]) == analysis.SCORED_POLICIES
        assert (
            len(row["prefixes"]) == 2
            and len(row["cotarget"]) == len(row["category"]) == 3
        )
        for probe in row["prefixes"] + row["cotarget"] + row["category"]:
            assert set(probe["M4"]["1"]) == {"coeff_op", "coeff_other_op", "cos_raw"}
        layer, times, peak = efficiency.online(
            model, tok, r, editors[name], factors[name], layers, (1, 0)
        )
        assert layer == row["picks"]["OpRank-AllL"] and len(times) == 5 and peak == 2


def test_mock_end_to_end(tmp_path, monkeypatch):
    rows, cal = records(15), records(3, "cal")
    tags = list(p.TOP2)
    models = {
        t: SimpleNamespace(depth=2, wilke_ceiling=1, output_projection="down_proj")
        for t in tags
    }
    metas = {t: dict(model_tag=t) for t in tags}
    out = tmp_path / "results"
    monkeypatch.setattr(p, "OUT", out)
    monkeypatch.setattr(p, "DATA", tmp_path / "banks")
    monkeypatch.setattr(p, "TOP2", {t: dict.fromkeys(p.EDITORS, (0, 1)) for t in tags})
    monkeypatch.setattr(p, "LGA", dict.fromkeys(tags, 0))
    monkeypatch.setattr(p, "DENOM", dict.fromkeys(tags, 2))
    monkeypatch.setattr(p, "checked_lock", lambda: "frozen-mock")
    monkeypatch.setattr(p, "load_holdout_panel", lambda: p.strip_panel(rows, len(rows)))
    monkeypatch.setattr(p, "DRAWS", 16)
    monkeypatch.setattr(analysis, "DATA_DIR", tmp_path)
    save(tmp_path / "split_audit.json", {"base_models": metas})
    for module in (op, scan, analysis, efficiency):
        monkeypatch.setattr(module, "PHASE7_MODELS", models)
    for module in (op, scan, efficiency):
        monkeypatch.setattr(module, "load", lambda tag: (None, None, metas[tag]))
    for module in (analysis, efficiency):
        monkeypatch.setattr(
            module,
            "panel",
            lambda split: cal if split == "calibration" else pytest.fail(split),
        )
    monkeypatch.setattr(analysis, "RESULTS_DIR", tmp_path / "calibration")
    editor = SimpleNamespace(config=lambda *a: {}, w0_cache=lambda *a: {})
    for module in (scan, efficiency):
        monkeypatch.setattr(module, "_editor", lambda *a: editor)
    monkeypatch.setattr(
        op,
        "preload",
        lambda tag, meta, names: (
            dict.fromkeys(names, editor),
            dict.fromkeys(names, {}),
            "cpu",
        ),
    )
    calls = []

    def gen(model, tok, prompt, subject, old, bank):
        idx = int(subject.split()[-1])
        calls.append((subject, bank))
        texts = ["near subject 1" if idx == 2 else "sibling", "unrelated", "more"]
        return {
            "accepted": [dict(prompt=t, subject=t, subject_last_pos=0) for t in texts]
        }

    monkeypatch.setattr(op, "generate", gen)
    monkeypatch.setattr(
        op.siblings_v3, "full_logp", lambda m, t, prompt, s, old: -float(len(s))
    )

    def scored(m, t, r, record, name, editors, factors, layers, pair):
        assert type(r) is SelectorInput
        return dict(
            case_id=r.id,
            picks={k: 0 for k in analysis.SCORED_POLICIES},
            signals={k: [0, 1] for k in analysis.SIGNALS},
        )

    monkeypatch.setattr(op, "scored_request", scored)

    def locate(locator, key, m, t, r):
        assert type(r) is SelectorInput
        result = dict(
            case_id=r.id,
            layer=0,
            scores={0: 1} if key == "wilke" else {0: 1, 1: 0},
            metadata={"trial_weights_restored": True},
            cost={"peak_vram_bytes": 0},
        )
        if key == "fidal":
            result.update(
                {
                    "out@1": {"layer": 0, "module": "down_proj"},
                    "all@1": {"layer": 1, "module": "up_proj"},
                }
            )
        return result

    for module in (scan, efficiency):
        monkeypatch.setattr(module, "baseline", lambda *a: object())
        monkeypatch.setattr(module, "localize", locate)
    monkeypatch.setattr(scan, "reference_cache", lambda *a: None)
    monkeypatch.setattr(scan, "compute_target_nll", lambda *a: 0)
    monkeypatch.setattr(scan, "factor_files", lambda *a: [])
    monkeypatch.setattr(
        scan,
        "PreparedMMLUPanel",
        lambda *a, **k: SimpleNamespace(
            evaluate_kr=lambda *a, **k: (1.0, 2, 2), prepare_layer=lambda *a: None
        ),
    )

    def endpoint(model, tok, req, neighbors, editor, layer, *args, **kwargs):
        eff = int(layer == 0)
        loc = (int(req.subject.split()[-1]) + 1) / 20
        return dict(
            eff=eff,
            gen=1.0,
            loc=loc,
            kr=1.0,
            h_score=compute_empirical_h(eff, 1.0, loc, 1.0),
            n_mmlu_base_correct=2,
            n_mmlu_retained=2,
            kl_global=0.0,
        )

    monkeypatch.setattr(scan, "_endpoint", endpoint)
    monkeypatch.setattr(efficiency, "exclusive", lambda gpu: "mock-uuid")
    monkeypatch.setattr(efficiency, "wait_for_gpu", lambda: None)
    monkeypatch.setattr(efficiency, "measure", lambda fn: (fn(), 2.0, 9.0))
    monkeypatch.setattr(efficiency, "online", lambda *a: (0, {"mock_s": 0.5}, 4))
    monkeypatch.setattr(
        efficiency, "compute_lga_layer_scores", lambda *a, **k: [1.0, 0.0]
    )
    monkeypatch.setattr(efficiency, "edit_once", lambda *a: (0.1, 3.0))
    for tag in tags:
        op.siblings(tag)
        op.siblings(tag)
        sheet = (out / f"blind_sibling_sample_{tag}.md").read_text()
        assert "secret-new" not in sheet and "logp" not in sheet
        for shard in range(2):
            scan.baselines(tag, shard, 2)
        for name in p.EDITORS:
            with journal(
                analysis.RESULTS_DIR / "scans",
                f"{tag}_{name}_calibration",
                dict(
                    split="calibration",
                    editor=name,
                    splits_sha256=analysis.SCAN_SPLIT_SHA,
                    model=metas[tag],
                ),
                ("case_id", "layer"),
            ) as (_, append):
                for r in cal:
                    for l in range(2):
                        append(
                            dict(
                                case_id=r["id"],
                                layer=l,
                                relation_id=r["metadata"]["relation_id"],
                                eff=1 - l,
                                gen=1,
                                loc=1,
                                kr=1,
                                h_score=1 - l,
                                weight_restored=True,
                                n_mmlu_base_correct=2,
                                n_mmlu_retained=2,
                            )
                        )
            op.score(tag, name)
            op.score(tag, name)
            for shard in (1, 0, 1):
                scan.scan(tag, name, shard, 2)
            efficiency.benchmark(tag, name, 7)
    assert len(calls) == len(rows) * 3 * 2
    report = analysis.analyze_eval()
    assert report["verified"] == dict(
        subjects=15, scan_endpoints=180, localizations=135, scores=90, bad_kr=0
    )
    assert len(report["primary_holm"]) == 9 and all(
        t["p"] == 1 for t in report["primary_holm"]
    )
    assert report["overlap_excluded"]["all_accepted"]["n"] == 14
    assert report["overlap_excluded"]["selected_top2"]["n"] == 15
    assert report["overlap_excluded"]["all_accepted"]["policies"]["OpRank-AllL"]["loc"][
        "mean"
    ] == pytest.approx(np.delete(np.arange(1, 16) / 20, 2).mean())
    assert read_json(out / "report_eval.json") == report
    assert "100 (extrapolated)" in (out / "report_eval.md").read_text()
    costs = report["efficiency"][f"{tags[0]}_rome"]["methods"]["OpRank-AllL"][
        "amortized_s"
    ]["10"]
    assert costs["selection"] == 0.9 and costs["select_plus_edit"] == pytest.approx(1.0)
    # The join refuses a stale seal before opening even the first scan journal.
    stem = f"{tags[0]}_rome"
    path = out / "oprank" / (stem + ".seal.json")
    seal = read_json(path)
    save(path, {**seal, "sha256": {}})
    with pytest.raises(ValueError, match="seal"):
        analysis.analyze_eval()
    save(path, seal)
    path = out / "scans" / (stem + "_shard0of2.jsonl")
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-1]) + "\n")
    with pytest.raises(ValueError, match="Incomplete endpoints"):
        analysis.analyze_eval()
    row = json.loads(lines[-1])
    lines[-1] = json.dumps({**row, "kr": 0.5})
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="retention"):
        analysis.analyze_eval()


def test_split_audit_with_synthetic_corpus(tmp_path, monkeypatch):
    from locweak.assets import _counterfact_from_ids

    directory = tmp_path / "data/phase7_empirical"
    monkeypatch.setattr(p, "DATA_DIR", directory)
    monkeypatch.setattr(p, "ROOT", tmp_path)
    monkeypatch.setattr(p, "OUT", tmp_path / "report")
    monkeypatch.setattr(p, "SPLIT", "mock_panel")
    monkeypatch.setattr(p, "RESULTS_DIR", tmp_path / "archive")
    monkeypatch.setattr(p, "COUNTERFACT_PATH", tmp_path / "corpus.json")
    tag = "toy"
    monkeypatch.setattr(p, "PHASE7_MODELS", {tag: SimpleNamespace(depth=2)})
    monkeypatch.setattr(p, "TOP2", {tag: dict.fromkeys(p.EDITORS, (0, 1))})
    monkeypatch.setattr(p, "LGA", {tag: 0})
    corpus = {
        str(i): dict(
            case_id=i,
            requested_rewrite=dict(
                subject=f"City {i}",
                prompt="{} has",
                target_true={"str": "old"},
                target_new={"str": "new"},
                relation_id=f"r{i % 7}",
            ),
            paraphrase_prompts=[f"para {i}"],
            neighborhood_prompts=[f"near {i}"],
        )
        for i in range(55)
    }
    corpus["54"]["requested_rewrite"]["subject"] = "CITY-17"
    full = [
        asdict(r) | dict(base_correct_loc_indices={tag: [0]})
        for r in _counterfact_from_ids(corpus, corpus)
    ]
    panels = {
        "mock_panel": full[:50],
        "calibration": full[50:52],
        "empirical": full[52:54],
    }
    save(p.COUNTERFACT_PATH, list(corpus.values()))
    save(directory / "splits.json", panels)
    monkeypatch.setattr(p, "SCAN_SPLIT_SHA", file_sha(directory / "splits.json"))
    historical = {}
    for i, name in enumerate(p.splits.HISTORY):
        historical[name] = tmp_path / f"history_{name}.json"
        save(
            historical[name],
            {"cases": [{"case_id": "54"}]} if i % 2 else {"eligible_case_ids": ["54"]},
        )
    monkeypatch.setattr(p.splits, "HISTORY", historical)
    save(
        directory / "split_audit.json",
        dict(
            split_sha256=fingerprint(panels),
            corpus_sha256=file_sha(p.COUNTERFACT_PATH),
            historical_manifest_hashes={k: file_sha(v) for k, v in historical.items()},
            overlaps={
                "mock_panel": {k: dict(subjects=1, prompts=1) for k in historical}
            },
            policy="dev_only",
        ),
    )
    for name in p.EDITORS:
        save(
            tmp_path / f"results/phase8_method/iter1/portfolio_{tag}_{name}.json",
            dict(all_layers=[0, 1], top_mean={"2": [0, 1]}, strong_fixed=0),
        )
    with journal(
        p.RESULTS_DIR / "locators", tag + "_golden_calibration", {}, ("case_id",)
    ) as (_, append):
        for r in panels["calibration"]:
            append(dict(case_id=r["id"], scores=[1, 0]))
    # Build a fixture-only filesystem for the actual lock writer and verifier.
    repo = Path(__file__).resolve().parents[1]
    for source in (repo / "src/locweak").rglob("*.py"):
        target = tmp_path / source.relative_to(repo)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("# mock source")
    cli = tmp_path / "scripts/run_phase8_eval.py"
    cli.parent.mkdir()
    cli.write_text("# mock CLI")
    for name in p.EDITORS:
        save(p.RESULTS_DIR / "scans" / f"{tag}_{name}_calibration.identity.json", {})
    pinned = {"data/phase7_empirical/splits.json": p.SCAN_SPLIT_SHA}
    for path in (tmp_path / "results/phase8_method/iter1").glob("*.json"):
        pinned[str(path.relative_to(tmp_path))] = file_sha(path)
    monkeypatch.setattr(p, "PINNED", pinned)
    full, inputs = p.load_holdout_panel()
    assert len(full) == 50 and inputs[0].id == full[0]["id"]
    result = p.audit_holdout_split()
    assert (
        sum(result["relation_sizes"].values()) == 50
        and len(result["relation_sizes"]) == 7
    )
    assert len(result["overlaps"]) == 10 and result["overlaps"]["dev"][
        "normalized_subjects"
    ] == ["city 17"]
    assert result["overlaps"]["dev"]["subjects"] == []
    assert read_json(p.OUT / "split_audit_holdout.json") == result
    assert p.checked_lock() == fingerprint(read_json(p.OUT / "protocol_lock.json"))
    cli.write_text("# changed")
    with pytest.raises(ValueError, match="protocol lock changed"):
        p.checked_lock()
    cli.write_text("# mock CLI")
    historical["dev"].write_text("{}")
    with pytest.raises(ValueError, match="historical manifest"):
        p.audit_holdout_split()


def test_exclusive_gpu_checks(monkeypatch):
    import os

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "6")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    props = SimpleNamespace(
        name="NVIDIA A100-SXM4-80GB", total_memory=80 * 2**30, uuid="abc"
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda i: props)
    processes = [str(os.getpid())]

    def query(args, text):
        assert args[1:3] == ["-i", "6"]
        return "\n".join(processes) if "--query-compute-apps=pid" in args else "GPU-abc"

    monkeypatch.setattr(efficiency.subprocess, "check_output", query)
    assert efficiency.exclusive(6) == "GPU-abc"
    processes.append("another process")
    with pytest.raises(RuntimeError, match="another compute"):
        efficiency.exclusive(6)
    processes.pop()
    props.name = "Mock 40GB"
    with pytest.raises(ValueError, match="A100"):
        efficiency.exclusive(6)


def test_tiny_localizers_and_timed_edit_restore(tiny, tmp_path, monkeypatch):
    from locweak.locators.wilke import WilKELocator
    from locweak.locators.fidal_loc import FiDALLocator
    from locweak.locators.rome_ct import ROMECTLocator

    model, tok, raw = tiny
    request = SelectorInput.strip(asdict(raw))
    config = ROMEConfig(
        v_num_grad_steps=2, proxy_mom2_cache=str(tmp_path), mom2_adjustment=True
    )
    for layer in range(2):
        torch.save(torch.eye(24), tmp_path / f"layer_{layer}.pt")
    starting = {k: v.detach().clone() for k, v in model.named_parameters()}
    for key, locator in (
        ("ct", ROMECTLocator(samples=2, window=1)),
        ("wilke", WilKELocator(2, config)),
        ("fidal", FiDALLocator(steps=1, formula="eq4")),
    ):
        r = scan.localize(locator, key, model, tok, request)
        if key == "fidal":
            assert r["out@1"]["layer"] == r["layer"] and r["all@1"]["module"]
        if key == "wilke":
            assert r["metadata"]["trial_weights_restored"]
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 1024)
    elapsed, peak = efficiency.edit_once(model, tok, ROMEEditor(config), request, 0)
    assert elapsed > 0 and peak == 1024 / 2**20
    for k, v in model.named_parameters():
        assert torch.equal(starting[k].view(torch.uint8), v.detach().view(torch.uint8))


def test_common_id_residuals_and_undefined():
    x = np.array([[1, 2, 3], [3, 2, 1], [np.nan] * 3, [0, 0, 0]], float)
    y = np.nan_to_num(x)
    ids = list("abcd")
    signal = {"spillover": x, "category": x}
    metrics = {"kl_global": -y, "loc": y, "h_score": y}
    table, mask = analysis.residual_table(signal, metrics, ids)
    assert mask.tolist() == [True, True, False, True]
    assert table["spillover"]["loc"]["mean"] == pytest.approx(1)
    signal["category"] = np.full_like(x, np.nan)
    table, mask = analysis.residual_table(signal, metrics, ids)
    assert not mask.any() and table["spillover"]["loc"]["undefined"] == 4
    assert table["spillover"]["loc"]["mean"] is None


def test_official_cli_dispatch(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from run_phase8_eval import main

    for cmd, module, fn, flags, expected in [
        ("audit-split", p, "audit_holdout_split", [], ()),
        (
            "scan",
            scan,
            "scan",
            ["--editor", "rome", "--shard-idx", "2", "--num-shards", "4"],
            ("llama3.1", "rome", 2, 4),
        ),
        ("baselines", scan, "baselines", [], ("llama3.1", 0, 1)),
        ("siblings", op, "siblings", [], ("llama3.1",)),
        ("oprank", op, "score", ["--editor", "rome"], ("llama3.1", "rome")),
        (
            "efficiency",
            efficiency,
            "benchmark",
            ["--editor", "rome"],
            ("llama3.1", "rome", 6),
        ),
        ("analyze", analysis, "analyze_eval", [], ()),
    ]:
        monkeypatch.setattr(module, fn, lambda *args: args)
        hardware = ["--gpu", "6", "--model", "llama3.1"] if expected else []
        assert main([cmd, *hardware, *flags]) == expected
    with pytest.raises(SystemExit):
        main(
            [
                "baselines",
                "--gpu",
                "6",
                "--model",
                "llama3.1",
                "--shard-idx",
                "3",
                "--num-shards",
                "2",
            ]
        )
