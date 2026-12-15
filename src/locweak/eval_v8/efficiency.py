"""Fresh-process single-device timing pass with per-request durable measurements."""

import os
import subprocess
from dataclasses import asdict
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch

from ..assets import read_json
from ..empirical.config import PHASE7_MODELS
from ..empirical.journal import journal
from ..empirical.runner import _editor
from ..locators.lga_loc import compute_lga_layer_scores, select_lga_layer
from ..method_v8.data import SelectorInput, panel
from ..method_v8.operators import operators
from ..phase4_utils import fingerprint, freeze
from ..types import LocalizationResult
from . import oprank_runner as op
from . import protocol as p
from .scan_runner import baseline, execute_scan, load, localize, wait_for_gpu

METHODS = ("CT", "WilKE", "FiDAL out@1", "LGA", "Strong-Fixed", "OpRank-AllL")


def exclusive(gpu):
    def query(field):
        return subprocess.check_output(
            ["nvidia-smi", "-i", str(gpu), field, "--format=csv,noheader,nounits"],
            text=True,
        ).strip()

    if torch.cuda.device_count() != 1 or os.environ.get("CUDA_VISIBLE_DEVICES") != str(
        gpu
    ):
        raise ValueError("Timing requires one visible GPU matching --gpu")
    props = torch.cuda.get_device_properties(0)
    if "A100" not in props.name or not 78 <= props.total_memory / 2**30 <= 81:
        raise ValueError("Timing requires an A100-80GB")
    if set(query("--query-compute-apps=pid").splitlines()) - {str(os.getpid())}:
        raise RuntimeError("Benchmark GPU has another compute process")
    uuid = query("--query-gpu=uuid")
    if (
        str(props.uuid).removeprefix("GPU-").lower()
        != uuid.removeprefix("GPU-").lower()
    ):
        raise ValueError("--gpu and the CUDA device resolve to different physical GPUs")
    return uuid


def measure(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    value = fn()
    torch.cuda.synchronize()
    return value, perf_counter() - start, torch.cuda.max_memory_allocated() / 2**20


@torch.inference_mode()
def online(model, tok, request, editor, factors, layers, pair):
    times, peaks = {}, []

    def stage(name, fn):
        value, times[name], peak = measure(fn)
        peaks.append(peak)
        return value

    r = request
    bank = stage(
        "sibling_gen_s",
        lambda: op.generate(
            model, tok, r.prompt, r.subject, r.original_target, "cotarget"
        ),
    )
    chosen = stage(
        "rerank_forward_s",
        lambda: op.rerank(model, tok, bank["accepted"], r.original_target),
    )
    dual = stage(
        "operator_dual_s",
        lambda: operators(model, tok, r, editor, layers, factors=factors),
    )
    projected = stage(
        "probe_forward_s",
        lambda: op.project(
            model, tok, op.primary_entries(tok, r, chosen), layers, dual
        ),
    )
    picks = stage("pick_s", lambda: op.primary_picks(projected, len(layers), pair))
    return picks[0], times, max(peaks)


def edit_once(model, tok, editor, request, layer):
    req = SimpleNamespace(**asdict(request), metadata={})
    # Stop the clock once the update is active. Roll back outside the timed window.
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    with editor.edit(
        model,
        tok,
        req,
        LocalizationResult("timed", (layer,)),
        allow_zero=True,
        device_snapshot=True,
    ) as record:
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        peak = (
            max(torch.cuda.max_memory_allocated(), record.cost.peak_vram_bytes) / 2**20
        )
    if record.weight_restored is not True:
        raise ValueError("Timed edit restoration failed")
    return elapsed, peak


def stats(values):
    return dict(
        mean=float(np.mean(values)),
        median=float(np.median(values)),
        p95=float(np.percentile(values, 95)),
    )


def summarize(rows, setup, method):
    selection = [sum(r["stages"].values()) for r in rows]
    edit = [r["edit_s"] for r in rows]
    total = np.add(selection, edit)
    model = setup["model_load_s"]
    factor = setup["factor_preload_s"] if method == "OpRank-AllL" else 0
    cal = setup["calibration_s"].get(method, 0)
    fixed = model + factor + cal
    return dict(
        n=len(rows),
        stages_s={k: stats([r["stages"][k] for r in rows]) for k in rows[0]["stages"]},
        selection_s=stats(selection),
        edit_s=stats(edit),
        select_plus_edit_s=stats(total),
        peak_selection_mib=max(r["peak_selection_mib"] for r in rows),
        peak_edit_mib=max(r["peak_edit_mib"] for r in rows),
        setup_s=fixed,
        amortized_s={
            str(n): dict(
                selection=fixed / n + np.mean(selection),
                select_plus_edit=fixed / n + total.mean(),
                extrapolated=n == 100,
            )
            for n in (1, 10, 50, 100)
        },
    )


def benchmark(tag, name, gpu):
    protocol = p.checked_lock()
    wait_for_gpu()
    uuid = exclusive(gpu)
    (model, tok, meta), load_s, load_peak = measure(lambda: load(tag))
    _, requests = p.load_holdout_panel()
    cal = panel("calibration")
    warm = [SelectorInput.strip(r) for r in cal[:2]]
    depth = PHASE7_MODELS[tag].depth
    pair = p.TOP2[tag][name]
    editor = _editor(tag, name, None, None)
    desc = dict(
        lock=protocol,
        split=p.SPLIT,
        model=meta,
        editor=name,
        gpu_uuid=uuid,
        batch_size=1,
    )
    directory = p.OUT / "efficiency"
    stem = f"{tag}_{name}"
    setup_path = directory / (stem + ".setup.json")
    setup = read_json(setup_path) if setup_path.exists() else {}
    if setup and setup["identity"] != desc:
        raise ValueError("Benchmark setup identity changed")
    # Preload directly after cold startup, before warming any method or editor.
    (eds, factors, location), preload_s, preload_peak = measure(
        lambda: op.preload(tag, meta, [name])
    )
    cold_path = directory / (stem + ".cold.json")
    if not cold_path.exists():
        freeze(
            cold_path,
            dict(
                identity=desc,
                model_load_s=load_s,
                model_load_peak_mib=load_peak,
                factor_preload_s=preload_s,
                factor_preload_peak_mib=preload_peak,
                factor_location=location,
            ),
        )
    cold = read_json(cold_path)
    if cold["identity"] != desc or cold["factor_location"] != location:
        raise ValueError("Cold benchmark identity changed")
    cal_times = setup.get("calibration_s", {})
    seal = read_json(p.OUT / "oprank" / (stem + ".seal.json"))
    sealed = p.strict_records(p.OUT / "oprank", stem, ("case_id",), {"lock": protocol})
    if seal["sha256"] != {i: fingerprint(row) for (i,), row in sealed.items()}:
        raise ValueError("Scoring seal mismatch")
    with journal(directory, stem, desc, ("case_id", "method")) as (seen, append):
        for method in ("OpRank-AllL", *METHODS[:-1]):
            pending = [r for r in requests if (r.id, method) not in seen]
            if not pending:
                if method == "OpRank-AllL":
                    del eds, factors
                    torch.cuda.empty_cache()
                continue
            locator = None
            if method in METHODS[:3]:
                key = method.split()[0].lower()
                locator = baseline(tag, key, meta)
            for index, r in enumerate(warm + pending):
                exclusive(gpu)
                if method == "OpRank-AllL":
                    layer, stages, peak = online(
                        model, tok, r, eds[name], factors[name], range(depth), pair
                    )
                    if index >= len(warm) and layer != sealed[r.id,]["picks"][method]:
                        raise ValueError("Online primary differs from sealed pick")
                elif locator is not None:
                    result, elapsed, peak = measure(
                        lambda: localize(locator, key, model, tok, r)
                    )
                    layer, stages = result["layer"], {"localize_s": elapsed}
                    peak = max(peak, result["cost"]["peak_vram_bytes"] / 2**20)
                else:
                    layer, elapsed, peak = measure(
                        lambda: p.LGA[tag] if method == "LGA" else p.TOP2[tag][name][0]
                    )
                    stages = {"lookup_s": elapsed}
                edit_s, edit_peak = edit_once(model, tok, editor, r, layer)
                exclusive(gpu)
                if index >= len(warm):
                    append(
                        dict(
                            case_id=r.id,
                            method=method,
                            layer=layer,
                            stages=stages,
                            edit_s=edit_s,
                            peak_edit_mib=edit_peak,
                            peak_selection_mib=peak,
                            weight_restored=True,
                        )
                    )
            if method == "OpRank-AllL":
                del eds, factors
                torch.cuda.empty_cache()
    if not setup:

        def lga_calibrate():
            return select_lga_layer(
                [
                    compute_lga_layer_scores(
                        model,
                        tok,
                        r["prompt"],
                        r["original_target"],
                        r["target"],
                        convention="upstream",
                    )
                    for r in cal
                ]
            )

        def fixed_calibrate():
            h = np.empty((len(cal), depth))
            index = {r["id"]: i for i, r in enumerate(cal)}

            def collect(row):
                h[index[row["case_id"]], row["layer"]] = row["h_score"]
                if row["case_id"] == cal[-1]["id"]:
                    exclusive(gpu)

            execute_scan(
                tag,
                name,
                model,
                tok,
                meta,
                editor,
                [(r, range(depth)) for r in cal],
                collect,
            )
            return int(np.argmax(h.mean(0)))

        for method, fn, expected in (
            ("LGA", lga_calibrate, p.LGA[tag]),
            ("Strong-Fixed", fixed_calibrate, pair[0]),
        ):
            cal_path = directory / (stem + f".{method}.setup.json")
            if not cal_path.exists():
                exclusive(gpu)
                layer, seconds, _ = measure(fn)
                exclusive(gpu)
                if layer != expected:
                    raise ValueError(
                        f"Timed {method} calibration differs from frozen pick"
                    )
                freeze(cal_path, dict(identity=desc, layer=layer, seconds=seconds))
            stored = read_json(cal_path)
            if stored["identity"] != desc or stored["layer"] != expected:
                raise ValueError("Calibration setup identity changed")
            cal_times[method] = stored["seconds"]
        setup = dict(
            **cold,
            calibration_s=cal_times,
            calibration_requests=len(cal),
            warmup_ids=[r.id for r in warm],
            factor_setup="The editor shares the MMLU-Cal-512 factors. The all-layer preload is charged to OpRank.",
            edit_timing="Fresh single edit at the selected layer. The timer stops before rollback.",
            calibration_source="Timed 20-request development calibration replay on benchmark GPU",
        )
        freeze(setup_path, setup)
    rows = p.strict_records(directory, stem, ("case_id", "method"), desc)
    if set(rows) != {(r.id, m) for r in requests for m in METHODS}:
        raise ValueError("Incomplete timing panel")
    freeze(
        directory / (stem + ".json"),
        dict(
            setup=setup,
            methods={
                method: summarize([rows[r.id, method] for r in requests], setup, method)
                for method in METHODS
            },
            records_sha256=fingerprint([rows[key] for key in sorted(rows)]),
        ),
    )
