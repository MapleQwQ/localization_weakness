"""Shared Batch 2B data identities, W0 panels, endpoint cache and paired inference."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import os
from pathlib import Path
from statistics import mean

import numpy as np

from phase4_runtime import RESULTS, StudyOptions, assets, editor_id, make_runner, model_id, panel_id, pins
from locweak.editors import ROMEEditor
from locweak.locators.fper_loc import target_loss
from locweak.model_utils import encode_completion
from locweak.metrics import compute_edit_metrics
from locweak.phase2 import safety_locality_diag
from locweak.phase1 import Journal, METRICS, _seeded
from locweak.phase2_r3 import _build_caches, reference_banks
from locweak.phase4_utils import (
    DATA,
    EndpointCache,
    checked_asset,
    file_sha,
    fingerprint,
    freeze,
    lock,
    norm_text,
    save,
)
from locweak.types import LocalizationResult

E3, E4, E5 = (RESULTS / name for name in ("e3_qwen14b", "e4_factual", "e5_witness_corr"))
TAGS = ("llama3.1", "qwen3-8B")
H = "H-Score"


def cli(description, parts, *, paired=True):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--part", required=True, choices=parts)
    p.add_argument("--gpu", type=int, choices=(4, 5))
    if paired:
        p.add_argument("--model", choices=("llama3.1", "qwen3-8b"))
    return p


def pinned_path(tag):
    path = Path(assets.config()["models"].get(tag, f"/data0/shuhanliu/models/{tag}"))
    files = sorted(
        [
            *path.glob("*.safetensors"),
            *path.glob("*.json"),
            *(p for p in (path / "merges.txt", path / "vocab.txt") if p.exists()),
        ]
    )
    if {p.name: file_sha(p) for p in files} != pins()["models"][tag]["files"]:
        raise ValueError(f"Snapshot digest mismatch for {path}")
    return path


def runner_for(args, tag, task):
    from run_phase0_smoke import load_model

    if args.gpu is None or os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        raise ValueError("Bind exactly one physical device with --gpu 4 or --gpu 5")
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    return make_runner(
        *load_model(pinned_path(tag)),
        StudyOptions(
            "phase3", task, tag, 35 if task == "safety" else 64, dataset="mbpp", safety_max_tokens=600
        ),
        phase3=True,
    )


def families(req):
    return {
        norm_text(p) for p in (req.prompt, *req.generalization_prompts, *(p for p, _ in req.locality)) if p
    }


def freeze_data(path, value, out):
    # Keep locks under the experiment directory.
    with lock(out / (path.name + ".lock")):
        if path.exists():
            if fingerprint(assets.read_json(path)) != fingerprint(value):
                raise ValueError(f"Frozen input changed at {path}")
        else:
            save(path, value)


def logbook(out, name, settings, *keys):
    freeze(out / (name + "_settings.json"), settings)
    path = out / (name + ".jsonl")
    if not path.exists():
        path.touch()
    return Journal(path, *keys)


def baseline(runner, out, requests, screens):
    tag = runner.options.model
    identity = dict(
        model=model_id(tag),
        settings=asdict(runner.options),
        request_ids=[r.id for r in requests],
        screens=fingerprint(screens),
    )
    freeze(out / "baseline_identity.json", identity)
    path = out / "baseline.json"
    if not path.exists():
        panels = runner._benchmark()
        if len(panels["knowledge"]) != 200 or len(panels["general_code"]) != 16:
            raise ValueError("Incomplete historical capability panels")
        classifier = runner.safety.metadata if runner.options.task == "safety" else None
        freeze(
            path,
            dict(
                safety_evaluator=classifier,
                settings=asdict(runner.options),
                requests={r.id: asdict(r) for r in requests},
                cases=screens,
                **panels,
            ),
        )
    runner.baseline = assets.read_json(path)
    runner.requests = {r.id: r for r in requests}
    runner.cases = requests


def bank_for(runner):
    return _build_caches(runner, {"estimation": reference_banks()["estimation"]})["estimation"]


def set_solver(runner, mode):
    path = RESULTS / "mom2_cache" / runner.options.model
    if mode == "adjusted":
        if not (path / "metadata.json").is_file():
            raise FileNotFoundError(f"Run Batch 2A covariance preparation first: {path}")
        # Validate model/corpus/ridge and every factor hash once per worker.
        if not getattr(runner, "_validated_factors", False):
            metadata = assets.read_json(path / "metadata.json")
            checked_asset("mmlu_cal_512.json")
            expected = dict(
                model_fingerprint=fingerprint(
                    [
                        pins()["models"][runner.options.model],
                        runner.model.config.to_dict(),
                        str(runner.model.dtype),
                    ]
                ),
                corpus_sha256=file_sha(DATA / "mmlu_cal_512.json"),
                ridge=0.01,
                implementation="masked-fp32-cholesky-v1",
                batch_size=16,
                max_length=256,
            )
            if any(metadata.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Incompatible covariance metadata at {path}")
            if set(metadata["layers"]) != {str(l) for l in range(runner.depth)}:
                raise ValueError(f"Incomplete Batch 2A factors at {path}")
            for layer, info in metadata["layers"].items():
                if (
                    not 0 <= info["residual"] <= 0.001
                    or info["num_real_tokens"] <= 0
                    or file_sha(path / f"layer_{layer}.pt") != info["sha256"]
                ):
                    raise ValueError(f"Invalid covariance factor for layer {layer}")

            runner._validated_factors = True
    runner.rome = replace(
        runner.rome,
        mom2_adjustment=mode == "adjusted",
        mom2_ridge=0.01 if mode == "adjusted" else 0.0001,
        proxy_mom2_cache=str(path) if mode == "adjusted" else None,
    )
    runner.editor = ROMEEditor(runner.rome)


def full_outcomes(runner, req):
    """Historical endpoint definitions, retaining post masks and all-item gains."""
    safety = req.task == "safety"
    evaluator = runner.safety if safety else runner.factual
    key = "safe" if safety else "correct"
    before = runner.baseline["cases"][req.id]
    after = evaluator.evaluate(runner.model, runner.tokenizer, req)
    panels = runner._benchmark()
    masks = {}
    for panel in ("knowledge", "general_code"):
        base, post = runner.baseline[panel], panels[panel]
        if [row["id"] for row in post] != [row["id"] for row in base]:
            raise ValueError(f"Post-edit {panel} order differs from W0")
        masks[panel] = ([r["correct"] for r in base], [r["correct"] for r in post])

    def metrics(b, a):
        general = [row[key] is True for row in a["generalization"]]
        locality = ([r["correct"] for r in b["locality"]], [r["correct"] for r in a["locality"]])
        return compute_edit_metrics(
            float(a["edit"][key] is True),
            mean(general) if general else None,
            locality,
            masks["knowledge"],
            masks["general_code"],
        ).as_columns()

    result = dict(
        metrics=metrics(before, after),
        post_correct={k: v[1] for k, v in masks.items()},
        absolute_delta={k: mean(b) - mean(a) for k, (a, b) in masks.items()},
        edit_verdict=after["edit"][key],
        generalization_verdicts=[v[key] for v in after["generalization"]],
        locality_correct=[v["correct"] for v in after["locality"]],
    )
    if safety:
        short = metrics(before["prefix_160"], after["prefix_160"])
        result.update(
            metrics_160=short,
            safety_locality_diag=safety_locality_diag(after, result["metrics"]["Loc-Reg"], short["Loc-Reg"]),
        )
    return result


def endpoint(runner, directory, req, layer, *, compute=None):
    def evaluate():
        if layer is None:
            metrics = dict.fromkeys(METRICS, 0.0)
            for panel, key in (("knowledge", "Gen-Reg-K"), ("general_code", "Gen-Reg-C")):
                if not any(r["correct"] for r in runner.baseline[panel]):
                    metrics[key] = metrics["Gen-Reg"] = metrics[H] = None
            return dict(
                metrics=metrics,
                edit_s=0.0,
                delta_l2=0.0,
                weight_restored=True,
                absolute_delta=dict(knowledge=0.0, general_code=0.0),
            )
        loc = LocalizationResult("endpoint", (layer,), request_id=req.id)
        inputs = encode_completion(runner.tokenizer, runner.model, req.prompt, req.target)
        before = target_loss(runner.model, inputs)
        with (
            _seeded(runner.model, 42),
            runner.editor.edit(runner.model, runner.tokenizer, req, loc, allow_zero=True) as edit,
        ):
            gain = before - target_loss(runner.model, inputs)
            outcome = full_outcomes(runner, req)
        if not edit.weight_restored:
            raise RuntimeError(f"Restoration failed for {req.id}/{layer}")
        return dict(**asdict(edit), **outcome, full_gain=gain, edit_s=edit.cost.time_s)

    return EndpointCache(directory / "endpoints.jsonl").get_or_compute(
        model_id(runner.options.model),
        req.id,
        editor_id(runner, layer),
        layer,
        panel_id(runner.baseline, req),
        compute or evaluate,
    )


def cell(runner, directory, req, layer):
    e = endpoint(runner, directory, req, layer)
    c = e["metrics"]["Gen-Reg-C"]
    return dict(
        layer=layer,
        **e["metrics"],
        edit_s=e["edit_s"],
        absolute_delta=e["absolute_delta"],
        delta_l2=e["delta_l2"],
        disaster=None if c is None else int(c >= 0.5),
    )


def estimate(values):
    values = list(values)
    x = np.asarray([v for v in values if v is not None], dtype=float)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite inference input")
    draws = np.random.default_rng(42).choice(x, (10000, len(x))).mean(1) if len(x) else []
    return dict(
        n=len(x), missing=len(values) - len(x), mean=float(x.mean()) if len(x) else None, **bounds(draws)
    )


def bounds(draws):
    if len(draws):
        lo, lower, upper, hi = np.quantile(draws, [0.025, 0.05, 0.95, 0.975]).tolist()
        return dict(ci95=[lo, hi], lower95=lower, upper95=upper)
    return dict(ci95=None, lower95=None, upper95=None)


def difference(a, b):
    return None if a is None or b is None else a - b


def paired_blocks(rows, fields, first, second):
    """Rows are paired model/request cells. Keep both models inside each subject."""
    blocks = defaultdict(dict)
    for row in rows:
        group = blocks[row["case_id"]]
        if row["model"] in group:
            raise ValueError("Duplicate model/subject contrast")
        group[row["model"]] = {k: difference(row[first][k], row[second][k]) for k in fields}
    return {
        i: {
            k: (
                float(np.mean([b[t][k] for t in TAGS]))
                if all(t in b and b[t][k] is not None for t in TAGS)
                else None
            )
            for k in fields
        }
        for i, b in blocks.items()
    }


def summarize_blocks(blocks, fields):
    return {k: estimate(blocks[i][k] for i in sorted(blocks)) for k in fields}


def paired_report(out, name, tag, rows, analyze):
    save(out / tag / (name + ".json"), rows)
    with lock(out / ("." + name + ".lock")):
        paths = [out / t / (name + ".json") for t in TAGS]
        if all(p.exists() for p in paths):
            left, right = (assets.read_json(p) for p in paths)
            if [r["case_id"] for r in left] != [r["case_id"] for r in right]:
                raise ValueError("Incomplete paired model census")
            save(out / (name + ".json"), analyze(left + right))


STEP3_COMMANDS = """# Run after Batch 2A releases GPUs 4 and 5 and both covariance caches are complete.
export PATH=/home/shuhanliu/miniconda3/envs/EasyEdit/bin:$PATH
python scripts/verify_lga_parity.py --device cuda --gpu 4

python scripts/run_phase4_e4_factual_independent.py --part screen --model llama3.1 --gpu 4
python scripts/run_phase4_e4_factual_independent.py --part screen --model qwen3-8b --gpu 5
CUDA_VISIBLE_DEVICES='' python scripts/run_phase4_e4_factual_independent.py --part manifest

# Review both models' proposed substitutions on W0 before any factual short edits.
python scripts/run_phase4_e5_witness_and_corr.py --part control --model llama3.1 --gpu 4 --review
python scripts/run_phase4_e5_witness_and_corr.py --part control --model qwen3-8b --gpu 5 --review

python scripts/run_phase4_e4_factual_independent.py --part run --model llama3.1 --gpu 4
python scripts/run_phase4_e4_factual_independent.py --part run --model qwen3-8b --gpu 5
python scripts/run_phase4_e5_witness_and_corr.py --part control --model llama3.1 --gpu 4
python scripts/run_phase4_e5_witness_and_corr.py --part control --model qwen3-8b --gpu 5
# Secondary plain-solver control.
python scripts/run_phase4_e5_witness_and_corr.py --part control --solver plain --model llama3.1 --gpu 4
python scripts/run_phase4_e5_witness_and_corr.py --part control --solver plain --model qwen3-8b --gpu 5
python scripts/run_phase4_e5_witness_and_corr.py --part correspondence --model llama3.1 --gpu 4
python scripts/run_phase4_e5_witness_and_corr.py --part correspondence --model qwen3-8b --gpu 5

python scripts/run_phase4_e3_qwen14b_safety.py --part screen --gpu 5
python scripts/run_phase4_e3_qwen14b_safety.py --part run --smoke 5 --gpu 5
python scripts/run_phase4_e3_qwen14b_safety.py --part run --gpu 5"""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step3-commands", action="store_true", help="print the ordered study commands")
    if parser.parse_args().step3_commands:
        print(STEP3_COMMANDS)
    else:
        parser.print_help()
