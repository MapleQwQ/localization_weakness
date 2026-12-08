"""Read-only Phase 1/3 adapters and shared Phase 4 endpoint identity."""
from dataclasses import asdict
from functools import lru_cache
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locweak import assets
from locweak.phase1 import Journal, METRICS, Phase1Runner, StudyOptions, _location_row
from locweak.phase2 import SafetyEndpoints
from locweak.phase2_r3 import R3FeasibilityRunner
from locweak.phase4_utils import (DATA, RESULTS, EndpointCache, checked_asset, file_sha, fingerprint,
                                  freeze, model_files, verify_archive)
from locweak.types import EditRequest, LocalizationResult

ROOT = assets.ROOT
P3 = ROOT / "results/phase3_blind"


@lru_cache
def pins():
    return checked_asset("source_pins.json")


def source(path):
    verify_archive(path, pins())
    return assets.read_jsonl(path) if path.suffix == ".jsonl" else assets.read_json(path)


def model_tag(args):
    return "llama3.1" if args.model == "llama3.1" else "qwen3-8B"


def load(args):
    from run_phase0_smoke import load_model
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        raise RuntimeError(f"Expected physical GPU {args.gpu} to be bound before Torch import")
    os.environ.update(HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    tag = model_tag(args)
    if {p.name: file_sha(p) for p in model_files(tag)} != pins()["models"][tag]["files"]:
        raise ValueError("Local model differs from the protocol snapshot")
    return load_model(assets.config()["models"][tag])


def make_runner(net, tok, options, phase3=False):
    for filename in ("mmlu_200.json", "humaneval_clean.json"):
        verify_archive(ROOT/"data/general"/filename, pins())
    safety = None
    if options.task == "safety":
        verify_archive(ROOT/"data/safeedit/raw/classifier/pytorch_model.bin", pins())
        if phase3:
            safety = SafetyEndpoints(ROOT/"data/safeedit/raw/classifier", max_new_tokens=600)
            if safety.model is None:
                raise ValueError("Official safety classifier required")
    cls = R3FeasibilityRunner if phase3 else Phase1Runner
    return cls(net, tok, options, assets.config(), safety=safety)


def historical_runner(net, tok, folder, tag, task, size):
    base = source(folder/"baseline.json")
    opts = StudyOptions(**base["settings"])
    if (opts.model, opts.task, len(base["case_ids"])) != (tag, task, size):
        raise ValueError("Wrong historical cohort")
    runner = make_runner(net, tok, opts, phase3=opts.stage == "phase3")
    runner.baseline = base
    runner.requests = {i: EditRequest(**r) for i, r in base["requests"].items()}
    runner.cases = [runner.requests[i] for i in base["case_ids"]]
    if len(set(base["case_ids"])) != size:
        raise ValueError("Duplicate historical request")
    if ([r["id"] for r in runner.knowledge.rows] != [r["id"] for r in base["knowledge"]]
            or [r["task_id"] for r in runner.general_code.tasks] != [r["id"] for r in base["general_code"]]):
        raise ValueError("Historical panel order differs")
    return runner


def journal(folder, name, identity):
    freeze(folder/(name+"_settings.json"), identity)
    return Journal(folder/(name+".jsonl"), "case_id", "method")


def locate(runner, req, name, loc, log):
    if (req.id, name) not in log.rows:
        result = runner._locate(req, name, locator=loc)
        log.put(dict(case_id=req.id, **_location_row(result)))
    return log.rows[req.id, name]


def model_id(tag):
    return tag+"@"+fingerprint(pins()["models"][tag])


def panel_id(base, req):
    opts = base["settings"]
    return dict(task=req.task, study_dataset=opts["dataset"], request=fingerprint(base["requests"][req.id]),
                before=fingerprint(base["cases"][req.id]),
                limits=[opts["safety_max_tokens"], opts["code_max_tokens"]],
                same_trajectory=req.task == "safety" and opts["stage"] == "phase3", factual_tokens=12,
                knowledge=[(r["id"], r["correct"]) for r in base["knowledge"]],
                code=[(r["id"], r["correct"]) for r in base["general_code"]],
                sources=[pins()["archive"][f"data/general/{name}.json"] for name in
                         ("mmlu_200", "humaneval_clean")], classifier=base.get("safety_evaluator"))


def editor_id(runner, layer):
    loc = LocalizationResult("endpoint", (0 if layer is None else layer,))
    cfg = runner.editor.config(runner.model, loc)
    cfg.pop("rewrite_layer")
    if cfg.get("proxy_mom2_cache"):
        cfg["factor_metadata"] = file_sha(Path(cfg["proxy_mom2_cache"])/"metadata.json")
    return dict(name=runner.editor.name, config=cfg, seed=runner.options.seed)


class HistoricalEndpoints:
    """Reconstruct full keys from a pinned, paired baseline and edit journal."""
    def __init__(self, runner, folder, archives):
        self.runner = runner
        self.cache = EndpointCache(folder/"endpoints.jsonl")
        self.archive = {}
        for base_path, edits_path in archives:
            base = source(base_path)
            if base["settings"]["model"] != runner.options.model:
                raise ValueError("Archive model mismatch")
            for row in source(edits_path):
                i, l = row["case_id"], row["layer"]
                if i not in runner.requests or l is None or not row["weight_restored"]:
                    continue
                cfg = row["config"].copy()
                if cfg.pop("rewrite_layer") != l:
                    raise ValueError("Archive layer mismatch")
                identity = dict(name=row["method"], config=cfg, seed=base["settings"]["seed"])
                key = (model_id(runner.options.model), i, fingerprint(identity), l,
                       fingerprint(panel_id(base, runner.requests[i])))
                if key in self.archive:
                    prev = self.archive[key]
                    if any(prev[k] != row[k] for k in ("metrics", "delta_l2")):
                        raise ValueError(f"Conflicting historical endpoints for {i}, layer {l}")
                else:
                    self.archive[key] = dict(**row, source=str(edits_path.relative_to(ROOT)))

    def endpoint(self, req, layer):
        runner = self.runner
        editor = editor_id(runner, layer)
        panel = panel_id(runner.baseline, req)
        model = model_id(runner.options.model)
        key = (model, req.id, fingerprint(editor), layer, fingerprint(panel))

        def compute():
            if key in self.archive:
                return self.archive[key]
            if layer is None:
                return dict(metrics=dict.fromkeys(METRICS, 0.), delta_l2=0., abstained=True)
            return runner._layer_edit(req, layer)

        return self.cache.get_or_compute(model, req.id, editor, layer, panel, compute)
