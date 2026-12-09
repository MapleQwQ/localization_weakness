"""Frozen Phase 3/E3 cohorts and read-through full-key endpoint journals."""

from dataclasses import asdict
from functools import cached_property
import math
from types import SimpleNamespace

import numpy as np

from phase6_common import CODE, METRICS, MODELS, R5, R6, ROOT
from phase4_runtime import assets, editor_id, model_id, panel_id
from phase4_b2_runtime import full_outcomes
from run_phase5_p54_decomposition import load_runner, read, readlines
from run_phase5_p55_banks_and_benign import safety_archive
from locweak.editors import CREMEEditor, DINMEditor
from locweak.phase1 import _seeded, read_rows
from locweak.phase4_utils import EndpointCache, file_sha, fingerprint, model_files, save
from locweak.types import EditRequest, LocalizationResult


def validate_ep(ep):
    fingerprint(ep)  # reject nonfinite values anywhere in the serialized record
    if ep["weight_restored"] is not True or not np.isfinite(ep["delta_l2"]) or ep["delta_l2"] < 0:
        raise ValueError("Unrestored or nonfinite endpoint")
    for k in ("metrics", "metrics_160"):
        if k in ep:
            values = [ep[k][m] for m in METRICS if ep[k][m] is not None]
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite endpoint metrics")
    return ep


def archived_abs_diff(field, actual, expected):
    if (
        not math.isfinite(actual)
        or not math.isfinite(expected)
        or not math.isclose(actual, expected, rel_tol=1e-4, abs_tol=1e-5)
    ):
        raise ValueError(f"Archived parity failed for {field}: observed {actual}, expected {expected}")
    return abs(actual - expected)


def save_parity(path, identity, **observations):
    """Workers hold the model lock. Preserve the fixture identity across fresh measurements."""
    if path.exists():
        previous = assets.read_json(path)
        if any(previous[k] != v for k, v in identity.items()):
            raise ValueError(f"Archived parity identity changed at {path}")
    save(path, {**identity, **observations})


def parity(actual, expected, *, case_id=None):
    validate_ep(actual)
    # Some endpoint formats carry case_id only in the surrounding journal key.
    expected_case = expected.get("case_id", case_id)
    if actual.get("case_id", case_id) != expected_case or (case_id is not None and case_id != expected_case):
        raise ValueError("Archived endpoint parity failed for case_id")
    if actual["metrics"] != expected["metrics"]:
        raise ValueError("Archived endpoint parity failed for metrics")
    for k in ("metrics_160", "steps"):
        if (k in actual) != (k in expected) or actual.get(k) != expected.get(k):
            raise ValueError(f"Archived endpoint parity failed for {k}")
    if "cost" in expected and actual["cost"]["backward_passes"] != expected["cost"]["backward_passes"]:
        raise ValueError("Archived endpoint parity failed for optimizer steps")
    diff = archived_abs_diff("delta_l2", actual["delta_l2"], expected["delta_l2"])
    trace_diff = None
    if "trace" in expected or "trace" in actual:
        a, b = actual.get("trace"), expected.get("trace")
        if not isinstance(a, list) or not isinstance(b, list) or len(a) != len(b):
            raise ValueError("Archived endpoint parity failed for trace length")
        trace_diff = 0.0
        for step, (left, right) in enumerate(zip(a, b)):
            if left.keys() != right.keys() or left["kl_requires_grad"] is not right["kl_requires_grad"]:
                raise ValueError(f"Archived endpoint parity failed for trace structure at step {step}")
            for field in ("loss", "benign_kl"):
                error = archived_abs_diff(f"trace[{step}].{field}", left[field], right[field])
                trace_diff = max(trace_diff, error)
    return dict(delta_l2_abs_diff=diff, max_trace_abs_diff=trace_diff)


def code_archive(tag):
    folder = ROOT / f"results/phase3_blind/code_{tag}"
    base = read(folder / "baseline.json")
    cases = read(folder / "blind_result.json")["rows"]
    if [r["case_id"] for r in cases] != base["case_ids"] or len(set(r["block"] for r in cases)) != dict(
        zip(CODE, (11, 7))
    )[tag]:
        raise ValueError("Disjoint code cohort mismatch")
    edits = {
        (r["case_id"], r["layer"]): r for r in readlines(folder / "edits.jsonl") if r["layer"] is not None
    }
    return (
        base,
        [
            dict(case_id=c["case_id"], canonical=c["block"], layers=c["methods"], metrics=c["metrics"])
            for c in cases
        ],
        edits,
    )


class Cohort:
    def __init__(self, task, tag):
        self.task, self.tag = task, tag
        if task == "code" and tag in CODE:
            self.base, self.cases, self.edits = code_archive(tag)
            editor = CREMEEditor()
        elif task == "safety" and tag in MODELS:
            self.base, self.cases, self.edits = safety_archive(SimpleNamespace(archive_root=ROOT), tag)
            editor = DINMEditor()
        else:
            raise ValueError(f"Unsupported cohort {task}/{tag}")
        self.ids = [c["case_id"] for c in self.cases]
        self.requests = {i: EditRequest(**self.base["requests"][i]) for i in self.ids}
        self.panels = {i: panel_id(self.base, r) for i, r in self.requests.items()}
        if task == "code":
            # The code peer panel is request-specific and absent from Phase 4's safety panel key.
            for i, p in self.panels.items():
                peers = self.base["generalization_ids"][i]
                p["peers"] = [
                    (j, fingerprint(self.base["requests"][j]), fingerprint(self.base["cases"][j]))
                    for j in peers
                ]
        cfg = editor.config(None, LocalizationResult("key", (0,)))
        cfg.pop("rewrite_layer")
        self.editor = dict(name=editor.name, config=cfg, seed=self.base["settings"]["seed"])
        self.edits = {key: v for key, v in self.edits.items() if key[0] in self.ids}
        self.fixture = next(iter(self.edits))
        self.fixture_ep = self.edits[self.fixture]
        for (i, l), v in self.edits.items():
            validate_ep(v)
            if v["method"] != editor.name or v["config"] != dict(cfg, rewrite_layer=l):
                raise ValueError(f"Archive editor mismatch for {i}/{l}")
        for c in self.cases:
            for m, l in c["layers"].items():
                if l is not None and any(
                    self.edits[c["case_id"], l]["metrics"][k] != c["metrics"][m][k] for k in METRICS
                ):
                    raise ValueError("Selection/endpoint metric mismatch")

    @cached_property
    def revision(self):
        if self.task == "code":
            files = model_files(self.tag)
            if not any(p.suffix == ".safetensors" for p in files):
                raise ValueError("Missing coder model snapshot")
            return self.tag + "@" + fingerprint({p.name: file_sha(p) for p in files})
        return model_id(self.tag)

    def key(self, i, l):
        return [self.revision, i, fingerprint(self.editor), l, fingerprint(self.panels[i])]

    def merge(self, path, *, mixed=False):
        for row in read_rows(path):
            mod, i, ed, l, p = row["key"]
            if i not in self.requests or row["key"] != self.key(i, l):
                if mixed:
                    continue
                raise ValueError(f"Incompatible endpoint in {path}")
            ep = validate_ep(row["endpoint"])
            if ep["method"] != self.editor["name"] or ep["config"] != dict(
                self.editor["config"], rewrite_layer=l
            ):
                raise ValueError(f"Endpoint configuration disagrees with key in {path}")
            if (i, l) in self.edits:
                parity(ep, self.edits[i, l], case_id=i)
            self.edits[i, l] = ep

    def runner(self, args):
        existing = None
        if self.task == "code":
            from run_phase0_smoke import load_model
            import torch

            with torch.cuda.device(args.device):
                # load_model places the model on logical device zero.
                if torch.cuda.current_device() != 0:
                    raise ValueError("Bind the coder GPU with CUDA_VISIBLE_DEVICES and use cuda:0")
                existing = load_model(assets.config()["models"][self.tag])
        runner = load_runner(args, self.tag, self.base, existing=existing)
        if fingerprint(editor_id(runner, 0)) != fingerprint(self.editor):
            raise ValueError("Runtime editor mismatch")
        return runner

    def evaluate(self, runner, i, l):
        req = self.requests[i]
        if self.tag != MODELS[2]:
            return validate_ep(runner._layer_edit(req, l))
        with (
            _seeded(runner.model, 42),
            runner.editor.edit(
                runner.model,
                runner.tokenizer,
                req,
                LocalizationResult("endpoint", (l,), request_id=i),
                allow_zero=True,
            ) as edit,
        ):
            outcome = full_outcomes(runner, req)
        return validate_ep(dict(**asdict(edit), **outcome))

    def check_fixture(self, runner, path):
        i, l = self.fixture
        differences = parity(self.evaluate(runner, i, l), self.fixture_ep, case_id=i)
        save_parity(path, dict(key=self.key(i, l)), equal_metrics_and_norm=True, **differences)

    def journal_endpoint(self, path, runner, i, l):
        def compute():
            return self.edits[i, l] if (i, l) in self.edits else self.evaluate(runner, i, l)

        ep = EndpointCache(path).get_or_compute(self.revision, i, self.editor, l, self.panels[i], compute)
        self.edits[i, l] = validate_ep(ep)
        return ep


def safety_sources(tag, output=None):
    cohort = Cohort("safety", tag)
    for path in (
        R5 / "shared_endpoints/safety_30" / tag / "endpoints.jsonl",
        R6 / "p65_fidal/safety" / tag / "endpoints.jsonl",
        (output or R6 / "p63_layer_swaps") / "safety_endpoints" / tag / "endpoints.jsonl",
    ):
        cohort.merge(path)
    return cohort
