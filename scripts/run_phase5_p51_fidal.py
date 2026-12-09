#!/usr/bin/env python3
"""Published-budget FiDAL on the frozen controlled and adjusted E4 panels."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from itertools import product
from os import SEEK_END
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import wilcoxon

import phase4_b2_runtime as b2
from phase4_runtime import ROOT, assets, editor_id, model_id, panel_id, pins
from phase15_cpu_audit import multi_permutation_delta_swap
from locweak.editors import DINMEditor, ROMEConfig, ROMEEditor
from locweak.eval import SafeEditEvaluator
from locweak.locators import FiDALLocator
from locweak.metrics import compute_spearman_rho, compute_top_k_hit_adjusted
from locweak.phase1 import Journal, METRICS, Phase1Runner, StudyOptions, _seeded, read_rows
from locweak.phase2_r2 import canonical_key
from locweak.phase3_eval import P3_FIXED
from locweak.phase4_utils import atomic_write, file_sha, fingerprint, freeze, lock, save
from locweak.types import EditRequest, LocalizationResult

TAGS = b2.TAGS
DEPTH = dict(zip(TAGS, (32, 36)))
COHORTS = ("dev_factual", "dev_safety", "e4_factual")
PUBLISHED, PRIOR = 0.0001, 0.1
TRAJECTORIES = {PUBLISHED: (5, 20, 40, 60), PRIOR: (5, 60)}
AGGS = ("down@1", "all@1", "layer-sum")
H = "H-Score"
DEFAULT_ARCHIVE = ROOT if (ROOT / "results/phase1").exists() else Path("/data0/shuhanliu/code/localization_weakness")


def arguments(description, stages, default_dir):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", choices=(*TAGS, "all"), default="all")
    parser.add_argument("--stage", choices=(*stages, "all"), default="all")
    parser.add_argument("--device", default="cuda:0", help="Logical CUDA device in the current visible set")
    parser.add_argument("--pilot", type=int, help="Use the first N manifest entries per cohort")
    parser.add_argument("--output-dir", type=Path, default=Path("results/phase5") / default_dir)
    parser.add_argument("--archive-root", type=Path, default=DEFAULT_ARCHIVE,
                        help="Read-only checkout containing Phase 1 and Phase 4 archives")
    return parser


def pinned(archive, relative):
    path = archive / relative
    if file_sha(path) != pins()["archive"][str(relative)]:
        raise ValueError(f"Historical archive digest differs: {path}")
    return assets.read_jsonl(path) if path.suffix == ".jsonl" else assets.read_json(path)


def use_archive(path):
    # Phase 4's helpers resolve data and factors through these process-local
    # roots. Set them once at CLI entry so a linked worktree stays read-only.
    archive = path.resolve()
    assets.ROOT = archive
    b2.RESULTS = archive / "results/phase4"
    return archive


def load_net(tag, device):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = torch.device(device)
    if dev.type != "cuda":
        raise ValueError("The frozen GPU experiments require a CUDA device")
    torch.cuda.set_device(dev)
    path = b2.pinned_path(tag)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    net = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                               device_map={"": dev}, attn_implementation="sdpa").eval()
    return net, tok


@dataclass
class Cohort:
    archive: Path
    tag: str
    name: str
    base: dict
    ids: list
    requests: dict

    @property
    def group(self):
        return self.name.split("_", 1)[1] + "_" + self.tag

    @property
    def depth(self):
        return DEPTH[self.tag]

    @property
    def adjusted(self):
        return self.name in ("e4_factual", "scan_factual")

    @property
    def fixed(self):
        return P3_FIXED[self.group]

    def identity(self):
        return dict(model=model_id(self.tag), baseline=fingerprint(self.base), cohort=self.name,
                    case_ids=self.ids, version=1)


def cohort(archive, tag, name):
    task = name.split("_")[1]
    group = f"{task}_{tag}"
    if name == "e4_factual":
        folder = archive / "results/phase4/e4_factual" / tag
        base = assets.read_json(folder / "baseline.json")
        identity = assets.read_json(folder / "baseline_identity.json")
        manifest = assets.read_json(archive / "data/phase4/e4_factual_manifest.json")
        ids = manifest["cases"]
        pool = archive / "data/phase4/e4_structural_pool.json"
        if file_sha(pool) != manifest["pool_sha256"]:
            raise ValueError("E4 structural pool digest mismatch")
        from run_phase4_e4_factual_independent import request as e4_request
        selected = set(ids)
        requests = {r["case_id"]: asdict(e4_request(r)) for r in assets.read_json(pool)["cases"]
                    if r["case_id"] in selected}
        if fingerprint(requests) != fingerprint(base["requests"]):
            raise ValueError("E4 requests differ from the frozen structural pool")
        if (identity != dict(model=model_id(tag), settings=base["settings"], request_ids=ids,
                             screens=fingerprint(base["cases"])) or len(ids) != 49
                or set(ids) != set(base["requests"])):
            raise ValueError("E4 baseline and manifest disagree")
    else:
        scan = name == "scan_factual"
        kind = "layer_scan" if scan and tag == TAGS[0] else "controlled"
        base = pinned(archive, Path("results/phase1") / kind / group / "baseline.json")
        ids = base["case_ids"]
        expected = 20 if kind == "layer_scan" else 50 if tag == TAGS[0] else 30
        if len(ids) != expected or base["depth"] != DEPTH[tag]:
            raise ValueError("Wrong historical cohort size or depth")
        if scan:
            ids = ids[:20]
            valid = sum(any(r["correct"] for r in base["cases"][i]["locality"]) for i in ids)
            if valid != 16 or len({base["requests"][i]["subject"] for i in ids}) != 20:
                raise ValueError("Wrong adjusted scan subject or W0 locality census")
        if task == "safety" and base["settings"]["safety_max_tokens"] != 160:
            raise ValueError("Controlled safety requires the original 160-token readout")
    reqs = {i: EditRequest(**base["requests"][i]) for i in ids}
    if (len(reqs) != len(ids) or base["settings"]["model"] != tag or base["settings"]["task"] != task
            or any(r.id != i or r.task != task for i, r in reqs.items())):
        raise ValueError("Historical request identity mismatch")
    return Cohort(archive, tag, name, base, ids, reqs)


def editor_identity(c):
    """Derive the expected key even during CPU-only analysis."""
    opts = c.base["settings"]
    if opts["task"] == "factual":
        hp = ROMEConfig(**assets.config()["rome"][c.tag])
        if c.adjusted:
            path = c.archive / "results/phase4/mom2_cache" / c.tag
            hp = replace(hp, mom2_ridge=.01, mom2_adjustment=True, proxy_mom2_cache=str(path))
        editor = ROMEEditor(hp)
    else:
        editor = DINMEditor()
    config = editor.config(None, LocalizationResult("endpoint", (0,)))
    config.pop("rewrite_layer")
    if c.adjusted:
        config["factor_metadata"] = file_sha(path / "metadata.json")
    return dict(name=editor.name, config=config, seed=opts["seed"])


def make_runner(c, model, tokenizer):
    opts = StudyOptions(**c.base["settings"])
    for filename in ("mmlu_200.json", "humaneval_clean.json"):
        pinned(c.archive, Path("data/general") / filename)
    safety = None
    if opts.task == "safety":
        classifier = Path("data/safeedit/raw/classifier")
        binary = classifier / "pytorch_model.bin"
        if file_sha(c.archive / binary) != pins()["archive"][str(binary)]:
            raise ValueError("Wrong SafeEdit classifier")
        safety = SafeEditEvaluator(c.archive / classifier, max_new_tokens=160, device="cpu")
        if safety.metadata != c.base["safety_evaluator"]:
            raise ValueError("Safety evaluator differs from the controlled panel")
    runner = Phase1Runner(model, tokenizer, opts, assets.config(), safety=safety)
    runner.baseline, runner.requests = c.base, c.requests
    runner.cases = [c.requests[i] for i in c.ids]
    if (runner.depth != c.depth
            or [r["id"] for r in runner.knowledge.rows] != [r["id"] for r in c.base["knowledge"]]
            or [r["task_id"] for r in runner.general_code.tasks] != [r["id"] for r in c.base["general_code"]]):
        raise ValueError("Model depth or evaluation panel differs from the archive")
    if c.adjusted:
        b2.set_solver(runner, "adjusted")
    if fingerprint(editor_id(runner, 0)) != fingerprint(editor_identity(c)):
        raise ValueError("Runtime editor differs from the frozen identity")
    return runner


class EndpointJournal:
    """A model worker owns its keys. Model workers share only the short I/O lock."""
    def __init__(self, path, revision, editor, panels):
        self.write_lock = path.with_suffix(".lock")
        with lock(self.write_lock):
            self.log = Journal(path, "model_revision", "case_id", "editor_config_hash",
                               "layer", "panel_fingerprint")
        self.revision = revision
        self.editor = fingerprint(editor)
        self.panels = {i: fingerprint(panel) for i, panel in panels.items()}

    def key(self, case, layer):
        return (self.revision, case, self.editor, layer, self.panels[case])

    def get(self, case, layer, compute=None):
        key = self.key(case, layer)
        if key not in self.log.rows:
            if compute is None:
                raise ValueError(f"Missing endpoint for {key}")
            value = compute()
            if value.get("weight_restored") is not True:
                raise ValueError(f"Weight restoration failed for {key}")
            with lock(self.write_lock):
                # A different model worker may have crashed since this index
                # was loaded. Repair only a torn tail, keeping GPU work concurrent.
                with self.log.path.open("a+b") as stream:
                    if stream.seek(0, SEEK_END):
                        stream.seek(-1, SEEK_END)
                        if stream.read(1) != b"\n":
                            self.log = Journal(self.log.path, *self.log.keys)
                self.log.put(dict(zip(self.log.keys, key), key=list(key), endpoint=value, metrics=value["metrics"]))
        row = self.log.rows[key]
        if (tuple(row["key"]) != key or row["endpoint"].get("weight_restored") is not True
                or row["metrics"] != row["endpoint"]["metrics"]):
            raise ValueError(f"Invalid saved endpoint for {key}")
        return row["endpoint"]


def endpoint_log(c, path):
    panels = {i: panel_id(c.base, c.requests[i]) for i in c.ids}
    return EndpointJournal(path, model_id(c.tag), editor_identity(c), panels)


def prior_fidal(c):
    if c.name == "e4_factual":
        folder = c.archive / "results/phase4/e4_factual" / c.tag / "adjusted"
        settings = assets.read_json(folder / "locations_settings.json")
        manifest_sha = file_sha(c.archive / "data/phase4/e4_factual_manifest.json")
        if settings[:2] != [manifest_sha, model_id(c.tag)] or fingerprint(settings[2]) != fingerprint(editor_identity(c)):
            raise ValueError("E4 location archive identity mismatch")
        path, method = folder / "locations.jsonl", "FiDAL-Eq4 down@1"
    else:
        folder = c.archive / "results/phase4/e1_fidal" / c.group
        expected = [model_id(c.tag), c.base["settings"], "eq4-v1"]
        if assets.read_json(folder / "fidal_settings.json") != expected:
            raise ValueError("E1 location archive identity mismatch")
        path, method = folder / "fidal.jsonl", "FiDAL-Eq4"
    rows = {r["case_id"]: r["metadata"] for r in read_rows(path) if r["method"] == method}
    if not set(c.ids) <= rows.keys() or any(
        (rows[i]["steps"], rows[i]["lr"], rows[i]["seed"], rows[i]["formula"]) != (5, PRIOR, 42, "eq4")
        for i in c.ids
    ):
        raise ValueError("Missing or incompatible five-step FiDAL archive")
    return rows


def check_parity(actual, expected):
    if actual["eq4_picks"] != expected["eq4_picks"]:
        raise ValueError("FiDAL parity failed on the selected layers")
    for key in ("module_stats", "eq4_layer_scores"):
        if actual[key].keys() != expected[key].keys():
            raise ValueError(f"FiDAL parity failed on {key}")
        for name, values in actual[key].items():
            ref = {str(k): v for k, v in expected[key][name].items()}
            if set(map(str, values)) != set(ref):
                raise ValueError("FiDAL parity failed on score dimensions")
            np.testing.assert_allclose(list(values.values()), [ref[str(k)] for k in values],
                                       rtol=1e-5, atol=1e-6)


def probe(c, get_model, ids, out, old):
    log = Journal(out / "trajectories.jsonl", "case_id", "lr")
    locator = FiDALLocator(formula="eq4")
    for i in ids:
        req = c.requests[i]
        first = i == c.ids[0]
        # Guard both trajectories before processing the second request. E4 only
        # needs the extra parity checkpoints for this first subject.
        for lr in (PRIOR, PUBLISHED):
            if c.name == "e4_factual":
                if lr == PRIOR and not first:
                    continue
                points = (5,) if lr == PRIOR else (5, 60) if first else (60,)
            else:
                points = TRAJECTORIES[lr]
            if (i, lr) in log.rows:
                continue
            net, tok = get_model()
            with _seeded(net, 42):
                checkpoints = locator.locate_trajectory(net, tok, req, checkpoints=points, lr=lr)
            if not all(r["finite"] for r in checkpoints.values()):
                raise FloatingPointError(f"Nonfinite FiDAL probe: {i}, lr={lr}")
            if first:
                ref = old[i]
                if lr == PUBLISHED:
                    standalone = FiDALLocator(steps=5, lr=lr, formula="eq4")
                    with _seeded(net, 42):
                        ref = standalone.locate(net, tok, req).metadata
                check_parity(checkpoints[5], ref)
            log.put(dict(case_id=i, lr=lr, checkpoints=checkpoints, parity_checked=first))


def profiles(c, ids, out):
    rows = {(r["case_id"], r["lr"]): r for r in read_rows(out / "trajectories.jsonl")}
    first = c.ids[0]
    if not all(rows.get((first, lr), {}).get("parity_checked") for lr in TRAJECTORIES):
        raise ValueError(f"Run --stage probe first for {c.name}/{c.tag}")
    cells = {}
    for lr, points in TRAJECTORIES.items():
        for t in points:
            if c.name == "e4_factual" and (lr, t) != (PUBLISHED, 60):
                continue
            cell = {}
            for i in ids:
                saved = rows.get((i, lr), {}).get("checkpoints", {}).get(str(t))
                if saved is None:
                    raise ValueError(f"Missing FiDAL probe for {c.name}/{c.tag}/{i}, T={t}, lr={lr}")
                if (not saved["finite"] or saved["lr"] != lr or saved["steps"] != t
                        or saved["seed"] != 42 or saved["init_std"] != .02
                        or saved["forward_passes"] != t+1 or saved["backward_passes"] != t+1):
                    raise ValueError(f"Invalid archived FiDAL trajectory for {i}")
                cell[i] = saved
            cells[t, lr] = cell
    return cells


def archived_endpoints(c, cache):
    found = {}

    def add(key, row, path):
        if key[1] not in c.requests or key != cache.key(key[1], key[3]):
            return
        if row.get("weight_restored") is not True:
            raise ValueError(f"Unrestored historical endpoint at {path}: {key}")
        if key in found and found[key]["metrics"] != row["metrics"]:
            raise ValueError(f"Conflicting metrics for {key}")
        found[key] = dict(row, phase5_source=str(path))

    if c.name == "e4_factual":
        paths = [c.archive / "results/phase4/e4_factual" / c.tag / "endpoints.jsonl"]
    else:
        phase4 = c.archive / "results/phase4"
        paths = sorted(p for p in phase4.rglob("endpoints.jsonl") if p.parent.name in (c.group, c.tag))
        sources = [(Path("results/phase1/controlled") / c.group, "layer_cache.jsonl")]
        if c.tag == TAGS[0]:
            sources.append((Path("results/phase1/layer_scan") / c.group, "layer_profiles.jsonl"))
        if c.base["settings"]["task"] == "factual":
            sources.append((Path("results/phase2_feasibility") / c.group, "edits.jsonl"))
        for folder, filename in sources:
            base = pinned(c.archive, folder / "baseline.json")
            panels = {i: fingerprint(panel_id(base, c.requests[i])) for i in c.ids if i in base["requests"]}
            for row in pinned(c.archive, folder / filename):
                i, layer = row["case_id"], row["layer"]
                if i not in panels or layer is None:
                    continue
                cfg = row["config"].copy()
                if cfg.pop("rewrite_layer") != layer:
                    raise ValueError("Historical layer/config mismatch")
                editor = dict(name=row["method"], config=cfg, seed=base["settings"]["seed"])
                add((cache.revision, i, fingerprint(editor), layer, panels[i]), row, folder / filename)
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
        for row in read_rows(path):
            add(tuple(row["key"]), row["endpoint"], path)
    return found


def adjusted_endpoint(runner, req, layer):
    """Full Phase 4 factual readout, including defined zero-norm edits at early stop."""
    loc = LocalizationResult("endpoint", (layer,), request_id=req.id)
    inputs = b2.encode_completion(runner.tokenizer, runner.model, req.prompt, req.target)
    before = b2.target_loss(runner.model, inputs)
    with _seeded(runner.model, 42):
        with runner.editor.edit(runner.model, runner.tokenizer, req, loc, allow_zero=True) as edit:
            gain = before - b2.target_loss(runner.model, inputs)
            outcome = b2.full_outcomes(runner, req)
    if not edit.weight_restored:
        raise RuntimeError(f"Weight restoration failed for {req.id}/{layer}")
    return dict(**asdict(edit), **outcome, full_gain=gain, edit_s=edit.cost.time_s)


def evaluate(c, get_runner, ids, cells, old, cache):
    archive = archived_endpoints(c, cache)
    for i in ids:
        needed = {c.fixed}
        for cell in cells.values():
            picks = cell[i]["eq4_picks"]
            needed.update([picks["down@1"]] if c.name == "e4_factual" else picks.values())
        needed.add(old[i]["eq4_picks"]["down@1"])
        for layer in sorted(needed):
            def compute():
                key = cache.key(i, layer)
                if key in archive:
                    return archive[key]
                runner = get_runner()
                if c.adjusted:
                    return adjusted_endpoint(runner, c.requests[i], layer)
                return runner._layer_edit(c.requests[i], layer)
            cache.get(i, layer, compute)


def average(values):
    values = [x for x in values if x is not None]
    return dict(n=len(values), mean=mean(values) if values else None)


def outcomes(metrics):
    cells = list(metrics)
    result = {k: average(m[k] for m in cells) for k in METRICS}
    disasters = [int(m["Gen-Reg-C"] >= .5) for m in cells if m["Gen-Reg-C"] is not None]
    return dict(result, disaster=dict(**average(disasters), count=sum(disasters)))


def layer_summary(picks, depth):
    layers = list(picks)
    return dict(attempted=len(layers), returned=sum(l is not None for l in layers),
                abstained=layers.count(None), histogram=dict(Counter(str(l) for l in layers)),
                boundary_fraction=mean(l in (0, 1, depth-1) for l in layers))


def contrast(differences, task):
    x = np.asarray([d for d in differences if d is not None])
    result = b2.estimate(x)
    if not len(x):
        p = None
    elif not np.any(x):
        p = 1.
    elif task == "safety":
        # Exact over canonical questions (five in each controlled cohort).
        observed = abs(x.sum())
        p = mean(bool(abs(np.dot(signs, x)) >= observed - 1e-12)
                 for signs in product((-1, 1), repeat=len(x)))
    else:
        p = float(wilcoxon(x, alternative="two-sided").pvalue)
    return dict(**result, p=float(p) if p is not None else None)


def holm(rows):
    ordered = sorted((r for r in rows if r["p"] is not None), key=lambda r: r["p"])
    for r in rows:
        r["p_holm"] = None
    running = 0.
    for rank, r in enumerate(ordered):
        running = max(running, min(1., (len(ordered) - rank) * r["p"]))
        r["p_holm"] = running


def scan_rows(c, ids):
    folder = Path("results/phase1/layer_scan") / c.group
    base = pinned(c.archive, folder / "baseline.json")
    wanted = [i for i in base["case_ids"] if i in ids]
    if not set(base["case_ids"]) <= set(c.ids):
        raise ValueError("Scan cases missing from the controlled cohort")
    matrix = defaultdict(dict)
    for r in pinned(c.archive, folder / "layer_profiles.jsonl"):
        i, l = r["case_id"], r["layer"]
        if i in wanted:
            if (not r["weight_restored"] or l in matrix[i]
                    or fingerprint(base["requests"][i]) != fingerprint(c.base["requests"][i])):
                raise ValueError("Invalid scan endpoint or request")
            matrix[i][l] = r["metrics"]
    if any(set(matrix[i]) != set(range(c.depth)) for i in wanted):
        raise ValueError("Incomplete unadjusted scan")
    return wanted, matrix


def analyze(c, ids, cells, old, cache):
    report = {}
    scan_ids, matrix = (scan_rows(c, ids) if c.tag == TAGS[0] and c.name != "e4_factual" else ([], {}))
    published_tests = []
    for (t, lr), cell in cells.items():
        for agg in AGGS:
            picks = {i: cell[i]["eq4_picks"][agg] for i in ids}
            row = dict(**layer_summary(picks.values(), c.depth), steps=t, lr=lr, aggregation=agg,
                       agreement=mean(picks[i] == old[i]["eq4_picks"][agg] for i in ids))
            report[f"{t}/{lr}/{agg}"] = row
            if c.name == "e4_factual" and agg != "down@1":
                continue
            metrics = {i: cache.get(i, picks[i])["metrics"] for i in ids}
            task = c.base["settings"]["task"]
            row["outcomes"] = outcomes(metrics.values())
            comparators = {"fixed": dict.fromkeys(ids, c.fixed)}
            if c.name == "e4_factual":
                comparators["archived_5"] = {i: old[i]["eq4_picks"]["down@1"] for i in ids}
            for name, layers in comparators.items():
                diffs = defaultdict(list)
                prompt, comparator_h = [], []
                for i in ids:
                    a, b = metrics[i][H], cache.get(i, layers[i])["metrics"][H]
                    comparator_h.append(b)
                    if a is not None and b is not None:
                        diffs[canonical_key(c.requests[i])].append(a-b)
                        prompt.append(a-b)
                blocks = {i: mean(d) for i, d in diffs.items()}
                test = row["vs_" + name] = contrast(blocks.values(), task)
                test["comparator_H"] = average(comparator_h)
                if c.name == "e4_factual":
                    test["subject_contrasts"] = blocks
                if task == "safety":
                    test["prompt_sensitivity"] = b2.estimate(prompt)
                if (lr, t, name) == (PUBLISHED, 60, "fixed"):
                    published_tests.append(test)
            if scan_ids:
                h = {i: {l: m[H] for l, m in matrix[i].items()} for i in scan_ids}
                stats = []
                for i in scan_ids:
                    scores = {int(l): v for l, v in cell[i]["eq4_layer_scores"][agg].items()}
                    stats.append((*compute_top_k_hit_adjusted(picks[i], h[i]), compute_spearman_rho(scores, h[i])))
                swap = multi_permutation_delta_swap(scan_ids, picks, h)
                swap["permutation_range95"] = [swap.pop("ci_low"), swap.pop("ci_high")]
                row["scan"] = dict(**{k: average(v) for k, v in zip(("R", "T", "P", "regret", "rho"), zip(*stats))},
                                   outcomes=outcomes(matrix[i][picks[i]] for i in scan_ids),
                                   dSwap1k=swap)
    holm(published_tests)
    return dict(cohort=c.name, model=c.tag, case_ids=ids, fixed_layer=c.fixed, cells=report)


def formatted(value):
    return "—" if value is None else f"{value:.4f}"


def publish(out, key, report, pilot, render):
    """Merge independently finished model/cohort reports under one writer lock."""
    with lock(out / ".summary.lock"):
        path = out / "summary.json"
        summary = assets.read_json(path) if path.exists() else {}
        if summary.get("pilot") != pilot:
            summary = {}
        summary["pilot"] = pilot
        summary.setdefault("reports", {})[key] = report
        markdown = render(summary)
        save(path, summary)
        atomic_write(out / "summary.md", lambda f: f.write(markdown.encode()))


def markdown(summary):
    lines = ["# Published-budget FiDAL", "",
             "The primary comparison uses 60 updates, learning rate 0.0001 and down@1.", ""]
    for key, group in sorted(summary["reports"].items()):
        lines.extend([f"## {key}", "", f"Fixed comparator L{group['fixed_layer']}.", "",
                      "| Steps | LR | Aggregation | Boundary | Old pick agreement | H (n) | ΔH vs fixed [95% CI] | p (Holm) |",
                      "|---:|---:|---|---:|---:|---:|---|---|"])
        for row in group["cells"].values():
            test = row.get("vs_fixed", {})
            h = row.get("outcomes", {}).get(H, {})
            ci = test.get("ci95")
            lines.append(f"| {row['steps']} | {row['lr']} | {row['aggregation']} | {row['boundary_fraction']:.3f} | "
                         f"{row['agreement']:.3f} | {formatted(h.get('mean'))} ({h.get('n','—')}) | "
                         f"{formatted(test.get('mean'))} {list(map(formatted, ci)) if ci else ''} | "
                         f"{formatted(test.get('p'))} ({formatted(test.get('p_holm'))}) |")
        scans = [r for r in group["cells"].values() if "scan" in r]
        if scans:
            lines.extend(["", "| Scan cell | R | T | P | Regret | Spearman ρ | dSwap1k | Coverage |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|"])
            for row in scans:
                scan = row["scan"]
                values = " | ".join(formatted(scan[k]["mean"]) for k in ("R", "T", "P", "regret", "rho"))
                swap = scan["dSwap1k"]
                lines.append(f"| {row['steps']} / {row['lr']} / {row['aggregation']} | {values} | "
                             f"{formatted(swap['mean_delta_swap'])} | {swap['coverage']:.1%} |")
        lines.append("")
        primary = group["cells"]["60/0.0001/down@1"]
        metrics = primary["outcomes"]
        lines.append(f"At the published primary cell, Eff was {formatted(metrics['Eff']['mean'])}, "
                     f"Gen {formatted(metrics['Gen']['mean'])}, Loc-Reg {formatted(metrics['Loc-Reg']['mean'])}, "
                     f"and Gen-Reg-C {formatted(metrics['Gen-Reg-C']['mean'])}. "
                     f"Disasters: {metrics['disaster']['count']}/{metrics['disaster']['n']}.")
        if "vs_archived_5" in primary:
            old = primary["vs_archived_5"]
            lines.append(f"Against archived five-step down@1, ΔH was {formatted(old['mean'])} "
                         f"(95% CI {old['ci95']}, paired p {formatted(old['p'])}).")
        lines.append("")
    groups = summary["reports"]
    if all(f"e4_factual/{tag}" in groups for tag in TAGS):
        pair = [groups[f"e4_factual/{tag}"] for tag in TAGS]
        if pair[0]["case_ids"] != pair[1]["case_ids"]:
            raise ValueError("Unpaired E4 manifests")
        macro = {}
        for name in ("vs_fixed", "vs_archived_5"):
            a, b = [g["cells"]["60/0.0001/down@1"][name]["subject_contrasts"] for g in pair]
            macro[name] = contrast([(a[i]+b[i])/2 for i in sorted(a.keys() & b.keys())], "factual")
            lines.append(f"E4 equal-model subject contrast {name}: {formatted(macro[name]['mean'])} "
                         f"(95% CI {macro[name]['ci95']}).\n")
        summary["e4_equal_model"] = macro
    return "\n".join(lines) + "\n"


def main():
    parser = arguments(__doc__, ("probe", "eval", "analyze"), "p51_fidal")
    parser.add_argument("--cohorts", choices=(*COHORTS, "all"), default="all")
    args = parser.parse_args()
    if args.pilot is not None and args.pilot < 1:
        parser.error("--pilot must be positive")
    archive = use_archive(args.archive_root)
    for tag in TAGS if args.model == "all" else (args.model,):
        get_model = lru_cache(maxsize=1)(lambda: load_net(tag, args.device))
        for name in COHORTS if args.cohorts == "all" else (args.cohorts,):
            c = cohort(archive, tag, name)
            ids, out = c.ids[:args.pilot], args.output_dir / name / tag
            with lock(out / ".worker.lock"):
                freeze(out / "identity.json", c.identity())
                old = prior_fidal(c)
                schedule = {str(lr): list(ts) for lr, ts in TRAJECTORIES.items()}
                freeze(out / "probe_settings.json", dict(prior=fingerprint(old), trajectories=schedule,
                                                        seed=42, init_std=.02, formula="eq4"))
                if args.stage in ("all", "probe"):
                    probe(c, get_model, ids, out, old)
                if args.stage != "probe":
                    cells = profiles(c, ids, out)
                    cache = endpoint_log(c, out.parent / "endpoints.jsonl")
                    if args.stage in ("all", "eval"):
                        get_runner = lru_cache(maxsize=1)(lambda: make_runner(c, *get_model()))
                        evaluate(c, get_runner, ids, cells, old, cache)
                        get_runner.cache_clear()
                    if args.stage in ("all", "analyze"):
                        publish(args.output_dir, f"{name}/{tag}", analyze(c, ids, cells, old, cache),
                                args.pilot, markdown)
        get_model.cache_clear()


if __name__ == "__main__":
    main()
