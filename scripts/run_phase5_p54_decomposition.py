"""Complete the adjusted endpoint matrix and decompose selection regret."""

import argparse
from collections import defaultdict
from dataclasses import replace
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np
import torch

from phase4_b2_runtime import H, assets, endpoint, estimate, full_outcomes, logbook, pinned_path
from phase4_runtime import StudyOptions, editor_id, model_id, panel_id, pins
from run_phase4_e4_factual_independent import encoded_specs
from run_phase4_e5_witness_and_corr import apply_value, trajectory
from locweak.editors import ROMEEditor
from locweak.locators import witness
from locweak.locators.anchor_bank import bank_metadata
from locweak.locators.exact_kl_bank import ExactReferenceKLCache, generate_r2_reference_bank
from locweak.locators.fper_loc import coarse_grid, target_loss
from locweak.model_utils import encode_completion, measure_cost
from locweak.phase1 import METRICS, _seeded
from locweak.phase2 import SafetyEndpoints
from locweak.phase2_r3 import R3FeasibilityRunner
from locweak.phase4_utils import atomic_write, file_sha, fingerprint, lock, save
from locweak.phase5_assets import DEPTH, MODELS, archive_root, pick_layers
from locweak.types import EditRequest

DEFAULT = Path("results/phase5/p54_decomposition")
HORIZONS = (1, 3, 7, 13, 25)
EXTRA = (2, 5, 6, 13, 22, 29, 32)
read = assets.read_json
readlines = assets.read_jsonl


def common(parser, models, stages, output):
    parser.add_argument("--model", choices=(*models, "all"), default="all")
    parser.add_argument("--stage", choices=(*stages, "all"), default="all")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--pilot", type=int)
    parser.add_argument("--output-dir", type=Path, default=output)
    parser.add_argument("--archive-root", type=Path, default=archive_root())
    parser.add_argument("--cache-dir", type=Path, default=Path("results/phase5/shared_endpoints"))


def selected(args, models):
    if args.pilot is not None and args.pilot < 1:
        raise ValueError("--pilot must be positive")
    return models if args.model == "all" else (args.model,)


def indexed(rows, *keys):
    result = {tuple(r[k] for k in keys): r for r in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate archive keys {keys}")
    return result


def checked_history(root, relative):
    path = root / relative
    if file_sha(path) != pins()["archive"][str(relative)]:
        raise ValueError(f"Historical archive changed: {path}")
    return readlines(path) if path.suffix == ".jsonl" else read(path)


def summary(out, value, tables=()):
    """Write both forms atomically. Render scalar fields and intervals as readable tables."""
    lines = list(tables)

    def render(path, obj):
        if not isinstance(obj, dict):
            return
        flat = {
            k: v
            for k, v in obj.items()
            if not isinstance(v, dict)
            and (not isinstance(v, list) or len(v) <= 8 and all(not isinstance(x, (list, dict)) for x in v))
        }
        if flat:
            lines.extend(["", "### " + " / ".join(map(str, path)), "", "| Measure | Value |", "|---|---:|"])
            lines.extend(
                f"| {k} | {v:.6g} |" if isinstance(v, float) else f"| {k} | {v} |" for k, v in flat.items()
            )
        for k, v in obj.items():
            render((*path, k), v)

    render(("Summary",), value)
    save(out / "summary.json", value)
    atomic_write(
        out / "summary.md", lambda f: f.write(("# Phase 5 results\n" + "\n".join(lines) + "\n").encode())
    )


def publish_models(out, results, args, combine=None, tables=None, merge_cohorts=False):
    """Publish independent workers' summaries without replacing another model's readout."""
    scope = dict(archive=str(args.archive_root.resolve()), pilot=args.pilot)
    with lock(out / ".summary.lock"):
        for tag, value in results.items():
            dest = out / tag / "model_summary.json"
            if merge_cohorts and dest.exists():
                prior = read(dest)
                if prior["scope"] == scope:
                    value = {**prior["report"], **value}
            save(dest, dict(scope=scope, report=value))
        reports = {}
        for tag in MODELS:
            path = out / tag / "model_summary.json"
            if path.exists():
                stored = read(path)
                if stored["scope"] == scope:
                    reports[tag] = stored["report"]
        if combine is not None:
            combine(reports)
        reports["run_scope"] = scope
        summary(out, reports, tables(reports) if tables else ())


@lru_cache(maxsize=3)
def model_path(tag):
    return pinned_path(tag)


def load_runner(args, tag, base, adjusted=False, existing=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if existing is None:
        path = model_path(tag)
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
        tok.padding_side = "left"
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        net = AutoModelForCausalLM.from_pretrained(
            path,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            device_map={"": args.device},
            attn_implementation="sdpa",
        ).eval()
    else:
        net, tok = existing
    opts = StudyOptions(**base["settings"])
    if opts.model != tag:
        raise ValueError("Wrong baseline model")
    safety = None
    if opts.task == "safety":
        folder = args.archive_root / "data/safeedit/raw/classifier"
        if (
            file_sha(folder / "pytorch_model.bin")
            != pins()["archive"]["data/safeedit/raw/classifier/pytorch_model.bin"]
        ):
            raise ValueError("Classifier snapshot changed")
        files = read(assets.ROOT / "data/MANIFEST.json")["safeedit_classifier"]
        for name, info in files.items():
            if name != "pytorch_model.bin" and file_sha(folder / name) != info["sha256"]:
                raise ValueError(f"Classifier asset changed at {name}")
        safety = SafetyEndpoints(folder, max_new_tokens=600)
    runner = R3FeasibilityRunner(net, tok, opts, assets.config(), safety=safety)
    runner.baseline = base
    runner.requests = {i: EditRequest(**r) for i, r in base["requests"].items()}
    runner.cases = [runner.requests[i] for i in base.get("case_ids", runner.requests)]
    for name in ("mmlu_200", "humaneval_clean"):
        checked_history(assets.ROOT, f"data/general/{name}.json")
    if [r["id"] for r in runner.knowledge.rows] != [r["id"] for r in base["knowledge"]] or [
        r["task_id"] for r in runner.general_code.tasks
    ] != [r["id"] for r in base["general_code"]]:
        raise ValueError("Capability panel changed")
    if adjusted:
        directory = args.archive_root / "results/phase4/mom2_cache" / tag
        meta = read(directory / "metadata.json")
        cfg = dict(
            model_fingerprint=fingerprint([pins()["models"][tag], net.config.to_dict(), str(net.dtype)]),
            corpus_sha256=file_sha(args.archive_root / "data/phase4/mmlu_cal_512.json"),
            ridge=0.01,
            implementation="masked-fp32-cholesky-v1",
            batch_size=16,
            max_length=256,
        )
        if any(meta[k] != v for k, v in cfg.items()):
            raise ValueError("Adjusted factor metadata mismatch")
        for l in range(runner.depth):
            row = meta["layers"][str(l)]
            if file_sha(directory / f"layer_{l}.pt") != row["sha256"] or not 0 <= row["residual"] <= 0.001:
                raise ValueError(f"Invalid factor at layer {l}")
        runner.rome = replace(
            runner.rome, mom2_adjustment=True, mom2_ridge=0.01, proxy_mom2_cache=str(directory)
        )
        runner.editor = ROMEEditor(runner.rome)
    return runner


def estimation_cache(root, tag, runner):
    b = generate_r2_reference_bank("estimation_r2")
    archive = read(root / f"results/phase3_blind/factual_{tag}/estimation_r2.json")
    if list(b) != archive["prefixes"] or bank_metadata(b, 42)["sha256"] != archive["sha256"]:
        raise ValueError("Historical estimation bank mismatch")
    b.r2_hash, b.r2_audit = archive["sha256"], archive["overlap_audit"]
    return ExactReferenceKLCache.build(runner.model, runner.tokenizer, b, keep_on_device=True)


class Adjusted:
    """Read-only E4/E5 inputs, lazy GPU runner, and a shared writer for new full endpoints."""

    def __init__(self, args, tag):
        self.args, self.tag = args, tag
        root = args.archive_root
        self.e4 = root / f"results/phase4/e4_factual/{tag}"
        self.e5 = root / f"results/phase4/e5_witness_corr/{tag}"
        self.data = root / "data/phase4"
        self.base = read(self.e4 / "baseline.json")
        self.requests = {i: EditRequest(**r) for i, r in self.base["requests"].items()}
        self.grid = coarse_grid(DEPTH[tag])
        settings = read(self.e4 / "adjusted/semantic_probes_settings.json")
        self.editor = settings[2]
        config = self.editor["config"]
        if (
            settings[0] != file_sha(self.data / "e4_factual_manifest.json")
            or settings[1] != model_id(tag)
            or not config["mom2_adjustment"]
            or config["mom2_ridge"] != 0.01
            or config["factor_metadata"] != file_sha(root / f"results/phase4/mom2_cache/{tag}/metadata.json")
            or settings[-1] != file_sha(self.e4 / "semantic_w0.jsonl")
        ):
            raise ValueError("E4 adjusted settings mismatch")
        self.ids = read(self.data / "e4_factual_manifest.json")["cases"]
        if len(set(self.ids)) != 49 or set(self.ids) != set(self.requests):
            raise ValueError("Expected all 49 paired subjects")
        baseline_id = dict(
            model=model_id(tag),
            settings=self.base["settings"],
            request_ids=self.ids,
            screens=fingerprint(self.base["cases"]),
        )
        if read(self.e4 / "baseline_identity.json") != baseline_id:
            raise ValueError("E4 baseline identity mismatch")
        self.corr = read(self.data / "e5_correspondence_24.json")["cases"]
        expected = [
            file_sha(self.data / "e5_correspondence_24.json"),
            settings[1],
            self.editor,
            settings[-1],
            list(self.grid),
        ]
        if read(self.e5 / "correspondence_layers_settings.json") != expected:
            raise ValueError("E5 configuration mismatch")
        self.history = indexed(readlines(self.e5 / "correspondence_layers.jsonl"), "case_id", "layer")
        if set(self.history) != {(i, l) for i in self.corr for l in self.grid} or len(self.history) != 192:
            raise ValueError("Incomplete correspondence archive")
        self.cache = args.cache_dir / "adj_factual_49" / tag
        self.panels = {i: fingerprint(panel_id(self.base, r)) for i, r in self.requests.items()}
        self.known = {}
        for path in (self.e4 / "endpoints.jsonl", self.cache / "endpoints.jsonl"):
            if path.exists():
                from locweak.phase1 import read_rows

                for r in read_rows(path):
                    model, i, editor, l, panel = r["key"]
                    if (model, editor, panel) == (
                        model_id(tag),
                        fingerprint(self.editor),
                        self.panels.get(i),
                    ):
                        e = r["endpoint"]
                        if not e["weight_restored"]:
                            raise ValueError("Unrestored historical endpoint")
                        self.known[i, l] = e
        for key, row in self.history.items():
            if key in self.known and self.known[key]["metrics"] != row["full"]:
                raise ValueError("E4/E5 endpoint conflict")
            self.known.setdefault(key, dict(metrics=row["full"], full_gain=row["full_gain"]))
        self.identity = [settings, fingerprint(self.panels)]

    @cached_property
    def runner(self):
        runner = load_runner(self.args, self.tag, self.base, adjusted=True)
        if fingerprint(editor_id(runner, 0)) != fingerprint(self.editor):
            raise ValueError("Recreated adjusted editor differs from E4")
        return runner

    @cached_property
    def bank(self):
        return estimation_cache(self.args.archive_root, self.tag, self.runner)

    @cached_property
    def semantic(self):
        return indexed(readlines(self.e4 / "semantic_w0.jsonl"), "case_id")

    def full(self, i, l, compute=None):
        if (i, l) not in self.known:
            self.known[i, l] = endpoint(self.runner, self.cache, self.requests[i], l, compute=compute)
        return self.known[i, l]


def telescope(od, o8, s25, s7, w7):
    if not np.isfinite([od, o8, s25, s7, w7]).all():
        raise ValueError("Nonfinite decomposition endpoint")
    terms = dict(grid=od - o8, score=o8 - s25, horizon=s25 - s7, witness=s7 - w7)
    if abs(sum(terms.values()) - (od - w7)) >= 1e-12:
        raise ArithmeticError("Telescoping residual")
    return dict(total=od - w7, **terms)


def probe(ctx, i, layers, horizons, journal):
    missing = [l for l in layers if (i, l) not in journal.rows]
    if not missing:
        return
    runner, req = ctx.runner, ctx.requests[i]
    net, tok = runner.model, runner.tokenizer
    specs = encoded_specs(runner, req, ctx.semantic[i,]["specs"])
    req = replace(
        req, metadata=dict(req.metadata, _w0_rome_cache=runner.editor.w0_cache(net, tok, req, missing))
    )
    inputs = encode_completion(tok, net, req.prompt, req.target)
    base_loss = target_loss(net, inputs)
    for l in missing:
        editor = ROMEEditor(
            replace(
                runner.rome, v_num_grad_steps=max(horizons), proxy_mom2_cache=runner.rome.proxy_mom2_cache
            )
        )
        with _seeded(net, 42), measure_cost(net) as cost:
            module, key, states = trajectory(editor, net, tok, req, l, horizons)
        short = {}
        for m in horizons:
            actual, value = states[m]
            with apply_value(net, l, module, key, value) as guard:
                g = base_loss - target_loss(net, inputs)
                k = ctx.bank.compute_kl(net, chunk_size=12)
                short[str(m)] = dict(
                    G=g, K=k, flips=witness.evaluate_witness_flips(net, specs)[0], steps=actual
                )
                if m == 25:

                    def evaluate():
                        return dict(
                            **full_outcomes(runner, ctx.requests[i]),
                            full_gain=g,
                            delta_l2=guard.measure(),
                            edit_s=cost.time_s,
                            steps=actual,
                            weight_restored=True,
                        )

                    # Only commit once the weight guard has restored W0.
                    pending = evaluate() if (i, l) not in ctx.known else None
            if not guard.weight_restored:
                raise RuntimeError("Probe restoration failed")
            if m == 25:
                e = ctx.full(i, l, lambda: pending)
                if e["full_gain"] != g:
                    raise ValueError("Full trajectory disagrees with archived endpoint")
        journal.put(dict(case_id=i, layer=l, short=short))


def dev_fixed(ctx):
    """Use frozen development requests, disjoint from E4, for a deployable C8 choice."""
    args, tag = ctx.args, ctx.tag
    grid = ctx.grid
    kind = "layer_scan" if tag == MODELS[0] else "controlled"
    base = checked_history(args.archive_root, f"results/phase1/{kind}/factual_{tag}/baseline.json")
    all_ids = base["case_ids"][:20]
    if len(set(all_ids)) != 20 or set(all_ids).intersection(ctx.ids):
        raise ValueError("Invalid adjusted development cohort")
    ids = all_ids[: args.pilot]
    path = args.dev_scan or args.output_dir.parent / "p52_adjusted_scans" / tag / "layer_profiles.jsonl"
    imported = {}
    if path.exists():
        identity = read(path.parent / "identity.json")
        expected = dict(
            model=model_id(tag),
            baseline=fingerprint(base),
            cohort="scan_factual",
            case_ids=all_ids,
            version=1,
            editor=ctx.editor,
        )
        if fingerprint(identity) != fingerprint(expected):
            raise ValueError("Development scan identity mismatch")
        imported = indexed(readlines(path), "case_id", "layer")
    log = logbook(
        args.output_dir / tag, "dev_scan", [ctx.editor, fingerprint(base), all_ids], "case_id", "layer"
    )
    runner = None
    for i in ids:
        for l in grid:
            if (i, l) in log.rows:
                continue
            if (i, l) in imported:
                row = imported[i, l]
                expected_key = [
                    model_id(tag),
                    i,
                    fingerprint(ctx.editor),
                    l,
                    fingerprint(panel_id(base, EditRequest(**base["requests"][i]))),
                ]
                if row["key"] != expected_key or not row["endpoint"]["weight_restored"]:
                    raise ValueError("Development scan identity mismatch")
                h = row["metrics"][H]
            elif not any(v["correct"] for v in base["cases"][i]["locality"]):
                # The undefined W0 denominator makes H undefined at every layer.
                h = None
            else:
                if args.stage == "analyze":
                    raise ValueError("Complete the adjusted development scan with --stage complete_c8")
                if runner is None:
                    # Reuse the resident model and restore the E4 baseline after each endpoint.
                    runner = ctx.runner
                old = runner.baseline
                try:
                    runner.baseline = base
                    req = EditRequest(**base["requests"][i])
                    h = endpoint(runner, args.cache_dir / "adjusted_dev" / tag, req, l)["metrics"][H]
                finally:
                    runner.baseline = old
            log.put(dict(case_id=i, layer=l, H=h))
    scores = {l: estimate(log.rows[i, l]["H"] for i in ids) for l in grid}
    valid = [l for l in grid if scores[l]["mean"] is not None]
    return min(valid, key=lambda l: (-scores[l]["mean"], l)) if valid else None


def run_stages(ctx):
    args, tag = ctx.args, ctx.tag
    out = args.output_dir / tag
    ids, corr = ctx.ids[: args.pilot], ctx.corr[: args.pilot]
    matrix = logbook(out, "endpoints_c8", ctx.identity, "case_id", "layer")
    probes = logbook(out, "extra_trajectories", [ctx.identity, ctx.corr, EXTRA], "case_id", "layer")
    stage = args.stage
    if stage in ("all", "complete_c8"):
        for i in ids:
            for l in ctx.grid:
                if (i, l) not in matrix.rows:
                    matrix.put(dict(case_id=i, layer=l, metrics=ctx.full(i, l)["metrics"]))
        if stage == "complete_c8":
            dev_fixed(ctx)
    if tag == MODELS[1] and stage in ("all", "dense_24", "qwen_l5_probe"):
        # L5 on a correspondence subject always uses one 25-step trajectory, independent of stage order.
        for i in set_order(ids if stage != "dense_24" else [], corr if stage != "qwen_l5_probe" else []):
            layers = EXTRA if i in corr and stage != "qwen_l5_probe" else (5,)
            if any((i, l) not in probes.rows for l in layers):
                _ = ctx.bank  # Build at W0 before any temporary edit.
                probe(ctx, i, layers, HORIZONS if i in ctx.corr else (7,), probes)
    if stage not in ("analyze", "all"):
        return
    if tag == MODELS[1]:
        for i in corr:
            for l in EXTRA:
                record = probes.rows.get((i, l))
                if record is None or set(record["short"]) != set(map(str, HORIZONS)):
                    raise ValueError(f"Complete dense_24 for {i}, layer {l}")
    chosen = dev_fixed(ctx)
    metrics = {(i, l): matrix.rows[i, l]["metrics"] for i in ids for l in ctx.grid}

    def outcome(i, l):
        if l is None:
            return dict.fromkeys(METRICS, 0.0)
        return metrics[(i, l)] if (i, l) in metrics else ctx.known[i, l]["metrics"]

    fixed = {l: estimate(outcome(i, l)[H] for i in ids) for l in ctx.grid}
    best_fixed = min(fixed, key=lambda l: (-fixed[l]["mean"], l))
    part_a = dict(
        n=len(ids),
        fixed=fixed,
        test_ceiling=best_fixed,
        test_ceiling_H=fixed[best_fixed],
        oracle_C8=estimate(max(outcome(i, l)[H] for l in ctx.grid) for i in ids),
        deployable_layer=chosen,
        deployable_H=fixed.get(chosen),
    )
    if tag == MODELS[1]:
        rows = []
        archived = indexed(readlines(ctx.e4 / "adjusted/semantic_probes.jsonl"), "case_id")
        for i in ids:
            old = archived[i,]
            prof = {
                l: dict(
                    G=old["smooth_profile"]["per_layer_G"][str(l)],
                    K=old["smooth_profile"]["per_layer_K"][str(l)],
                    flips=old["flips"][str(l)],
                )
                for l in ctx.grid
            }
            a = pick_layers(prof)
            if [a["smooth"], a["witnessed"]] != [old["smooth"], old["selected"]]:
                raise ValueError("C8 replay mismatch")
            b = pick_layers({**prof, 5: probes.rows[i, 5]["short"]["7"]})
            best = max(outcome(i, l)[H] for l in ctx.grid)
            row = {"oracle_gap": max(0.0, outcome(i, 5)[H] - best)}
            for method in ("smooth", "witnessed"):
                row[method + "_L5"] = int(b[method] == 5)
                for k in (H, "Loc-Reg"):
                    row[method + " delta " + k] = outcome(i, b[method])[k] - outcome(i, a[method])[k]
            rows.append(row)
        part_a["C9_minus_C8"] = aggregate(rows)
        part_a["L5_selection_counts"] = {m: sum(r[m + "_L5"] for r in rows) for m in ("smooth", "witnessed")}
    decompositions, contrasts, observations = defaultdict(list), defaultdict(list), []
    archived = indexed(readlines(ctx.e4 / "adjusted/semantic_probes.jsonl"), "case_id")
    for i in corr:
        h = {l: outcome(i, l)[H] for l in ctx.grid}
        h[None] = 0.0
        oracle = max(h[l] for l in ctx.grid)
        hs = {}
        for m in HORIZONS:
            prof = {l: ctx.history[i, l]["short"][str(m)] for l in ctx.grid}
            picks = pick_layers(prof)
            if m == 7 and (picks["smooth"], picks["witnessed"]) != (
                archived[i,]["smooth"],
                archived[i,]["selected"],
            ):
                raise ValueError("Seven-step correspondence picks differ from adjusted E4")
            hs[m] = {name: h[l] for name, l in picks.items()}
            ranks = sorted(prof, key=lambda l: (-prof[l]["G"], l))
            smooth = sorted(
                prof, key=lambda l: (-max(0.0, prof[l]["G"]) / (1 + prof[l]["K"] / 0.02), prof[l]["K"], l)
            )
            for l, p in prof.items():
                ratio = p["K"] / 0.02
                observations.append(
                    dict(
                        m=m,
                        case_id=i,
                        layer=l,
                        ratio=ratio,
                        discount=1 / (1 + ratio),
                        rank_change=ranks.index(l) - smooth.index(l),
                    )
                )
            row = {}
            for a, b in (("smooth", "gain"), ("witnessed", "smooth")):
                prefix = a + "_minus_" + b
                diff = hs[m][a] - hs[m][b]
                row.update(
                    {
                        prefix: diff,
                        prefix + "_rescue": int(diff > 0),
                        prefix + "_harm": int(diff < 0),
                        prefix + "_winner_change": int(picks[a] != picks[b]),
                        prefix + "_delta_locality": outcome(i, picks[a])["Loc-Reg"]
                        - outcome(i, picks[b])["Loc-Reg"],
                    }
                )
            row["G_S_rank_agreement"] = 1 - 6 * sum(
                (ranks.index(l) - smooth.index(l)) ** 2 for l in ranks
            ) / (len(ranks) * (len(ranks) ** 2 - 1))
            contrasts[m].append(dict(case_id=i, **row))
        grids = {"C8": ctx.grid}
        if tag == MODELS[1]:
            grids.update(C9=(*ctx.grid, 5), dense=(*ctx.grid, *EXTRA))
        for name, layers in grids.items():
            od = max(outcome(i, l)[H] for l in layers)
            decompositions[name].append(
                dict(
                    case_id=i,
                    OD=od,
                    O8=oracle,
                    S25=hs[25]["smooth"],
                    S7=hs[7]["smooth"],
                    W7=hs[7]["witnessed"],
                    **telescope(od, oracle, hs[25]["smooth"], hs[7]["smooth"], hs[7]["witnessed"]),
                    W25_minus_W7=hs[25]["witnessed"] - hs[7]["witnessed"],
                )
            )
    return dict(
        part_A=part_a,
        part_B=dict(
            per_request=dict(decompositions),
            terms={k: aggregate(rows, exclude=("case_id",)) for k, rows in decompositions.items()},
            horizon_contrasts={m: aggregate(rows, exclude=("case_id",)) for m, rows in contrasts.items()},
            request_contrasts=dict(contrasts),
            distributions={
                m: {
                    key: np.quantile(
                        [r[key] for r in observations if r["m"] == m], [0, 0.25, 0.5, 0.75, 1]
                    ).tolist()
                    for key in ("ratio", "discount", "rank_change")
                }
                for m in HORIZONS
            },
            rank_observations=observations,
        ),
    )


def set_order(a, b):
    return list(dict.fromkeys([*a, *b]))


def aggregate(rows, exclude=()):
    return {k: estimate(r[k] for r in rows) for k in rows[0] if k not in exclude}


def combine_correspondence(reports):
    if not all(tag in reports for tag in MODELS[:2]):
        return
    left, right = (reports[tag]["part_B"] for tag in MODELS[:2])

    def paired(a, b):
        a = indexed(a, "case_id")
        b = indexed(b, "case_id")
        if a.keys() != b.keys():
            raise ValueError("Correspondence subjects differ across models")
        return aggregate([{k: (a[i][k] + b[i][k]) / 2 for k in a[i] if k != "case_id"} for i in sorted(a)])

    reports["paired_C8"] = dict(
        terms=paired(left["per_request"]["C8"], right["per_request"]["C8"]),
        horizon_contrasts={
            m: paired(left["request_contrasts"][str(m)], right["request_contrasts"][str(m)]) for m in HORIZONS
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common(p, MODELS[:2], ("complete_c8", "qwen_l5_probe", "dense_24", "analyze"), DEFAULT)
    p.add_argument("--dev-scan", type=Path, help="verified P5-2 adjusted development cells (single model)")
    args = p.parse_args()
    results = {}
    for tag in selected(args, MODELS[:2]):
        with lock(args.output_dir / tag / ".run.lock"):
            results[tag] = run_stages(Adjusted(args, tag))
    if args.stage in ("all", "analyze"):
        publish_models(args.output_dir, results, args, combine_correspondence)


if __name__ == "__main__":
    main()
