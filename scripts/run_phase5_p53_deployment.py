"""Compare source-only transfer, frozen defaults and five-example deployment."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np

from run_phase5_p54_decomposition import (
    Adjusted,
    DEPTH,
    H,
    METRICS,
    MODELS,
    checked_history,
    common,
    estimate,
    fingerprint,
    model_id,
    file_sha,
    indexed,
    load_runner,
    lock,
    logbook,
    read,
    readlines,
    selected,
    publish_models,
)
from run_phase4_e4_factual_independent import relation_inference
from locweak.locators import SmoothFPERLocator, WitnessedSmoothFPERLocator
from locweak.locators.fper_loc import coarse_grid, target_loss
from locweak.model_utils import measure_cost
from locweak.phase1 import _seeded
from locweak.phase2_r4 import SMOOTH, WITNESSED
from locweak.phase5_assets import fewshot
from locweak.phase4_utils import freeze, norm_text
from locweak.types import EditRequest, LocalizationResult

DEFAULT = Path("results/phase5/p53_deployment")
G = "Smooth-G-only"
ONLINE = "Online Smooth F-PER"
GRAD = "MLP old/new gradient-dot baseline"
NS = (1, 5, 30, 100)


def calibration(root, tag):
    manifest = checked_history(root, "results/phase3_blind/factual_paired_40.json")
    folder = root / f"results/phase4/e2_editor_dependence/rome/{tag}/adjusted"
    settings = read(folder / "locations_settings.json")
    cfg = settings[2]["config"]
    if (
        settings[0] != model_id(tag)
        or settings[1] != manifest
        or not cfg["mom2_adjustment"]
        or cfg["factor_metadata"] != file_sha(root / f"results/phase4/mom2_cache/{tag}/metadata.json")
    ):
        raise ValueError("Unverified historical adjusted calibration picks")
    ids, subjects = [], set()
    for r in manifest["cases"]:
        s = norm_text(r["subject"])
        if s not in subjects:
            ids.append(r["case_id"])
            subjects.add(s)
        if len(ids) == 5:
            break
    rows = indexed(
        [r for r in readlines(folder / "locations.jsonl") if r["method"] == SMOOTH and r["case_id"] in ids],
        "case_id",
    )
    picks = [next(iter(rows[i,]["selected_layers"]), None) for i in ids]
    return dict(
        ids=ids,
        subjects=sorted(subjects),
        picks=picks,
        layer=fewshot(picks, DEPTH[tag]),
        probe_s=sum(rows[i,]["loc_time_s"] for i in ids),
    )


def policies(tag, frozen, adjusted):
    depth = DEPTH[tag]
    source_l, source_depth = (5, 36) if depth == 32 else (24, 32)
    return {
        "Relative-depth transfer": source_l * depth // source_depth,
        "Literal transfer": source_l,
        "Universal L5": 5,
        "Universal 3L/4": 3 * depth // 4,
        "FewShot-k5": frozen["layer"],
        **{name: adjusted[name]["layer"] for name in ("Adapted ROME-CT", SMOOTH, WITNESSED, "Strong-Fixed")},
    }


def factual(ctx, args, cal):
    tag = ctx.tag
    if set(cal["ids"]) & set(ctx.ids) or set(cal["subjects"]) & {
        norm_text(r.subject) for r in ctx.requests.values()
    }:
        raise ValueError("Calibration/test subjects overlap")
    cases = indexed(read(ctx.e4 / "paired_summary.json"), "case_id")
    out = args.output_dir / tag
    scope = [ctx.identity, cal]
    cells = logbook(out, "deployment_endpoints", scope, "case_id", "layer")
    timing = logbook(out, "factual_hot", [scope, "historical_warmup"], "case_id", "method")
    setup = logbook(out, "bank_setup", scope, "model")
    ids = ctx.ids[: args.pilot]
    if args.stage in ("time", "all"):
        if (tag,) not in setup.rows:
            with measure_cost(ctx.runner.model) as cost:
                _ = ctx.bank
            setup.put(dict(model=tag, seconds=cost.time_s))
        warmed = set()
        for i in ids:
            for method, cls in ((SMOOTH, SmoothFPERLocator), (WITNESSED, WitnessedSmoothFPERLocator)):
                if (i, method) in timing.rows:
                    continue
                runner = ctx.runner
                loc = cls(runner.editor, ctx.bank, kl_chunk_size=12)
                if method not in warmed:
                    history = checked_history(
                        args.archive_root, f"results/phase3_blind/factual_{tag}/baseline.json"
                    )
                    req = EditRequest(**history["requests"][cal["ids"][0]])
                    with _seeded(runner.model, 42):
                        loc.locate(runner.model, runner.tokenizer, req)
                    warmed.add(method)
                with _seeded(runner.model, 42), measure_cost(runner.model) as cost:
                    result = loc.locate(runner.model, runner.tokenizer, ctx.requests[i])
                if next(iter(result.selected_layers), None) != cases[i,]["adjusted"][method]["layer"]:
                    raise ValueError(f"Timed selector disagrees with E4 at {i}/{method}")
                timing.put(dict(case_id=i, method=method, seconds=cost.time_s))
    cts = indexed(readlines(ctx.e4 / "adjusted/locations.jsonl"), "case_id", "method")
    methods = defaultdict(list)
    rows = []
    for i in ids:
        case = cases[i,]
        choices = policies(tag, cal, case["adjusted"])
        record = {}
        for m, l in choices.items():
            if args.stage in ("fill", "all") and (i, l) not in cells.rows:
                ep = ctx.full(i, l)
                cells.put(dict(case_id=i, layer=l, metrics=ep["metrics"], edit_s=ep["edit_s"]))
            if args.stage not in ("all", "analyze"):
                continue
            ep = cells.rows[i, l]
            if m == "Adapted ROME-CT":
                ct = next(v for (j, _), v in cts.items() if j == i and v["method"] in (m, "ROME-CT"))
                hot = ct["loc_time_s"]
            else:
                hot = timing.rows[i, m]["seconds"] if m in (SMOOTH, WITNESSED) else 0.0
            entry = dict(**ep["metrics"], hot_s=hot, edit_s=ep["edit_s"], layer=l)
            methods[m].append(entry)
            record[m] = entry
        rows.append(dict(case_id=i, relation=case["relation"], methods=record))
    if args.stage not in ("analyze", "all"):
        return None, []
    arms = {}
    for m, entries in methods.items():
        cold = setup.rows[tag,]["seconds"] if m in (SMOOTH, WITNESSED, "FewShot-k5") else 0.0
        if m == "FewShot-k5":
            cold += cal["probe_s"]
        arms[m] = frontier(entries, cold)
        arms[m]["budget"] = (
            "five historical target examples"
            if m == "FewShot-k5"
            else "historically swept reference"
            if m == "Strong-Fixed"
            else "zero target examples"
        )
    arms["Strong-Fixed"]["setup_accounting"] = "Historical sweep cost excluded from reference replay"
    return dict(
        calibration=cal,
        arms=arms,
        strong_fixed_coincides_with="Universal 3L/4" if tag == MODELS[0] else "Universal L5",
        contrasts=factual_contrasts([rows]),
    ), rows


def frontier(entries, setup):
    hot = [e["hot_s"] for e in entries]
    edit = [e["edit_s"] for e in entries]
    return dict(
        n=len(entries),
        metrics={k: estimate(e[k] for e in entries) for k in METRICS},
        disasters=sum(e["Gen-Reg-C"] >= 0.5 for e in entries),
        setup_s=setup,
        hot_s=mean(hot),
        edit_s=mean(edit),
        hot_p50_p95=np.percentile(hot, [50, 95]).tolist(),
        edit_p50_p95=np.percentile(edit, [50, 95]).tolist(),
        amortized_s={n: setup / n + mean(hot) + mean(edit) for n in NS},
    )


def factual_contrasts(by_model):
    models = [indexed(rows, "case_id") for rows in by_model]
    arms = by_model[0][0]["methods"]
    relations = {r["case_id"]: r["relation"] for r in by_model[0]}
    result = {}
    for arm in arms:
        for ref in ("Strong-Fixed", SMOOTH):
            if arm == ref:
                continue
            blocks = {
                i: {
                    k: mean(model[i,]["methods"][arm][k] - model[i,]["methods"][ref][k] for model in models)
                    for k in (H, "Loc-Reg")
                }
                for i in relations
            }
            result[f"{arm} minus {ref}"] = {
                k: dict(
                    subject=estimate(v[k] for v in blocks.values()),
                    equal_relation=relation_inference(blocks, relations, k),
                    LORO={
                        rel: estimate(v[k] for i, v in blocks.items() if relations[i] != rel)
                        for rel in sorted(set(relations.values()))
                    },
                )
                for k in (H, "Loc-Reg")
            }
    return result


def standalone_gain(runner, req):
    loc = SmoothFPERLocator(runner.editor, None)
    short = loc._short_editor()
    net, tok = runner.model, runner.tokenizer
    inputs = loc.target_inputs(net, tok, req)
    base = target_loss(net, inputs)
    req = replace(req, metadata=dict(req.metadata, _w0_dinm_locality_cache=short.w0_cache(net, tok, req)))
    gains = {}
    for l in coarse_grid(runner.depth):
        with short.edit(net, tok, req, LocalizationResult(G, (l,)), allow_zero=True, device_snapshot=True):
            gains[l] = base - target_loss(net, inputs)
    l = min(gains, key=lambda l: (-gains[l], l))
    return l if gains[l] > 1e-6 else None


def crossover(online, grad):
    marginal = (online["hot_s"] + online["edit_s"]) - (grad["hot_s"] + grad["edit_s"])
    diff = grad["setup_s"] - online["setup_s"]
    n = diff / marginal if marginal else None
    return dict(
        N_star=n if n is not None and n > 0 else None,
        setup_difference_s=diff,
        marginal_difference_s=marginal,
        identical=(not diff and not marginal),
    )


def safety(args, tag):
    root = args.archive_root
    if tag == MODELS[2]:
        if args.stage not in ("analyze", "all"):
            return
        archive = read(root / "results/phase4/e3_qwen14b/run/paired_summary.json")
        manifest = read(root / "data/phase4/e3_qwen14b_manifest.json")
        if (
            archive["calibration"]["ids"] != manifest["cal"]
            or len(manifest["cal"]) != 5
            or [r["case_id"] for r in archive["rows"]] != manifest["test"]
            or len(set(manifest["test"])) != 30
        ):
            raise ValueError("E3 split mismatch")
        cases = archive["rows"][: args.pilot]
        arms = {
            m: frontier([r["methods"][m] for r in cases], archive["arms"][m]["setup_s"])
            for m in ("Static-L30", "FewShot-Reuse-k5", GRAD, ONLINE, "Native (DINM-Loc)", G)
        }
        pairs = [(r["canonical"], r["methods"][ONLINE], r["methods"][G]) for r in cases]
        result = dict(
            arms=arms,
            crossover=crossover(arms[ONLINE], arms[GRAD]),
            calibration=archive["calibration"],
            online_contrasts={
                m: {
                    k: estimate(r["methods"][ONLINE][k] - r["methods"][m][k] for r in cases)
                    for k in (H, "Loc-Reg", "Gen-Reg-C")
                }
                for m in arms
                if m != ONLINE
            },
        )
    else:
        folder = Path(f"results/phase3_blind/safety_{tag}")
        archive = checked_history(root, folder / "blind_result.json")
        cases = archive["rows"][: args.pilot]
        timing = logbook(
            args.output_dir / tag, "g_only_hot", [tag, fingerprint(archive), "dev_warmup"], "case_id"
        )
        if args.stage in ("time", "all"):
            runner = None
            for r in cases:
                i = r["case_id"]
                if (i,) in timing.rows:
                    continue
                if runner is None:
                    runner = load_runner(args, tag, checked_history(root, folder / "baseline.json"))
                    dev = checked_history(root, f"results/phase1/controlled/safety_{tag}/baseline.json")
                    with _seeded(runner.model, 42):
                        standalone_gain(runner, EditRequest(**dev["requests"][dev["case_ids"][0]]))
                with _seeded(runner.model, 42), measure_cost(runner.model) as cost:
                    layer = standalone_gain(runner, runner.requests[i])
                if layer != r["methods"][G]:
                    raise ValueError(f"Standalone G-only disagrees at {i}")
                timing.put(dict(case_id=i, layer=layer, seconds=cost.time_s))
        if args.stage not in ("all", "analyze"):
            return
        pairs = [(r["block"], r["metrics"][SMOOTH], r["metrics"][G]) for r in cases]
        bank_s = read(root / folder / "estimation_r2.json")["build_time_s"]
        arms = {}
        for m in (SMOOTH, G, "Native", "Strong-Fixed"):
            entries = [
                dict(
                    **r["metrics"][m],
                    hot_s=timing.rows[r["case_id"],]["seconds"] if m == G else r["hot_s"][m],
                    edit_s=r["edit_time_s"][m],
                )
                for r in cases
            ]
            arms[m] = frontier(entries, bank_s if m == SMOOTH else 0.0)
        result = dict(arms=arms)
    if len({q for q, _, _ in pairs}) != len(pairs):
        raise ValueError("Repeated canonical question")
    result["online_minus_gain"] = {k: estimate(a[k] - b[k] for _, a, b in pairs) for k in (H, "Gen-Reg-C")}
    result["disaster_discordance"] = dict(
        online_only=sum(a["Gen-Reg-C"] >= 0.5 > b["Gen-Reg-C"] for _, a, b in pairs),
        gain_only=sum(b["Gen-Reg-C"] >= 0.5 > a["Gen-Reg-C"] for _, a, b in pairs),
        risk_difference=estimate(
            int(a["Gen-Reg-C"] >= 0.5) - int(b["Gen-Reg-C"] >= 0.5) for _, a, b in pairs
        ),
    )
    return result


def frontier_tables(reports):
    lines = []
    for tag in MODELS:
        for domain, data in reports.get(tag, {}).items():
            if domain not in ("safety", "factual") or not data:
                continue
            lines.extend(
                [
                    "",
                    f"## {tag} {domain}",
                    "",
                    "| Policy | H | Loc-Reg | Gen-Reg-C | Disasters | Setup s | Hot s | Edit s | N=1 s | N=5 s | N=30 s | N=100 s |",
                    "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for name, a in data["arms"].items():
                values = [a["metrics"][k]["mean"] for k in (H, "Loc-Reg", "Gen-Reg-C")]
                values += [a["disasters"], a["setup_s"], a["hot_s"], a["edit_s"]]
                values += [a["amortized_s"].get(str(n), a["amortized_s"].get(n)) for n in NS]
                lines.append(
                    "| "
                    + name
                    + " | "
                    + " | ".join(f"{v:.4g}" if v is not None else "—" for v in values)
                    + " |"
                )
    return lines


def mark_frontier(arms):
    for m, row in arms.items():
        row["dominated_by"] = {}
        for n in NS:
            row["dominated_by"][n] = [
                name
                for name, b in arms.items()
                if name != m
                and b.get("budget") == row.get("budget")
                and b["amortized_s"][n] <= row["amortized_s"][n]
                and b["metrics"][H]["mean"] >= row["metrics"][H]["mean"]
                and (
                    b["amortized_s"][n] < row["amortized_s"][n]
                    or b["metrics"][H]["mean"] > row["metrics"][H]["mean"]
                )
            ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    common(p, MODELS, ("fill", "time", "analyze"), DEFAULT)
    args = p.parse_args()
    result = {}
    for tag in selected(args, MODELS):
        with lock(args.output_dir / tag / ".run.lock"):
            row = {}
            if tag in MODELS[:2]:
                cal = calibration(args.archive_root, tag)
                freeze(args.output_dir / tag / "five_example_policy.json", cal)
                row["factual"], cases = factual(Adjusted(args, tag), args, cal)
                row["factual_cases"] = cases
            row["safety"] = safety(args, tag)
            for domain in ("factual", "safety"):
                if row.get(domain):
                    mark_frontier(row[domain]["arms"])
            result[tag] = row
    if args.stage in ("all", "analyze"):

        def combine(reports):
            if all(t in reports for t in MODELS[:2]):
                reports["paired_factual"] = factual_contrasts(
                    [reports[t]["factual_cases"] for t in MODELS[:2]]
                )

        publish_models(args.output_dir, result, args, combine, frontier_tables)


if __name__ == "__main__":
    main()
