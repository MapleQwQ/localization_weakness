"""Shared, read-only cohort reconstruction and Phase 6 reporting."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.stats import binomtest

from run_phase5_p54_decomposition import Adjusted, MODELS, estimate, indexed, read, readlines
from locweak.assets import ROOT
from locweak.phase1 import METRICS
from locweak.phase4_utils import atomic_write, save
from locweak.phase5_assets import pick_layers
from locweak.phase6_utils import holm_adjust, paired_sign_randomization_p, select_witnessed_no_kl

R4 = ROOT / "results/phase4"
R5 = ROOT / "results/phase5"
R6 = ROOT / "results/phase6"
PAIR = MODELS[:2]
CODE = ("deepseekcoder", "qwencoder")
GAIN, SMOOTH, NO_KL, WIT = ("Smooth-G-only", "Smooth F-PER", "Witnessed without KL", "Witnessed Smooth F-PER")
ARMS = (GAIN, SMOOTH, NO_KL, WIT)
FIDAL = "FiDAL (60, 1e-4, down@1)"
H = "H-Score"
FIELDS = (H, "Loc-Reg", "Gen-Reg-C")
NAMES = {"Smooth-F-PER": SMOOTH, "Witnessed-Smooth-F-PER": WIT}


def options(name, stages=("analyze",), models=(), tasks=()):
    p = argparse.ArgumentParser(description=name)
    p.add_argument(
        "--stage",
        choices=stages,
        help="Cross-task FiDAL runs the selected task/model by default" if tasks else "Defaults to analyze",
    )
    p.add_argument("--output-dir", type=Path, default=R6 / name)
    p.add_argument("--device", default="cuda:0", help="Logical CUDA device inside CUDA_VISIBLE_DEVICES")
    if models:
        p.add_argument("--model", choices=models)
    if tasks:
        p.add_argument("--task", choices=tasks)
    args = p.parse_args()
    if args.stage is None:
        args.stage = "run" if tasks and (args.model or args.task) else "analyze"
    if args.stage != "analyze" and (not args.model or tasks and not args.task):
        p.error("GPU stages require --model and, for cross-task FiDAL, --task")
    args.archive_root = ROOT
    args.cache_dir = R5 / "shared_endpoints"
    return args


def publish(out, title, report, tables):
    save(out / "summary.json", report)
    content = "# " + title + "\n\n" + "\n\n".join(tables) + "\n"
    atomic_write(out / "summary.md", lambda f: f.write(content.encode()))


def table(title, rows):
    if not rows:
        return "## " + title + "\n\nNo completed rows."
    cols = list(rows[0])

    def fmt(x):
        if isinstance(x, float):
            return f"{x:.8g}"
        if isinstance(x, (list, tuple)):
            return "[" + ", ".join(map(fmt, x)) + "]"
        return "—" if x is None else str(x)

    lines = ["## " + title, "", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(row.get(k)) for k in cols) + " |" for row in rows]
    return "\n".join(lines)


def factual(tag):
    ctx = Adjusted(SimpleNamespace(archive_root=ROOT, cache_dir=R5 / "shared_endpoints"), tag)
    folder = R5 / "p54_decomposition" / tag
    if read(folder / "endpoints_c8_settings.json") != ctx.identity:
        raise ValueError("C8 journal scope mismatch")
    cells = indexed(readlines(folder / "endpoints_c8.jsonl"), "case_id", "layer")
    if set(cells) != {(i, l) for i in ctx.ids for l in ctx.grid} or len(cells) != 392:
        raise ValueError("Incomplete adjusted C8 census")
    if len(read(ctx.data / "e4_factual_manifest.json")["selected_relation_counts"]) != 16:
        raise ValueError("Factual relation census mismatch")
    for key, cell in cells.items():
        ep = ctx.known[key]
        if (
            ep.get("weight_restored") is not True
            or ep["metrics"] != cell["metrics"]
            or not np.isfinite([ep["full_gain"], *[ep["metrics"][k] for k in METRICS]]).all()
        ):
            raise ValueError(f"Unverified full-key endpoint {tag}/{key}")
    probes = indexed(readlines(ctx.e4 / "adjusted/semantic_probes.jsonl"), "case_id")
    archive = indexed(read(ctx.e4 / "paired_summary.json"), "case_id")
    if set(probes) != set(ctx.semantic) or set(probes) != {(i,) for i in ctx.ids}:
        raise ValueError("Witness cohort mismatch")
    ctx.probes, ctx.picks, ctx.cases_by_id = {}, {}, archive
    for i in ctx.ids:
        r = probes[i,]
        m = r["smooth_profile"]
        if tuple(m["evaluated_layers"]) != tuple(ctx.grid):
            raise ValueError("Probe grid mismatch")
        valid = sum(s["valid"] for s in ctx.semantic[i,]["specs"])
        profile = {
            l: dict(G=m["per_layer_G"][str(l)], K=m["per_layer_K"][str(l)], flips=r["flips"][str(l)])
            for l in ctx.grid
        }
        if any(
            not 0 <= p["flips"] <= valid or not np.isfinite([p["G"], p["K"]]).all() for p in profile.values()
        ):
            raise ValueError("Invalid probe")
        picks = pick_layers(profile)
        a = archive[i,]["adjusted"]
        if (
            picks["smooth"] != r["smooth"]
            or picks["witnessed"] != r["selected"]
            or a["Smooth-F-PER"]["layer"] != r["smooth"]
            or a["Witnessed-Smooth-F-PER"]["layer"] != r["selected"]
        ):
            raise ValueError(f"Archived pick mismatch at {tag}/{i}")
        ctx.probes[i] = dict(r, valid_witness_count=valid)
        ctx.picks[i] = dict(
            zip(
                ARMS,
                (picks["gain"], picks["smooth"], select_witnessed_no_kl(ctx.probes[i]), picks["witnessed"]),
            )
        )
    return ctx


def factual_arm_rows(ctx):
    return {
        i: {m: dict(layer=l, **ctx.known[i, l]["metrics"]) for m, l in ctx.picks[i].items()} for i in ctx.ids
    }


def aggregate(cells):
    cells = list(cells)
    valid = [c["Gen-Reg-C"] for c in cells if c["Gen-Reg-C"] is not None]
    returned = sum(c["layer"] is not None for c in cells)
    ans = {}
    for k in METRICS:
        x = [c[k] for c in cells if c[k] is not None]
        if not np.isfinite(x).all():
            raise ValueError("Nonfinite endpoint metric")
        ans["H" if k == H else k] = float(np.mean(x)) if x else None
    return dict(
        **ans,
        disasters=sum(v >= 0.5 for v in valid),
        valid_n=len(valid),
        returned_n=returned,
        attempted_n=len(cells),
        abstention_rate=1 - returned / len(cells),
    )


def inference(values):
    values = list(values)
    stats = estimate(values)
    clean = [v for v in values if v is not None]
    return dict(**stats, p=paired_sign_randomization_p(clean) if clean else None)


def adjust(records, key="p"):
    rows = [r for r in records if r[key] is not None]
    for r, p in zip(rows, holm_adjust([r[key] for r in rows])):
        r["p_holm"] = p


def comparisons(rows, definitions, fields=FIELDS):
    """Apply paired contrasts after aligning each subject. Holm family spans contrasts and fields."""
    result = {}
    for label, terms in definitions.items():
        metrics = {}
        for k in fields:
            values = []
            for case in rows.values():
                values.append(
                    sum(w * case[m][k] for m, w in terms)
                    if all(case[m][k] is not None for m, w in terms)
                    else None
                )
            metrics[k] = inference(values)
        if len(terms) == 2:
            a, b = [m for m, _ in terms]
            pairs = [(c[a]["Gen-Reg-C"], c[b]["Gen-Reg-C"]) for c in rows.values()]
            pairs = [(x >= 0.5, y >= 0.5) for x, y in pairs if None not in (x, y)]
            plus, minus = sum(x and not y for x, y in pairs), sum(y and not x for x, y in pairs)
            metrics["disasters"] = dict(
                first_only=plus,
                second_only=minus,
                n=len(pairs),
                p_exact=binomtest(plus, plus + minus).pvalue if plus + minus else 1.0,
            )
        result[label] = metrics
    adjust(r[k] for r in result.values() for k in fields)
    return result


def paired_report(rows, reference, *, pending=()):
    methods = list(next(iter(rows.values())))
    if any(set(c) != set(methods) for c in rows.values()):
        raise ValueError("Unbalanced policy cohort")
    contrasts = {reference + " minus " + m: [(reference, 1), (m, -1)] for m in methods if m != reference}
    arms = {m: aggregate(c[m] for c in rows.values()) for m in methods}
    for m in pending:
        arms[m] = dict.fromkeys(next(iter(arms.values())))
        arms[m]["status"] = "pending_gpu"
    intervals = {m: {k: estimate(c[m][k] for c in rows.values()) for k in METRICS} for m in methods}
    if reference != "Native" and {"Native", "Strong-Fixed"} <= set(methods):
        contrasts["Native minus Strong-Fixed"] = [("Native", 1), ("Strong-Fixed", -1)]
    return dict(
        arms=arms, arm_intervals=intervals, contrasts=comparisons(rows, contrasts), paired_ids=list(rows)
    )
