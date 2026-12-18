"""CPU-only paired report for the complete frozen Step 6 panel."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from ..assets import read_json
from ..empirical.config import PHASE7_MODELS
from ..empirical.journal import merged
from ..empirical.metrics_v7 import compute_empirical_h
from ..phase4_utils import atomic_write, save
from .r8_editors import EDITORS
from .r8_step6_runner import ARMS, OUT, STEP6_IDS

METRICS = ("eff", "gen", "loc", "kr", "h_score")


def outcome(row, arm):
    return row["outcomes"][str(row["picks"][arm])]


def read_cell(root, tag, editor, ids):
    directory = root / tag
    meta = read_json(directory / f"{editor}.identity.json")
    points = merged(directory, editor, ("case_id",))
    if (meta["tag"] != tag or meta["editor"] != editor or meta["ids"] != list(ids)
            or set(points) != {(i,) for i in ids}):
        raise ValueError(f"Incomplete or mismatched panel {tag}/{editor}")
    width = meta["configs"][editor]["width"] if editor == "MEMIT" else 1
    for (i,), row in points.items():
        if (row["case_id"], row["model"], row["editor"]) != (i, tag, editor):
            raise ValueError("Cell mismatch")
        if set(row["outcomes"]) != {str(row["picks"][a]) for a in ARMS}:
            raise ValueError("Incorrect deduplication")
        for anchor, point in row["outcomes"].items():
            p = int(anchor)
            if (point["case_id"] != i or point["editor"] != editor or point["anchor"] != p
                    or point["weight_restored"] is not True or not 0 <= p <= meta["depth"]-width
                    or point["layers"] != list(range(p, p+width))
                    or any(not 0 <= point[k] <= 1 for k in METRICS)
                    or point["h_score"] != compute_empirical_h(*(point[k] for k in METRICS[:-1]))
                    or point["n_mmlu_base_correct"] != len(meta["panel"])
                    or point["kr"] != point["n_mmlu_retained"]/point["n_mmlu_base_correct"]
                    or point["loc"] != point["n_loc_retained"]/point["n_loc_base_correct"]):
                raise ValueError(f"Invalid endpoint {tag}/{editor}/{i}/{anchor}")
    return list(points.values())


def placement(point):
    layers = point["layers"]
    return str(layers[0]) if len(layers) == 1 else f"{layers[0]}-{layers[-1]}"


def summarize(rows):
    result = {}
    for arm in ARMS:
        points = [outcome(r, arm) for r in rows]
        delta = [outcome(r, "DSV")["h_score"]-outcome(r, arm)["h_score"] for r in rows]
        result[arm] = dict(n=len(rows), **{k: mean(p[k] for p in points) for k in METRICS},
                           delta_h=mean(delta), wins=sum(d > 0 for d in delta),
                           ties=delta.count(0), losses=sum(d < 0 for d in delta),
                           placements=dict(Counter(placement(p) for p in points)),
                           localization_s=mean(r["localization_s"][arm] for r in rows),
                           edit_s=mean(p["edit_time_s"] for p in points))
    return result


def markdown(report):
    lines = ["# Step 6 · Fresh development subjects", "",
             "Each comparison pairs DSV with the row’s arm on the same model, editor and subject. "
             "ΔH and W/T/L use DSV minus that arm. H is the mean of request-level harmonic means. "
             "All cells have equal size. Macro rows give each cell equal weight.", "",
             "Placement counts use zero-based layers or inclusive windows. "
             "Localization seconds cover one shared call per request for all editors, excluding model setup. "
             "Edit seconds include the snapshot and measurement. Identical picks share one endpoint.", "",
             f"Verified unique edits across the panel — {report['unique_edits']}.", ""]
    for cell, arms in report["tables"].items():
        lines.extend([f"## {cell}", "",
                      "|Arm|n|Eff|Gen|Loc|KR|H_emp|ΔH|W/T/L|Loc s/req|Edit s|Placement counts|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|"])
        for arm, s in arms.items():
            values = "|".join(f"{s[k]:.5f}" for k in METRICS)
            freq = ", ".join(f"{p} × {n}" for p, n in s["placements"].items())
            lines.append(f"|{arm}|{s['n']}|{values}|{s['delta_h']:+.5f}|"
                         f"{s['wins']}/{s['ties']}/{s['losses']}|{s['localization_s']:.6f}|"
                         f"{s['edit_s']:.4f}|{freq}|")
        lines.append("")
    return "\n".join(lines)


def evaluate(root=OUT, tags=tuple(PHASE7_MODELS), ids=STEP6_IDS):
    cells = {(e, tag): read_cell(root, tag, e, ids) for e in EDITORS for tag in tags}
    tables = {}
    for editor in (*EDITORS, "Macro"):
        for model in (*tags, "Macro"):
            rows = [r for (e, t), cell in cells.items() if editor in (e, "Macro") and model in (t, "Macro")
                    for r in cell]
            tables[f"{editor} / {model}"] = summarize(rows)
    report = dict(ids=list(ids), models=list(tags), comparison="DSV minus row arm",
                  unique_edits=sum(len(r["outcomes"]) for cell in cells.values() for r in cell),
                  tables=tables)
    save(root / "report_step6.json", report)
    atomic_write(root / "report_step6.md", lambda stream: stream.write(markdown(report).encode()))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    report = evaluate(args.out)
    print(args.out / "report_step6.md", report["unique_edits"], "verified edits")


if __name__ == "__main__":
    main()
