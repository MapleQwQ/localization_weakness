"""CPU-only, paired Step 6 Part 2 reports from complete fingerprinted journals."""
import argparse
from collections import Counter
from statistics import mean

import numpy as np

from ..assets import read_json
from ..empirical.config import PHASE7_MODELS
from ..empirical.journal import merged
from ..empirical.metrics_v7 import compute_empirical_h
from ..phase4_utils import atomic_write, save
from . import r8_dsv_universal as ds
from . import r8_part2_editors as ed
from .r8_part2_runner import ARMS, OUT, STEP6_IDS, arms
from .r8_step6_evaluate import METRICS, outcome


def read_cell(root, tag, editor, ids):
    directory = root / tag
    meta = read_json(directory / f"{editor}.identity.json")
    points = merged(directory, editor, ("case_id",))
    if (meta["tag"] != tag or meta["editor"] != editor or meta["ids"] != list(ids)
            or set(points) != {(i,) for i in ids}
            or meta != dict(read_json(directory / "placements.identity.json"), editor=editor)):
        raise ValueError(f"Incomplete or mismatched panel {tag}/{editor}")
    hp = ed.Config(**meta["configs"][editor])
    depth = meta["depth"]
    for (i,), row in points.items():
        if (row["case_id"], row["model"], row["editor"]) != (i, tag, editor):
            raise ValueError("Cell mismatch")
        picks = row["picks"]
        if set(picks) != set(arms(editor)) or set(row["outcomes"]) != {str(p) for p in picks.values()}:
            raise ValueError("Incorrect arms or deduplication")
        d = row["dsv"]
        scores = ds.score_dsv(d["A"], d["phi_pos"], d["sigma_ctx"], d["G_stop"])
        expected = [float(s) if np.isfinite(s) else None for s in scores]
        if (len(scores) != depth-hp.width+1 or d["scores"] != expected
                or picks["DSV"] != ds.winner(scores) or picks["DSV"] != d["anchor"]
                or len(row["fisher"]) != len(scores) or not np.isfinite(row["fisher"]).all()
                or picks["FiDAL"] != int(np.argmax(row["fisher"]))):
            raise ValueError("Invalid localization")
        if editor == "KN":
            if (picks["Native-Global"] != ed.GLOBAL or picks["Native-Top1Layer"] !=
                    int(np.argmax(row["plan"]["maxima"])) or ed.GLOBAL in [picks[a] for a in ARMS[1:]]):
                raise ValueError("Invalid KN placement")
        elif picks["Native-Default"] != hp.start:
            raise ValueError("Invalid native placement")
        for anchor, point in row["outcomes"].items():
            p = point["anchor"]
            layers = ed.edit_layers(hp, p, depth, row.get("plan"))
            if (point["case_id"] != i or point["editor"] != editor or str(p) != anchor
                    or point["weight_restored"] is not True or point["layers"] != list(layers)
                    or any(not 0 <= point[k] <= 1 for k in METRICS)
                    or point["h_score"] != compute_empirical_h(*(point[k] for k in METRICS[:-1]))
                    or point["n_mmlu_base_correct"] != len(meta["panel"])
                    or point["kr"] != point["n_mmlu_retained"]/point["n_mmlu_base_correct"]
                    or point["loc"] != point["n_loc_retained"]/point["n_loc_base_correct"]):
                raise ValueError(f"Invalid endpoint {tag}/{editor}/{i}/{anchor}")
    return list(points.values())


def placement(point):
    layers = point["layers"]
    if point["anchor"] == ed.GLOBAL:
        return "{" + ",".join(map(str, layers)) + "}"
    return str(layers[0]) if len(layers) == 1 else f"{layers[0]}-{layers[-1]}"


def summarize(rows, editor):
    result = {}
    for arm in arms(editor):
        pairs = [(r, "Native-Top1Layer" if arm == "Native-Default" and r["editor"] == "KN" else arm)
                 for r in rows]
        points = [outcome(r, a) for r, a in pairs]
        delta = [outcome(r, "DSV")["h_score"]-outcome(r, a)["h_score"] for r, a in pairs]
        result[arm] = dict(n=len(rows), **{k: mean(p[k] for p in points) for k in METRICS},
                           delta_h=mean(delta), wins=sum(d > 0 for d in delta),
                           ties=delta.count(0), losses=sum(d < 0 for d in delta),
                           placements=dict(Counter(placement(p) for p in points)),
                           localization_s=mean(r["localization_s"][a] for r, a in pairs),
                           edit_s=mean(p["edit_time_s"] for p in points))
    return result


def markdown(report):
    lines = ["# Step 6 Part 2", "",
             "ΔH and wins/ties/losses pair DSV minus each arm on the same editor, model and request. "
             "Macro averages give each cell equal weight and use KN Native-Top1Layer as its default. "
             "Native-Global is a separate KN comparison. Braces show its exact layer set.", "",
             "Shared selector costs repeat across editors. Every KN arm includes the same IG cost. "
             "Edit times include snapshot and measurement. Equal anchor choices share an endpoint.", "",
             f"Verified unique endpoints across the panel — {report['unique_edits']}.", "",
             "## Native window check", "",
             "Self-response averages q/(15000+q) at W₀ over native layers and requests. "
             "Eff is measured after the actual edits.", "",
             "|Editor / model|Mean self-response|Native Eff|", "|---|---:|---:|"]
    for cell, stats in report["native_check"].items():
        lines.append(f"|{cell}|{stats['self_response']:.6f}|{stats['eff']:.4f}|")
    for cell, entries in report["tables"].items():
        lines.extend(["", f"## {cell}", "",
                      "|Arm|n|Eff|Gen|Loc|KR|H_emp|ΔH|W/T/L|Loc s/req|Edit s|Placement counts|",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|"])
        for arm, s in entries.items():
            values = "|".join(f"{s[k]:.5f}" for k in METRICS)
            freq = ", ".join(f"{p} × {n}" for p, n in s["placements"].items())
            lines.append(f"|{arm}|{s['n']}|{values}|{s['delta_h']:+.5f}|"
                         f"{s['wins']}/{s['ties']}/{s['losses']}|{s['localization_s']:.6f}|"
                         f"{s['edit_s']:.4f}|{freq}|")
    return "\n".join(lines) + "\n"


def evaluate(root=OUT, tags=tuple(PHASE7_MODELS), ids=STEP6_IDS):
    cells = {(e, tag): read_cell(root, tag, e, ids) for e in ed.EDITORS for tag in tags}
    tables, check = {}, {}
    for editor in (*ed.EDITORS, "Macro"):
        for model in (*tags, "Macro"):
            rows = [r for (e, t), cell in cells.items() if editor in (e, "Macro") and model in (t, "Macro")
                    for r in cell]
            cell = f"{editor} / {model}"
            tables[cell] = summarize(rows, editor)
            if editor in ("PMET", "NSE") and model != "Macro":
                vals = [r["dsv"]["self_response"][i] for r in rows for i in outcome(r, "Native-Default")["layers"]]
                check[cell] = dict(self_response=mean(vals), eff=tables[cell]["Native-Default"]["eff"])
    report = dict(ids=list(ids), models=list(tags), comparison="DSV minus row arm", native_check=check,
                  unique_edits=sum(len(r["outcomes"]) for cell in cells.values() for r in cell),
                  tables=tables)
    save(root / "report_step6_part2.json", report)
    atomic_write(root / "report_step6_part2.md", lambda stream: stream.write(markdown(report).encode()))
    return report


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    report = evaluate()
    print(OUT / "report_step6_part2.md", report["unique_edits"], "verified edits")


if __name__ == "__main__":
    main()
