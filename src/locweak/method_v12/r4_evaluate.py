"""Offline RET evaluation. Freeze the complete panel before opening real-edit scans."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np

from ..method_v9 import data
from ..method_v11.panels import DEV_80_IDS, FACTS, REP_38_NON_DONOR_IDS
from . import r3_bank, r3_drol, r4_ret, r4_runner as runner
from .evaluate import BASELINES, DRAWS, METRICS, SF, baselines, swap
from .r3_evaluate import contrast, outcomes

PANELS = {**runner.PANELS, "dev80": DEV_80_IDS, "rep38": REP_38_NON_DONOR_IDS}
LA = ("llama3.1", "alphaedit")
JR = ("gpt-j-6b", "rome")
QR = ("qwen3-8B", "rome")
QA = ("qwen3-8B", "alphaedit")
BG8 = "DROL-Bg8"
PRIMARY = ("RET", "RET-Cal0", "RET-Cal2")


def source_panel(panel, i):
    if panel in ("dev80", "rep38"):
        return "fresh20" if i in runner.PANELS["fresh20"] else "rep60"
    return panel


def freeze(panel, root):
    picks, info = ({c: {} for c in data.CELLS} for _ in range(2))
    attr = None
    ids = PANELS[panel]
    for tag, spec in data.PHASE7_MODELS.items():
        identity = None
        stamps = {}
        for i in ids:
            source = source_panel(panel, i)
            if source not in stamps:
                stamps[source] = runner.stamp(tag, source)
                stamps[source].pop("attr")
            expected = dict(stamps[source])
            if identity is not None:
                expected.update(identity=identity)
            if attr is not None:
                expected.update(attr=attr)
            a, meta = runner.read(root / source / tag / f"{i}.npz", expected)
            attr, identity = meta["attr"], meta["identity"]
            if a["tau_max"].shape[-1] != spec.depth:
                raise ValueError(f"Incomplete All-L support {tag}/{i}")
            for editor in runner.EDITORS:
                c = tag, editor
                results = r4_ret.score_all(a, editor, runner.EDITORS)
                picks[c][i] = {k: v.layer for k, v in results.items()}
                info[c][i] = dict(meta=meta,
                                  invalid={k: int((~v.valid).sum()) for k, v in results.items()},
                                  zero={k: v.zero_update_layers for k, v in results.items()})
    return picks, info


def references(panel, ids, picks):
    paths = {(tag, i): runner.R3 / source_panel(panel, i) / tag / f"{i}.npz"
             for tag in data.PHASE7_MODELS for i in ids}
    include_bg8 = all(p.exists() for p in paths.values())
    for c in picks:
        tag, editor = c
        refs = baselines(c, ids)
        for i in ids:
            picks[c][i].update(refs[i])
            if include_bg8:
                arrays, _ = runner.read_npz(paths[tag, i], dict(model=tag, panel=source_panel(panel, i)))
                adapter = r3_drol.CachedAdapter(arrays, runner.EDITORS.index(editor))
                picks[c][i][BG8] = r3_drol.score(adapter.local_trigger("bg8")).layer


def diagnostics(rows):
    unique = {(r["meta"]["model"], r["meta"]["case_id"]): r["meta"] for r in rows}.values()
    cold = [m["timing"]["request"] + sum(m["setup"].values()) for m in unique if m["cold"]]
    warm = [m["timing"]["request"] for m in unique if not m["cold"]]
    return dict(cold_seconds=float(np.mean(cold)) if cold else None,
                warm_seconds=float(np.mean(warm)) if warm else None,
                total_seconds=sum(cold + warm), peak_vram_mb=max(m["peak_vram_mb"] for m in unique),
                backward_count=sum(m["backward_count"] + m["cold"]*m["setup_backward_count"] for m in unique),
                collisions=sum(m["quality"]["collisions"] for m in unique),
                r3_reused=sum(m["quality"]["origin"] == "r3" for m in unique),
                r3_filtered_collisions=sum(m["quality"].get("r3_collisions", 0) for m in unique))


def control(name, kind):
    return name.replace("RET", "RET-" + kind, 1)


def analyze(ids, picks, truth, info, relations, draws=DRAWS):
    cells, n = list(picks), len(ids)
    labels = ["/".join(c) for c in cells] + ["macro"]
    tables = {k: {} for k in labels}
    names = list(picks[cells[0]][ids[0]])
    groups = defaultdict(list)
    for j, i in enumerate(ids):
        groups[relations[i]].append(j)
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws)
    signs = np.random.default_rng(43).choice([-1, 1], size=counts.shape)
    endpoints = {c: np.array([[[row[k] for k in METRICS.values()] for row in layers]
                              for layers in truth[c]], float) for c in cells}
    if any(len(y) != n or not np.isfinite(y).all() for y in endpoints.values()):
        raise ValueError("Invalid endpoints")
    rows = [[info[c][i] for i in ids] for c in cells]
    diag = {label: diagnostics(group) for label, group in zip(labels, [*rows, sum(rows, [])], strict=True)}
    results = {}
    for name in names:
        measured = [outcomes(endpoints[c], [picks[c][i][name] for i in ids]) for c in cells]
        results[name] = tuple(map(np.stack, zip(*measured, strict=True)))

    def paired(name, ref, subset):
        delta = (results[name][0][subset, :, -1] - results[ref][0][subset, :, -1]).mean(0)
        return contrast(ids, delta, counts, signs)

    swaps = {}
    for name, (values, cross, failures, bins, _) in results.items():
        global_swap = swap(cross, [list(range(n))], draws, 42)
        within = swap(cross, groups.values(), draws, 43)
        refs = [*BASELINES]
        if BG8 in names:
            refs.append(BG8)
        if name in PRIMARY:
            refs += [control(name, k) for k in ("SingleSource", "Swapped", "PosOnly")
                     if control(name, k) in names]
            if name == "RET":
                refs += ["RET-SelfOnly", "RET-BgOnly", "RET-SubOnly", "RET-Bg8", "RET-WithQ4"]
            subsets = {"non-LA": [j for j, c in enumerate(cells) if c != LA],
                       "JR": [cells.index(JR)], "QR": [cells.index(QR)]}
            swaps[name] = {k: paired(name, control(name, "Swapped"), v) for k, v in subsets.items()}
        for j, label in enumerate(labels):
            subset = slice(None) if label == "macro" else slice(j, j+1)
            metrics = dict(zip(METRICS, values[subset].mean((0, 1)).tolist(), strict=True))
            contrasts = {ref: paired(name, ref, subset) for ref in refs}
            matrix = cross[subset].mean(0)
            background = float((matrix.sum() - matrix.trace()) / (n * (n-1)))
            population = background - float(results[SF][0][subset, :, -1].mean())
            matching = metrics["H_emp"] - background
            if (abs(population + matching - contrasts[SF]["delta_H"]) > 1e-12 or
                    abs(matching - global_swap[j]["delta_H"]) > 1e-12):
                raise AssertionError("Inconsistent population/matching decomposition")
            selected = sum(rows[subset], [])
            wins = [picks[c][i][name] for c in cells[subset] for i in ids]
            depth = max(endpoints[c].shape[1] for c in cells[subset])
            tables[label][name] = dict(
                **metrics, contrasts=contrasts, B_pi=background, population=population, matching=matching,
                global_swap=global_swap[j], within_relation=within[j],
                depth=dict(zip(("shallow", "middle", "late"), bins[subset].sum(0).astype(int).tolist())),
                failures=dict(zip(("Eff=0", "Eff=1&Gen=0", "Loc<0.5", "KR<0.95"),
                                  failures[subset].sum(0).astype(int).tolist())),
                winner_histogram=np.bincount(wins, minlength=depth).tolist(),
                invalid_layers=sum(r["invalid"].get(name, 0) for r in selected),
                zero_update_layers=sum(r["zero"].get(name, 0) for r in selected))
    return dict(ids=list(ids), tables=tables, diagnostics=diag, draws=draws, seeds=[42, 43],
                swapped=swaps, picks={"/".join(c): {i: picks[c][i] for i in ids} for c in cells})


def gates(report):
    """Keep the Fresh screen and Dev objectives distinct. Never select a variant here."""
    macro = report["tables"]["macro"]
    result = {}
    for name in PRIMARY:
        row = macro[name]
        refs = row["contrasts"]
        fixed, swapped = refs[SF], report["swapped"][name]["non-LA"]
        tests = dict(beats_fixed=fixed["delta_H"] > 0,
                     beats_single_source=refs[control(name, "SingleSource")]["delta_H"] > 0,
                     beats_swapped=refs[control(name, "Swapped")]["delta_H"] > 0,
                     global_positive=row["matching"] > 0,
                     within_relation_positive=(row["within_relation"]["delta_H"] or 0.) > 0,
                     non_LA_swap_positive_significant=swapped["delta_H"] > 0 and swapped["p_sign_flip"] < .05)
        for key in ("JR", "QR"):
            tests[key + "_beats_swapped"] = report["swapped"][name][key]["delta_H"] > 0
        if control(name, "PosOnly") in refs:
            tests["beats_pos_only"] = refs[control(name, "PosOnly")]["delta_H"] > 0
        if BG8 in refs:
            tests["beats_DROL_Bg8"] = refs[BG8]["delta_H"] > 0
        elif report["panel"] == "fresh20":
            tests["beats_DROL_Bg8_rounded"] = row["H_emp"] > .7038
        if report["panel"] != "fresh20":
            tests.update(ci_lower_positive=fixed["ci95"][0] > 0,
                         leave_3_out_positive=fixed["leave_top3_out"] > 0,
                         leave_top3_pos_out_positive=(fixed["leave_top3_pos_out"] or 0.) > 0)
            for label, c in (("LA", LA), ("QR", QR), ("QA", QA)):
                tests[label + "_above_fixed"] = report["tables"]["/".join(c)][name]["contrasts"][SF]["delta_H"] > 0
        if report["panel"] == "dev80":
            tests["H_at_least_0.665"] = row["H_emp"] >= .665
        result[name] = tests
    return result


def markdown(report):
    def fmt(x):
        return "—" if x is None else f"{x:.5f}"

    def line(items):
        return "|" + "|".join(map(str, items)) + "|"

    def header(names):
        return ["", line(names), line(["---"]*len(names))]

    lines = [f"# RET · {report['panel']} · All-L", ""]
    if report["localization_failures"]:
        return "\n".join(lines + ["Localization failed. Endpoint join withheld.",
                                  json.dumps(report["localization_failures"])])
    lines += [f"{len(report['ids'])} subjects. UNIV20 passed the 120-subject text overlap audit. "
              f"Paired subject bootstrap and two-sided sign flips use {report['draws']} draws, seeds 42 and 43. "
              "Macro weights cells equally. One-sided permutations share subject assignments across cells. "
              "Within-relation excludes singletons. Leave-3 removes the largest absolute differences. "
              "Leave-positive removes up to three largest positive differences.",
              "Times cover both editors together. Cold includes panel setup and model load. "
              "Totals sum model seconds. Backward counts include setup once per run. "
              "RET-Cal0 denotes RET-Cal. Zero counts physical layers with any valid zero source update. "
              "The Fresh screen compares each variant with fixed, DROL-Bg8 and its single-source control. "
              "Mechanism checks are shown separately from the screen. No variant is selected here.",
              "", "## Falsification checks"]
    for name, checks in report["gates"].items():
        lines += ["", name, *[f"- {k} {'PASS' if v else 'FAIL'}" for k, v in checks.items()]]
    lines += header(["Operator contrast", "Cells", "Δ H", "95% CI", "Flip p", "Leave-3", "Leave-positive"])
    for name, groups in report["swapped"].items():
        for label, r in groups.items():
            lines.append(line([name, label, fmt(r["delta_H"]), ", ".join(map(fmt, r["ci95"])),
                               fmt(r["p_sign_flip"]), fmt(r["leave_top3_out"]), fmt(r["leave_top3_pos_out"])]))
    for label in ["macro", *(k for k in report["tables"] if k != "macro")]:
        table = report["tables"][label]
        lines += ["", f"## {label}", "", " · ".join(f"{k} {fmt(v)}" for k, v in report["diagnostics"][label].items())]
        refs = list(BASELINES) + ([BG8] if BG8 in table else [])
        lines += header(["Method", *METRICS, *["Δ " + k for k in refs], "Invalid", "Zero", "S/M/L",
                         "Eff=0 / Eff=1 Gen=0 / Loc<.5 / KR<.95"])
        for name, row in table.items():
            values = [row[k] for k in METRICS] + [row["contrasts"][b]["delta_H"] for b in refs]
            lines.append(line([name, *map(fmt, values), row["invalid_layers"], row["zero_update_layers"],
                               *["/".join(map(str, row[k].values())) for k in ("depth", "failures")]]))
        lines += header(["Method", "B_pi", "Population", "Matching", "Global p", "Within-Rel", "Within p",
                         "Δ SF 95% CI", "Flip p", "Leave-3", "Leave-positive"])
        for name, row in table.items():
            fixed, within = row["contrasts"][SF], row["within_relation"]
            vals = [row["B_pi"], row["population"], row["matching"], row["global_swap"]["p_permutation"],
                    within["delta_H"], within["p_permutation"]]
            lines.append(line([name, *map(fmt, vals), ", ".join(map(fmt, fixed["ci95"])),
                               fmt(fixed["p_sign_flip"]), fmt(fixed["leave_top3_out"]),
                               fmt(fixed["leave_top3_pos_out"])]))
        lines += header(["Method", "Control", "Δ H", "95% CI", "Flip p"])
        for name in PRIMARY:
            for k, r in table[name]["contrasts"].items():
                if k.startswith("RET-"):
                    lines.append(line([name, k, fmt(r["delta_H"]), ", ".join(map(fmt, r["ci95"])),
                                       fmt(r["p_sign_flip"])]))
        lines += ["", "Winner counts by physical layer, starting at 0", ""]
        lines.extend(f"- {k} {v['winner_histogram']}" for k, v in table.items())
    if "rep38" in report:
        lines += ["", markdown(report["rep38"])]
    return "\n".join(lines) + "\n"


def analyze_panel(panel, root):
    ids = PANELS[panel]
    picks, info = freeze(panel, root)
    overlap = r3_bank.audit_univ20_overlap()
    failures = [dict(cell=c, case_id=i, variant=k) for c in picks for i in ids
                for k, layer in picks[c][i].items() if layer is None]
    if failures:
        report = dict(panel=panel, localization_failures=failures, overlap=overlap)
    else:
        references(panel, ids, picks)
        scans = data.load_scans(data.CELLS, ("empirical", "historical_holdout"))

        def summarize(name, subset):
            truth = {c: [[scans[c + (i, l)] for l in range(data.PHASE7_MODELS[c[0]].depth)]
                         for i in subset] for c in picks}
            result = analyze(subset, picks, truth, info, {i: FACTS[i].relation_id for i in subset})
            result.update(panel=name, overlap=overlap, localization_failures=[])
            result["gates"] = gates(result)
            return result

        report = summarize(panel, ids)
        if panel == "rep60":
            report["rep38"] = summarize("rep38", REP_38_NON_DONOR_IDS)
    directory = root / panel
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "report_r4.json"
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    path.with_suffix(".md").write_text(markdown(report))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, default="fresh20")
    parser.add_argument("--out", type=Path, default=runner.OUT)
    args = parser.parse_args(argv)
    report = analyze_panel(args.panel, args.out)
    print(args.out / args.panel / "report_r4.md")
    if report["localization_failures"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
