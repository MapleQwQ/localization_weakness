#!/usr/bin/env python3
"""Read-only reconstruction from the original journals and local chronology."""
from collections import Counter
from pathlib import Path
from statistics import median
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from locweak.assets import ROOT, read_json, read_jsonl
from locweak.phase2_r4_report import paired_subject_bootstrap
from locweak.phase4_utils import RESULTS, atomic_write, file_sha, save

P3 = ROOT / "results/phase3_blind"
MODELS = ("llama3.1", "qwen3-8B")


def rebuild(model):
    folder = P3 / ("factual_" + model)
    loc = {(r["case_id"], r["method"]): r for r in read_jsonl(folder / "locations.jsonl")}
    methods = ("Smooth-F-PER", "Smooth-F-PER-Rebuilt")
    rows = []
    for case in read_json(folder / "blind_result.json")["rows"]:
        banks = [loc[case["case_id"], m] for m in methods]
        layers = [b["selected_layers"][0] for b in banks]
        details = []
        for b in banks:
            data = b["metadata"]
            ranked = sorted(data["per_layer_S"], key=lambda k: (-data["per_layer_S"][k], int(k)))
            top, second = (data["per_layer_S"][k] for k in ranked[:2])
            details.append(dict(top_two=ranked[:2], margin=(top-second)/top,
                                competing={l: {k: data["per_layer_"+k][str(l)] for k in ("K", "S")}
                                           for l in set(layers)}))
        g0, g1 = [r["metadata"]["per_layer_G"] for r in banks]
        assert g0.keys() == g1.keys()
        rows.append(dict(case_id=case["case_id"], subject=case["block"], layers=layers,
                         flipped=layers[0] != layers[1], estimation=details[0], audit=details[1],
                         g_identical=sum(g0[k] == g1[k] for k in g0), g_total=len(g0),
                         endpoints=[case["metrics"][m] for m in methods]))
    flipped = [r for r in rows if r["flipped"]]
    changes = Counter()
    for r in flipped:
        a, b = [e["H-Score"] for e in r["endpoints"]]
        changes["fell" if b < a else "rose" if b > a else "tied"] += 1
    return dict(n=len(rows), flips=len(flipped), h_changes=changes,
                g_identical=sum(r["g_identical"] for r in rows), g_total=sum(r["g_total"] for r in rows),
                median_margin={s: median(r["estimation"]["margin"] for r in rows if r["flipped"] == flag)
                               for s, flag in (("flipped", True), ("stable", False))}, rows=rows)


def chronology():
    protocol = ROOT / "docs/phase3_experiment_protocol.md"
    paths = [protocol, *(P3 / f"screen_factual_{m}.jsonl" for m in MODELS), P3/"factual_paired_40.json",
             *(P3 / f"factual_{m}/edits.jsonl" for m in MODELS)]
    rows = []
    for path in paths:
        born = subprocess.check_output(["stat", "-c", "%w", str(path)], text=True).strip()
        rows.append(dict(path=str(path.relative_to(ROOT)), created=born, sha256=file_sha(path)))
    commit, date = subprocess.check_output(["git", "log", "--diff-filter=A", "--format=%H %aI",
                                            "--", str(protocol)], cwd=ROOT, text=True).strip().split()
    manifest = read_json(paths[3])
    from locweak.phase3_eval import _paired_manifest
    from locweak.assets import counterfact_blind_pool
    # Replay the screen in a temporary Phase 4 directory, leaving Phase 3 read-only.
    from tempfile import TemporaryDirectory
    with TemporaryDirectory(dir=RESULTS) as tmp:
        for path in paths[1:3]:
            (Path(tmp)/path.name).symlink_to(path)
        replay = _paired_manifest(Path(tmp), counterfact_blind_pool(allow_sealed=True), 40)
    assert manifest == replay
    paired = {}
    for model in MODELS:
        for row in read_json(P3/f"factual_{model}"/"blind_result.json")["rows"]:
            if row["case_id"] in manifest["test_240_both_ids"]:
                paired.setdefault(row["case_id"], []).append(row["metrics"])
    bounds = {metric: paired_subject_bootstrap({
        i: [m["Witnessed-Smooth-F-PER"][metric] - m["Smooth-F-PER"][metric] for m in cells]
        for i, cells in paired.items()}) for metric in ("Loc-Reg", "H-Score")}
    return dict(files=rows, prefix_bounds=bounds, first_commit=commit, author_date=date, prefix=manifest["test_240"],
                extension=sum(c["blind_source"] != "test_240" for c in manifest["cases"]))


def reuse_check(model):
    group = f"factual_{model}"
    controls = {(r["case_id"], r["layer"]): r for r in
                read_jsonl(ROOT/"results/phase1/controlled"/group/"layer_cache.jsonl")}
    pairs = []
    for row in read_jsonl(ROOT/"results/phase2_feasibility"/group/"edits.jsonl"):
        old = controls.get((row["case_id"], row["layer"]))
        if old and old["config"] == row["config"]:
            pairs.append((old, row))
    return dict(common=len(pairs), different_metrics=sum(a["metrics"] != b["metrics"] for a, b in pairs))


def main():
    out = RESULTS / "historical_audits"
    out.mkdir(parents=True, exist_ok=True)
    state = {m: rebuild(m) for m in MODELS}
    assert [(state[m]["n"], state[m]["flips"]) for m in MODELS] == [(40, 11), (40, 7)]
    timeline = chronology()
    reuse = {m: reuse_check(m) for m in MODELS}
    save(out/"audit.json", dict(rebuild=state, chronology=timeline, phase1_phase2_reuse= reuse))
    lines = ["# Historical factual audits", "", "| Model | Flips | Median margin, flipped | Stable | Identical G |",
             "|---|---:|---:|---:|---:|"]
    for m, r in state.items():
        margins = r["median_margin"]
        lines.append(f"| {m} | {r['flips']}/{r['n']} | {margins['flipped']:.2%} | {margins['stable']:.2%} | {r['g_identical']}/{r['g_total']} |")
    c = next(r for r in state[MODELS[0]]["rows"] if r["case_id"] == "2660")
    lines += ["", "## Case 2660 · Google Person Finder", "",
              "| Bank | Layer | K | S | Selected |", "|---|---:|---:|---:|---|"]
    for bank, selected in zip(("estimation", "audit"), c["layers"]):
        for l, v in c[bank]["competing"].items():
            lines.append(f"| {bank} | {l} | {v['K']:.10g} | {v['S']:.10g} | {l == selected} |")
    a, b = c["endpoints"]
    lines += ["", f"The estimation margin was {c['estimation']['margin']:.3%}. Generalization changed from {a['Gen']} to {b['Gen']}, locality regression from {a['Loc-Reg']} to {b['Loc-Reg']}, and H from {a['H-Score']:.6f} to {b['H-Score']:.6f}.",
              "", "## Factual cohort chronology", "", "| Source | Filesystem birth time (UTC offset shown) |", "|---|---|"]
    lines += [f"| {r['path']} | {r['created']} |" for r in timeline["files"]]
    lines += ["", f"The original 240 contained {timeline['prefix']}. The extension supplied {timeline['extension']} jointly eligible subjects.",
              f"On the original prefix the one-sided upper locality bound was {timeline['prefix_bounds']['Loc-Reg']['upper_95']:.4f} and the lower H bound was {timeline['prefix_bounds']['H-Score']['lower_95']:.4f}. Neither crossed its prespecified threshold.",
              f"The first Git commit containing the protocol was {timeline['first_commit']} at {timeline['author_date']}. Local creation times place the 40-subject target before recorded screening. The commit postdates editing. External registration and the time of first inspection are unknown."]
    lines += ["", "## Factual archive reuse", "",
              "| Model | Same request, layer and recorded ROME config | Different recorded metrics |",
              "|---|---:|---:|"]
    lines += [f"| {m} | {r['common']} | {r['different_metrics']} |" for m, r in reuse.items()]
    lines += ["", "Phase 1 controlled and Phase 2 feasibility have different study panel settings. E1 keeps their fingerprints distinct. The journals do not identify the cause of the endpoint differences."]
    atomic_write(out/"audit.md", lambda f: f.write(("\n".join(lines)+"\n").encode()))
    print(out)


if __name__ == "__main__":
    main()
