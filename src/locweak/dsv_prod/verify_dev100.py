"""CPU-only replay. Freeze placements from the raw arrays before opening endpoints."""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from locweak.dsv_prod.core import ABLATIONS, score_dsv
from locweak.dsv_prod.inference import ci, paired, resamples, swap
from locweak.dsv_prod.registry import MANIFEST_SHA, OUT, PHASE, ROOT, TAGS, development

TIMES = (1, 3, 5, 10, 20)
EDITORS = ("rome", "alphaedit")
CELLS = ("JR", "JA", "LR", "LA", "QR", "QA")
METRICS = ("eff", "gen", "loc", "kr", "h_score")
GROUPS = {
    **{cell: [i] for i, cell in enumerate(CELLS)},
    "macro": list(range(6)),
    "ROME": [0, 2, 4],
    "AlphaEdit": [1, 3, 5],
    "non-LA": [0, 1, 2, 4, 5],
    "non-Llama": [0, 1, 4, 5],
}


def freeze(panels):
    sources = {i: s for s in ("pilot20", "fresh20", "rep60") for i in panels[s]}
    picks = {c: {} for c in CELLS}
    for tag, prefix in zip(TAGS, "JLQ", strict=True):
        with np.load(PHASE / f"r8/dev100/{tag}.npz") as cache:
            meta = json.loads(str(cache["meta"]))
            index = {i: j for j, i in enumerate(meta["ids"])}
            if (
                meta["model"] != tag
                or meta["panel"] != "dev100"
                or meta["manifest"] != MANIFEST_SHA
                or len(meta["ids"]) != 100
                or set(index) != sources.keys()
                or meta["editors"] != list(EDITORS)
                or meta["contexts"] != ["bare", "gp1", "gp2"]
            ):
                raise ValueError(f"Inconsistent bank metadata for {tag}")
            phi = cache["phi_pos"]
            sigma = np.sqrt((cache["sigma_A_raw"] ** 2 + cache["sigma_B_raw"] ** 2) / 2)
        for i, source in sources.items():
            pilot = source == "pilot20"
            directory = PHASE / ("r6" if pilot else "r6_blind") / source / tag
            with np.load(directory / f"{i}.npz") as cache:
                m = json.loads(str(cache["meta"]))
                if (
                    m["case_id"] != i
                    or m["panel"] != source
                    or m["model"] != tag
                    or m["editors"] != list(EDITORS)
                    or m["identity"] != meta["identity"]
                    or m["active"] != (7 if pilot else [7, 4])
                    or m["steps"] != [*TIMES, "stop"]
                ):
                    raise ValueError(f"Inconsistent trajectory {tag}/{i}")
                margins = cache["margins"][..., -7:] if pilot else cache["margins_k7"]
            for j, suffix in enumerate("RA"):
                row = index[i], j
                pos = phi[row]
                args = np.abs(pos[:, 0]), pos, sigma[row]
                gains = expit(margins[j, :, :, :3].astype(float)).mean(-1)
                result = {f"t{t}": score_dsv(*args, gains[m["steps"].index(t)]).anchor for t in TIMES}
                result["DSV"] = result["t20"]
                result.update(
                    {a: score_dsv(*args, gains[m["steps"].index(20)], ablation=a).anchor for a in ABLATIONS}
                )
                if None in result.values():
                    raise ValueError(f"No valid cached placement for {tag}/{suffix}/{i}")
                picks[prefix + suffix][i] = result
    return picks


def endpoints(ids):
    # Only the registered development scans and the frozen Strong-Fixed layer indices.
    p7, p8 = (ROOT / "results" / p for p in ("phase7_empirical", "phase8_eval"))
    fixed = json.loads((p8 / "protocol_lock.json").read_text())["top_mean_2"]
    index = {i: j for j, i in enumerate(ids)}
    values, sf = {}, {}
    for c, tag, e, depth in zip(
        CELLS, [t for t in TAGS for _ in EDITORS], EDITORS * 3, (28, 28, 32, 32, 36, 36), strict=True
    ):
        y = np.full((len(ids), depth, len(METRICS)), np.nan)
        stem = f"{tag}_{e}"
        paths = [*(p7 / "scans").glob(stem + "_empirical*.jsonl"), p8 / "scans" / (stem + ".jsonl")]
        for path in paths:
            with path.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    j, layer = index[row["case_id"]], row["layer"]
                    if (
                        type(layer) is not int
                        or not 0 <= layer < depth
                        or np.isfinite(y[j, layer]).any()
                        or row["weight_restored"] is not True
                        or row.get("model", tag) != tag
                        or row.get("editor", e) != e
                    ):
                        raise ValueError(f"Invalid endpoint {c}/{j}/{layer}")
                    y[j, layer] = [row[k] for k in METRICS]
        if not np.isfinite(y).all():
            raise ValueError(f"Missing endpoints in {c}")
        values[c], sf[c] = y, fixed[tag][e][0]
    return values, sf


def analyze(draws=10000):
    panels, facts, _ = development()
    picks = freeze(panels)
    ids = panels["dev100"]
    y, fixed = endpoints(ids)
    for j, c in enumerate(CELLS):
        for i in ids:
            picks[c][i].update(SF=fixed[c], Swapped=picks[CELLS[j ^ 1]][i]["DSV"])
    results = {}
    for panel, group in panels.items():
        n = len(group)
        ix = [ids.index(i) for i in group]
        counts, signs = resamples(n, draws)
        measures, cross = {}, []
        relations = defaultdict(list)
        for j, i in enumerate(group):
            relations[facts[i]["metadata"]["relation_id"]].append(j)
        for name in picks["JR"][group[0]]:
            layers = {c: [picks[c][i][name] for i in group] for c in CELLS}
            measures[name] = np.stack([y[c][ix, layers[c]] for c in CELLS])
            if name == "DSV":
                cross = np.stack([y[c][ix][:, layers[c], -1] for c in CELLS])
        within = swap(np.stack([cross[js].mean(0) for js in GROUPS.values()]), relations.values(), draws, 43)
        tables = results[panel] = {}
        for j, (label, js) in enumerate(GROUPS.items()):
            table = tables[label] = {}
            for name, values in measures.items():
                h = values[js, :, -1]
                delta = (h - measures["SF"][js, :, -1]).mean(0)
                table[name] = dict(
                    zip(METRICS, values[js].mean((0, 1)).tolist(), strict=True),
                    h_ci95=ci(h.mean(0), counts),
                    vs_sf=paired(delta, counts, signs),
                )
            table["DSV"].update(
                within_relation=within[j],
                vs_swapped=paired(
                    (measures["DSV"][js, :, -1] - measures["Swapped"][js, :, -1]).mean(0), counts, signs
                ),
            )
    return {
        "method": "DSV-Wiki48",
        "horizon": "capped-20",
        "draws": draws,
        "seeds": [42, 43],
        "ids": panels,
        "placements": picks,
        "panels": results,
    }


def markdown(report):
    lines = [
        "# DSV-Wiki48 on Dev-100",
        "",
        "Raw within-entity variance over 48 entities, three contexts, K=7 plus tail, capped-20.",
        (
            "Paired differences average cells within subject. Bootstrap seed 42, two-sided sign flips "
            f"and one-sided within-relation permutations seed 43, {report['draws']} draws. "
            "Singleton relations are omitted from permutations."
        ),
        "",
    ]
    for panel, groups in report["panels"].items():
        lines += [
            f"## {panel}",
            "",
            "|Group|Eff|Gen|Loc|KR|H|Δ SF|95% CI|Flip p|Within-Rel p|Δ swapped|95% CI|Flip p|",
            "|---|" + "---:|" * 12,
        ]
        for label, table in groups.items():
            d = table["DSV"]
            vs, op = d["vs_sf"], d["vs_swapped"]

            def contrast(r):
                lo, hi = r["ci95"]
                return f"{r['delta_H']:+.8f}|[{lo:.6f}, {hi:.6f}]|{r['p_sign_flip']:.6f}|"

            lines.append(
                f"|{label}|"
                + "".join(f"{d[k]:.8f}|" for k in METRICS)
                + contrast(vs)
                + f"{d['within_relation']['p_permutation']}|"
                + contrast(op)
            )
        lines += ["", "|Macro|H|Δ SF|95% CI|Flip p|", "|---|---:|---:|---:|---:|"]
        for name, row in groups["macro"].items():
            lines.append(f"|{name}|{row['h_score']:.8f}|" + contrast(row["vs_sf"]))
        lines.append("")
    return "\n".join(lines)


def main():
    report = analyze()
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "dev100_canonical.json"
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    path.with_suffix(".md").write_text(markdown(report))
    for name, table in report["panels"].items():
        row = table["macro"]["DSV"]
        print(name, row["h_score"], row["vs_sf"])


if __name__ == "__main__":
    main()
