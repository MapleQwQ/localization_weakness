"""CPU-only R6-B. Freeze all placements before joining panel-specific endpoints."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re

import numpy as np
from scipy.special import expit
import torch

from ..method_v9 import data
from ..method_v11.panels import FACTS
from . import r5_k1_evaluate as k1, r6_blind_runner as run, r6_runner as pilot, r6_surrogate as lds
from .adapters import swap_operator
from .evaluate import DRAWS, METRICS, SF, swap
from .r3_evaluate import contrast, outcomes
from .r5_evaluate import pair_auc
from .r5_rtep import adjacency
from .r6_evaluate import LABEL, average

PANELS = k1.PANELS
CELLS = data.CELLS
PRIMARY = "LDS-SFT-t10"
SWAPS = {f"LDS-SFT-t{t}": f"LDS-SFT-Swapped-t{t}" for t in (1, 10)}
AUC_METHODS = (*(f"LDS-SFT-t{t}" for t in lds.STEPS), "LDS-GOnly-t10", "LDS-DriftOnly-t10")
SUBSETS = {LABEL[c]: [j] for j, c in enumerate(CELLS)}
SUBSETS["macro"] = list(range(len(CELLS)))
SUBSETS["non-LA"] = [j for j, c in enumerate(CELLS) if LABEL[c] != "LA"]
TIMING = ("jacobian_s", "rollout_k7_s", "rollout_k4_s", "deploy_s", "total_s", "peak_mb",
          "backward_count")


def components(m, m0):
    """One [physical layer, PREFIX + Sub4] slice. Drift penalizes either sign."""
    m, m0 = np.asarray(m, float), np.asarray(m0, float)
    if m.ndim != 2 or m.shape[1] != 7 or m0.shape != (7,):
        raise ValueError("Expected exactly PREFIX and Sub4")
    g = expit(m[:, :3]).mean(-1)
    rms = np.sqrt(np.square(m[:, 3:] - m0[3:]).mean(-1))
    return g, rms


def policies(m0, k7, k4):
    scores = {}
    for t in lds.STEPS:
        g, rms = components(k7[run.TIMES.index(t)], m0)
        r = g / (1 + rms)
        scores[f"LDS-SFT-t{t}"] = adjacency(r)
        if t == 10:
            scores["LDS-SFT-Nom-t10"] = r
            scores["LDS-Exp-t10"] = adjacency(g * np.exp(-rms))
            scores["LDS-GOnly-t10"] = adjacency(g)
            scores["LDS-DriftOnly-t10"] = adjacency(1 / (1 + rms))
    g, rms = components(k4[run.TIMES.index(10)], m0)
    scores["LDS-SFT-K4-t10"] = adjacency(g / (1 + rms))
    return scores


def winner(x):
    if not np.isfinite(x).all():
        raise ValueError("Incomplete All-L support")
    return int(np.argmax(x))  # first physical layer at ties


def pilot_margins(path, expected, configs):
    """Replay K=4 from the cached origin. Only Regime-B columns enter either score."""
    a, meta = pilot.read(path, expected)
    states = []
    for e, hp in zip(data.EDITORS, configs, strict=True):
        train = lds.Training(**{key.split(".")[1]: torch.from_numpy(x)
                                for key, x in a.items() if key.startswith(e+".")})
        states.append(lds.rollout(train.slice(4), hp, e)[0])
    m0 = a["m0"][-7:]
    deriv = torch.from_numpy(a["deriv"][:, :, -7:])
    k4 = pilot.project(torch.from_numpy(m0), deriv, torch.stack(states)).numpy()
    return dict(m0=m0, margins_k7=a["margins"][..., -7:], margins_k4=k4), meta


def freeze(panel, root):
    ids = PANELS[panel]
    picks = {c: {} for c in CELLS}
    scores = {c: {name: [] for name in AUC_METHODS} for c in CELLS}
    timing = defaultdict(dict)
    for tag in data.PHASE7_MODELS:
        sources = {k1.SOURCES[i] for i in ids}
        stamps = {s: pilot.stamp(tag) if s == "pilot20" else run.stamp(tag, s) for s in sources}
        quality = {s: run.preflight(tag, s) for s in sources if s != "pilot20"}
        if "pilot20" in sources:
            # Decompress the large R6-A archives concurrently, retaining only seven margins.
            configs = [data.load_hparams(tag, e) for e in data.EDITORS]
            with ThreadPoolExecutor(max_workers=4) as pool:
                replays = {i: pool.submit(pilot_margins, pilot.OUT / tag / f"{i}.npz",
                                          stamps["pilot20"], configs)
                           for i in ids if k1.SOURCES[i] == "pilot20"}
        for i in ids:
            source = k1.SOURCES[i]
            if source == "pilot20":
                a, m = replays[i].result()
                times = dict(m["timing"], rollout_k7_s=m["timing"]["rollout_s"], rollout_k4_s=None)
                cold = i == pilot.IDS[0]
            else:
                expected = dict(stamps[source], quality=quality[source][i])
                a, m = run.read(root / source / tag / f"{i}.npz", expected)
                times, cold = m["timing"], m["cold"]
            timing[source, tag][i] = dict(**times, cold=cold, peak_mb=m["peak_mb"],
                                         backward_count=m["backward_count"])
            for j, e in enumerate(data.EDITORS):
                c = tag, e
                rows = policies(a["m0"], a["margins_k7"][j], a["margins_k4"][j])
                picks[c][i] = {name: winner(x) for name, x in rows.items()}
                for name in AUC_METHODS:
                    scores[c][name].append(rows[name])
    # Only use cached localizer inputs for the archived first-step controls.
    archived, _ = k1.freeze(panel, k1.runner.OUT, k1.runner.legacy.OUT)
    for c in CELLS:
        refs = k1.baselines(c, ids)
        other = c[0], swap_operator(c[1])
        for i in ids:
            picks[c][i].update({v: picks[other][i][k] for k, v in SWAPS.items()})
            picks[c][i].update(archived[c][i], **refs[i])
            if any(v is None for v in picks[c][i].values()):
                raise ValueError(f"Missing placement for {c}/{i}")
        scores[c] = {k: np.stack(rows) for k, rows in scores[c].items()}
    return picks, scores, timing


def endpoints(ids):
    """Filter shared development shards before decoding, as in R6-A."""
    index = {i: j for j, i in enumerate(ids)}
    splits = data.load_splits()
    result = {}
    for c in CELLS:
        tag, e = c
        depth = data.PHASE7_MODELS[tag].depth
        y = np.full((len(ids), depth, len(METRICS)), np.nan)
        stem = "_".join(c)
        for split, paths in (
            ("empirical", (data.P7 / "scans").glob(stem+"_empirical*.jsonl")),
            ("historical_holdout", [data.P8 / "scans" / (stem+".jsonl")]),
        ):
            allowed = index.keys() & {r["id"] for r in splits[split]}
            for path in paths:
                with path.open() as stream:
                    for line in stream:
                        case = re.search(r'"case_id":\s*"(\d+)"', line)[1]
                        if case not in allowed:
                            continue
                        row = json.loads(line)
                        j, layer = index[case], row["layer"]
                        if (type(layer) is not int or not 0 <= layer < depth or np.isfinite(y[j, layer]).any()
                                or row["weight_restored"] is not True or row.get("model", tag) != tag
                                or row.get("editor", e) != e or row.get("split", split) != split):
                            raise ValueError(f"Invalid endpoint {c} {case} {layer}")
                        y[j, layer] = [row[k] for k in METRICS.values()]
        if not np.isfinite(y).all():
            raise ValueError(f"Incomplete outcomes for {c}")
        result[c] = y
    return result


def discrimination(end, scores):
    auc = {}
    for c, y in end.items():
        common = np.logical_and.reduce([np.isfinite(x) for x in scores[c].values()])
        eff, gen, loc, _, h = np.moveaxis(y, -1, 0)
        eligible = (eff == 1) & common
        transfer = eligible & (loc >= .5)
        targets = {"Gen": (gen, transfer), "Gen>0": ((gen > 0).astype(float), transfer),
                   "Loc": (loc, eligible), "H": (h, common)}
        auc[LABEL[c]] = {name: {metric: pair_auc(np.where(common, x, np.nan), outcome, mask)
                               for metric, (outcome, mask) in targets.items()}
                         for name, x in scores[c].items()}
    for label in ("macro", "non-LA"):
        auc[label] = {}
        for name in AUC_METHODS:
            auc[label][name] = {}
            for metric in targets:
                rows = [auc[LABEL[CELLS[j]]][name][metric] for j in SUBSETS[label]]
                auc[label][name][metric] = {k: fn(row[k] for row in rows) for k, fn in
                                            (("raw", average), ("layer_adjusted", average),
                                             ("pairs", sum), ("subjects", sum))}
    return auc


def selection(ids, picks, end, draws, *, swap_pairs=SWAPS):
    n = len(ids)
    groups = defaultdict(list)
    for j, i in enumerate(ids):
        groups[FACTS[i].relation_id].append(j)
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws)
    signs = np.random.default_rng(43).choice([-1, 1], size=counts.shape)
    tables = {label: {} for label in SUBSETS}
    results = {}
    for name in picks[CELLS[0]][ids[0]]:
        measured = [outcomes(end[c], [picks[c][i][name] for i in ids]) for c in CELLS]
        results[name] = tuple(map(np.stack, zip(*(r[:4] for r in measured), strict=True)))

    def paired(name, ref, ix):
        delta = (results[name][0][ix, :, -1] - results[ref][0][ix, :, -1]).mean(0)
        return contrast(ids, delta, counts, signs)

    swaps = {name: {label: paired(name, ref, SUBSETS[subset]) for label, subset in
                    (("all-6", "macro"), ("non-LA", "non-LA"), ("JR", "JR"), ("QR", "QR"))}
             for name, ref in swap_pairs.items()}
    for name, (values, cross, failures, bins) in results.items():
        # Each subset gets the same subject permutations. Ignore swap's extra pooled row.
        matrices = np.stack([cross[ix].mean(0) for ix in SUBSETS.values()])
        global_swap = swap(matrices, [list(range(n))], draws, 42)
        within = swap(matrices, groups.values(), draws, 43)
        for j, (label, ix) in enumerate(SUBSETS.items()):
            metrics = dict(zip(METRICS, values[ix].mean((0, 1)).tolist(), strict=True))
            matrix = matrices[j]
            b = float((matrix.sum() - matrix.trace()) / (n * (n-1)))
            matching = metrics["H_emp"] - b
            population = b - float(results[SF][0][ix, :, -1].mean())
            contrasts = {SF: paired(name, SF, ix)}
            if name in swap_pairs:
                ref = swap_pairs[name]
                contrasts[ref] = paired(name, ref, ix)
            if (abs(population + matching - contrasts[SF]["delta_H"]) > 1e-12
                    or abs(matching - global_swap[j]["delta_H"]) > 1e-12):
                raise AssertionError("Inconsistent matching decomposition")
            depth = max(end[CELLS[k]].shape[1] for k in ix)
            hist = np.zeros(depth)
            for k in ix:
                chosen = np.asarray([picks[CELLS[k]][i][name] for i in ids]).reshape(n, -1)
                hist += np.bincount(chosen.ravel(), minlength=depth) / chosen.shape[1]
            dtype = float if name == "Random" else int
            tables[label][name] = dict(
                **metrics, contrasts=contrasts, B_pi=b, population=population, matching=matching,
                global_swap=global_swap[j], within_relation=within[j],
                depth=dict(zip(("shallow", "middle", "late"), bins[ix].sum(0).astype(dtype).tolist())),
                failures=dict(zip(("Eff=0", "Eff=1&Gen=0", "Loc<0.5", "KR<0.95"),
                                  failures[ix].sum(0).astype(dtype).tolist())),
                winner_histogram=hist.astype(dtype).tolist())
    return tables, swaps


def analyze(panel, root=run.OUT, draws=DRAWS):
    ids = PANELS[panel]
    picks, scores, timing = freeze(panel, root)
    end = endpoints(ids)
    tables, swaps = selection(ids, picks, end, draws)
    summary = {}
    for (source, tag), rows in timing.items():
        group = summary[f"{source}/{tag}"] = {}
        for cold in (True, False):
            subset = [r for r in rows.values() if r["cold"] == cold]
            group["cold" if cold else "warm"] = dict(
                n=len(subset), **{k: average(r[k] for r in subset) for k in TIMING},
                max_peak_mb=max((r["peak_mb"] for r in subset), default=None))
    return dict(panel=panel, ids=ids, primary=PRIMARY, draws=draws, seeds=[42, 43],
                endpoints=sum(y[..., 0].size for y in end.values()), tables=tables, swapped=swaps,
                auc=discrimination(end, scores), picks={LABEL[c]: p for c, p in picks.items()},
                timing=summary, requests={f"{s}/{tag}": v for (s, tag), v in timing.items()})


def fmt(x):
    return "—" if x is None else f"{x:.5f}"


def paired_fields(r):
    return (fmt(r["delta_H"]), ", ".join(map(fmt, r["ci95"])), fmt(r["p_sign_flip"]),
            fmt(r["leave_top3_out"]), fmt(r["leave_top3_pos_out"]))


def markdown(report):
    lines = [f"# R6-B · {report['panel']} · All-L · {report['endpoints']} endpoints", "",
             f"Frozen primary **{PRIMARY}** uses K=7 plus tail, PREFIX transfer, two-sided Sub4 RMS drift "
             "and physical adjacency. Ties select the lowest layer. K=4 rebuckets the same origin.", "",
             "J, L and Q denote GPT-J, Llama and Qwen. R and A denote ROME and AlphaEdit. "
             "Macro weights cells equally. Random averages all layers, including expected event counts.", "",
             f"Paired subject bootstrap, two-sided sign flips and one-sided permutations use {report['draws']} "
             "draws with seeds 42 and 43. Leave-3 drops the largest three absolute subject differences. "
             "Leave-positive drops up to three largest positive differences. Within-Rel excludes singletons.", "",
             "B_pi averages H off the assignment diagonal. Population subtracts Strong-Fixed H from B_pi. "
             "Matching subtracts B_pi from selected H. Failure counts can overlap.", "",
             "Pair AUC shows raw / layer-adjusted / unequal pairs on common support. Adjustment subtracts "
             "per-layer means before conditioning. Gen and Gen>0 require Eff=1 and Loc≥0.5. Loc requires "
             "Eff=1. H uses all placements. Score ties count half.", "", "## Operator contrasts"]

    def line(*xs):
        lines.append("|" + "|".join(map(str, xs)) + "|")

    def header(*xs):
        lines.append("")
        line(*xs)
        line(*(["---"] * len(xs)))

    cols = ("95% CI", "Flip p", "Leave-3", "Leave-positive")
    header("Method", "Cells", "Δ vs swapped", *cols)
    for name, groups in report["swapped"].items():
        for label, r in groups.items():
            line(name, label, *paired_fields(r))
    for label in ("macro", "non-LA", *LABEL.values()):
        lines += ["", f"## {label}"]
        table = report["tables"][label]
        header("Method", *METRICS, "Δ vs SF", *cols)
        for name, row in table.items():
            line(name, *(fmt(row[k]) for k in METRICS), *paired_fields(row["contrasts"][SF]))
        header("Method", "B_pi", "Population", "Matching", "Global p", "Within-Rel", "Within p")
        for name, row in table.items():
            within = row["within_relation"]
            line(name, *map(fmt, (row["B_pi"], row["population"], row["matching"],
                                  row["global_swap"]["p_permutation"], within["delta_H"], within["p_permutation"])))
        header("Method", "Gen", "Gen>0", "Loc", "H")
        for name, row in report["auc"][label].items():
            line(name, *(f"{fmt(v['raw'])} / {fmt(v['layer_adjusted'])} / {v['pairs']}" for v in row.values()))
        header("Method", "S/M/L", "Eff=0", "Eff=1&Gen=0", "Loc<0.5", "KR<0.95", "Winner histogram from layer 0")
        for name, row in table.items():
            line(name, "/".join(f"{x:.5g}" for x in row["depth"].values()),
                 *(f"{x:.5g}" for x in row["failures"].values()),
                 ", ".join(f"{x:.5g}" for x in row["winner_histogram"]))
    lines += ["", "## Per-request collection means", "",
              "Both editors together, excluding shared setup and file I/O. Cold includes the origin gate. "
              "Pilot-20 uses original R6-A timings including trajectory checks and the larger deployment batch. "
              "Offline Pilot K=4 replay is excluded. Peak memory is in MiB."]
    header("Source/model", "Run", "n", *TIMING, "max_peak_mb")
    for key, groups in report["timing"].items():
        for kind, row in groups.items():
            line(key, kind, row["n"], *(fmt(row[k]) for k in (*TIMING, "max_peak_mb")))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=PANELS, required=True)
    parser.add_argument("--out", type=Path, default=run.OUT)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    report = analyze(args.panel, args.out)
    path = args.out / args.panel / "report_r6_blind.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    path.with_suffix(".md").write_text(markdown(report))
    row = report["tables"]["macro"][PRIMARY]
    delta, ci, flip, leave, pos = paired_fields(row["contrasts"][SF])
    print(path)
    print(f"{PRIMARY} H={fmt(row['H_emp'])} Δ SF={delta} 95% CI=[{ci}] Flip p={flip} "
          f"Within-Rel p={fmt(row['within_relation']['p_permutation'])} Leave-3={leave} "
          f"Leave-positive={pos} Matching={fmt(row['matching'])}")


if __name__ == "__main__":
    main()
