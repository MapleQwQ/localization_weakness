"""CPU-only, strictly Pilot-20. Freeze placements before reading outcomes."""
import argparse
from collections import defaultdict
import json
import re

import numpy as np
import torch

from ..method_v9 import data
from ..method_v9.pilot_runner import load_records
from ..method_v9.selectors import summarize
from . import r6_runner as run
from .r3_drol import drol_score
from .r5_rtep import adjacency, moments

IDS = run.IDS
CELLS = data.CELLS
LABEL = dict(zip(CELLS, ("JR", "JA", "LR", "LA", "QR", "QA"), strict=True))
METRICS = ("Eff", "Gen", "Loc", "KR", "H")
CONTROLS = ("Strong-Fixed", "DROL-Bg8", "Arb-W-k1", "ROS-Unit-AllL", "FiDAL")
AUC = {"Gen": "G", "Gen>0": "G", "Loc": "L_soft", "H": "H_exp"}
DRAWS = 10_000


def endpoints():
    """Filter shared JSONL shards by ID before deserializing any endpoint."""
    result = {}
    for cell in CELLS:
        tag, e = cell
        depth = data.PHASE7_MODELS[tag].depth
        y = np.full((len(IDS), depth, len(METRICS)), np.nan)
        stem = tag+"_"+e
        for split, paths, ids in (
            ("empirical", (data.P7/"scans").glob(stem+"_empirical*.jsonl"), data.EMP10),
            ("historical_holdout", [data.P8/"scans"/(stem+".jsonl")], data.HIST10),
        ):
            for path in paths:
                with path.open() as stream:
                    for line in stream:
                        case = re.search(r'"case_id":\s*"(\d+)"', line)[1]
                        if case not in ids:
                            continue
                        row = json.loads(line)
                        j, l = IDS.index(case), row["layer"]
                        if (type(l) is not int or not 0 <= l < depth or np.isfinite(y[j, l]).any()
                                or row["weight_restored"] is not True or row.get("model", tag) != tag
                                or row.get("editor", e) != e or row.get("split", split) != split):
                            raise ValueError(f"Invalid endpoint {cell} {case} {l}")
                        y[j, l] = [row[k] for k in ("eff", "gen", "loc", "kr", "h_score")]
        if not np.isfinite(y).all():
            raise ValueError(f"Missing Pilot endpoints {cell}")
        result[cell] = y
    return result


def relations():
    # Read only the Pilot relation annotations from the frozen shared manifest.
    labels = {}
    case = None
    with data.SPLITS.open() as stream:
        for line in stream:
            if match := re.match(r'      "id": "(\d+)"', line):
                case = match[1]
            if case in IDS and '"relation_id":' in line:
                labels[case] = json.loads(line.split(":", 1)[1].strip().rstrip(","))
                case = None
    return [labels[i] for i in IDS]


def controls():
    path = run.ROOT/"r5_k1/pilot20/report_r5_k1.json"
    report = json.loads(path.read_text())
    if report["panel"] != "pilot20" or tuple(report["ids"]) != IDS:
        raise ValueError("Expected frozen Pilot controls")
    return {c: {i: {k: report["picks"]["/".join(c)][i][k] for k in CONTROLS}
                for i in IDS} for c in CELLS}


def phase9():
    result = {}
    for tag, e in CELLS:
        rows = load_records(data.OUT/"pilot"/f"{tag}_{e}.jsonl", tag, e, run.PROBE_SHA)
        depth = data.PHASE7_MODELS[tag].depth
        result[tag, e] = scores = {}
        for t in ("1", "3", "5"):
            values = []
            for i in IDS:
                r = rows[i]
                values.append([summarize(r["kinds"], r["layers"][str(l)]["scores"][t]["Linear"],
                                         r["base"]) for l in range(0, depth, 1 if t == "1" else 4)])
            scores["True-k"+t] = {k: np.array([[x[k] for x in row] for row in values])
                                   for k in set(AUC.values())}
    return result


def utilities(kinds, margins, base):
    """Same soft utility, kind exclusion, and harmonic floor as Phase 9."""
    refs = [dict(min_margin=float(x)) for x in base]
    rows = [summarize(kinds, [dict(min_margin=float(x)) for x in m], refs) for m in margins]
    return {k: np.array([r[k] for r in rows]) for k in ("G", "U_G", "E_soft", "L_soft", "H_exp")}


def policies(a, meta, e):
    w, bg, sub = moments(a["psi_bg"][e], a["psi_sub"][e])
    radii = {name: drol_score(a["phi"][e], sigma).r for name, sigma in
             (("W", a["sigma_bg8"][e]), ("Tot", np.sqrt(w + bg + sub)))}
    scores, picks = {}, {}
    for t, m, divergence in zip(run.TIMES, a["margins"][e], a["bg_kl"][e], strict=True):
        drop = np.maximum(0., a["m0"][-4:] - m[:, -4:]).mean(-1)
        for regime, kinds, sl in (("A", meta["kinds"], slice(None, -7)),
                                  ("B", ["edit", "gp1", "gp2"]+["contrasts"]*4, slice(-7, None))):
            key = f"{regime}-t{t}"
            u = scores[key] = utilities(kinds, m[:, sl], a["m0"][sl])
            h = u["H_exp"]
            # KL and one-sided margin drop are both in nats. No geometry in EU/KL.
            variants = {"EU": h, "Bg": h*np.exp(-divergence), "KL": h*np.exp(-divergence-drop)}
            for name, r in radii.items():
                variants["Rad-"+name] = h*r
                variants["Rad-"+name+"-Adj"] = adjacency(h*r)
            for variant, x in variants.items():
                if not np.isfinite(x).any():
                    raise ValueError(f"No valid placements for {key}/{variant}")
                picks[f"LDS-{variant}/{key}"] = int(np.nanargmax(x))
    return scores, picks


def fidelity(v, truth):
    rows = {}
    for t in (3, 5):
        real = truth[(1, 3, 5).index(t)].astype(float)
        for name, x in (("LDS", v[run.TIMES.index(t), ::4]), ("v1", truth[0])):
            x = x.astype(float)
            nx, ny = (np.linalg.norm(z, axis=-1) for z in (x, real))
            with np.errstate(invalid="ignore", divide="ignore"):
                rows[f"cos{t}_{name}"] = (x*real).sum(-1)/(nx*ny)
                rows[f"ratio{t}_{name}"] = nx/ny
    return rows


def average(values):
    valid = [x for x in values if x is not None and np.isfinite(x)]
    return float(np.mean(valid)) if valid else None


def fidelity_table(rows):
    table = {}
    for label, values in rows.items():
        table[label] = {}
        for k in values[0]:
            x = np.concatenate([r[k] for r in values])
            x = x[np.isfinite(x)]
            table[label][k] = dict(mean=average(x), median=float(np.median(x)) if x.size else None,
                                   n=len(x))
    table["macro"] = {k: {stat: average(v[k][stat] for v in table.values())
                           for stat in ("mean", "median")} for k in next(iter(table.values()))}
    return table


def freeze(root, k):
    picks, scores, fidelity_rows, timing, audit = {}, {}, defaultdict(list), {}, {}
    for tag in data.PHASE7_MODELS:
        expected = run.stamp(tag)
        if k != run.K:
            with np.load(root/"bg8"/(tag+".npz"), allow_pickle=False) as archive:
                if json.loads(str(archive["meta"])) != expected:
                    raise ValueError("Stale Bg8 Jacobian")
                bg = tuple(torch.from_numpy(archive[x]) for x in ("f", "jac"))
            configs = [data.load_hparams(tag, e) for e in run.EDITORS]
        timing[tag] = {}
        for i in IDS:
            a, m = run.read(root/tag/(i+".npz"), expected)
            if k != run.K:
                a = run.reproject(a, configs, bg, k)
            timing[tag][i] = dict(**m["timing"], peak_mb=m["peak_mb"], native=m["native"],
                                  setup=m["setup"], backward_count=m["backward_count"],
                                  terminal_steps=a["stop"].tolist())
            for j, e in enumerate(run.EDITORS):
                c = tag, e
                if i == IDS[0]:
                    audit[LABEL[c]] = m["native"][e]
                u, p = policies(a, m, j)
                scores.setdefault(c, []).append(u)
                picks.setdefault(c, {})[i] = p
                fidelity_rows[LABEL[c]].append(fidelity(a["v"][j], a["truth"][j]))
    for c, rows in scores.items():
        scores[c] = {name: {k: np.stack([r[name][k] for r in rows]) for k in set(AUC.values())}
                     for name in rows[0]}
    return picks, scores, fidelity_table(fidelity_rows), timing, audit


def pair_auc(x, y, mask):
    """Phase 12 within-request pairs. Center before endpoint conditioning."""
    i, j = np.triu_indices(x.shape[1], 1)
    dy = y[:, i]-y[:, j]
    use = mask[:, i] & mask[:, j] & (dy != 0)

    def concordance(z):
        diff = (z[:, i]-z[:, j])[use]*np.sign(dy[use])
        return float(((diff > 0)+.5*(diff == 0)).mean()) if diff.size else None

    return dict(raw=concordance(x), layer_adjusted=concordance(x-np.nanmean(x, axis=0)),
                pairs=int(use.sum()), subjects=int(use.any(1).sum()))


def discrimination(end, scores, archived, stride):
    tables = {}
    for c, y in end.items():
        table = tables[LABEL[c]] = {}
        eff, gen, loc, _, h = np.moveaxis(y[:, ::stride], -1, 0)
        gen_mask = (eff == 1) & (loc >= .5)
        outcomes = {"Gen": (gen, gen_mask), "Gen>0": ((gen > 0).astype(float), gen_mask),
                    "Loc": (loc, eff == 1), "H": (h, np.ones_like(h, bool))}
        series = {name: {k: x[:, ::stride] for k, x in row.items()} for name, row in
                  {**scores[c], "True-k1": archived[c]["True-k1"]}.items()}
        if stride == 4:
            series.update({k: archived[c][k] for k in ("True-k3", "True-k5")})
        common = np.logical_and.reduce([np.isfinite(x) for row in series.values() for x in row.values()])
        for name, row in series.items():
            table[name] = {metric: pair_auc(np.where(common, row[AUC[metric]], np.nan), o, mask & common)
                           for metric, (o, mask) in outcomes.items()}
    macro = {}
    for name in table:
        macro[name] = {}
        for metric in AUC:
            rows = [v[name][metric] for v in tables.values()]
            macro[name][metric] = {key: fn(r[key] for r in rows) for key, fn in
                                   (("raw", average), ("layer_adjusted", average),
                                    ("pairs", sum), ("subjects", sum))}
    tables["macro"] = macro
    return tables


def assignments(groups, n, draws, seed):
    """Shared subject permutations across cells and policies, excluding singletons."""
    rng = np.random.default_rng(seed)
    perms = np.broadcast_to(np.arange(n), (draws, n)).copy()
    for group in groups:
        if len(group) > 1:
            perms[:, group] = rng.permuted(perms[:, group], axis=1)
    return perms


def selection(end, picks, rel, draws=DRAWS):
    n = len(rel)
    groups = defaultdict(list)
    for i, r in enumerate(rel):
        groups[r].append(i)
    perms = [assignments([list(range(n))], n, draws, 42), assignments(groups.values(), n, draws, 43)]
    cells = list(end)
    subsets = {LABEL[c]: [j] for j, c in enumerate(cells)}
    subsets["macro"] = list(range(len(cells)))
    subsets["non-LA"] = [j for j, c in enumerate(cells) if LABEL[c] != "LA"]
    tables = {k: {} for k in subsets}
    names = list(picks[cells[0]][IDS[0]])
    metrics = {}
    for name in names:
        vals, cross = [], []
        for c in cells:
            winners = [picks[c][i][name] for i in IDS]
            if any(type(l) is not int or not 0 <= l < end[c].shape[1] for l in winners):
                raise ValueError(f"Invalid pick for {c}/{name}")
            vals.append(end[c][np.arange(n), winners])
            cross.append(end[c][:, winners, -1])
        metrics[name] = np.stack(vals)
        cross = np.stack(cross)
        gaps = np.diagonal(cross, axis1=1, axis2=2)[:, :, None] - cross
        null = [gaps[:, np.arange(n), p].sum(-1) for p in perms]
        for label, table in tables.items():
            ix = subsets[label]
            matrix = cross[ix].mean(0)
            b = float((matrix.sum()-matrix.trace()) / (n*(n-1)))
            row = table[name] = dict(zip(METRICS, metrics[name][ix].mean((0, 1)).tolist(), strict=True))
            row.update(background=b, matching=row["H"]-b)
            for kind, samples in zip(("global_p", "within_rel_p"), null, strict=True):
                row[kind] = (1+int((samples[ix].mean(0) <= 1e-12).sum()))/(draws+1)
                if kind == "within_rel_p" and len(groups) == n:
                    row[kind] = None
    signs = np.random.default_rng(43).choice([-1, 1], size=(draws, n))
    for label, table in tables.items():
        ix = subsets[label]
        for name, row in table.items():
            row["population"] = row["background"] - table["Strong-Fixed"]["H"]
            if name.startswith("LDS-") and not name.startswith("LDS-Swapped"):
                swapped = name.replace("LDS-", "LDS-Swapped-", 1)
                diff = (metrics[name][ix, :, -1]-metrics[swapped][ix, :, -1]).mean(0)
                row["delta_swapped"] = float(diff.mean())
                null = np.einsum("dn,n->d", signs, diff)
                row["swap_flip_p"] = (1+int((abs(null) >= abs(diff.sum())-1e-12).sum()))/(draws+1)
    return tables


def analyze(root=run.OUT, k=run.K, draws=DRAWS):
    picks, scores, fidel, timing, audit = freeze(root, k)
    refs = controls()
    for c in CELLS:
        other = c[0], run.EDITORS[1-run.EDITORS.index(c[1])]
        for i in IDS:
            swapped = {name.replace("LDS-", "LDS-Swapped-", 1): l for name, l in picks[other][i].items()
                       if name.startswith("LDS-") and not name.startswith("LDS-Swapped-")}
            picks[c][i].update(swapped, **refs[c][i])
    archived = phase9()
    end = endpoints()
    auc = {name: discrimination(end, scores, archived, stride)
           for name, stride in (("Stride-4", 4), ("All-L", 1))}
    return dict(panel="pilot20", ids=IDS, k=k, draws=draws, endpoints=sum(y[..., 0].size for y in end.values()),
                timing=timing, audit=audit, fidelity=fidel, auc=auc, selection=selection(end, picks, relations(), draws),
                picks={LABEL[c]: v for c, v in picks.items()})


def markdown(report):
    lines = [f"# R6-A · Pilot-20 · K={report['k']} · {report['endpoints']} endpoints", "",
             "JR/JA, LR/LA and QR/QA denote GPT-J, Llama and Qwen with ROME/AlphaEdit. "
             "Macro averages cells equally. A uses Phase 9 probes. B uses PREFIX and Sub4.",
             "", "## Gate 1 · Stride-4 fidelity", "",
             "Cosines are mean / median. Ratios are median predicted or native first norm over true norm. "
             "Zero denominators are excluded. Macro medians average cell medians."]

    def fmt(x):
        return "—" if x is None else f"{x:.5f}"

    def line(*xs):
        lines.append("|"+"|".join(map(str, xs))+"|")

    def header(*xs):
        lines.append("")
        line(*xs)
        line(*(["---"]*len(xs)))

    header("Cell", "cos3 LDS", "cos3 v1", "cos5 LDS", "cos5 v1", "ratio5 LDS", "ratio5 v1",
           "Raw row error", "Origin gate")
    for label, row in report["fidelity"].items():
        audit = report["audit"].get(label, {})
        line(label, *(" / ".join(fmt(row[k][s]) for s in ("mean", "median"))
                      for k in ("cos3_LDS", "cos3_v1", "cos5_LDS", "cos5_v1")),
             *(fmt(row[k]["median"]) for k in ("ratio5_LDS", "ratio5_v1")),
             *(f"{audit[k]:.3e}" if k in audit else "—" for k in ("raw_row_error", "parity")))
    lines += ["", "## Gate 1B · Common-support AUC", "",
              "Raw / layer-adjusted / pairs. Gen and Gen>0 use G at Eff=1 and Loc≥0.5. "
              "Loc uses L_soft at Eff=1. H uses H_exp at all placements. True k3/k5 are stride-only."]
    for scope, tables in report["auc"].items():
        for label, table in tables.items():
            header(scope+" · "+label, *AUC)
            for name, row in table.items():
                line(name, *(f"{fmt(x['raw'])} / {fmt(x['layer_adjusted'])} / {x['pairs']}" for x in row.values()))
    lines += ["", "## Gate 2 · All-L selection", "",
              f"{report['draws']} joint subject permutations. Population is off-diagonal H minus fixed H. "
              "Matching is selected H minus off-diagonal H. Swap p uses two-sided paired sign flips."]
    for label, table in report["selection"].items():
        header(label, *METRICS, "Population", "Matching", "Global p", "Within-Rel p", "Δ swapped", "Swap p")
        for name, row in table.items():
            line(name, *(fmt(row.get(k)) for k in (*METRICS, "population", "matching", "global_p",
                                                    "within_rel_p", "delta_swapped", "swap_flip_p")))
    lines += ["", "## Collection timing", "", "Both editors together. Total includes truth and audit, "
              "excludes shared setup and file I/O. K=4 reuses the original K=7 collection times and audit."]
    keys = ("jacobian_s", "rollout_s", "deploy_s", "truth_s", "audit_s", "total_s", "peak_mb", "backward_count")
    header("Model", "Pilot ID", *keys)
    for tag, rows in report["timing"].items():
        for i, r in rows.items():
            line(tag, i, *(fmt(r[k]) for k in keys))
    return "\n".join(lines)+"\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, choices=(4, run.K), default=run.K)
    args = parser.parse_args(argv)
    report = analyze(k=args.k)
    path = run.OUT/("report_r6.json" if args.k == run.K else "report_r6_k4.json")
    path.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    path.with_suffix(".md").write_text(markdown(report))
    print(path)


if __name__ == "__main__":
    main()
