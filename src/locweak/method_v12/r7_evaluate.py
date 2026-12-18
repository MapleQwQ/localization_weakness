"""CPU Pilot-20 falsification. Freeze all physical-layer decisions before endpoints."""
from collections import defaultdict
import json

import numpy as np
from scipy.special import expit

from . import r6_evaluate as pilot, r7_runner as run
from .adapters import swap_operator
from .r5_rtep import adjacency

IDS, CELLS, LABEL = pilot.IDS, pilot.CELLS, pilot.LABEL
SF = "Strong-Fixed"
LINEAR = "LDS-SFT-t10"
SUBSETS = {LABEL[c]: [j] for j, c in enumerate(CELLS)}
SUBSETS["macro"] = list(range(len(CELLS)))
SUBSETS["non-LA"] = [j for j, c in enumerate(CELLS) if LABEL[c] != "LA"]
B_KINDS = ["edit", "gp1", "gp2"] + ["contrasts"] * 4


def components(m, base):
    """Frozen R6-B PREFIX and two-sided Sub4 drift, in float64."""
    m, base = np.asarray(m, float), np.asarray(base, float)
    g = expit(m[:, :3]).mean(-1)
    rms = np.sqrt(np.square(m[:, 3:] - base[3:]).mean(-1))
    dm = np.maximum(m[:, :3] - base[:3], 0).mean(-1)
    return g, rms, dm


def policies(linear, nt, kinds, editor):
    """AUC uses Phase 9 task components. B deployment rules use all three PREFIX rows."""
    scores, picks = {}, {}
    base = nt["m0_pos"][:-8].astype(float)
    lin_base = linear["m0"]
    lin = linear["margins"][editor]
    g, rms, _ = components(lin[run.STEPS.index(10), :, -7:], lin_base[-7:])
    picks[LINEAR] = int(np.argmax(adjacency(g / (1+rms))))
    for k, step in enumerate(run.STEPS):
        m = nt["nl_margins"][editor, k, :, :-8].astype(float)
        variants = {}
        for regime, labels, sl in (("B", B_KINDS, slice(-7, None)),
                                   ("A", kinds, slice(None, -7))):
            key = f"{regime}-t{step}"
            linear_u = pilot.utilities(labels, lin[k, :, sl], lin_base[sl])
            u = pilot.utilities(labels, m[:, sl], base[sl])
            for method, utility in (("LDS", linear_u), ("LDS-NT", u)):
                scores[f"{method}/{key}"] = {metric: utility[name] for metric, name in pilot.AUC.items()}
            variants["EU-"+regime] = u["H_exp"]
            # Also expose the plain harmonic G variant with the same Phase 9 floor.
            variants["EU-G-"+regime] = 3 / sum(1/np.maximum(u[x], 1e-4)
                                                for x in ("E_soft", "G", "L_soft"))
        g, rms, dm = components(m[:, -7:], base[-7:])
        sub, bg = (nt[f"nl_{group}_kl"][editor, k].mean(-1, dtype=float) for group in ("sub", "bg"))
        scores[f"Sub4-KL/t{step}"] = {"Loc": -sub}
        scores[f"Bg8-KL/t{step}"] = {"Loc": -bg}
        variants.update({
            "KL-Exp": g * np.exp(-sub),
            "KL-Inv": g / (1+sub),
            "KL-Bg8": g * np.exp(-sub-bg),
            "SFT": g / (1+rms),
            "SFT-Exp": g * np.exp(-rms),
            "Sel": g * np.divide(dm, dm+rms, out=np.zeros_like(g), where=dm+rms > 0),
        })
        for name, x in variants.items():
            if not np.isfinite(x).all():
                raise ValueError(f"Incomplete All-L support for {name}")
            for suffix, values in (("", x), ("-Adj", adjacency(x))):
                picks[f"NT-{name}{suffix}-t{step}"] = int(np.argmax(values))
    return picks, scores


def freeze(root):
    picks, scores = {c: {} for c in CELLS}, {c: [] for c in CELLS}
    timing, audit = {}, {}
    for tag in run.PHASE7_MODELS:
        expected = run.stamp(tag)
        timing[tag] = {}
        for case in IDS:
            nt, meta = run.read(root / tag / f"{case}.npz", expected)
            linear, parent = run.source(tag, case, expected)
            if any(meta[key] != parent[key] for key in ("kinds", "sub4")):
                raise ValueError(f"R6/R7 probe mismatch {tag}/{case}")
            if case == IDS[0]:
                audit[tag] = meta["audit"]
            times = parent["timing"]
            timing[tag][case] = dict(**meta["timing"], setup=meta["setup"],
                                     jacobian_s=times["jacobian_s"], rollout_s=times["rollout_s"],
                                     m0_max_error=float(abs(nt["m0_pos"][:-8]-linear["m0"]).max()))
            for j, e in enumerate(run.EDITORS):
                picks[tag, e][case], row = policies(linear, nt, meta["kinds"], j)
                scores[tag, e].append(row)
    controls = pilot.controls()
    for c, rows in scores.items():
        for case in IDS:
            picks[c][case].update(controls[c][case])
        scores[c] = {name: {key: np.stack([r[name][key] for r in rows]) for key in metrics}
                     for name, metrics in rows[0].items()}
    return picks, scores, timing, audit


def discrimination(end, scores):
    tables = {}
    for c, y in end.items():
        eff, gen, loc, _, h = np.moveaxis(y, -1, 0)
        eligible = eff == 1
        transfer = eligible & (loc >= .5)
        outcomes = {"Gen": (gen, transfer), "Gen>0": ((gen > 0).astype(float), transfer),
                    "Loc": (loc, eligible), "H": (h, np.ones_like(h, bool))}
        tables[LABEL[c]] = {name: {key: pilot.pair_auc(x, *outcomes[key]) for key, x in row.items()}
                            for name, row in scores[c].items()}
    for label in ("macro", "non-LA"):
        cells = [tables[LABEL[CELLS[j]]] for j in SUBSETS[label]]
        tables[label] = {
            name: {metric: {key: fn(t[name][metric][key] for t in cells) for key, fn in
                            (("raw", pilot.average), ("layer_adjusted", pilot.average),
                             ("pairs", sum), ("subjects", sum))}
                   for metric in row} for name, row in cells[0].items()}
    return tables


def selection(end, picks, relations, draws):
    """Same subject resamples across editors, models, rules and physical layers."""
    n = len(IDS)
    groups = defaultdict(list)
    for i, rel in enumerate(relations):
        groups[rel].append(i)
    perms = [pilot.assignments([list(range(n))], n, draws, 42),
             pilot.assignments(groups.values(), n, draws, 43)]
    counts = np.random.default_rng(42).multinomial(n, np.full(n, 1/n), size=draws)
    signs = np.random.default_rng(43).choice([-1, 1], size=(draws, n))
    subjects = np.arange(n)
    tables = {label: {} for label in SUBSETS}

    def layers(c, name):
        choices = [picks[c][i][name] for i in IDS]
        if any(type(l) is not int or not 0 <= l < end[c].shape[1] for l in choices):
            raise ValueError(f"Invalid placement {c}/{name}")
        return choices

    def flip(diff):
        null = np.einsum("dn,n->d", signs, diff)
        return (1+int((abs(null) >= abs(diff.sum())-1e-12).sum()))/(draws+1)

    fixed = np.stack([end[c][subjects, layers(c, SF), -1] for c in CELLS])
    for name in picks[CELLS[0]][IDS[0]]:
        chosen = {c: layers(c, name) for c in CELLS}
        values = np.stack([end[c][subjects, chosen[c]] for c in CELLS])
        swapped = np.stack([end[tag, e][subjects, chosen[tag, swap_operator(e)], -1]
                            for tag, e in CELLS])
        cross = np.stack([end[c][:, chosen[c], -1] for c in CELLS])
        gaps = values[:, :, -1, None] - cross
        nulls = [gaps[:, subjects, p].sum(-1) for p in perms]
        for label, ix in SUBSETS.items():
            row = dict(zip((*pilot.METRICS[:-1], "H_emp"), values[ix].mean((0, 1)).tolist(), strict=True))
            matrix = cross[ix].mean(0)
            background = float((matrix.sum()-matrix.trace()) / (n*(n-1)))
            delta = (values[ix, :, -1] - fixed[ix]).mean(0)
            swap_delta = (values[ix, :, -1] - swapped[ix]).mean(0)

            p, within = [(1+int((x[ix].mean(0) <= 1e-12).sum()))/(draws+1) for x in nulls]
            boot = np.einsum("dn,n->d", counts, delta) / n
            row.update(delta_sf=float(delta.mean()), ci95=np.percentile(boot, [2.5, 97.5]).tolist(),
                       flip_p=flip(delta), population=background-float(fixed[ix].mean()),
                       matching=row["H_emp"]-background, global_p=p,
                       within_rel_p=within if len(groups) < n else None, swapped=float(swapped[ix].mean()),
                       delta_swapped=float(swap_delta.mean()), swap_flip_p=flip(swap_delta))
            tables[label][name] = row
    return tables


def latency(timing):
    """Amortize setup per prepared request. Never charge truth trajectories or audits."""
    summary = {}
    for tag, rows in timing.items():
        for name, cases in (("B-first", [IDS[0]]), ("full-first", [IDS[0]]), ("full-all", IDS)):
            records = [rows[i] for i in cases]
            batches = [r["B" if name == "B-first" else "full"] for r in records]
            dual = pilot.average(r["setup"]["dual_s"]/r["setup"]["requests"] for r in records)
            forecast = pilot.average(r["jacobian_s"]+r["rollout_s"] for r in records)
            transport = pilot.average(x["total_s"] for x in batches)
            summary[f"{tag}/{name}"] = dict(
                n=len(cases), probes=pilot.average(x["probes"] for x in batches),
                base_s=pilot.average(x["base_s"] for x in batches),
                suffix_s=pilot.average(x["suffix_s"] for x in batches), transport_s=transport,
                dual_s=dual, cached_stage_s=transport+dual, forecast_s=forecast,
                estimated_total_s=transport+dual+forecast, peak_mb=max(x["peak_mb"] for x in batches),
                setup_peak_mb=max(r["setup"]["peak_mb"] for r in records),
                m0_max_error=max(r["m0_max_error"] for r in records))
    return summary


def analyze(root=run.OUT, draws=pilot.DRAWS):
    picks, scores, timing, audit = freeze(root)
    end = pilot.endpoints()
    return dict(panel="pilot20", ids=IDS, steps=run.STEPS, draws=draws, seeds=[42, 43],
                endpoints=sum(y[..., 0].size for y in end.values()),
                auc=discrimination(end, scores), selection=selection(end, picks, pilot.relations(), draws),
                picks={LABEL[c]: rows for c, rows in picks.items()}, timing=timing,
                latency=latency(timing), audit=audit)


def markdown(report):
    lines = [f"# R7-A · Pilot-20 · All-L · {report['endpoints']} endpoints", "",
             "JR/JA, LR/LA and QR/QA denote GPT-J, Llama and Qwen with ROME/AlphaEdit. "
             "Macro weights cells equally. A uses Phase 9 probes. B uses PREFIX and Sub4.",
             "", "## Within-request pair AUC", "",
             "Raw / layer-adjusted / unequal pairs. Adjustments subtract layer means before conditioning. "
             "Gen and Gen>0 use Phase 9 G at Eff=1 and Loc≥0.5. Loc uses L_soft or negative mean "
             "forward KL at Eff=1. H uses H_exp on all layers. Ties count half."]

    def fmt(x):
        return "—" if x is None else f"{x:.5f}"

    def line(*xs):
        lines.append("|"+"|".join(map(str, xs))+"|")

    def header(*xs):
        lines.append("")
        line(*xs)
        line(*(["---"]*len(xs)))

    def auc(row):
        return f"{fmt(row['raw'])} / {fmt(row['layer_adjusted'])} / {row['pairs']}"

    for label, table in report["auc"].items():
        header(label, "Metric", "Linear LDS", "LDS-NT")
        for step in report["steps"]:
            for regime in ("B", "A"):
                key = f"{regime}-t{step}"
                for metric in pilot.AUC:
                    line(key, metric, auc(table["LDS/"+key][metric]), auc(table["LDS-NT/"+key][metric]))
            for group in ("Sub4", "Bg8"):
                line(f"{group}-KL/t{step}", "Loc", "—", auc(table[f"{group}-KL/t{step}"]["Loc"]))
    lines += ["", "## All-L selection", "",
              "EU uses Phase 9 H_exp with U_G. EU-G substitutes G. Other NT rules use the mean sigmoid "
              "of all three PREFIX margins. KL-Exp and KL-Inv use mean Sub4 KL. KL-Bg8 adds mean Bg8 KL "
              "in the exponent. SFT uses reciprocal and SFT-Exp exponential attenuation by RMS Sub4 drift. "
              "Sub4 gaps use each forward's top two logits. Sel uses mean positive PREFIX margin gain "
              "divided by gain plus drift, with 0/0 set to zero. Adj applies R5 physical adjacency. "
              "Linear LDS-SFT-t10 includes adjacency. Ties choose the lowest layer.", "",
              f"{report['draws']} subject draws with seeds 42 and 43. CIs bootstrap Δ vs Strong-Fixed. "
              "Flip tests are paired and two-sided. Global and within-relation assignment tests are "
              "one-sided. Population is off-diagonal H minus fixed H. Matching is selected H minus "
              "off-diagonal H. Swapped uses the other editor’s placement for the same request and model."]
    tables = report["selection"]
    header("Method", "H_emp", *LABEL.values(), "Swapped", "Δ swapped", "Swap p",
           "non-LA swapped", "non-LA Δ", "non-LA p")
    for name, row in tables["macro"].items():
        line(name, fmt(row["H_emp"]), *(fmt(tables[k][name]["H_emp"]) for k in LABEL.values()),
             *(fmt(tables[k][name][v]) for k in ("macro", "non-LA")
               for v in ("swapped", "delta_swapped", "swap_flip_p")))
    for label in ("macro", "non-LA", *LABEL.values()):
        header(label, "H_emp", "Δ SF", "95% CI", "Flip p", "Pop", "Match", "Global p",
               "Within-Rel p", "Eff", "Gen", "Loc", "KR", "Swapped", "Δ swapped", "Swap p")
        for name, row in tables[label].items():
            line(name, fmt(row["H_emp"]), fmt(row["delta_sf"]), ", ".join(map(fmt, row["ci95"])),
                 *(fmt(row[k]) for k in ("flip_p", "population", "matching", "global_p", "within_rel_p",
                                         "Eff", "Gen", "Loc", "KR", "swapped", "delta_swapped", "swap_flip_p")))
    lines += ["", "## Latency and peak allocated memory", "",
              "Seconds per request for both editors and five checkpoints. B-first and full-first use "
              "the same request. Full-all averages all requests. Transport includes tokenization, base "
              "and suffix scoring. Cached stage adds amortized dual preparation. Estimated total also "
              "adds archived R6 Jacobian and rollout times. Model loading, file I/O, audits and truth "
              "trajectories are excluded. Peaks are maxima in MiB. m0 error compares R6 and R7 base margins."]
    header("Model/batch", *next(iter(report["latency"].values())))
    for key, row in report["latency"].items():
        line(key, *map(fmt, row.values()))
    header("First request", "Editor", "Layer", "Step", "Max logit error", "Max margin error", "Tolerance")
    for tag, rows in report["audit"].items():
        for r in rows:
            line(tag, r["editor"], r["layer"], r["step"], fmt(r["max_logit_error"]),
                 fmt(r["max_margin_error"]), fmt(r["tolerance"]))
    return "\n".join(lines)+"\n"


def main():
    report = analyze()
    path = run.OUT / "report_r7.json"
    path.write_text(json.dumps(report, allow_nan=False, indent=2)+"\n")
    path.with_suffix(".md").write_text(markdown(report))
    print(path)


if __name__ == "__main__":
    main()
