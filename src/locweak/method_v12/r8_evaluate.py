"""R8-A CPU evaluation. Freeze all requested placements before the endpoint join."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from ..method_v9 import data
from . import r5_k1_evaluate as k1, r6_blind_evaluate as blind, r8_runner as run
from .adapters import swap_operator
from .evaluate import DRAWS, METRICS, SF
from .r2_probes import BACKGROUND
from .r5_rtep import adjacency
from .r6_blind_evaluate import CELLS, LABEL, fmt, paired_fields

PANELS = {p: k1.PANELS[p] for p in ("pilot20", "fresh20", "rep60", "dev80", "dev100")}
PRIMARY = "DSV-WikiA-raw"
KINDS = ("raw", "shrunk")
SWAPS = {f"DSV-Wiki{bank}-{kind}": f"DSV-Wiki{bank}-Swapped" + ("" if kind == "raw" else "-shrunk")
         for bank in run.banks.BANKS for kind in KINDS}


def dsv(phi, sigma, g, *, delivery=True, smooth=True):
    """One request and operator, in physical layer order. Undefined ratios stay missing."""
    phi, sigma, g = (np.asarray(x, float) for x in (phi, sigma, g))
    if sigma.ndim != 1 or phi.shape != (len(sigma), 3) or g.shape != sigma.shape:
        raise ValueError("Expected [L,3] PREFIX and [L] scale and gain")
    valid = np.isfinite(sigma) & (sigma > run.EPS) & np.isfinite(phi).all(-1) & np.isfinite(g)
    oriented = (np.sign(phi[:, :1]) * phi).min(-1)
    stability = np.divide(oriented, sigma, out=np.full_like(sigma, np.nan), where=valid)
    r = (np.abs(phi[:, 0]) if delivery else 1.) * stability * g
    # Preserve signed nominal values. The geometric mean requires nonnegative support.
    return adjacency(np.where(r >= 0, r, np.nan)) if smooth else r


def policies(phi, scales, m0, k7, k4):
    """G_T is the R6 mean sigmoid over the three PREFIX margins, without Sub4 drift."""
    gains = {t: blind.components(k7[blind.run.TIMES.index(t)], m0)[0] for t in blind.lds.STEPS}
    g = gains[10]
    scores = {f"DSV-{key}": dsv(phi, sigma, g) for key, sigma in scales.items()}
    for bank in run.banks.BANKS:
        key = f"Wiki{bank}"
        scores[f"DSV-{key}-NoDel"] = dsv(phi, scales[key+"-raw"], g, delivery=False)
    a = scales["WikiA-raw"]
    scores["DSV-WikiA-Nom"] = dsv(phi, a, g, smooth=False)
    scores["DSV-WikiA-NoG"] = dsv(phi, a, np.ones_like(g))
    for t, gt in gains.items():
        scores[f"DSV-WikiA-t{t}"] = dsv(phi, a, gt)
    g4 = blind.components(k4[blind.run.TIMES.index(10)], m0)[0]
    scores["DSV-WikiA-K4-t10"] = dsv(phi, a, g4)
    return scores


def winner(scores):
    valid = np.isfinite(scores)
    if not valid.any():
        raise ValueError("No valid DSV layer")
    return int(np.argmax(np.where(valid, scores, -np.inf)))


def margins(tag, ids):
    """Replay Pilot K=4 once per subject, even when evaluating all five panels."""
    pilot, other = blind.pilot, blind.run
    cases = [i for i in ids if i in pilot.IDS]
    result = {}
    if cases:
        stamp = pilot.stamp(tag)
        configs = [data.load_hparams(tag, e) for e in data.EDITORS]

        def replay(i):
            return blind.pilot_margins(pilot.OUT / tag / f"{i}.npz", stamp, configs)[0]

        with ThreadPoolExecutor(max_workers=4) as pool:
            result.update(zip(cases, pool.map(replay, cases), strict=True))
    for source, group in other.PANELS.items():
        if not set(group).intersection(ids):
            continue
        expected = other.stamp(tag, source)
        for i in group:
            if i in ids:
                result[i], _ = other.read(other.OUT / source / tag / f"{i}.npz", expected)
    return result


def gen3_scales(cell, ids):
    """Archived CAL20 context scales only. The original Gen3 uses 90/10 shrinkage."""
    tag, e = cell
    path = data.ROOT / f"results/phase11_method_v3/ros_verify/{tag}_{e}.jsonl"
    scales = {}
    for row in data.jsonl([path]):
        i = row["case_id"]
        if i not in ids:
            continue
        if (row["model"], row["editor"]) != cell or i in scales:
            raise ValueError(f"Invalid Gen3 record {cell}/{i}")
        scales[i] = np.array([row["layers"][str(l)]["sigma_gen3"]
                              for l in range(data.PHASE7_MODELS[tag].depth)], float)
    if set(scales) != set(ids):
        raise ValueError(f"Missing Gen3 records for {cell}")
    return scales


def archived(tag, ids):
    """Read R5 PREFIX controls and both Bg8 scales without reading outcomes."""
    stamps = {}
    identity = run.stamp(tag)["identity"]
    for i in ids:
        source = k1.SOURCES[i]
        fast = source == "rep60"
        base = k1.runner if fast else k1.runner.legacy
        if source not in stamps:
            stamps[source] = dict(base.stamp(tag, source), identity=identity)
        read = k1.runner.read if fast else k1.runner.read_legacy
        a, _ = read(base.OUT / source / tag / f"{i}.npz", stamps[source])
        raw = np.sqrt(a["psi_bg"].astype(float).var(-1).mean(-1))
        yield i, a, raw


def diagnostics(cache, rows):
    result = {}
    for name, bank in run.banks.BANKS.items():
        subjects = [s for s, _ in bank]
        counts = cache[f"bank_{name}_nonzero_entities"]
        first = cache[f"bank_{name}_variance0"]
        varying = cache[f"bank_{name}_varying_keys"]
        result[name] = dict(
            nonzero_entities=counts.tolist(), varying_keys=allowed_names(subjects, varying[0]),
            l0_nonzero_subjects=[allowed_names(subjects, x > run.EPS) for x in first[:, 0]],
            l0_excluded={}, l0_identically_zero={})
        for kind in KINDS:
            x = cache[f"sigma_{name}_{kind}"][rows, :, 0]
            result[name]["l0_excluded"][kind] = ((x <= run.EPS) | ~np.isfinite(x)).sum(0).tolist()
            result[name]["l0_identically_zero"][kind] = (x == 0).all(0).tolist()
    return result


def allowed_names(subjects, mask):
    return [s for s, keep in zip(subjects, mask, strict=True) if keep]


def freeze(panel, root):
    run.banks.audit_overlap()
    ids = PANELS[panel]
    rows = {i: run.IDS.index(i) for i in ids}
    picks = {c: {} for c in CELLS}
    caches = {}
    bg8_l0 = {}
    for tag in data.PHASE7_MODELS:
        cache = caches[tag] = run.read(root / "dev100" / f"{tag}.npz", tag)
        dynamic = margins(tag, ids)
        gen3 = [gen3_scales((tag, e), ids) for e in data.EDITORS]
        for i, old, raw in archived(tag, ids):
            if tag == "gpt-j-6b":
                bg8_l0[i] = old["psi_bg"][:, 0].astype(float).var(-1)
            m = dynamic[i]
            for j, e in enumerate(data.EDITORS):
                index = rows[i], j
                scales = {f"Wiki{name}-{kind}": cache[f"sigma_{name}_{kind}"][index]
                          for name in run.banks.BANKS for kind in KINDS}
                scales.update({"Bg8-raw": raw[j], "Bg8-shrunk": old["sigma_bg8"][j],
                               "Gen3": gen3[j][i]})
                scores = policies(cache["phi_pos"][index], scales, m["m0"],
                                  m["margins_k7"][j], m["margins_k4"][j])
                p = picks[tag, e][i] = {key: winner(x) for key, x in scores.items()}
                controls = k1.native_scores(old, j)
                for key in (k1.DROL, k1.W):
                    p[key] = controls[key].layer
                    if p[key] is None:
                        raise ValueError(f"Missing {key} placement for {tag}/{e}/{i}")
    for c in CELLS:
        other = c[0], swap_operator(c[1])
        refs = k1.baselines(c, ids)
        for i in ids:
            picks[c][i].update({ref: picks[other][i][key] for key, ref in SWAPS.items()})
            picks[c][i].update(refs[i])
    return picks, caches, bg8_l0


def agreement(picks, kind):
    differences = [abs(p[f"DSV-WikiA-{kind}"] - p[f"DSV-WikiB-{kind}"])
                   for cell in picks.values() for p in cell.values()]
    d = np.array(differences)
    return dict(n=len(d), exact=int((d == 0).sum()), within_one=int((d <= 1).sum()),
                exact_pct=float(100 * (d == 0).mean()), within_one_pct=float(100 * (d <= 1).mean()))


def split_comparison(ids, picks, end):
    """Dev-100 paired subject gains in the three disjoint source panels."""
    def h(name):
        return np.mean([end[c][np.arange(len(ids)), [picks[c][i][name] for i in ids], -1]
                        for c in CELLS], axis=0)

    fixed = h(SF)
    rows = {}
    for name in SWAPS:
        delta = h(name) - fixed
        rows[name] = {p: float(delta[[ids.index(i) for i in PANELS[p]]].mean())
                      for p in ("pilot20", "fresh20", "rep60")}
    return rows


def analyze(panel, frozen, draws=DRAWS):
    ids = PANELS[panel]
    all_picks, caches, bg8_l0 = frozen
    picks = {c: {i: all_picks[c][i] for i in ids} for c in CELLS}
    rows = [run.IDS.index(i) for i in ids]
    diagnostics_by_tag = {tag: diagnostics(cache, rows) for tag, cache in caches.items()}
    consistency = {kind: agreement(picks, kind) for kind in KINDS}
    bg = np.stack([bg8_l0[i] for i in ids])
    bg_counts = {s: (bg[:, :, j] > run.EPS).sum(0).tolist() for j, (s, _) in enumerate(BACKGROUND)}
    end = blind.endpoints(ids)
    tables, swaps = blind.selection(ids, picks, end, draws, swap_pairs=SWAPS)
    l0 = {name: {label: tables[label][name]["winner_histogram"][0] for label in ("JR", "JA")}
          for name in tables["macro"]}
    return dict(panel=panel, ids=ids, primary=PRIMARY, draws=draws, seeds=[42, 43],
                endpoints=sum(y[..., 0].size for y in end.values()), tables=tables, swapped=swaps,
                picks={LABEL[c]: p for c, p in picks.items()}, agreement=consistency,
                gptj_l0_picks=l0, bank_diagnostics=diagnostics_by_tag, request0=run.IDS[0],
                bg8_gptj_l0_nonzero_requests=bg_counts,
                split_delta_sf=split_comparison(ids, picks, end) if panel == "dev100" else {})


def markdown(report):
    lines = [f"# R8-A · {report['panel']} · {report['endpoints']} endpoints", "",
             "WikiA and WikiB use 24 entities each. Raw scales use within-entity variance. "
             "Shrunk scales mix 90% projected and 10% isotropic variance. Gen3 uses its archived shrunk scale. "
             "Unqualified Wiki controls use raw scales. All DSV variants share the R8 PREFIX couplings. "
             "Nonfinite scales and σ ≤ 1e-12 break adjacency. Ties select the lowest valid physical layer.", "",
             "G is the mean sigmoid of the three PREFIX margins at t=10 with K=7 unless specified. "
             "Pilot K=4 replays the frozen R6 origin. J, L, Q denote GPT-J, Llama and Qwen. "
             "R and A denote ROME and AlphaEdit. Random averages all physical layers.", "",
             f"Paired inference uses {report['draws']} subject draws and seeds 42 and 43. "
             "CIs use bootstrap percentiles. Sign flips are two-sided and permutations one-sided. "
             "Leave-3 removes the three largest absolute differences. Leave-positive removes up to three "
             "largest gains. Matching compares H with off-diagonal assignments. Population compares those "
             "assignments with Strong-Fixed. Within-relation tests omit singletons."]

    def line(*xs):
        lines.append("|" + "|".join(map(str, xs)) + "|")

    def header(*xs):
        lines.append("")
        line(*xs)
        line(*(["---"] * len(xs)))

    if report["split_delta_sf"]:
        lines += ["", "## Dev-100 bank comparison", "",
                  "Read each variant against H ≥ 0.675, flip p < 0.01 and positive gains on all three splits."]
        header("Method", "H", "Δ SF", "Flip p", "Pilot Δ SF", "Fresh Δ SF", "Rep Δ SF")
        for name, splits in report["split_delta_sf"].items():
            row = report["tables"]["macro"][name]
            paired = row["contrasts"][SF]
            line(name, *map(fmt, (row["H_emp"], paired["delta_H"], paired["p_sign_flip"], *splits.values())))
    lines += ["", "## Bank agreement"]
    header("Scale", "Requests", "Same layer", "Within ±1")
    for kind, a in report["agreement"].items():
        line(kind, a["n"], f"{a['exact']} ({a['exact_pct']:.2f}%)",
             f"{a['within_one']} ({a['within_one_pct']:.2f}%)")
    lines += ["", "## Layer zero", "",
              f"Projected entity counts use raw variance > 1e-12 on Dev-100 request 0 "
              f"({report['request0']}). Exclusions cover this panel. Counts run from layer 0 upward."]
    header("Model", "Bank", "Editor", "L0 varying keys", "L0 nonzero entities", "L0 excluded raw / shrunk",
           "L0 all exactly zero raw / shrunk", "Nonzero entity counts by layer")
    for tag, banks in report["bank_diagnostics"].items():
        for name, diag in banks.items():
            for j, e in enumerate(data.EDITORS):
                line(tag, name, e, ", ".join(diag["varying_keys"]) or "none",
                     ", ".join(diag["l0_nonzero_subjects"][j]) or "none",
                     " / ".join(str(diag["l0_excluded"][k][j]) for k in KINDS),
                     " / ".join(str(diag["l0_identically_zero"][k][j]) for k in KINDS),
                     ", ".join(map(str, diag["nonzero_entities"][j])))
    header("Bg8 entity", "JR requests with L0 variance > 1e-12", "JA requests with L0 variance > 1e-12")
    for subject, counts in report["bg8_gptj_l0_nonzero_requests"].items():
        line(subject, *counts)
    header("GPT-J L0 picks", "JR", "JA")
    for name, counts in report["gptj_l0_picks"].items():
        line(name, *(f"{counts[k]:.5g}" for k in ("JR", "JA")))
    lines += ["", "## Operator contrasts"]
    cols = ("95% CI", "Flip p", "Leave-3", "Leave-positive")
    header("Method", "Cells", "Δ vs swapped", *cols)
    for name, groups in report["swapped"].items():
        for label, row in groups.items():
            line(name, label, *paired_fields(row))
    for label in ("macro", "non-LA", *LABEL.values()):
        lines += ["", f"## {label}"]
        table = report["tables"][label]
        header("Method", *METRICS, "Δ vs SF", *cols)
        for name, row in table.items():
            line(name, *(fmt(row[k]) for k in METRICS), *paired_fields(row["contrasts"][SF]))
        header("Method", "Population", "Matching", "Global p", "Within-Rel p", "Winner histogram from layer 0")
        for name, row in table.items():
            line(name, *map(fmt, (row["population"], row["matching"], row["global_swap"]["p_permutation"],
                                  row["within_relation"]["p_permutation"])),
                 ", ".join(f"{x:.5g}" for x in row["winner_histogram"]))
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", choices=(*PANELS, "all"), default="all")
    parser.add_argument("--out", type=Path, default=run.OUT)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    all_panels = args.panel == "all"
    frozen = freeze("dev100" if all_panels else args.panel, args.out)
    for panel in PANELS if all_panels else [args.panel]:
        report = analyze(panel, frozen)
        path = args.out / panel / "report_r8.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
        path.with_suffix(".md").write_text(markdown(report))
        print(path)
        for name in SWAPS:
            row = report["tables"]["macro"][name]
            delta, ci, flip, *_ = paired_fields(row["contrasts"][SF])
            print(f"{name} H={fmt(row['H_emp'])} Δ SF={delta} 95% CI=[{ci}] Flip p={flip}", flush=True)


if __name__ == "__main__":
    main()
