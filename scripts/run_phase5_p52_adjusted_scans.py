#!/usr/bin/env python3
"""Adjusted-ROME all-layer factual scans and conditional matching inference."""
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
import random

import numpy as np

import run_phase5_p51_fidal as p51
from locweak.editors import ROMEEditor
from locweak.locators import WitnessedSmoothFPERLocator
from locweak.metrics import compute_top_k_hit_adjusted
from locweak.phase1 import Journal, read_rows
from locweak.phase4_utils import fingerprint, freeze, lock


CT, WILKE, HALF = "Adapted ROME-CT", "WilKE", "WilKE-Half"
OLD, NEW = "FiDAL (5, 0.1) down@1", "FiDAL (60, 1e-4) down@1"
SMOOTH, WITNESS = "Smooth F-PER", "Witnessed Smooth F-PER"
PRIMARY = (CT, WILKE, HALF, OLD, NEW, SMOOTH, WITNESS)
H = p51.H


@lru_cache(maxsize=8)
def derangements(n):
    """Preserve the Phase 1.5 shuffle stream, including rejected draws."""
    rng = random.Random(42)
    draws = []
    for _ in range(1000):
        perm = list(range(n))
        while any(i == j for i, j in enumerate(perm)):
            rng.shuffle(perm)
        draws.append(perm)
    return np.asarray(draws)


def matching_matrix(ids, picks, h):
    """D[i,j] is the benefit on recipient i of its own vs donor j's choice."""
    crossed = np.asarray([[h[i][picks[j]] for j in ids] for i in ids], dtype=float)
    return crossed.diagonal()[:, None] - crossed


def finite_means(x, axis):
    valid = np.isfinite(x)
    count = valid.sum(axis=axis)
    return np.divide(np.nansum(x, axis=axis), count, where=count > 0,
                     out=np.full(count.shape, np.nan))


def permutation_values(d):
    n = len(d)
    if n < 2:
        return np.full(1000, np.nan), 0.
    values = d[np.arange(n), derangements(n)]
    return finite_means(values, 1), float(np.isfinite(values).mean())


def interval(values, quantiles):
    finite = values[np.isfinite(values)]
    return np.quantile(finite, quantiles).tolist() if len(finite) else None


def donor_means(d):
    """Average over the other sampled positions, then over usable recipients."""
    offdiag = d.copy()
    np.einsum("...ii->...i", offdiag)[...] = np.nan
    return finite_means(finite_means(offdiag, -1), -1)


def boot_donors(d, other=None):
    n = len(d)
    rng = np.random.default_rng(42)
    samples = []
    for _ in range(20):
        idx = rng.integers(n, size=(500, n))
        selection = (idx[:, :, None], idx[:, None, :])
        value = donor_means(d[selection])
        if other is not None:
            value -= donor_means(other[selection])
        samples.append(value)
    return np.concatenate(samples)


def matching(d):
    n = len(d)
    vals, coverage = permutation_values(d)
    result = dict(n=n, coverage=coverage, usable_pairs=round(coverage * n * 1000),
                  mean_delta_swap=None, permutation_range95=None, analytic=None,
                  ci95=None, ci90=None, equivalent=None, p=None)
    vals = np.sort(vals[np.isfinite(vals)])
    if not len(vals):
        return result
    # Historical lower/upper order statistics, not a sampling confidence interval.
    result.update(mean_delta_swap=float(vals.mean()),
                  permutation_range95=[float(vals[int(q*len(vals))]) for q in (.025, .975)],
                  analytic=float(donor_means(d)))
    boots = boot_donors(d)
    result["ci95"] = interval(boots, (.025, .975))
    result["ci90"] = interval(boots, (.05, .95))
    lo, hi = result["ci90"]
    result["equivalent"] = -.02 < lo and hi < .02

    # Positive matching alternative. Include the observed identity once;
    # draw 9,999 ordinary permutations (fixed points are allowed).
    rng = np.random.default_rng(42)
    perms = rng.permuted(np.tile(np.arange(n), (9999, 1)), axis=1)
    null = finite_means(d[np.arange(n), perms], 1)
    usable = null[np.isfinite(null)]
    result["p"] = (int(np.count_nonzero(usable <= 1e-14)) + 1) / (len(usable) + 1)
    result["null_draws_including_identity"] = len(usable) + 1
    return result


def paired_editor(d, unadjusted):
    adj, _ = permutation_values(d)
    plain, _ = permutation_values(unadjusted)
    delta = adj - plain
    valid = delta[np.isfinite(delta)]
    return dict(n=len(d), delta_swap=float(valid.mean()) if len(valid) else None,
                permutation_range95=interval(delta, (.025, .975)),
                ci95=interval(boot_donors(d, unadjusted), (.025, .975)) if len(valid) else None)


def no_edit(metrics):
    """W0 abstention on this recipient; propagate undefined panel denominators."""
    return {k: None if v is None else 0. for k, v in metrics.items()}


def selection_report(ids, picks, matrix, depth):
    h = {i: {l: row[H] for l, row in matrix[i].items()} for i in ids}
    valid = [i for i in ids if all(v is not None for v in h[i].values())]
    metrics, hits = [], []
    for i in ids:
        layer = picks[i]
        baseline = no_edit(matrix[i][0])
        m = baseline if layer is None else matrix[i][layer]
        metrics.append(m)
        hit = compute_top_k_hit_adjusted(layer, h[i])
        if layer is None and i in valid:
            best = max(h[i].values())
            hit = (0., 0., 0. if best > 0 else None, best - baseline[H])
        hits.append(hit)
        h[i][None] = baseline[H]
    full = matching_matrix(ids, picks, h)
    complete = matching_matrix(valid, picks, h) if valid else np.empty((0, 0))
    valid_stats = matching(complete)
    valid_stats["by_subject"] = {}
    if len(valid) > 1:
        for i in valid:
            own = h[i][picks[i]]
            donor = sum(h[i][picks[j]] for j in valid if j != i) / (len(valid) - 1)
            valid_stats["by_subject"][i] = dict(layer=picks[i], own_H=own, donor_mean_H=donor, delta=own-donor)
    valid_stats["donor_mean_H"] = p51.average(v["donor_mean_H"] for v in valid_stats["by_subject"].values())
    return dict(**p51.layer_summary(picks.values(), depth), outcomes=p51.outcomes(metrics),
                **{k: p51.average(v) for k, v in zip(("R", "T", "P", "oracle_gap"), zip(*hits))},
                historical=matching(full), complete=valid_stats,
                valid_subjects=valid), (full, complete)


def scan(c, runner, ids, cache):
    for i in ids:
        req = c.requests[i]
        # ROME reads identical W0 activations at every layer. Build this small
        # cache only if the request still has missing full endpoints.
        missing = [l for l in range(c.depth) if cache.key(i, l) not in cache.log.rows]
        if missing:
            w0 = runner.editor.w0_cache(runner.model, runner.tokenizer, req, missing)
            req = replace(req, metadata={**req.metadata, "_w0_rome_cache": w0})
        for layer in range(c.depth):
            cache.get(i, layer, lambda: p51.adjusted_endpoint(runner, req, layer))


def read_picks(c, ids, p51_dir):
    dev = p51.cohort(c.archive, c.tag, "dev_factual")
    if any(fingerprint(dev.base["requests"][i]) != fingerprint(c.base["requests"][i]) for i in ids):
        raise ValueError("W0 locators and scan requests differ")
    folder = Path("results/phase1/controlled") / c.group
    locations = {(r["case_id"], r["method"]): r for r in p51.pinned(c.archive, folder / "locators.jsonl")}
    prior = p51.prior_fidal(dev)
    out = p51_dir / dev.name / c.tag
    if p51.assets.read_json(out / "identity.json") != dev.identity():
        raise ValueError("Published FiDAL results have a different cohort identity")
    published = p51.profiles(dev, ids, out)[60, p51.PUBLISHED]
    by_case = {}
    for i in ids:
        wilke = locations[i, "WilKE"]
        align = {int(l): v for l, v in wilke["metadata"]["per_layer_alignment"].items()}
        if set(align) != set(range(c.depth)):
            raise ValueError("Incomplete WilKE W0 profile")
        picks = {CT: locations[i, "ROME-CT"]["selected_layers"][0], WILKE: wilke["selected_layers"][0],
                 HALF: min(range(c.depth//2), key=lambda l: (align[l], l)),
                 OLD: prior[i]["eq4_picks"]["down@1"], NEW: published[i]["eq4_picks"]["down@1"],
                 "Fixed": c.fixed}
        for agg in ("all@1", "layer-sum"):
            picks[f"FiDAL (60, 1e-4) {agg}"] = published[i]["eq4_picks"][agg]
        by_case[i] = picks
    return by_case


class CheckedROMEEditor(ROMEEditor):
    @contextmanager
    def edit(self, *args, **kwargs):
        with super().edit(*args, **kwargs) as record:
            yield record
        if not record.weight_restored:
            raise RuntimeError("Candidate probe did not restore W0")


def selectors(c, get_runner, ids, out, p51_dir):
    picks = read_picks(c, ids, p51_dir)
    log = Journal(out / "selectors.jsonl", "case_id", "solver")
    modes = ("adjusted", "plain") if c.tag == p51.TAGS[0] else ("adjusted",)
    bank = None
    for mode in modes:
        for i in ids:
            if (i, mode) in log.rows:
                if any(log.rows[i, mode]["picks"][k] != v for k, v in picks[i].items()):
                    raise ValueError("Cached W0 selector picks changed")
                continue
            runner = get_runner()
            if bank is None:
                bank = p51.b2.bank_for(runner)
            hp = runner.rome if mode == "adjusted" else replace(
                runner.rome, mom2_adjustment=False, mom2_ridge=.0001, proxy_mom2_cache=None
            )
            # One witnessed pass also gives the exact Smooth winner or abstention.
            locator = WitnessedSmoothFPERLocator(CheckedROMEEditor(hp), bank, kl_chunk_size=12)
            result = runner._locate(c.requests[i], WITNESS, locator=locator)
            meta = result.metadata
            selected = next(iter(result.selected_layers), None)
            smooth = None if meta["abstained"] else meta["smooth_top1"]
            log.put(dict(case_id=i, solver=mode, picks={**picks[i], SMOOTH: smooth, WITNESS: selected},
                         bank=bank.metadata, probe=meta, weight_restored=True))
    wlog = Journal(out / "wilke_adjusted.jsonl", "case_id")
    for i in ids:
        if (i,) in wlog.rows:
            continue
        runner = get_runner()
        result = runner._locate(c.requests[i], WILKE, seed=42)
        align = {int(l): float(v) for l, v in result.metadata["per_layer_alignment"].items()}
        if set(align) != set(range(c.depth)):
            raise ValueError("Incomplete adjusted WilKE profile")
        wlog.put(dict(case_id=i, wilke=int(result.selected_layers[0]),
                      wilke_half=min(range(c.depth // 2), key=lambda l: (align[l], l)),
                      per_layer_alignment=align,
                      trial_rome_config=result.metadata.get("trial_rome_config"),
                      trial_weights_restored=bool(result.metadata.get("trial_weights_restored"))))


def oracle(matrix, ids):
    picks = {}
    for i in ids:
        valid = [l for l, row in matrix[i].items() if row[H] is not None]
        picks[i] = max(valid, key=lambda l: (matrix[i][l][H], -l), default=None)
    return picks


def analyze(c, ids, cache, out):
    adj = {i: {l: cache.get(i, l)["metrics"] for l in range(c.depth)} for i in ids}
    for i in ids:
        valid = any(m["correct"] for m in c.base["cases"][i]["locality"])
        if any((row[H] is not None) != valid for row in adj[i].values()):
            raise ValueError(f"Adjusted H availability disagrees with the W0 locality mask: {i}")
    plain = p51.scan_rows(c, ids)[1] if c.tag == p51.TAGS[0] else None
    selections = {(r["case_id"], r["solver"]): dict(r["picks"]) for r in read_rows(out / "selectors.jsonl")}
    wpath = out / "wilke_adjusted.jsonl"
    if not wpath.exists():
        raise ValueError(f"Missing required solver-matched adjusted WilKE journal: {wpath}")
    wrows = {}
    for r in read_rows(wpath):
        cid = r["case_id"]
        if cid in wrows:
            raise ValueError(f"Duplicate adjusted WilKE record for case_id={cid}")
        if r.get("trial_weights_restored") is not True:
            raise ValueError(f"Adjusted WilKE record did not restore weights for case_id={cid}")
        cfg = r.get("trial_rome_config") or {}
        if (
            cfg.get("mom2_adjustment") is not True
            or cfg.get("mom2_ridge") != 0.01
            or cfg.get("v_num_grad_steps") != 5
        ):
            raise ValueError(f"Adjusted WilKE solver config mismatch for case_id={cid}: {cfg}")
        align = {int(l): float(v) for l, v in (r.get("per_layer_alignment") or {}).items()}
        if set(align) != set(range(c.depth)) or not all(np.isfinite(v) for v in align.values()):
            raise ValueError(f"Incomplete or non-finite adjusted WilKE alignment profile for case_id={cid}")
        w_pick = min(range(c.depth), key=lambda l: (align[l], l))
        h_pick = min(range(c.depth // 2), key=lambda l: (align[l], l))
        raw_w, raw_h = r.get("wilke"), r.get("wilke_half")
        if (
            not isinstance(raw_w, int)
            or isinstance(raw_w, bool)
            or not isinstance(raw_h, int)
            or isinstance(raw_h, bool)
            or raw_w != w_pick
            or raw_h != h_pick
        ):
            raise ValueError(f"Adjusted WilKE pick disagrees with alignment profile for case_id={cid}")
        wrows[cid] = (w_pick, h_pick)
    missing_w = [i for i in ids if i not in wrows]
    if missing_w:
        raise ValueError(f"Missing adjusted WilKE records for {len(missing_w)} case_ids: {missing_w[:5]}")
    for i in ids:
        selections[i, "adjusted"][WILKE], selections[i, "adjusted"][HALF] = wrows[i]
    rows = {}
    methods = [*PRIMARY, "FiDAL (60, 1e-4) all@1", "FiDAL (60, 1e-4) layer-sum", "Fixed", "Oracle"]
    for method in methods:
        def picks(matrix, mode):
            if method == "Oracle":
                return oracle(matrix, ids)
            return {i: selections[i, mode][method] for i in ids}

        row, adjusted_ds = selection_report(ids, picks(adj, "adjusted"), adj, c.depth)
        rows[method] = row
        if plain is not None:
            reference, plain_ds = selection_report(ids, picks(plain, "plain"), plain, c.depth)
            if reference["valid_subjects"] != row["valid_subjects"]:
                raise ValueError("Paired editor comparison has different valid subjects")
            row["unadjusted"] = reference
            row["adjusted_minus_unadjusted"] = {
                name: paired_editor(a, b) for name, a, b in zip(("historical", "complete"), adjusted_ds, plain_ds)
            }
    for population in ("historical", "complete"):
        p51.holm([rows[name][population] for name in PRIMARY])
        fixed = rows["Fixed"][population]["mean_delta_swap"]
        if fixed is not None and fixed != 0.:
            raise AssertionError("Fixed-layer matching benefit must be exactly zero")
    return dict(model=c.tag, case_ids=ids, selectors=rows)


def markdown(summary):
    lines = ["# Adjusted-ROME all-layer scans", "",
             "The permutation range describes random donor assignments. Confidence intervals resample subjects.",
             ""]
    for tag, group in sorted(summary["reports"].items()):
        lines += [f"## {tag}", "", "| Selector | H | All-case dSwap (coverage) | Valid n | Exact donor Δ | "
                  "95% subject CI | 90% subject CI | Adjusted p | Δ vs unadjusted dSwap (valid) |",
                  "|---|---:|---:|---:|---:|---|---|---:|---:|"]
        for name, row in group["selectors"].items():
            all_cases, valid = row["historical"], row["complete"]
            fmt = p51.formatted
            def bounds(key):
                ci = valid[key]
                return "—" if ci is None else f"[{fmt(ci[0])}, {fmt(ci[1])}]"
            diff = row.get("adjusted_minus_unadjusted", {}).get("complete", {}).get("delta_swap")
            lines.append(f"| {name} | {fmt(row['outcomes'][H]['mean'])} | {fmt(all_cases['mean_delta_swap'])} "
                         f"({all_cases['coverage']:.1%}) | {valid['n']} | {fmt(valid['analytic'])} | "
                         f"{bounds('ci95')} | {bounds('ci90')} | {fmt(valid.get('p_holm'))} | {fmt(diff)} |")
        lines.extend(["", "| Selector | R | T | P | Oracle gap | Boundary | Eff | Gen | Loc-Reg | "
                      "Gen-Reg-C | Disasters | Derangement range (valid) |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"])
        for name, row in group["selectors"].items():
            metrics = row["outcomes"]
            scan = " | ".join(fmt(row[k]["mean"]) for k in ("R", "T", "P", "oracle_gap"))
            components = " | ".join(fmt(metrics[k]["mean"]) for k in ("Eff", "Gen", "Loc-Reg", "Gen-Reg-C"))
            bounds = row["complete"]["permutation_range95"]
            spread = "—" if bounds is None else f"[{fmt(bounds[0])}, {fmt(bounds[1])}]"
            lines.append(f"| {name} | {scan} | {fmt(row['boundary_fraction'])} | {components} | "
                         f"{metrics['disaster']['count']}/{metrics['disaster']['n']} | {spread} |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = p51.arguments(__doc__, ("scan", "selectors", "analyze"), "p52_adjusted_scans")
    parser.add_argument("--p51-dir", type=Path, help="P5-1 output (defaults to sibling p51_fidal)")
    args = parser.parse_args()
    if args.pilot is not None and args.pilot < 1:
        parser.error("--pilot must be positive")
    archive = p51.use_archive(args.archive_root)
    for tag in p51.TAGS if args.model == "all" else (args.model,):
        c = p51.cohort(archive, tag, "scan_factual")
        out, ids = args.output_dir / tag, c.ids[:args.pilot]
        with lock(out / ".worker.lock"):
            freeze(out / "identity.json", dict(**c.identity(), editor=p51.editor_identity(c)))
            cache = p51.endpoint_log(c, out / "layer_profiles.jsonl")
            if args.stage != "analyze":
                get_runner = lru_cache(maxsize=1)(lambda: p51.make_runner(c, *p51.load_net(tag, args.device)))
                if args.stage in ("all", "scan"):
                    if any(cache.key(i, l) not in cache.log.rows for i in ids for l in range(c.depth)):
                        scan(c, get_runner(), ids, cache)
                if args.stage in ("all", "selectors"):
                    selectors(c, get_runner, ids, out, args.p51_dir or args.output_dir.parent / "p51_fidal")
                get_runner.cache_clear()
            if args.stage in ("all", "analyze"):
                p51.publish(args.output_dir, tag, analyze(c, ids, cache, out), args.pilot, markdown)


if __name__ == "__main__":
    main()
