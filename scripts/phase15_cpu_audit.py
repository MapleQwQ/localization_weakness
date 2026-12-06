#!/usr/bin/env python3
"""Phase 1.5 Step 1 (0 GPU): Bootstrap CIs, Wilcoxon+Holm tests, tie-adjusted Top-20%,
multi-permutation Delta_swap, FiDAL-all/layer-sum replay, and DINM-norm replay."""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys

from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from locweak.metrics import compute_spearman_rho
from locweak.phase1 import read_rows, write_json


def paired_bootstrap_and_wilcoxon(a_by_id, b_by_id, *, n_boot=10000, seed=42):
    """Compare A - B on shared non-null request IDs."""
    common = sorted(k for k in (set(a_by_id) & set(b_by_id))
                    if a_by_id[k] is not None and b_by_id[k] is not None)
    n = len(common)
    if n == 0:
        return {"n": 0, "mean_a": None, "mean_b": None, "diff": None,
                "ci_low": None, "ci_high": None, "p_wilcoxon": None}
    xs = [float(a_by_id[k]) for k in common]
    ys = [float(b_by_id[k]) for k in common]
    diffs = [x - y for x, y in zip(xs, ys)]
    obs = mean(diffs)
    rng = random.Random(seed)
    boots = sorted(mean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    if all(d == 0.0 for d in diffs):
        p_val = 1.0
    else:
        try:
            p_val = float(wilcoxon(diffs, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            p_val = 1.0
    return {
        "n": n,
        "mean_a": mean(xs),
        "mean_b": mean(ys),
        "diff": obs,
        "ci_low": lo,
        "ci_high": hi,
        "p_wilcoxon": p_val,
    }


def holm_adjust(records):
    valid = [(i, r["p_wilcoxon"]) for i, r in enumerate(records) if r["p_wilcoxon"] is not None]
    m = len(valid)
    order = sorted(valid, key=lambda pair: pair[1])
    running = 0.0
    for rank, (idx, p) in enumerate(order):
        adj = min(1.0, max(running, (m - rank) * p))
        running = adj
        records[idx]["p_holm"] = adj
    for r in records:
        r.setdefault("p_holm", None)
    return records


def tie_adjusted_top_k(selected_layer, effects, fraction=0.2):
    """Return (raw_hit, fractional_tie_hit, positive_hit, best_minus_selected)."""
    clean = {int(k): v for k, v in effects.items() if v is not None}
    if not clean or selected_layer not in clean:
        return None, None, None, None
    vals = sorted(clean.values(), reverse=True)
    slots = math.ceil(fraction * len(vals))
    cutoff = vals[slots - 1]
    sel = clean[selected_layer]
    raw_hit = float(sel >= cutoff)
    strictly_above = sum(v > cutoff for v in vals)
    tied_at_cutoff = sum(v == cutoff for v in vals)
    if sel > cutoff:
        frac_hit = 1.0
    elif sel == cutoff:
        frac_hit = (slots - strictly_above) / tied_at_cutoff
    else:
        frac_hit = 0.0
    best = vals[0]
    pos_hit = float(sel > 0 and sel >= cutoff) if best > 0 else None
    return raw_hit, frac_hit, pos_hit, best - sel


def multi_permutation_delta_swap(case_ids, selected_by_case, layer_h_by_case, *, n_perm=1000, seed=42):
    """Compute mean(H(own) - H(derangement donor)) across n_perm derangements using exact layer cache."""
    n = len(case_ids)
    if n < 2:
        return {"n_cases": n, "coverage": 0.0, "mean_delta_swap": None, "ci_low": None, "ci_high": None}
    rng = random.Random(seed)
    perm_means = []
    pair_hits, pair_total = 0, 0
    for _ in range(n_perm):
        perm = list(range(n))
        # Generate derangement via rejection (n <= 50, succeeds in ~e tries).
        while any(perm[i] == i for i in range(n)):
            rng.shuffle(perm)
        deltas = []
        for i, cid in enumerate(case_ids):
            own_l = selected_by_case[cid]
            donor_l = selected_by_case[case_ids[perm[i]]]
            h_own = layer_h_by_case.get(cid, {}).get(own_l)
            h_don = layer_h_by_case.get(cid, {}).get(donor_l)
            pair_total += 1
            if h_own is not None and h_don is not None:
                pair_hits += 1
                deltas.append(h_own - h_don)
        if deltas:
            perm_means.append(mean(deltas))
    if not perm_means:
        return {"n_cases": n, "coverage": 0.0, "mean_delta_swap": None, "ci_low": None, "ci_high": None}
    perm_means.sort()
    return {
        "n_cases": n,
        "coverage": pair_hits / pair_total if pair_total else 0.0,
        "mean_delta_swap": mean(perm_means),
        "ci_low": perm_means[int(0.025 * len(perm_means))],
        "ci_high": perm_means[int(0.975 * len(perm_means))],
    }


def analyze_controlled(phase1_root):
    comparisons = []
    specs = [
        ("factual_llama3.1", "Fixed-Late", "ROME-CT"),
        ("factual_llama3.1", "Fixed-Late", "WilKE-Half"),
        ("factual_llama3.1", "Fixed-Late", "FiDAL"),
        ("factual_llama3.1", "Fixed-Late", "WilKE"),
        ("factual_llama3.1", "ROME-CT", "Random-avg"),
        ("factual_llama3.1", "ROME-CT", "Swapped-ROME-CT"),
        ("factual_llama3.1", "WilKE-Half", "Swapped-WilKE-Half"),
        ("factual_llama3.1", "FiDAL", "Swapped-FiDAL"),
        ("factual_qwen3-8B", "Fixed-Official", "ROME-CT"),
        ("factual_qwen3-8B", "Fixed-Official", "WilKE-Half"),
        ("factual_qwen3-8B", "Fixed-Official", "FiDAL"),
        ("factual_qwen3-8B", "Fixed-Official", "Fixed-Late"),
        ("factual_qwen3-8B", "ROME-CT", "Swapped-ROME-CT"),
        ("factual_qwen3-8B", "WilKE-Half", "Swapped-WilKE-Half"),
        ("factual_qwen3-8B", "FiDAL", "Swapped-FiDAL"),
        ("safety_llama3.1", "Fixed-Late", "DINM-Loc"),
        ("safety_llama3.1", "Fixed-Mid", "DINM-Loc"),
        ("safety_llama3.1", "Random-avg", "DINM-Loc"),
        ("safety_llama3.1", "Fixed-Late", "FiDAL"),
        ("safety_llama3.1", "FiDAL", "Swapped-FiDAL"),
        ("safety_qwen3-8B", "Fixed-Late", "DINM-Loc"),
        ("safety_qwen3-8B", "DINM-Loc", "Swapped-DINM-Loc"),
        ("safety_qwen3-8B", "Fixed-Late", "FiDAL"),
        ("safety_qwen3-8B", "FiDAL", "Swapped-FiDAL"),
        ("code_qwencoder_mbpp_C3", "Fixed-Mid", "CREME-Loc"),
        ("code_qwencoder_mbpp_C3", "Fixed-Late", "CREME-Loc"),
        ("code_qwencoder_mbpp_D2", "Fixed-Late", "CREME-Loc"),
        ("code_qwencoder_mbpp_D2", "Random-avg", "CREME-Loc"),
        ("code_deepseekcoder_C3", "Fixed-Mid", "CREME-Loc"),
    ]
    by_dir = {}
    valid_denominators = {}
    for run_dir in sorted((phase1_root / "controlled").iterdir()):
        if not (run_dir / "controlled_results.jsonl").exists():
            continue
        rows = list(read_rows(run_dir / "controlled_results.jsonl"))
        base = json.loads((run_dir / "baseline.json").read_text(encoding="utf-8"))
        n_total = len(base["case_ids"])
        loc_map = defaultdict(dict)
        for r in rows:
            loc_map[r["locator"]][r["case_id"]] = r["metrics"]
        # Build Random-avg per case_id across Random-s42/43/44
        rand_keys = [k for k in loc_map if k.startswith("Random-s")]
        if rand_keys:
            for cid in base["case_ids"]:
                merged = {}
                for field in ("Eff", "Gen", "Loc-Reg", "Gen-Reg-K", "Gen-Reg-C", "Gen-Reg", "H-Score"):
                    vals = [loc_map[rk][cid][field] for rk in rand_keys
                            if cid in loc_map[rk] and loc_map[rk][cid][field] is not None]
                    merged[field] = mean(vals) if vals else None
                loc_map["Random-avg"][cid] = merged
        by_dir[run_dir.name] = loc_map
        valid_denominators[run_dir.name] = {
            "n_total": n_total,
            "base_code_passing": sum(bool(x["correct"]) for x in base["general_code"]),
            "base_mmlu_correct": sum(bool(x["correct"]) for x in base["knowledge"]),
            "by_locator_valid_h": {
                loc: sum(m["H-Score"] is not None for m in cases.values())
                for loc, cases in loc_map.items()
            },
        }
    for run_name, loc_a, loc_b in specs:
        if run_name not in by_dir:
            continue
        loc_map = by_dir[run_name]
        if loc_a not in loc_map or loc_b not in loc_map:
            continue
        for metric in ("H-Score", "Gen-Reg", "Loc-Reg"):
            a_vals = {cid: m[metric] for cid, m in loc_map[loc_a].items()}
            b_vals = {cid: m[metric] for cid, m in loc_map[loc_b].items()}
            res = paired_bootstrap_and_wilcoxon(a_vals, b_vals)
            comparisons.append({
                "run": run_name, "loc_a": loc_a, "loc_b": loc_b, "metric": metric, **res
            })
    # Apply Holm adjustment within each (run, metric) family
    grouped = defaultdict(list)
    for row in comparisons:
        grouped[(row["run"], row["metric"])].append(row)
    for grp in grouped.values():
        holm_adjust(grp)
    return comparisons, valid_denominators


def analyze_layer_scan_replays(phase1_root):
    replays = {}
    for run_dir in sorted((phase1_root / "layer_scan").iterdir()):
        if not (run_dir / "layer_profiles.jsonl").exists():
            continue
        base = json.loads((run_dir / "baseline.json").read_text(encoding="utf-8"))
        depth = base["depth"]
        case_ids = base["case_ids"]
        profiles = defaultdict(dict)
        for r in read_rows(run_dir / "layer_profiles.jsonl"):
            profiles[r["case_id"]][r["layer"]] = r["metrics"]
        locs_by_method = defaultdict(dict)
        for r in read_rows(run_dir / "locators.jsonl"):
            locs_by_method[r["method"]][r["case_id"]] = r

        entry = {"depth": depth, "n_cases": len(case_ids), "methods": {}, "replays": {}}
        layer_h_by_case = {cid: {l: m["H-Score"] for l, m in lm.items()} for cid, lm in profiles.items()}

        def evaluate_selector(name, selected_map, scores_map=None):
            raw_hits, frac_hits, pos_hits, gaps = [], [], [], []
            hs, effs, gens, locrs, genrs = [], [], [], [], []
            rhos = []
            layers = []
            for cid in case_ids:
                if cid not in selected_map or cid not in profiles:
                    continue
                layer = selected_map[cid]
                layers.append(layer)
                m = profiles[cid][layer]
                if m["H-Score"] is not None:
                    hs.append(m["H-Score"])
                if m["Eff"] is not None:
                    effs.append(m["Eff"])
                if m["Gen"] is not None:
                    gens.append(m["Gen"])
                if m["Loc-Reg"] is not None:
                    locrs.append(m["Loc-Reg"])
                if m["Gen-Reg"] is not None:
                    genrs.append(m["Gen-Reg"])
                rh, fh, ph, gap = tie_adjusted_top_k(layer, layer_h_by_case[cid])
                if rh is not None:
                    raw_hits.append(rh)
                    frac_hits.append(fh)
                    gaps.append(gap)
                if ph is not None:
                    pos_hits.append(ph)
                if scores_map and cid in scores_map:
                    rho = compute_spearman_rho(scores_map[cid], layer_h_by_case[cid])
                    if rho is not None:
                        rhos.append(rho)
            counts = Counter(layers)
            ent = (-sum((c / len(layers)) * math.log2(c / len(layers)) for c in counts.values())
                   if layers else None)
            boundary_frac = (sum(l in (0, 1, depth - 1) for l in layers) / len(layers)) if layers else None
            dswap = multi_permutation_delta_swap(case_ids, selected_map, layer_h_by_case)
            return {
                "n": len(layers),
                "mean_layer": mean(layers) if layers else None,
                "layer_entropy_bits": ent,
                "boundary_0_1_last_frac": boundary_frac,
                "top_layers": counts.most_common(5),
                "H-Score": mean(hs) if hs else None,
                "H-Score_n": len(hs),
                "Eff": mean(effs) if effs else None,
                "Gen": mean(gens) if gens else None,
                "Loc-Reg": mean(locrs) if locrs else None,
                "Gen-Reg": mean(genrs) if genrs else None,
                "rho_H": mean(rhos) if rhos else None,
                "top20_raw": mean(raw_hits) if raw_hits else None,
                "top20_tie_split": mean(frac_hits) if frac_hits else None,
                "top20_positive_h": mean(pos_hits) if pos_hits else None,
                "top20_positive_n": len(pos_hits),
                "mean_h_gap_to_best": mean(gaps) if gaps else None,
                "multi_perm_delta_swap": dswap,
            }

        for method, cmap in locs_by_method.items():
            sel = {cid: r["selected_layers"][0] for cid, r in cmap.items()}
            sc = {cid: {int(k): v for k, v in r["per_layer_scores"].items()} for cid, r in cmap.items()}
            entry["methods"][method] = evaluate_selector(method, sel, sc)

        # Zero-cost replay 1: FiDAL all-projection max & layer-sum
        if "FiDAL" in locs_by_method:
            sel_all, sel_sum = {}, {}
            sc_all, sc_sum = {}, {}
            for cid, r in locs_by_method["FiDAL"].items():
                pm = r["metadata"]["per_module_fisher"]
                by_layer = defaultdict(list)
                for mod_name, val in pm.items():
                    layer = int(mod_name.split(".", 1)[0])
                    by_layer[layer].append(val)
                max_scores = {l: max(vs) for l, vs in by_layer.items()}
                sum_scores = {l: sum(vs) for l, vs in by_layer.items()}
                sc_all[cid], sc_sum[cid] = max_scores, sum_scores
                sel_all[cid] = max(max_scores, key=max_scores.get)
                sel_sum[cid] = max(sum_scores, key=sum_scores.get)
            entry["replays"]["FiDAL-all@1"] = evaluate_selector("FiDAL-all@1", sel_all, sc_all)
            entry["replays"]["FiDAL-layer-sum"] = evaluate_selector("FiDAL-layer-sum", sel_sum, sc_sum)

        # Zero-cost replay 2: DINM norm-normalized (L2 / base_hidden_norm)
        if "DINM-Loc" in locs_by_method:
            sel_norm, sc_norm = {}, {}
            for cid, r in locs_by_method["DINM-Loc"].items():
                dists = r["metadata"]["per_layer_l2_dist"]
                norms = r["metadata"]["per_layer_base_hidden_norm"]
                ratios = {int(l): dists[l] / max(norms[l], 1e-8) for l in dists}
                sc_norm[cid] = ratios
                sel_norm[cid] = max(ratios, key=ratios.get)
            entry["replays"]["DINM-norm-div"] = evaluate_selector("DINM-norm-div", sel_norm, sc_norm)

        # Zero-cost check: actual L31 / L1 update norms from layer_profiles
        norm_stats = {}
        for l_check in sorted({0, 1, 2, depth // 2, (3 * depth) // 4, depth - 1}):
            if 0 <= l_check < depth:
                d_vals = [r["delta_l2"] for r in read_rows(run_dir / "layer_profiles.jsonl") if r["layer"] == l_check]
                if d_vals:
                    d_vals.sort()
                    norm_stats[str(l_check)] = {
                        "n": len(d_vals),
                        "min": d_vals[0],
                        "median": d_vals[len(d_vals) // 2],
                        "max": d_vals[-1],
                        "nonzero_count": sum(v > 0 for v in d_vals),
                    }
        entry["layer_delta_l2_stats"] = norm_stats
        replays[run_dir.name] = entry
    return replays


def main():
    phase1_root = ROOT / "results/phase1"
    out_dir = ROOT / "results/phase15"
    out_dir.mkdir(parents=True, exist_ok=True)
    comparisons, valid_denoms = analyze_controlled(phase1_root)
    replays = analyze_layer_scan_replays(phase1_root)
    payload = {
        "controlled_comparisons": comparisons,
        "valid_denominators": valid_denoms,
        "layer_scan_replays": replays,
    }
    write_json(out_dir / "cpu_audit.json", payload)

    print("=== KEY PAIRWISE COMPARISONS (H-Score, 10k Bootstrap 95% CI + Wilcoxon/Holm) ===")
    for r in comparisons:
        if r["metric"] == "H-Score":
            print(f"{r['run']:24s} {r['loc_a']:14s} vs {r['loc_b']:18s}: n={r['n']:2d} "
                  f"diff={r['diff']:+.3f} [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] "
                  f"p={r['p_wilcoxon']:.4g} p_holm={r['p_holm']:.4g}")

    print("\n=== LAYER SCAN TIE-ADJUSTED TOP-20%, REPLAYS & MULTI-PERM DELTA_SWAP ===")
    for run, data in replays.items():
        print(f"\n--- {run} (n={data['n_cases']}, depth={data['depth']}) ---")
        for bucket in ("methods", "replays"):
            for name, m in data[bucket].items():
                ds = m["multi_perm_delta_swap"]
                ds_str = (f"{ds['mean_delta_swap']:+.3f} [{ds['ci_low']:+.3f},{ds['ci_high']:+.3f}]"
                          if ds["mean_delta_swap"] is not None else "—")
                print(f"  [{bucket[:3]}] {name:16s} L={m['mean_layer']:5.2f} ent={m['layer_entropy_bits']:.3f} "
                      f"bnd={m['boundary_0_1_last_frac']:.2f} H={m['H-Score']:.3f} gap={m['mean_h_gap_to_best']:.3f} "
                      f"top20(raw/tie/pos)={m['top20_raw']:.2f}/{m['top20_tie_split']:.2f}/"
                      f"{m['top20_positive_h'] if m['top20_positive_h'] is not None else -1:.2f} dSwap1k={ds_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
