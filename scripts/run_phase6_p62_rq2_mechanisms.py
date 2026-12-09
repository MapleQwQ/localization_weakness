"""Replay the adjusted C8 factorial, witness failures and oracle diagnostics."""

import numpy as np

from phase6_common import (
    ARMS,
    FIELDS,
    GAIN,
    H,
    METRICS,
    NO_KL,
    PAIR,
    R4,
    R5,
    SMOOTH,
    WIT,
    aggregate,
    comparisons,
    estimate,
    factual,
    factual_arm_rows,
    options,
    publish,
    read,
    table,
)
from locweak.phase6_utils import within_request_spearman
from run_phase5_p54_decomposition import telescope

CONTRASTS = {
    a + " minus " + b: [(a, 1), (b, -1)]
    for a, b in ((SMOOTH, GAIN), (WIT, SMOOTH), (NO_KL, GAIN), (WIT, NO_KL))
}
CONTRASTS["interaction"] = [(WIT, 1), (SMOOTH, -1), (NO_KL, -1), (GAIN, 1)]


def ratio_ci(numer, denom):
    """Resample whole subjects with all their opportunities."""
    a, b = np.array(numer), np.array(denom)
    ix = np.random.default_rng(42).integers(len(b), size=(10000, len(b)))
    d = b[ix].sum(1)
    boot = a[ix].sum(1)[d > 0] / d[d > 0]
    return dict(
        count=int(a.sum()),
        denominator=int(b.sum()),
        rate=a.sum() / b.sum() if b.sum() else None,
        ci95=np.quantile(boot, [0.025, 0.975]).tolist() if len(boot) else None,
        defined_bootstraps=len(boot),
    )


def screen(ctx, layers, damage, negative, eligible):
    misses, damaged, negatives = [], [], []
    for i in ctx.ids:
        pairs = [(damage(i, l), negative(i, l)) for l in layers(i) if eligible(i)]
        misses.append(sum(a and b for a, b in pairs))
        damaged.append(sum(a for a, b in pairs))
        negatives.append(sum(b for a, b in pairs))
    return dict(
        FN_over_damaged=ratio_ci(misses, damaged), damaged_over_screen_neg=ratio_ci(misses, negatives)
    )


def diagnostics(ctx, rows):
    def valid(i):
        return ctx.probes[i]["valid_witness_count"]

    def flips(i, l):
        return ctx.probes[i]["flips"][str(l)]

    def signal(i, l, k):
        return ctx.probes[i]["smooth_profile"]["per_layer_" + k][str(l)]

    misses = {"zero_valid_peer_requests": sum(not valid(i) for i in ctx.ids), "attempted": len(ctx.ids)}
    for scope, layers in [("C8", lambda i: ctx.grid), ("Smooth pick", lambda i: [ctx.picks[i][SMOOTH]])]:
        misses[scope] = {
            severity: screen(
                ctx,
                layers,
                lambda i, l: op(ctx.known[i, l]["metrics"]["Loc-Reg"]),
                lambda i, l: flips(i, l) == 0,
                valid,
            )
            for severity, op in [("any", lambda x: x > 0), ("severe", lambda x: x >= 0.5)]
        }
    misses["global_KL"] = {
        severity: screen(
            ctx,
            lambda i: ctx.grid,
            lambda i, l: op(ctx.known[i, l]["metrics"]["Gen-Reg-C"]),
            lambda i, l: signal(i, l, "K") <= 0.02,
            lambda i: True,
        )
        for severity, op in [("any", lambda x: x > 0), ("disaster", lambda x: x >= 0.5)]
    }
    switches = {}
    for after, before in ((WIT, SMOOTH), (NO_KL, GAIN)):
        switched, triggered, changes = [], [], []
        for i, c in rows.items():
            a, b = c[after], c[before]
            switched.append(int(a["layer"] != b["layer"]))
            triggered.append(bool(valid(i) and flips(i, b["layer"])))
            changes.append([a[H] - b[H], a["Loc-Reg"] - b["Loc-Reg"]])
        counts = dict(
            n_total=len(rows),
            n_witness_triggered=sum(triggered),
            n_switched=sum(switched),
            n_fallback_no_safe_plateau=sum(triggered) - sum(switched),
        )
        for k, (j, sign) in dict(
            rescued_H=(0, 1),
            tied_H=(0, 0),
            harmed_H=(0, -1),
            improved_Loc=(1, -1),
            tied_Loc=(1, 0),
            harmed_Loc=(1, 1),
        ).items():
            hits = [int(s and np.sign(v[j]) == sign) for s, v in zip(switched, changes)]
            counts[k] = dict(
                switched_only=ratio_ci(hits, switched), all_requests=ratio_ci(hits, np.ones(len(rows)))
            )
        switches[after] = counts
    signals = {
        "Gain": lambda i, l: max(0.0, signal(i, l, "G")),
        "G": lambda i, l: signal(i, l, "G"),
        "K": lambda i, l: signal(i, l, "K"),
        "any_peer_flip": lambda i, l: flips(i, l) > 0,
        "peer_flip_rate": lambda i, l: flips(i, l) / valid(i) if valid(i) else np.nan,
        "Smooth score": lambda i, l: signal(i, l, "S"),
    }
    corr = {}
    for x, ys in {
        "G": ["full_gain", "Eff"],
        "Gain": [H],
        "K": ["Gen-Reg-K", "Gen-Reg-C", "Gen-Reg", "Loc-Reg"],
        "any_peer_flip": ["Loc-Reg"],
        "peer_flip_rate": ["Loc-Reg"],
        "Smooth score": [H],
    }.items():
        for y in ys:
            xx = [[signals[x](i, l) for l in ctx.grid] for i in ctx.ids]
            yy = [
                [
                    ctx.known[i, l]["full_gain"] if y == "full_gain" else ctx.known[i, l]["metrics"][y]
                    for l in ctx.grid
                ]
                for i in ctx.ids
            ]
            corr[x + " -> " + y] = within_request_spearman(xx, yy)
    return dict(
        misses=misses,
        switches=switches,
        correlations=corr,
        peer_margin_status="Per-peer post-edit margins absent from semantic_probes.jsonl",
    )


def preserved(ctx):
    r = read(R5 / "p54_decomposition" / ctx.tag / "model_summary.json")["report"]
    residuals = []
    for grid, cases in r["part_B"]["per_request"].items():
        if [row["case_id"] for row in cases] != ctx.corr or len(cases) != 24:
            raise ValueError("Wrong oracle correspondence cohort")
        for row in cases:
            terms = telescope(*[row[k] for k in ("OD", "O8", "S25", "S7", "W7")])
            residuals.extend(abs(v - row[k]) for k, v in terms.items())
            residuals.append(abs(sum(row[k] for k in ("grid", "score", "horizon", "witness")) - row["total"]))
    if max(residuals) >= 1e-12:
        raise ValueError("Archived telescope failed")
    return dict(
        n=24,
        max_abs_residual=max(residuals),
        terms=r["part_B"]["terms"],
        O8_minus_W7=estimate(
            max(ctx.known[i, l]["metrics"][H] for l in ctx.grid)
            - ctx.known[i, ctx.picks[i][WIT]]["metrics"][H]
            for i in ctx.ids
        ),
        C9=r["part_A"].get("C9_minus_C8"),
        C9_L5_counts=r["part_A"].get("L5_selection_counts"),
    )


def factorial(rows):
    return dict(
        arms={m: aggregate(c[m] for c in rows.values()) for m in ARMS},
        contrasts=comparisons(rows, CONTRASTS, fields=METRICS),
    )


def analyze():
    from run_phase6_p61_rq1_ledger import matched_ablations

    # Complete both identity audits before inference.
    contexts = [factual(tag) for tag in PAIR]
    results, panels = {}, []
    for ctx in contexts:
        rows = factual_arm_rows(ctx)
        panels.append(rows)
        results[ctx.tag] = dict(**factorial(rows), **diagnostics(ctx, rows), oracle=preserved(ctx))
    if list(panels[0]) != list(panels[1]):
        raise ValueError("Model subjects are misaligned")
    macro = {
        i: {m: {k: float(np.mean([r[i][m][k] for r in panels])) for k in METRICS} for m in ARMS}
        for i in panels[0]
    }
    # Contrast the subject-level means. Disaster discordances are model-specific events.
    contrasts = comparisons(macro, CONTRASTS, fields=METRICS)
    for c in contrasts.values():
        c.pop("disasters", None)
    macro_arms = {m: aggregate(c[m] for panel in panels for c in panel.values()) for m in ARMS}
    confirm = read(R4 / "e4_factual/paired_summary.json")["adjusted"]
    witness = contrasts[WIT + " minus " + SMOOTH]
    gate = witness["Loc-Reg"]["upper95"] < 0 and witness[H]["lower95"] > -0.02
    if gate != confirm["confirmed"]:
        raise ValueError("Original confirmation gate mismatch")
    control = R4 / "e5_witness_corr"
    controls = {
        mode: dict(
            caliper=read(control / f"control_{mode}.json"),
            relaxed=read(control / "count_matched" / f"count_matched_{mode}.json"),
        )
        for mode in ("adjusted", "plain")
    }
    archive = read(R5 / "p55_banks_benign/banks/summary.json")
    banks = archive["paired_adjusted_confirmation"]
    stability = {
        tag: {
            cohort: {design: v["arms"] for design, v in panel["variants"].items()}
            for cohort, panel in archive[tag].items()
        }
        for tag in PAIR
    }
    for panels_by_cohort in stability.values():
        for designs in panels_by_cohort.values():
            if len(designs) != 4 or any(
                len(arm["per_bank"]) != 8 for methods in designs.values() for arm in methods.values()
            ):
                raise ValueError("Incomplete per-bank policy stability")

    if len(banks) != 4 or any(
        set(v["banks"]) - {"estimation_r2"} != {f"{s}/{k}" for s in range(5001, 5009)}
        for k, v in banks.items()
    ):
        raise ValueError("Incomplete bank comparisons")
    selected = controls["adjusted"]
    if (selected["caliper"]["exact_count"], selected["caliper"]["total"]) != (15, 98) or round(
        selected["relaxed"]["median_margin_distance"], 2
    ) != 2.73:
        raise ValueError("Donor-control census mismatch")
    n_cells = sum(len(c.grid) * len(c.ids) for c in contexts)
    n_picks = sum(len(c.picks) * 2 for c in contexts)
    return dict(
        audit=dict(
            full_key_endpoints=n_cells,
            restored=n_cells,
            finite_full_gains=n_cells,
            archived_picks_reproduced=n_picks,
        ),
        models=results,
        equal_model_macro=dict(
            n_subjects=49,
            arms=macro_arms,
            contrasts=contrasts,
            confirmed=gate,
            leave_one_relation_out=confirm["leave_one_relation_out"],
            equal_relation=confirm["equal_relation_cluster"],
        ),
        cross_task=matched_ablations(),
        donor_controls=controls,
        bank_stability=banks,
        per_model_bank_stability=stability,
        caliper_interpretation="The 0.25 nat/token caliper covers 15/98 model-requests. The relaxed count-matched median gap is 2.73 nat/token, so relatedness and baseline margin remain confounded.",
        global_disasters=dict(
            count=sum(
                p["misses"]["global_KL"]["disaster"]["FN_over_damaged"]["denominator"]
                for p in results.values()
            ),
            endpoints=784,
        ),
    )


def main():
    args = options("p62_rq2_mechanisms")
    r = analyze()
    tables = []
    for tag, p in {**r["models"], "equal-model macro": r["equal_model_macro"]}.items():
        tables.append(table(tag, [dict(policy=m, **v) for m, v in p["arms"].items()]))
        tables.append(
            table(
                tag + " paired contrasts",
                [dict(contrast=m, metric=k, **v[k]) for m, v in p["contrasts"].items() for k in FIELDS],
            )
        )
        if "correlations" in p:
            tables.append(
                table(
                    tag + " within-request correlations",
                    [dict(pair=k, **v) for k, v in p["correlations"].items()],
                )
            )
            tables.append(
                table(
                    tag + " witness switches",
                    [
                        dict(policy=m, **{k: v for k, v in rec.items() if k.startswith("n_")})
                        for m, rec in p["switches"].items()
                    ],
                )
            )
            miss_rows = [
                dict(screen=scope, severity=s, rate_name=name, **v)
                for scope in ("C8", "Smooth pick", "global_KL")
                for s, rates in p["misses"][scope].items()
                for name, v in rates.items()
            ]
            tables.append(table(tag + " screen failures", miss_rows))
            tables.append(
                table(
                    tag + " consequences of replacement",
                    [
                        dict(policy=m, outcome=k, sample=sample, **v)
                        for m, rec in p["switches"].items()
                        for k, rates in rec.items()
                        if not k.startswith("n_")
                        for sample, v in rates.items()
                    ],
                )
            )
            tables.append(
                table(
                    tag + " oracle gap on the 24 correspondence subjects",
                    [
                        dict(grid=g, term=k, **terms[k])
                        for g, terms in p["oracle"]["terms"].items()
                        for k in ("grid", "score", "horizon", "witness", "total")
                    ],
                )
            )
    tables.append(
        table(
            "Matched-grid cross-task contrasts",
            [
                dict(task=task, model=t, metric=k, **rec["Smooth minus gain"][k])
                for task, models in r["cross_task"].items()
                for t, rec in models.items()
                if "Smooth minus gain" in rec
                for k in FIELDS
            ],
        )
    )
    tables.append(
        table(
            "Adjusted witness gate by reference bank",
            [
                dict(design=k, draw=d, **v)
                for k, design in r["bank_stability"].items()
                for d, v in design["banks"].items()
                if d != "estimation_r2"
            ],
        )
    )
    tables.append(r["caliper_interpretation"])
    tables.append(
        "Disasters across the 784 full factual C8 endpoints: " + str(r["global_disasters"]["count"]) + "."
    )
    publish(args.output_dir, "RQ2 component contributions and mechanisms", r, tables)


if __name__ == "__main__":
    main()
