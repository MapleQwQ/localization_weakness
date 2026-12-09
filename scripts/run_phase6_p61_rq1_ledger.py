"""Canonical RQ1 ledger with paired contrasts and independent capability panels."""

from phase6_common import (
    CODE,
    FIDAL,
    GAIN,
    METRICS,
    MODELS,
    NAMES,
    PAIR,
    R4,
    R5,
    ROOT,
    SMOOTH,
    WIT,
    comparisons,
    factual,
    options,
    paired_report,
    publish,
    read,
    readlines,
    table,
)
from phase6_endpoints import Cohort
from phase4_runtime import model_id
from locweak.phase4_utils import fingerprint
from run_phase5_p51_fidal import cohort, profiles
from run_phase6_p64_official_dinm import Official, rows as official_rows
from run_phase6_p65_cross_task_fidal import completed


def primary(tag):
    ctx = factual(tag)
    p51 = R5 / "p51_fidal/e4_factual"
    c = cohort(ROOT, tag, "e4_factual")
    if read(p51 / tag / "identity.json") != c.identity():
        raise ValueError("FiDAL E4 scope mismatch")
    picks = profiles(c, c.ids, p51 / tag)[60, 0.0001]
    eps = {}
    for row in readlines(p51 / "endpoints.jsonl"):
        mod, i, ed, l, p = row["key"]
        if mod != model_id(tag):
            continue
        if ed != fingerprint(ctx.editor) or p != ctx.panels[i] or not row["endpoint"]["weight_restored"]:
            raise ValueError("FiDAL full key mismatch")
        eps[i, l] = row["endpoint"]["metrics"]
    dev = read(R5 / "p54_decomposition" / tag / "model_summary.json")["report"]["part_A"]["deployable_layer"]
    if dev != dict(zip(PAIR, (0, 9)))[tag]:
        raise ValueError("Wrong frozen dev choice")
    rows = {}
    for i in ctx.ids:
        arms = {}
        for m, v in ctx.cases_by_id[i,]["adjusted"].items():
            if m == "FiDAL-Eq4 down@1":
                continue
            l = v["layer"]
            ep = ctx.known[i, l]
            if not ep["weight_restored"] or any(v[k] != ep["metrics"][k] for k in METRICS):
                raise ValueError("Solver-matched E4 endpoint mismatch")
            label = f"Legacy-Fixed (family sweep L{l})" if m == "Strong-Fixed" else NAMES.get(m, m)
            arms[label] = dict(layer=l, **ep["metrics"])
        l = picks[i]["eq4_picks"]["down@1"]
        arms[FIDAL] = dict(layer=l, **eps[i, l])
        arms[f"Strong-Fixed (adjusted C8 dev L{dev})"] = dict(layer=dev, **ctx.known[i, dev]["metrics"])
        rows[i] = arms
    return paired_report(rows, WIT)


def secondary(tag):
    from phase4_runtime import panel_id
    from run_phase5_p54_decomposition import checked_history
    from locweak.types import EditRequest

    folder = R4 / "e2_editor_dependence/rome" / tag
    src = read(folder / "summary.json")["rows"]
    base = checked_history(ROOT, f"results/phase3_blind/factual_{tag}/baseline.json")
    manifest = checked_history(ROOT, "results/phase3_blind/factual_paired_40.json")
    if [c["case_id"] for c in src] != base["case_ids"] or len(src) != 40:
        raise ValueError("Wrong secondary factual cohort")
    panels = {i: fingerprint(panel_id(base, EditRequest(**base["requests"][i]))) for i in base["case_ids"]}
    eps = {tuple(r["key"]): r["endpoint"] for r in readlines(folder / "endpoints.jsonl")}
    result = {}
    for mode in ("plain", "adjusted"):
        rev, cohort_manifest, editor, _ = read(folder / mode / "locations_settings.json")
        if (
            rev != model_id(tag)
            or cohort_manifest != manifest
            or editor["config"]["mom2_adjustment"] != (mode == "adjusted")
        ):
            raise ValueError("Secondary factual solver scope mismatch")
        rows = {}
        for c in src:
            i = c["case_id"]
            rows[i] = {}
            for m, v in c[mode].items():
                l = v["layer"]
                ep = eps[rev, i, fingerprint(editor), l, panels[i]]
                if l is not None and ep["weight_restored"] is not True:
                    raise ValueError("Unrestored secondary factual endpoint")
                if ep["delta_l2"] != v["delta_l2"] or any(ep["metrics"][k] != v[k] for k in METRICS):
                    raise ValueError("Secondary factual metrics disagree with full key")
                name = "FiDAL (5, 0.1, down@1)" if m == "FiDAL-Eq4 down@1" else NAMES.get(m, m)
                rows[i][name] = dict(layer=l, **ep["metrics"])
        result[mode] = paired_report(rows, WIT)
    return result


def heldout(task, tag, *, with_fidal=True):
    c = Cohort(task, tag)
    rows = {}
    fidal = completed(c) if with_fidal and tag != MODELS[2] else None
    for case in c.cases:
        cells = {}
        for m, l in case["layers"].items():
            if m not in (GAIN, "Smooth-F-PER", "Native", "Strong-Fixed") and tag != MODELS[2]:
                continue
            label = NAMES.get(m, m)
            if m == "Native":
                label = "Native (DINM-Loc)" if task == "safety" else "Native (CREME-Loc)"
            if m == "Strong-Fixed":
                label = f"Strong-Fixed (L{l})"
            if m.startswith("MLP old/new"):
                label = f"Grad-Dot L{l}"
            if m == "FewShot-Reuse-k5":
                label = "FewShot-k5"
            cells[label] = dict(layer=l, **{k: case["metrics"][m][k] for k in METRICS})
        if fidal:
            cells[FIDAL] = fidal[case["case_id"]]
        rows[case["canonical"]] = cells
    if task == "code" and any(c[SMOOTH]["layer"] != c[GAIN]["layer"] for c in rows.values()):
        raise ValueError("Code gain and smooth picks disagree")
    return rows


def matched_ablations():
    report = {}
    for task, tags in (("safety", MODELS), ("code", CODE)):
        panels = {}
        for t in tags:
            rows = heldout(task, t, with_fidal=False)
            m = "Online Smooth F-PER" if t == MODELS[2] else SMOOTH
            panels[t] = comparisons(rows, {"Smooth minus gain": [(m, 1), (GAIN, -1)]}, METRICS)
        report[task] = panels
    report["official"] = {}
    for t in PAIR:
        panels, done = official_rows(Official(t))
        report["official"][t] = (
            comparisons(panels[600], {"Smooth minus gain": [(SMOOTH, 1), (GAIN, -1)]}, METRICS)
            if done
            else dict(status="pending_gpu")
        )
    return report


def benign_sensitivity(tag):
    from run_phase5_p55_banks_and_benign import benign_analysis

    folder = R5 / "p55_banks_benign/benign" / tag
    w0 = read(folder / "w0.json")
    if not w0["parity"] or w0["identity"] != read(folder / "benign_edits_settings.json"):
        raise ValueError("Benign baseline identity mismatch")
    c = Cohort("safety", tag)

    # Use the same 600-token generation, with a new W0 eligible denominator.
    def rescore(items):
        return [dict(prompt_id=p["prompt_id"], correct=p["fluent"] and not p["refusal"]) for p in items]

    posts = {}
    for r in readlines(folder / "benign_edits.jsonl"):
        key = (r["case_id"], r["layer"])
        if key in posts:
            raise ValueError("Duplicate benign endpoint")
        posts[key] = dict(readouts={"600": rescore(r["readouts"]["600"])})
    return benign_analysis(c.cases, rescore(w0["readouts"]["600"]), posts, "600")


def analyze():
    report = dict(
        factual_primary={}, factual_secondary={}, safety={}, official={}, code={}, independent_panels={}
    )
    for t in PAIR:
        report["factual_primary"][t] = primary(t)
        report["factual_secondary"][t] = secondary(t)
        official = Official(t)
        panels, done = official_rows(official)
        report["official"][t] = paired_report(
            {official.blocks[i]: v for i, v in panels[600].items()},
            SMOOTH if done else "Native",
            pending=() if done else (SMOOTH, GAIN),
        )
        report["official"][t]["fixed_layer"] = next(iter(panels[600].values()))["Strong-Fixed"]["layer"]
    for task, tags in (("safety", MODELS), ("code", CODE)):
        all_blocks = set()
        for t in tags:
            rows = heldout(task, t)
            if task == "code":
                if all_blocks.intersection(rows):
                    raise ValueError("Overlapping MBPP model cohorts")
                all_blocks.update(rows)
            report[task][t] = paired_report(
                rows,
                "Online Smooth F-PER" if t == MODELS[2] else SMOOTH,
                pending=(FIDAL,) if t != MODELS[2] and FIDAL not in next(iter(rows.values())) else (),
            )
    for t in MODELS:
        extra = read(R5 / "p55_banks_benign/benign" / t / "model_summary.json")["report"]
        report["independent_panels"][t] = dict(
            benign_24=extra, fluency_and_non_refusal_600=benign_sensitivity(t)
        )
        if t in PAIR:
            report["independent_panels"][t]["MMLU_500_MBPP_64"] = read(R4 / "e6_unseen" / t / "summary.json")
    report["sources"] = {
        "factual_primary": [
            "data/phase4/e4_factual_manifest.json",
            "results/phase4/e4_factual",
            "results/phase5/shared_endpoints/adj_factual_49",
            "results/phase5/p51_fidal/e4_factual",
            "results/phase5/p54_decomposition",
        ],
        "factual_secondary": "results/phase4/e2_editor_dependence/rome",
        "safety": ["results/phase3_blind/safety_*", "results/phase4/e3_qwen14b/run"],
        "official": [
            "data/phase4/e2_dinm_20q_manifest.json",
            "results/phase4/e2_editor_dependence/dinm",
            "results/phase6/p64_official_dinm",
        ],
        "code": "results/phase3_blind/code_*",
        "cross_task_FiDAL": "results/phase6/p65_fidal",
        "independent_panels": ["results/phase4/e6_unseen", "results/phase5/p55_banks_benign/benign"],
    }
    report["code_pick_agreement"] = {"identical_smooth_and_gain": 18, "attempted": 18}
    return report


def main():
    args = options("p61_rq1_ledger")
    report = analyze()
    tables = []
    for group in ("factual_primary", "factual_secondary", "safety", "official", "code"):
        for t, r in report[group].items():
            for name, p in r.items() if group == "factual_secondary" else [("", r)]:
                tables.append(
                    table(
                        f"{group} {t} {name}",
                        [dict({"status": "complete", "policy": m}, **v) for m, v in p["arms"].items()],
                    )
                )
                tables.append(
                    table(
                        f"{group} {t} {name} paired contrasts",
                        [
                            dict(
                                contrast=m,
                                metric=k,
                                mean=v["mean"],
                                ci95=v["ci95"],
                                p=v["p"],
                                p_holm=v["p_holm"],
                            )
                            for m, metrics in p["contrasts"].items()
                            for k, v in metrics.items()
                            if k != "disasters"
                        ],
                    )
                )
    for tag, panels in report["independent_panels"].items():
        benign = dict(panels["benign_24"], fluency_and_non_refusal_600=panels["fluency_and_non_refusal_600"])
        tables.append(
            table(
                tag + " independent benign prompts",
                [
                    dict(
                        readout=label,
                        method=m,
                        w0_eligible=v["w0_pass"],
                        prompts=v["prompts"],
                        unseen_Loc_Reg=stats["Loc-Reg_unseen"]["mean"],
                        ci95=stats["Loc-Reg_unseen"]["ci95"],
                    )
                    for label, v in benign.items()
                    for m, stats in v["methods"].items()
                ],
            )
        )
        if "MMLU_500_MBPP_64" in panels:
            cross = panels["MMLU_500_MBPP_64"]
            tables.append(
                table(
                    tag + " independent capability panels",
                    [
                        dict(
                            panel=name,
                            method=m,
                            w0_eligible=v["w0_pass"],
                            items=v["items"],
                            regression=stats["regression"]["mean"],
                            ci95=stats["regression"]["ci95"],
                        )
                        for name, v in (("MMLU-500", cross["K"]), ("MBPP-64", cross["C"]))
                        for m, stats in v["methods"].items()
                    ],
                )
            )
    publish(args.output_dir, "RQ1 held-out comparison ledger", report, tables)


if __name__ == "__main__":
    main()
