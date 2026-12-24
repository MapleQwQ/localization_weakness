"""CPU-only Phase 35 reports. Fail closed on missing endpoints or historical drift."""

from dataclasses import dataclass

import numpy as np

from ..assets import read_json
from ..empirical.studies import METRICS
from ..phase4_utils import atomic_write, fingerprint, save
from ..phase28_fixed import analyze_fixed_revision as ref
from ..phase28_fixed.common import (
    CONTROLS,
    DYNAMIC,
    MODELS,
    P28_OUT_DIR,
    STATIC,
    family,
)
from .config import (
    ALL_DATASETS,
    BANK_IDS,
    EDITORS,
    LOC,
    MODEL,
    MULTIBANK,
    MULTIBANK_DATASETS,
    P35_RESULTS_DIR,
    PRIMARY_DATASETS,
    checked_output,
    load_manifest,
    valid_rows,
    verify_frozen_oprank,
)
from .run_endpoints import PLAN, build_plan, pins, read_done
from .statistics import bank_summary, comparison, metrics, paired_inference

GPT, LLAMA, QWEN = MODELS
PLANS = {"A": MODELS, "B": (MODEL, LLAMA, QWEN), "C": (GPT, MODEL, LLAMA, QWEN)}
SCOPES = {"ROME": [0], "AlphaEdit": [1], "Mean": [0, 1]}


@dataclass
class Panel:
    keys: list
    values: dict  # method -> [request, cell, metric]
    banks: dict  # focal method -> [extra bank, request, cell, metric]


def historical():
    """Recompute all of Phase 28's evaluation, including its secondary checks."""
    archive = read_json(P28_OUT_DIR / "fixed_revision_report.json")
    if archive["sha256"] != verify_frozen_oprank():
        raise ValueError("Historical OpRank drift")
    panels = ref.load_panels()
    result = ref.evaluation(panels)
    if result != archive["evaluation"] or result["unique_primary_endpoints"] != 91284:
        raise ValueError("Plan A does not reproduce the Phase 28 evaluation")
    return panels, {k: result[k] for k in ("original", "matched_10")}


def deepseek_panels(manifest, plan):
    if plan != build_plan(manifest):
        raise ValueError("Frozen plan differs from current policy picks")
    done = read_done(plan, pins(manifest, plan))
    if len(done) != plan["total"]:
        raise ValueError(f"Missing {plan['total'] - len(done)} endpoints")
    cache = {key: [r[k] for k in METRICS] for key, r in done.items()}
    panels = {}
    for ds, picks in plan["choices"].items():
        ids = sorted(manifest["datasets"][ds]["valid"])
        names = picks["rome"][ids[0]]
        cubes = {
            name: np.array(
                [
                    [cache[ds, ed, cid, picks[ed][cid][name]] for ed in EDITORS]
                    for cid in ids
                ],
                dtype=float,
            )
            for name in names
        }
        banks = {}
        if ds in MULTIBANK_DATASETS:
            banks = {
                m: np.stack([cubes.pop(f"{m}/{bid}") for bid in BANK_IDS])
                for m in ref.FOCAL
            }
        panels[ds] = Panel([(ds, cid) for cid in ids], cubes, banks)
    return panels


def combined(history, deep, common):
    """Align once across all four models, before selecting any plan or omission."""
    result = {}
    for ds, h in history.items():
        d = deep[ds]
        h_idx = {k: i for i, k in enumerate(h.keys)}
        if not set(d.keys) <= set(h.keys):
            raise ValueError(f"Unknown DeepSeek requests {ds}")
        ix = [h_idx[k] for k in d.keys]

        def join(a, b, ix=ix):
            # The first six historical columns are the two main editors per model.
            a = a[..., :6, :]
            if common:
                return np.concatenate([a[..., ix, :, :], b], axis=-2)
            full = np.full((*a.shape[:-2], 8, 5), np.nan)
            full[..., :6, :] = a
            full[..., ix, 6:, :] = b
            return full

        result[ds] = Panel(
            d.keys if common else h.keys,
            {m: join(h.values[m], d.values[m]) for m in ref.METHODS},
            {m: join(h.banks[m], d.banks[m]) for m in h.banks},
        )
    return result


def tables(panels, cells, individual=True):
    original, ten = {}, {}
    for label, splits in ref.COLUMNS.items():
        keys = [k for ds in splits for k in panels[ds].keys]
        vals = {
            m: np.concatenate([panels[ds].values[m][:, cells] for ds in splits])
            for m in ref.METHODS
        }
        original[label] = comparison(keys, vals)
        if label in ref.TEN:
            banks = {m: v[:, :, cells] for m, v in panels[splits[0]].banks.items()}
            if individual:
                ten[label] = bank_summary(keys, vals, banks)
            else:
                ten[label] = comparison(
                    keys, {**vals, **{m: v.mean(0) for m, v in banks.items()}}, 202705
                )
                for m in ref.FOCAL:
                    ten[label]["means"][m] = metrics(keys, banks[m])
    for group in (original, ten):
        ref.adjust({k: v["dynamic_minus_static"] for k, v in group.items()})
    return {"original": original, "matched_10": ten}


def contributions(panels, models):
    """Signed model contributions sum to each plan's two focal H contrasts."""
    result = {}
    for model in models:
        i = (*MODELS, MODEL).index(model) * 2
        result[model] = {}
        for label, splits in ref.COLUMNS.items():
            result[model][label] = {}
            for mode in (
                ("original", "matched_10") if label in ref.TEN else ("original",)
            ):

                def mean_h(ds, m, mode=mode, i=i):
                    p = panels[ds]
                    a = (
                        p.banks[m].mean(0)
                        if mode == "matched_10" and m in ref.FOCAL
                        else p.values[m]
                    )
                    return np.nanmean(a[:, i : i + 2, 4], axis=0)

                h = {
                    m: np.mean([mean_h(ds, m) for ds in splits], axis=0)
                    for m in ref.METHODS
                }
                entry = {
                    ed: {m: float(v[j]) for m, v in h.items()}
                    for j, ed in enumerate(EDITORS)
                }
                entry["static_minus_fixed"] = float(
                    (h[STATIC] - h["Fixed"]).mean() / len(models)
                )
                entry["dynamic_minus_static"] = float(
                    (h[DYNAMIC] - h[STATIC]).mean() / len(models)
                )
                result[model][label][mode] = entry
    return result


def plan_comparison(history, deep, verified):
    out = {}
    for cohort in ("full_valid", "common_valid"):
        panels = combined(history, deep, cohort == "common_valid")
        result = {"keys": {ds: p.keys for ds, p in panels.items()}, "plans": {}}
        for name, models in PLANS.items():
            indices = [
                (*MODELS, MODEL).index(m) * 2 + j for m in models for j in range(2)
            ]
            main = (
                verified
                if cohort == "full_valid" and name == "A"
                else tables(panels, indices)
            )
            result["plans"][name] = dict(
                models=models,
                **main,
                leave_llama_out=tables(
                    panels, [i for i in indices if i not in (2, 3)], False
                ),
                leave_llama_alphaedit_out=tables(
                    panels, [i for i in indices if i != 3], False
                ),
                contributions=contributions(panels, models),
            )
        out[cohort] = result
    return out


def sensitivity(panels, manifest):
    reduced = {}
    for ds in (*PRIMARY_DATASETS, "cf_confirm"):
        flag = "pilot_a" if ds in PRIMARY_DATASETS else "screening_overlap_10"
        p = panels[ds]
        ix = [
            i
            for i, (_, cid) in enumerate(p.keys)
            if not manifest["datasets"][ds]["screening"][cid][flag]
        ]
        reduced[ds] = Panel(
            [p.keys[i] for i in ix], {m: a[ix] for m, a in p.values.items()}, {}
        )
    out = {}
    for label, splits in ref.COLUMNS.items():
        if any(ds not in reduced for ds in splits):
            continue
        if label == "CF-Conf" and not manifest["overlap_audit_available"]:
            out[label] = {"available": False}
            continue
        keys = [key for ds in splits for key in reduced[ds].keys]
        out[label] = {
            scope: comparison(
                keys,
                {
                    m: np.concatenate([reduced[d].values[m][:, cells] for d in splits])
                    for m in ref.METHODS
                },
            )
            for scope, cells in SCOPES.items()
        }
    return out


def diagnostics(panels):
    """Separate five-test mechanism families and unadjusted sensitivity tests."""
    out = {}
    for label, splits in ref.COLUMNS.items():
        keys = [k for ds in splits for k in panels[ds].keys]
        out[label] = {}
        for scope, cells in SCOPES.items():
            h = {
                m: np.concatenate([panels[d].values[m][:, cells, 4] for d in splits])
                for m in panels[splits[0]].values
            }
            extra = ["Uniform L5", "Uniform L6", "FiDAL-all@1"]
            if ref.LGA_ALT in h:
                extra.append(ref.LGA_ALT)
            out[label][scope] = {
                m: {
                    "mechanism": ref.adjust(
                        {
                            suffix: paired_inference(
                                keys, h[m], h[ref.control_name(m, suffix)]
                            )
                            for suffix in CONTROLS
                        }
                    ),
                    "sensitivity": {
                        k: paired_inference(keys, h[m], h[k]) for k in extra
                    },
                }
                for m in ref.FOCAL
            }
    return out


def leave_one_out(keys, diff):
    if len(keys) < 2:
        raise ValueError("Need at least two subjects")
    loo = (diff.sum() - diff) / (len(keys) - 1)
    i = int(np.abs(loo - diff.mean()).argmax())
    return {
        "delta": float(diff.mean()),
        "minimum": float(loo.min()),
        "maximum": float(loo.max()),
        "most_influential": keys[i][1],
        "max_shift": float(abs(loo[i] - diff.mean())),
        "by_excluded_id": {k[1]: float(v) for k, v in zip(keys, loo, strict=True)},
    }


def rq2(panels, plan, standalone):
    multi = checked_output(MULTIBANK, plan["manifest_hash"])["datasets"]
    out = {}
    for label in ref.TEN:
        ds = ref.COLUMNS[label][0]
        p = panels[ds]
        original = checked_output(LOC / f"oprank_ros_{ds}.json", plan["manifest_hash"])[
            "original"
        ]
        out[ds] = {}
        for i, ed in enumerate(EDITORS):
            v = {m: a[:, i] for m, a in p.values.items()}
            table = standalone[tuple(SCOPES)[i]]["matched_10"][label]
            entry = {
                "original": original["editors"][ed],
                "banks": {},
                "stability": table["stability"],
                "static_minus_fixed": table["paired"][STATIC]["Fixed"],
                "matched_dynamic_minus_static": table["dynamic_minus_static"],
                "ten_minus_original": {
                    m: paired_inference(
                        p.keys, p.banks[m][:, :, i, 4].mean(0), v[m][:, 4], 202705
                    )
                    for m in ref.FOCAL
                },
            }
            for j, bid in enumerate(BANK_IDS):
                votes = multi[ds]["banks"][bid]["editors"][ed]
                entry["banks"][bid] = dict(
                    **votes, H={m: table["stability"][m]["means"][j] for m in ref.FOCAL}
                )
            if family(ds) == "cf_sealed":
                first = plan["choices"][ds][ed][p.keys[0][1]]
                entry["layers"] = {
                    k: dict(layer=first[k], **ref.metrics(v[k]))
                    for k in ("L2", "L7", "Fixed", STATIC, "Static-SwappedRaw")
                }
                entry["own_minus_swap"] = paired_inference(
                    p.keys, v[STATIC][:, 4], v["Static-SwappedRaw"][:, 4]
                )
                if ed == "alphaedit":
                    entry["leave_one_out"] = {
                        f"{x} minus {y}": leave_one_out(p.keys, v[x][:, 4] - v[y][:, 4])
                        for x, y in (
                            (STATIC, "Fixed"),
                            (STATIC, "Static-SwappedRaw"),
                            ("L7", "L2"),
                            (DYNAMIC, STATIC),
                        )
                    }
            out[ds][ed] = entry
    return out


def inspect_cases(panels, manifest, plan):
    result = {}
    for ds, p in panels.items():
        data = {r["case_id"]: r for r in valid_rows(manifest, ds)}
        result[ds] = {}
        for j, ed in enumerate(EDITORS):
            examples = {}
            for x, y in ((STATIC, "Fixed"), (DYNAMIC, STATIC)):
                delta = p.values[x][:, j, 4] - p.values[y][:, j, 4]
                for label, i in (("best", delta.argmax()), ("worst", delta.argmin())):
                    cid = p.keys[i][1]
                    r = data[cid]
                    picks = plan["choices"][ds][ed][cid]
                    examples[f"{label} {x} minus {y}"] = {
                        "case_id": cid,
                        "subject": r["subject"],
                        "prompt": r["prompt"],
                        "target": r["target"],
                        "original_target": r.get("original_target"),
                        "delta": float(delta[i]),
                        "policies": {
                            m: dict(
                                layer=picks[m],
                                **dict(zip(ref.LABELS, p.values[m][i, j].tolist())),
                            )
                            for m in ("Fixed", STATIC, DYNAMIC)
                        },
                    }
            result[ds][ed] = examples
    return result


def interactions(panels):
    result = {}
    for m in ref.FOCAL:
        tests = {}
        for label in ref.REGIMES:
            group = [panels[ds] for ds in ref.COLUMNS[label]]
            keys = [key for p in group for key in p.keys]
            tests[label] = {}
            for b in (*ref.PUBLISHED, "Fixed"):
                delta = np.concatenate(
                    [p.values[m][:, :, 4] - p.values[b][:, :, 4] for p in group]
                )
                tests[label][b] = paired_inference(keys, delta[:, 1], delta[:, 0])
        for bases in (ref.PUBLISHED, ("Fixed",)):
            ref.adjust(
                {
                    f"{label}/{b}": tests[label][b]
                    for label in ref.REGIMES
                    for b in bases
                }
            )
        result[m] = tests
    return result


def markdown(report):
    lines = [
        "# DeepSeek formal evaluation",
        "",
        "H is the mean of per-edit harmonic scores. KE Avg. weights its three datasets equally.",
        "OpRank denotes Dynamic OpRank. Ten-bank averages exclude the original bank.",
        "Intervals use 10,000 paired request bootstrap draws. Adjusted p-values use Holm correction.",
        "",
    ]

    def table(headers, body):
        lines.extend(["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)])
        for row in body:
            lines.append(
                "| "
                + " | ".join(
                    f"{v:.4f}" if isinstance(v, float) else str(v) for v in row
                )
                + " |"
            )
        lines.append("")

    def show(title, section):
        lines.extend([f"### {title}", ""])
        original = section["original"]
        table(
            ["Table 2 · H", *original],
            [
                [m, *[v["means"][m]["H"] for v in original.values()]]
                for m in ref.METHODS
            ],
        )
        contrasts = []
        for label in ("CF-Conf", "ZsRE-Conf"):
            for key in ("original", "matched_10"):
                t = section[key][label]
                test = t["dynamic_minus_static"]
                contrasts.append(
                    [
                        label,
                        key,
                        *[
                            t["means"][m]["H"]
                            for m in ("Random", "Fixed", STATIC, DYNAMIC)
                        ],
                        test["delta"],
                        *test["ci95"],
                        test["p_holm"],
                    ]
                )
        table(
            [
                "Table 3",
                "Bank",
                "Random",
                "Fixed",
                "Static",
                "Dynamic",
                "D − S",
                "CI low",
                "CI high",
                "Holm p",
            ],
            contrasts,
        )

    lines.extend(["## DeepSeek", ""])
    table(
        ["Split", "Valid", "Excluded"],
        [[k, v["valid"], v["excluded"]] for k, v in report["coverage"].items()],
    )
    for scope, section in report["deepseek"].items():
        show(scope, section)
    lines.extend(["## DeepSeek submetrics on the original bank", ""])
    table(
        ["Split", "Editor", "Method", *ref.LABELS, "H=0%"],
        [
            [label, scope, m, *[values[k] for k in (*ref.LABELS, "H=0%")]]
            for scope, section in report["deepseek"].items()
            for label, t in section["original"].items()
            for m, values in t["means"].items()
        ],
    )
    lines.extend(["## Editor swap and bank stability", ""])
    for ds, editors in report["rq2"].items():
        lines.extend([f"### {ds}", ""])
        if "layers" in editors["rome"]:
            table(
                ["Editor", "Policy", "Layer", *ref.LABELS, "H=0%"],
                [
                    [ed, k, v["layer"], *[v[m] for m in (*ref.LABELS, "H=0%")]]
                    for ed, r in editors.items()
                    for k, v in r["layers"].items()
                ],
            )
            table(
                [
                    "AlphaEdit contrast",
                    "Full ΔH",
                    "Minimum after omission",
                    "Maximum after omission",
                    "Most influential request",
                ],
                [
                    [key, t["delta"], t["minimum"], t["maximum"], t["most_influential"]]
                    for key, t in editors["alphaedit"]["leave_one_out"].items()
                ],
            )
        table(
            ["Editor", "Bank", "Layer", "Votes", "Tie", "Static H", "Dynamic H"],
            [
                [
                    ed,
                    bid,
                    b["selected_layer"],
                    b["bank_pick_counts"],
                    b["had_modal_tie"],
                    b["H"][STATIC],
                    b["H"][DYNAMIC],
                ]
                for ed, r in editors.items()
                for bid, b in r["banks"].items()
            ],
        )
        table(
            ["Editor", "Method", "Ten-bank H", "SD", "Ten minus original"],
            [
                [
                    ed,
                    m,
                    float(np.mean(s["means"])),
                    s["sd"],
                    r["ten_minus_original"][m]["delta"],
                ]
                for ed, r in editors.items()
                for m, s in r["stability"].items()
            ],
        )
    lines.extend(["## Exclusion sensitivity", ""])
    table(
        ["Split", "Remaining", "Fixed", "Static", "Dynamic"],
        [
            [
                label,
                v["Mean"]["n"],
                *[v["Mean"]["means"][m]["H"] for m in ("Fixed", STATIC, DYNAMIC)],
            ]
            for label, v in report["exclusions"].items()
            if "Mean" in v
        ],
    )
    lines.extend(["## Mechanism contrasts", ""])
    table(
        ["Split", "Method", *CONTROLS],
        [
            [label, m, *[r["mechanism"][k]["delta"] for k in CONTROLS]]
            for label, d in report["diagnostics"].items()
            for m, r in d["Mean"].items()
        ],
    )
    for cohort, groups in report["comparison"].items():
        lines.extend([f"## {cohort}", ""])
        for name, section in groups["plans"].items():
            show(f"Plan {name} · {' + '.join(section['models'])}", section)
            show(f"Plan {name} without Llama", section["leave_llama_out"])
            show(
                f"Plan {name} without Llama AlphaEdit",
                section["leave_llama_alphaedit_out"],
            )
            lines.extend(
                [f"### Plan {name} model contributions to mean H differences", ""]
            )
            table(
                ["Model", "Split", "Bank", "Static − Fixed", "Dynamic − Static"],
                [
                    [
                        model,
                        label,
                        mode,
                        v["static_minus_fixed"],
                        v["dynamic_minus_static"],
                    ]
                    for model, cols in section["contributions"].items()
                    for label, splits in cols.items()
                    for mode, v in splits.items()
                ],
            )
    lines.extend(["## Case inspection", ""])
    for ds, editors in report["cases"].items():
        for ed, examples in editors.items():
            for label, v in examples.items():
                prompt = " ".join(v["prompt"].split())
                lines.append(
                    f"- {ds} / {ed} / {label} ({v['case_id']}, ΔH {v['delta']:+.4f}) — {prompt} → {v['target']}"
                )
    return "\n".join(lines) + "\n"


def run():
    manifest = load_manifest()
    plan = read_json(PLAN)
    deep = deepseek_panels(manifest, plan)
    history, verified = historical()
    print("Plan A reproduced all Phase 28 evaluation sections", flush=True)
    standalone = {scope: tables(deep, cells) for scope, cells in SCOPES.items()}
    report = {
        "manifest_hash": fingerprint(manifest),
        "plan_hash": fingerprint(plan),
        "oprank_sha256": verify_frozen_oprank(),
        "historical_evaluation_exact": True,
        "inference": {
            "draws": ref.DRAWS,
            "original_seed": 2027,
            "matched_seed": 202705,
            "single_bank_seeds": {bid: 202705 + b for b, bid in enumerate(BANK_IDS, 1)},
            "full_valid": "Shared ID resampling within datasets, renormalized per model-editor cell. One sign per request.",
            "common_valid": "One four-model intersection per split, held constant across plans and omissions.",
            "weighting": "Equal datasets within KE Avg. and equal model-editor cell weights within each dataset.",
        },
        "historical_endpoint_count": 91284,
        "endpoint_count": plan["total"],
        "coverage": {
            ds: {
                "valid": len(deep[ds].keys),
                "excluded": len(manifest["datasets"][ds]["excluded"]),
            }
            for ds in ALL_DATASETS
        },
        "deepseek": standalone,
        "diagnostics": diagnostics(deep),
        "editor_interactions": interactions(deep),
        "exclusions": sensitivity(deep, manifest),
        "rq2": rq2(deep, plan, standalone),
        "comparison": plan_comparison(history, deep, verified),
        "cases": inspect_cases(deep, manifest, plan),
    }
    content = markdown(report).encode()
    save(P35_RESULTS_DIR / "phase35_report.json", report)
    atomic_write(P35_RESULTS_DIR / "phase35_tables.md", lambda f: f.write(content))


if __name__ == "__main__":
    run()
