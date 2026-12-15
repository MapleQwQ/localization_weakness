"""Regenerate descriptive diagnostics and three paper figures from frozen results.

Run with the repository's EasyEdit Python. All loads use the original analysis
panel order. Only descriptive_diagnostics.json and the six figures are written.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from locweak.assets import read_json
from locweak.empirical.config import DATA_DIR, PHASE7_MODELS, RESULTS_DIR
from locweak.empirical.statistics import distribution, summary
from locweak.eval_v8 import protocol as p
from locweak.eval_v8.analyze_eval import BASELINES, load_cells, sealed_inputs
from locweak.method_v8.data import panel

FIGURES = ROOT / "paper_ACL/figures"
NAMES = {
    "gpt-j-6b": "GPT-J-6B",
    "llama3.1": "Llama-3.1-8B-Instruct",
    "qwen3-8B": "Qwen3-8B",
}
METRICS = {"Eff": "eff", "Gen": "gen", "Loc": "loc", "KR": "kr", "H_emp": "h_score"}
ALL, TOP, SF = "OpRank-AllL", "OpRank-Top2", "Strong-Fixed"
ABLATIONS = (
    "Transfer-Only-AllL",
    "Spillover-Only-AllL",
    SF,
    "Raw-Cosine-AllL",
    "Swapped-Operator-AllL",
)
BLUE, RED, TEAL, GRAY = "#0072B2", "#D55E00", "#009E73", "#4D4D4D"
COLORS = (BLUE, RED)


def verify(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)


def empirical():
    study = read_json(RESULTS_DIR / "study1_effectiveness.json")["panels"]
    dependence = read_json(RESULTS_DIR / "study3_signals.json")["editor_dependence"]
    ids = [r["id"] for r in panel("empirical")]
    cells, correlations = {}, {}
    for model in NAMES:
        curves = []
        for editor in p.EDITORS:
            cell = f"{model}_{editor}"
            source = study[f"{model}/{editor}"]
            layers = np.arange(PHASE7_MODELS[model].depth)
            rows = p.strict_records(
                RESULTS_DIR / "scans",
                cell + "_empirical",
                ("case_id", "layer"),
                {"split": "empirical", "editor": editor},
            )
            verify(len(rows), len(ids) * len(layers))
            h = np.array([[rows[i, l]["h_score"] for l in layers] for i in ids])
            curve = h.mean(0)
            verify(curve, [v["mean"] for v in source["layer_profiles"]["h_score"]])
            policies = source["policies"]
            fixed, lga = [
                policies[k]["selection"]["mode"] for k in ("strong_fixed", "lga")
            ]
            cells[cell] = {
                "n": len(ids),
                "mean_H_emp": curve.tolist(),
                "se_H_emp": (h.std(0, ddof=1) / np.sqrt(len(ids))).tolist(),
                "strong_fixed_layer": fixed,
                "lga_layer": lga,
                "policy_H_emp": {
                    m: v["metrics"]["h_score"] for m, v in policies.items()
                },
            }
            curves.append(curve)
        rho = float(spearmanr(*curves).statistic)
        verify(rho, dependence[model]["profiles"]["h_score"]["layer_mean_rho"])
        correlations[model] = rho
    return {"cells": cells, "cross_editor_spearman": correlations}


def headroom(means):
    pair_gain = means["Pair-Oracle"] - means[SF]
    all_gain = means["All-L-Oracle"] - means[SF]
    return {
        **means,
        "fraction_all_L_headroom_retained": pair_gain / all_gain if all_gain else None,
    }


def summarize_holdout(frames, report):
    selections, shifts, ceilings, values = {}, {}, {}, {}
    ix = np.arange(report["verified"]["subjects"])
    for cell, frame in frames.items():
        model, editor = cell.rsplit("_", 1)
        pair = p.TOP2[model][editor]
        h, picks = frame["values"]["h_score"], frame["picks"]
        methods = (ALL, TOP, *ABLATIONS, *BASELINES.values(), "LGA", "Oracle")
        values[cell] = {}
        for method in methods:
            scores = {
                k: frame["values"][v][ix, picks[method]] for k, v in METRICS.items()
            }
            published = report["cells"][cell]["policies"][method]
            verify(
                [v.mean() for v in scores.values()],
                [published[k] for k in METRICS.values()],
            )
            values[cell][method] = scores
        chosen = picks[ALL]
        depth = h.shape[1]
        dist = distribution(chosen, depth)
        edges = np.linspace(0, depth, 5)
        selections[cell] = dict(
            **dist,
            median=float(np.median(chosen)),
            mean=float(chosen.mean()),
            quarter_edges=edges.tolist(),
            quarter_counts=np.histogram(chosen, edges)[0].tolist(),
            strong_fixed_layer=pair[0],
        )
        pair_h = h[:, pair]
        ceilings[cell] = dict(
            **{SF: h[:, pair[0]].mean(), TOP: h[ix, picks[TOP]].mean()},
            **{
                "Fair-Coin-Top2": pair_h.mean(),
                "Pair-Oracle": pair_h.max(1).mean(),
                "All-L-Oracle": h.max(1).mean(),
            },
        )
    for model in NAMES:
        delta = (
            frames[f"{model}_alphaedit"]["picks"][ALL]
            - frames[f"{model}_rome"]["picks"][ALL]
        )
        shifts[model] = {
            "deeper": int(sum(delta > 0)),
            "same": int(sum(delta == 0)),
            "earlier": int(sum(delta < 0)),
        }
    verify(list(shifts["llama3.1"].values()), [47, 2, 1])
    cell = "llama3.1_alphaedit"
    pair = p.TOP2["llama3.1"]["alphaedit"]
    verify(pair, (21, 16))
    changed = frames[cell]["picks"][TOP] == pair[1]
    diff = (values[cell][TOP]["H_emp"] - values[cell][SF]["H_emp"])[changed]
    switches = {
        "from_layer": pair[0],
        "to_layer": pair[1],
        "n": len(diff),
        "improved": int(sum(diff > 0)),
        "worsened": int(sum(diff < 0)),
        "tied": int(sum(diff == 0)),
        "mean_change": diff.mean(),
    }
    macro = {k: np.mean([v[k] for v in ceilings.values()]) for k in ceilings[cell]}
    groups = {}
    for name, models in (
        ("Llama + Qwen", ["llama3.1", "qwen3-8B"]),
        ("GPT-J", ["gpt-j-6b"]),
    ):
        members = [c for c, f in frames.items() if f["model"] in models]
        means = {
            m: np.mean([values[c][m]["H_emp"].mean() for c in members])
            for m in (ALL, *BASELINES.values(), "LGA", SF)
        }
        groups[name] = {
            "cells": members,
            "mean_H_emp": means,
            "AllL_minus_baseline": {
                m: means[ALL] - v for m, v in means.items() if m != ALL
            },
        }
    components = {}
    for baseline in ABLATIONS:
        per_cell = {c: {} for c in frames}
        macro_ci = {}
        for metric in METRICS:
            delta = np.array(
                [v[ALL][metric] - v[baseline][metric] for v in values.values()]
            )
            for c, row in zip(frames, delta, strict=True):
                per_cell[c][metric] = summary(row, p.DRAWS)
            macro_ci[metric] = summary(delta.mean(0), p.DRAWS)
        for test in report["primary_holm"]:
            if test["test"] == f"{ALL} vs {baseline}":
                verify(macro_ci["H_emp"]["ci95"], test["ci95"])
                verify(macro_ci["H_emp"]["mean"], test["mean"])
        components[f"{ALL} minus {baseline}"] = {"cells": per_cell, "macro": macro_ci}
    return {
        "layer_distributions": selections,
        "paired_layer_shifts": shifts,
        "oracle_ceilings": {
            "cells": {c: headroom(v) for c, v in ceilings.items()},
            "macro": headroom(macro),
            "llama_alphaedit_switch": switches,
            "reference": "Headroom above Strong-Fixed. Macro uses ratio of macro gains.",
        },
        "paired_component_bootstrap": components,
        "subgroup_H_emp": groups,
    }


def efficiency(timing):
    cells = {}
    for cell, timed in timing.items():
        methods, setup = timed["methods"], timed["setup"]
        speedup = {
            m: methods[m]["selection_s"]["mean"] / methods[ALL]["selection_s"]["mean"]
            for m in BASELINES.values()
        }
        fields = (
            "selection_s",
            "select_plus_edit_s",
            "peak_selection_mib",
            "peak_edit_mib",
            "amortized_s",
            "setup_s",
            "n",
        )
        cells[cell] = {
            "methods": {m: {k: v[k] for k in fields} for m, v in methods.items()},
            "setup": {
                k: setup[k]
                for k in (
                    "model_load_s",
                    "model_load_peak_mib",
                    "factor_preload_s",
                    "factor_preload_peak_mib",
                    "calibration_s",
                )
            },
            "matched_mean_selection_speedup": speedup,
        }
    ranges = {}
    for m in BASELINES.values():
        ratios = [v["matched_mean_selection_speedup"][m] for v in cells.values()]
        ranges[m] = [min(ratios), max(ratios)]
    return {
        "cells": cells,
        "matched_mean_selection_speedup_range": ranges,
        "definition": "Baseline / OpRank-AllL mean warm selection seconds in the same cell.",
    }


def save(fig, number, stem):
    fig.savefig(
        FIGURES / f"fig{number}_{stem}.pdf",
        metadata={"CreationDate": None, "ModDate": None},
    )
    fig.savefig(FIGURES / f"preview_fig{number}.png", dpi=200)
    plt.close(fig)


def panels(layer_label_y=0.02):
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(6.45, 2.25))
    fig.subplots_adjust(left=0.081, right=0.983, top=0.72, bottom=0.22, wspace=0.16)
    for ax, model in zip(axes, NAMES, strict=True):
        depth = PHASE7_MODELS[model].depth
        ax.set_title(f"{NAMES[model]} ($L$={depth})", fontsize=8.5, pad=5)
        ax.set_xlim(-0.8, depth - 0.2)
        ax.set_xticks([0, depth // 4, depth // 2, 3 * depth // 4, depth - 1])
        ax.tick_params(length=2, pad=2)
        ax.grid(axis="y", color="#e3e3e3", linewidth=0.5)
        ax.set_axisbelow(True)
    fig.supxlabel("Layer", fontsize=8.5, y=layer_label_y)
    return fig, axes


def legend(fig, handles):
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=len(handles),
        frameon=False,
        handlelength=1.4,
        handletextpad=0.4,
        columnspacing=1.3,
    )


def curves_figure(data):
    fig, axes = panels()
    for ax, model in zip(axes, NAMES, strict=True):
        for editor, color, ls in zip(p.EDITORS, COLORS, ("-", "--"), strict=True):
            row = data["cells"][f"{model}_{editor}"]
            mean, se = map(np.array, (row["mean_H_emp"], row["se_H_emp"]))
            layers = np.arange(len(mean))
            ax.plot(layers, mean, color=color, ls=ls, lw=1.35)
            ax.fill_between(
                layers, mean - se, mean + se, color=color, alpha=0.14, linewidth=0
            )
            fixed = row["strong_fixed_layer"]
            ax.axvline(fixed, color=color, ls=":", lw=0.7)
            ax.plot(fixed, mean[fixed], "^", color=color, ms=4.2)
        lga = row["lga_layer"]
        ax.axvline(lga, color=GRAY, dashes=(3, 2), lw=0.8)
        right = lga > len(mean) / 2
        ax.annotate(
            f"LGA L{lga}",
            (lga, 0.72 if right else 0.07),
            xytext=(-3 if right else 3, 0),
            textcoords="offset points",
            ha="right" if right else "left",
            color=GRAY,
        )
        rho = data["cross_editor_spearman"][model]
        label = f"ρ = {rho:+.3f}".replace("0.", ".").replace("-", "−")
        ax.text(
            0.50,
            0.97,
            label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            color=GRAY,
            bbox={"fc": "white", "ec": "none", "pad": 1},
        )
        ax.set_ylim(-0.025, 1)
    axes[0].set_ylabel(r"Mean $H_{\mathrm{emp}}$")
    legend(
        fig,
        [
            Line2D([], [], color=BLUE, ls="-", label="ROME"),
            Line2D([], [], color=RED, ls="--", label="Single-layer AlphaEdit"),
            Line2D([], [], marker="^", ls=":", color=GRAY, label="Strong-Fixed"),
            Line2D([], [], color=GRAY, dashes=(3, 2), label="LGA"),
        ],
    )
    save(fig, 1, "empirical_curves")


def adaptation_figure(data):
    fig, axes = panels(layer_label_y=0.115)
    fig.subplots_adjust(top=0.735, bottom=0.29)
    for ax, model in zip(axes, NAMES, strict=True):
        for sign, editor, color in zip((1, -1), p.EDITORS, COLORS, strict=True):
            row = data["layer_distributions"][f"{model}_{editor}"]
            counts = np.array(row["counts"])
            ax.bar(np.arange(len(counts)), sign * counts, width=0.84, color=color)
            ax.scatter(
                row["strong_fixed_layer"],
                sign * 33,
                marker="v" if sign > 0 else "^",
                color=color,
                s=18,
                zorder=4,
            )
            ax.scatter(
                row["median"],
                sign * 29,
                marker="D",
                facecolors="white",
                edgecolors=color,
                linewidths=1,
                s=15,
                zorder=4,
            )
        ax.axhline(0, color=GRAY, lw=0.65)
        ax.set_ylim(-36, 36)
        ax.set_yticks([-20, 0, 20], ["20", "0", "20"])
    axes[0].set_ylabel("Subjects")
    legend(
        fig,
        [
            Line2D([], [], color=BLUE, lw=4, label="ROME ↑"),
            Line2D([], [], color=RED, lw=4, label="AlphaEdit ↓"),
            Line2D([], [], color=GRAY, ls="", marker="v", label="SF"),
            Line2D([], [], marker="D", ls="", color=GRAY, mfc="white", label="med"),
        ],
    )
    n = data["paired_layer_shifts"]["llama3.1"]["deeper"]
    medians = [
        data["layer_distributions"][f"llama3.1_{e}"]["median"] for e in p.EDITORS
    ]
    fig.text(
        0.5,
        0.014,
        f"Llama-3.1    {n}/50 deeper under AlphaEdit (med L{medians[0]:g} → L{medians[1]:g})",
        ha="center",
        color=GRAY,
        fontsize=8.5,
    )
    save(fig, 3, "holdout_adaptation")


def method_figure():
    fig = plt.figure(figsize=(6.45, 2.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    columns = [0.012, 0.262, 0.512, 0.762]
    width = 0.225

    def box(x, y, w, h, edge, face, style="-"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.002,rounding_size=0.012",
                facecolor=face,
                edgecolor=edge,
                linestyle=style,
                linewidth=0.75,
            )
        )

    def label(j, y, text, **kwargs):
        ax.text(columns[j] + width / 2, y, text, ha="center", va="center", **kwargs)

    titles = [
        "Input & blind probes",
        "Rank-1 editor dual",
        "Forward geometry",
        "Midrank selection",
    ]
    for j, (x, title) in enumerate(zip(columns, titles, strict=True)):
        box(x, 0.212, width, 0.733, "#c7cdd0", "#fafbfb")
        label(j, 0.87, title, weight="bold", fontsize=8.2)
        ax.plot([x + 0.016, x + width - 0.016], [0.805, 0.805], color="#c7cdd0", lw=0.6)
        if j:
            ax.annotate(
                "",
                (x - 0.001, 0.60),
                (columns[j - 1] + width + 0.001, 0.60),
                arrowprops={
                    "arrowstyle": "-|>",
                    "color": GRAY,
                    "lw": 0.8,
                    "shrinkA": 0,
                    "shrinkB": 0,
                },
            )
    label(0, 0.735, r"$(x_{\rm edit}, s, y_{\rm old})$")
    label(0, 0.63, r"Fixed prefixes → $\hat g_1,\hat g_2$", color=BLUE)
    label(0, 0.51, "Base-LM co-targets")
    label(0, 0.414, r"$\log P_{W_0}(y_{\rm old}\mid p_{\rm sib})$")
    label(0, 0.307, r"Top $\leq 2$ → $\widehat{\mathcal{N}}_i$", color=RED)

    label(1, 0.73, "ROME · 2nd moment", color=BLUE)
    label(1, 0.61, r"$d_\ell = a_\ell / (b_\ell^\top a_\ell)$ (Eq. 2)")
    label(1, 0.48, "AlphaEdit · projector", color=RED)
    label(1, 0.375, r"$d_\ell = P_\ell k_\ell / (L_2{+}k_\ell^\top P_\ell k_\ell)$")
    label(1, 0.278, "Precomputed factors")

    label(2, 0.735, "Batched probe pass")
    label(2, 0.615, "Transfer", color=BLUE, weight="bold")
    label(
        2,
        0.504,
        r"$C_{i\ell}=\frac{1}{2}\sum_{\hat g} d_{i\ell}^{\mathcal{E}\top} k_\ell(\hat g)$",
    )
    label(2, 0.382, "Spillover", color=RED, weight="bold")
    label(
        2,
        0.295,
        r"$B_{i\ell}=\frac{1}{|\widehat{\mathcal{N}}|}\sum_{\hat n}|d_{i\ell}^{\mathcal{E}\top} k_\ell(\hat n)|$",
    )

    label(3, 0.738, "0 fitted parameters")
    label(3, 0.63, r"$S_{i\ell}=\frac{1}{2}[R_\ell(C_i)+R_\ell(-B_i)]$")
    label(3, 0.537, ALL, color=TEAL, weight="bold")
    label(3, 0.439, r"$\arg\max_{\ell\in[L]} S_{i\ell}$ · 0 cal.")
    label(3, 0.344, TOP, color=TEAL, weight="bold")
    label(3, 0.267, "Best of 20-cal pair")

    ax.text(0.014, 0.143, "Illustrative request · “Paris is in” (France)", weight="bold", va="center", fontsize=7.5)
    ax.text(0.014, 0.055, "Prefix: “In an encyclopedia…, Paris is in” · Sib.: “Lyon is in”", va="center", fontsize=6.7)
    box(0.505, 0.018, 0.482, 0.165, "#99716b", "white", "--")
    ax.text(
        0.746,
        0.133,
        "Hidden during selection",
        ha="center",
        va="center",
        weight="bold",
        fontsize=7.7,
    )
    ax.text(
        0.746,
        0.058,
        r"Target $y^*$ (editor) · Eval: $\mathcal{G}_r$, $\mathcal{N}_r$, MMLU-500",
        ha="center",
        va="center",
        fontsize=7.0,
    )
    save(fig, 2, "oprank_method")


def main():
    lock = p.checked_lock()
    report = read_json(p.OUT / "report_eval.json")
    if (lock, p.SEED, p.DRAWS) != (
        report["protocol_lock"],
        report["seed"],
        report["draws"],
    ):
        raise ValueError("Report and frozen protocol disagree")
    rows, _ = p.load_holdout_panel()
    models = PHASE7_MODELS
    metas = read_json(DATA_DIR / "split_audit.json")["base_models"]
    _, seals = sealed_inputs(rows, models, lock, metas)
    frames, timing = load_cells(rows, panel("calibration"), models, lock, metas, seals)
    if timing != report["efficiency"]:
        raise ValueError("Reconstructed timings differ from report")
    data = summarize_holdout(frames, report)
    data.update(
        split=p.SPLIT,
        subject_ids=[r["id"] for r in rows],
        seed=p.SEED,
        draws=p.DRAWS,
        bootstrap="Percentile CI. Average paired cell differences per subject before macro resampling.",
        efficiency=efficiency(timing),
        phase7_empirical=empirical(),
    )
    macro = np.mean(
        [
            frame["values"]["h_score"][np.arange(len(rows)), frame["picks"][ALL]].mean()
            for frame in frames.values()
        ]
    )
    verify(macro, report["secondary_macro"][ALL]["h_score"])
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8,
            "mathtext.fontset": "dejavusans",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.6,
            "axes.edgecolor": "#999999",
            "pdf.fonttype": 42,
        }
    )
    FIGURES.mkdir(exist_ok=True)
    curves_figure(data["phase7_empirical"])
    method_figure()
    adaptation_figure(data)
    (p.OUT / "descriptive_diagnostics.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        f"Verified {len(rows)} aligned subjects, {len(frames)} cells, all timing summaries."
    )
    print(
        f"Verified macro OpRank-AllL H_emp = {macro:.8f} and three published paired H_emp intervals."
    )
    print("Llama ROME → AlphaEdit:", data["paired_layer_shifts"]["llama3.1"])
    print("Cross-editor Spearman ρ:", data["phase7_empirical"]["cross_editor_spearman"])


if __name__ == "__main__":
    main()
