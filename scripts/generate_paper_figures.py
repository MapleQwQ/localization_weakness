#!/usr/bin/env python3
"""Generate all 4 CCF-A publication vector figures directly from verified artifacts."""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figure"
PREVIEW_DIR = ROOT / "paper" / "figure_preview"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B4965"
TEAL = "#2A9D8F"
CORAL = "#C84B31"
AMBER = "#D98A1A"
SLATE = "#5C677D"
BORDER = "#CBD5E1"
PURPLE = "#6D597A"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 9.4,
    "axes.labelsize": 8.8,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(PREVIEW_DIR / f"{stem}.png", dpi=240, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def make_fig1() -> None:
    """Fig. 1: Same Editor, Two Layer Choices (official-semantics DINM, 600-tok)."""
    rows = [
        json.loads(line)
        for line in (ROOT / "results/phase15/safety_audit.jsonl").read_text().splitlines()
        if line.strip()
    ]
    official = [r for r in rows if r["variant"] == "official_dinm"]

    def agg(model: str, tag: str) -> dict[str, float]:
        sub = [r for r in official if r["model"] == model and r["layer_tag"] == tag]
        assert sub, f"missing {model} {tag}"
        out = {}
        for k in ("Eff", "Loc-Reg", "Gen-Reg-C", "H-Score"):
            vals = [r["metrics_600"][k] for r in sub if r["metrics_600"][k] is not None]
            out[k] = float(np.mean(vals)) * 100.0
        out["n"] = len(sub)
        out["layer"] = int(round(np.mean([r["layer"] for r in sub])))
        return out

    llama_nat = agg("llama3.1", "native_dinm_loc")
    llama_fix = agg("llama3.1", "fixed_late")
    qwen_nat = agg("qwen3-8B", "native_dinm_loc")
    qwen_fix = agg("qwen3-8B", "fixed_late")

    # Sized cleanly for single-column readability (scaled ~0.58x in sigconf -> >= 6.5pt)
    fig, axes = plt.subplots(1, 2, figsize=(5.9, 2.55), sharey=True)
    metrics = ["Gen-Reg-C ↓", "Loc-Reg ↓", "H-Score ↑"]
    keys = ["Gen-Reg-C", "Loc-Reg", "H-Score"]
    x = np.arange(len(metrics))
    w = 0.36

    panels = [
        (axes[0], f"Llama-3.1 (n={int(llama_nat['n'])}, 1 Q)",
         llama_nat, llama_fix, f"DINM-Loc (L{llama_nat['layer']})", f"Fixed-Late (L{llama_fix['layer']})"),
        (axes[1], f"Qwen3-8B (n={int(qwen_nat['n'])}, 1 Q)",
         qwen_nat, qwen_fix, f"DINM-Loc (L{qwen_nat['layer']})", f"Fixed-Late (L{qwen_fix['layer']})"),
    ]

    for ax, title, nat, fix, lbl_nat, lbl_fix in panels:
        y_nat = [nat[k] for k in keys]
        y_fix = [fix[k] for k in keys]
        b1 = ax.bar(x - w / 2, y_nat, w, color=CORAL, edgecolor="white", linewidth=0.6, label=lbl_nat)
        b2 = ax.bar(x + w / 2, y_fix, w, color=NAVY, edgecolor="white", linewidth=0.6, label=lbl_fix)
        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 2.5,
                    f"{val:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=8.3,
                    fontweight="bold",
                    color="#1A1A1A",
                )
        ax.set_title(title, pad=8, fontsize=10.2, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=8.8)
        ax.tick_params(axis="y", labelsize=8.8)
        ax.set_ylim(0, 148)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.legend(frameon=True, facecolor="white", edgecolor=BORDER, loc="upper right", fontsize=8.4)

    axes[0].set_ylabel("Mean Score / Regression (%)", fontsize=9.4)
    ratio = llama_nat["Gen-Reg-C"] / llama_fix["Gen-Reg-C"]
    axes[0].annotate(
        f"{llama_nat['Gen-Reg-C']:.0f}% vs. {llama_fix['Gen-Reg-C']:.1f}%\n({ratio:.0f}× lower)",
        xy=(0 + w / 2 + 0.14, llama_fix["Gen-Reg-C"] + 2.0),
        xytext=(1.32, 48),
        fontsize=8.0,
        color=NAVY,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", fc="#EEF6FA", ec=NAVY, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.0, connectionstyle="arc3,rad=-0.18"),
    )
    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig1_safety_layers")


def make_fig2_layer_scan() -> None:
    """Fig. 2: Localization Scores vs Realized Edit Outcomes (3 tasks x 2 rows)."""
    with open(ROOT / "results/phase1/summary/rq1_layer_scan.csv") as f:
        scan_rows = list(csv.DictReader(f))

    def load_profile(task: str, model: str):
        sub = [r for r in scan_rows if r["task"] == task and r["model"] == model and r["kind"] == "profile"]
        sub.sort(key=lambda r: int(r["layer"]))
        layers = np.array([int(r["layer"]) for r in sub])
        h = np.array([float(r["H-Score"]) for r in sub])
        gen_c = np.array([float(r["Gen-Reg-C"]) for r in sub])
        return layers, h, gen_c

    def load_picks(group_dir: str) -> dict[str, Counter]:
        rows = [
            json.loads(line)
            for line in (ROOT / "results/phase1/layer_scan" / group_dir / "locators.jsonl").read_text().splitlines()
            if line.strip()
        ]
        out: dict[str, Counter] = {}
        for r in rows:
            out.setdefault(r["method"], Counter())[int(r["selected_layers"][0])] += 1
        return out

    specs = [
        ("Factual (Llama-3.1, n=20*)", "factual", "llama3.1", "factual_llama3.1", 24,
         [("ROME-CT", TEAL), ("WilKE", CORAL)]),
        ("Safety (Llama-3.1, n=20, 2 Qs)", "safety", "llama3.1", "safety_llama3.1", 24,
         [("DINM-Loc", CORAL), ("FiDAL", AMBER)]),
        ("Code (Qwen2.5-Coder, n=7)", "code", "qwencoder", "code_qwencoder_C3", 21,
         [("CREME-Loc", PURPLE)]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(7.1, 3.7), sharex="col",
                             gridspec_kw={"height_ratios": [1.15, 1.0]})

    for col, (title, task, model, gdir, fixed_l, loc_specs) in enumerate(specs):
        layers, h, gen_c = load_profile(task, model)
        picks = load_picks(gdir)
        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        ax_top.plot(layers, h, color=NAVY, linewidth=1.6, marker="o", markersize=2.5, label="Realized H-Score ↑")
        ax_top.fill_between(layers, 0, h, color=NAVY, alpha=0.10)
        ax_top.plot(layers, gen_c, color=CORAL, linewidth=1.2, linestyle="--", label="Gen-Reg-C ↓")
        ax_top.axvline(fixed_l, color=TEAL, linestyle=":", linewidth=1.2, label=f"Fixed-Late (L{fixed_l})")
        ax_top.set_title(title, fontweight="bold", pad=6, fontsize=8.3)
        ax_top.set_ylim(-0.04, 1.08)
        ax_top.grid(axis="y", linestyle="--", alpha=0.35)
        if col == 0:
            ax_top.set_ylabel("Realized Outcome")
            ax_top.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.6)
        elif col == 1:
            ax_top.annotate(
                f"L31 collapse\n(Gen-Reg-C={gen_c[-1]:.3f})",
                xy=(31, gen_c[-1]), xytext=(6.5, 0.84),
                fontsize=6.6, color=CORAL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.85),
            )
        else:
            best_l = int(layers[int(np.argmax(h))])
            ax_top.annotate(
                f"Late peaks (L18, L{best_l})",
                xy=(best_l, h[best_l]), xytext=(1.5, 0.72),
                fontsize=6.6, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.85),
            )

        width = 0.72 if len(loc_specs) == 1 else 0.42
        offsets = [0.0] if len(loc_specs) == 1 else [-0.22, 0.22]
        max_cnt = 1
        for (mname, color), off in zip(loc_specs, offsets):
            cnts = np.array([picks[mname].get(int(l), 0) for l in layers])
            max_cnt = max(max_cnt, int(cnts.max()))
            ax_bot.bar(layers + off, cnts, width=width, color=color, alpha=0.88, label=mname)
        ax_bot.axvline(fixed_l, color=TEAL, linestyle=":", linewidth=1.1)
        ax_bot.set_xlabel("Transformer Layer Index")
        ax_bot.grid(axis="y", linestyle="--", alpha=0.35)
        ax_bot.set_axisbelow(True)
        if col == 2:
            ax_bot.set_ylim(0, 2.55)
            ax_bot.set_yticks([0, 1, 2])
            ax_bot.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER,
                          fontsize=6.1, handlelength=1.1, borderpad=0.3)
            ax_bot.text(
                0.98, 0.96,
                "Top-20% Hit (n=7):\n71% raw → 7% tie-split\n→ 0% positive-H\n(MBPP dev: 18/20 ties)",
                transform=ax_bot.transAxes,
                ha="right", va="top", fontsize=5.8,
                color="#4A2C5A",
                bbox=dict(boxstyle="round,pad=0.20", fc="#F7F2FA", ec=PURPLE, lw=0.7),
            )
        else:
            ax_bot.set_ylim(0, max_cnt * 1.28 + 0.5)
            ax_bot.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.8)
        if col == 0:
            ax_bot.set_ylabel("Selection Count")

    fig.tight_layout(h_pad=0.45, w_pad=0.9)
    save_fig(fig, "fig2_layer_scan")


def _card(ax, x, y, w, h, title, body, fc, ec, badge, title_color):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.022",
        facecolor=fc, edgecolor=ec, linewidth=1.15,
    )
    ax.add_patch(patch)
    ax.plot([x + 0.008, x + w - 0.008], [y + h - 0.105, y + h - 0.105], color=ec, alpha=0.25, lw=0.8)
    ax.text(
        x + 0.017, y + h - 0.052, badge,
        color="white", fontsize=6.9, fontweight="bold",
        ha="center", va="center",
        bbox=dict(boxstyle="circle,pad=0.19", fc=ec, ec="none"),
    )
    ax.text(
        x + 0.036, y + h - 0.052, title,
        color=title_color, fontsize=7.0, fontweight="bold", ha="left", va="center",
    )
    ax.text(
        x + 0.010, y + h - 0.125, body,
        color="#1E293B", fontsize=6.25, ha="left", va="top", linespacing=1.38,
    )


def make_fig3_workflow() -> None:
    """Fig. 3: From Short-Run Edits to a Layer Decision (Smooth F-PER & Witnessed)."""
    fig, ax = plt.subplots(figsize=(7.6, 3.35))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    online_bg = FancyBboxPatch(
        (0.006, 0.255), 0.988, 0.735,
        boxstyle="round,pad=0.0,rounding_size=0.022",
        facecolor="#F8FAFC", edgecolor=NAVY, linewidth=1.05,
    )
    ax.add_patch(online_bg)
    ax.text(
        0.020, 0.955,
        "Online Layer Selection  (Request-Visible Inputs + Frozen 24-Seq Synthetic Bank Only)",
        fontsize=8.0, fontweight="bold", color=NAVY, ha="left", va="center",
    )

    card_y, card_h = 0.355, 0.560
    _card(
        ax, 0.018, card_y, 0.232, card_h,
        "Short-Run Probe",
        "Pre-gen $\\leq 2$ factual peers\n"
        "($\\bar{\\ell}_{W_0}(y_{old}) > \\bar{\\ell}_{W_0}(y^*)$).\n"
        "For $\\ell\\in\\mathcal{C}_8(L)$, run $\\leq m$\n"
        "steps of target editor; record\n"
        "NLL gain $G_\\ell$, KL $K_\\ell$, &\n"
        "peer flips, then byte-restore.",
        fc="#FFFFFF", ec=NAVY, badge="1", title_color=NAVY,
    )
    _card(
        ax, 0.275, card_y, 0.228, card_h,
        "Smooth F-PER Rank",
        "Exact full-vocab KL $K_\\ell$\n"
        "(24 seqs, 3 domains, FP32).\n"
        "Score $\\ell \\in \\mathcal{C}_8(L)$:\n"
        "$S_\\ell = \\frac{\\max(G_\\ell,0)}{1 + K_\\ell / \\tau_K},\\; \\tau_K=0.02$\n"
        "Sort $(-S_\\ell, K_\\ell, \\ell)$; abstain\n"
        "if $\\max_\\ell S_\\ell \\leq 10^{-6}$.",
        fc="#EEF6FA", ec=NAVY, badge="2", title_color=NAVY,
    )
    _card(
        ax, 0.528, card_y, 0.248, card_h,
        "Factual Witness Veto",
        "Factual only (peer prompt\n"
        "omits $y^*$; flip iff mean log-\n"
        "prob $\\bar{\\ell}(y^*) > \\bar{\\ell}(y_{old})$).\n"
        "If $\\ell_1$ flips a witness, pick\n"
        "first 0-flip $\\ell$ ($K_\\ell\\leq 0.02$,\n"
        "$S_\\ell\\geq 0.5S_{\\ell_1}$); else keep $\\ell_1$.",
        fc="#FDF6EC", ec=AMBER, badge="3", title_color="#9C5700",
    )
    _card(
        ax, 0.802, card_y, 0.180, card_h,
        "Full Edit",
        "Apply full $T$-step\n"
        "edit once at the\n"
        "selected layer $\\ell^*$.\n\n"
        "Safety & Code\n"
        "bypass Stage 3\n"
        "($\\ell^* = \\ell_1$).",
        fc="#EDF7F6", ec=TEAL, badge="4", title_color="#1B6B63",
    )

    arrow_kw = dict(arrowstyle="-|>,head_length=0.45,head_width=0.25", lw=1.25, color=NAVY)
    mid_y = card_y + card_h / 2
    ax.add_patch(FancyArrowPatch((0.251, mid_y), (0.274, mid_y), **arrow_kw))
    ax.add_patch(FancyArrowPatch((0.504, mid_y), (0.527, mid_y), **arrow_kw))
    ax.add_patch(FancyArrowPatch((0.777, mid_y), (0.801, mid_y), **arrow_kw))

    bx1, bx2, by = 0.389, 0.892, 0.292
    ax.plot([bx1, bx1, bx2], [card_y, by, by], linestyle="--", color=TEAL, linewidth=1.15)
    ax.add_patch(FancyArrowPatch(
        (bx2, by), (bx2, card_y),
        arrowstyle="-|>,head_length=0.42,head_width=0.22", lw=1.15, color=TEAL,
    ))
    ax.text(
        0.640, by, "Safety & Code bypass Stage 3 (use $\\ell^*=\\ell_1$)",
        fontsize=6.9, fontweight="bold", color="#1B6B63", ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.16", fc="#F8FAFC", ec="none"),
    )

    ax.plot([0.006, 0.994], [0.210, 0.210], linestyle=(0, (4, 3)), color=CORAL, linewidth=1.15)
    ax.text(
        0.50, 0.210, "Unobserved During Selection (Offline Benchmark Evaluation Endpoints)",
        fontsize=7.1, fontweight="bold", color=CORAL, ha="center", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none"),
    )

    eval_box = FancyBboxPatch(
        (0.006, 0.015), 0.988, 0.155,
        boxstyle="round,pad=0.0,rounding_size=0.022",
        facecolor="#FFF5F3", edgecolor=CORAL, linewidth=0.95, linestyle="--",
    )
    ax.add_patch(eval_box)
    ax.text(
        0.50, 0.092,
        "Factual: held-out CounterFact locality & paraphrase  |  "
        "Safety: $\\leq$600-tok gen / 512-tok classifier & code (benign prompt in DINM)\n"
        "Code: cross-task peer recovery & disjoint HumanEval / MMLU-200 panels",
        fontsize=6.2, color="#7A2416", ha="center", va="center", linespacing=1.45,
    )

    save_fig(fig, "fig3_workflow")


def make_fig4() -> None:
    """Fig. 4: What Happens When a Witness Changes the Layer?"""
    p3 = json.loads((ROOT / "results/phase3_blind/phase3_blind_summary.json").read_text())
    flow = p3["fig4"]["flow"]
    prec = p3["fig4"]["precision"]
    events = p3["fig4"]["events"]

    # Dynamically compute baseline-correct locality counts and total verified witness entities
    base_denoms: dict[tuple[str, str], int] = {}
    total_valid_entities = 0
    total_parsed_entities = 0
    for m in ("llama3.1", "qwen3-8B"):
        base = json.loads((ROOT / "results/phase3_blind" / f"factual_{m}/baseline.json").read_text())
        for cid, row in base["cases"].items():
            base_denoms[(m, str(cid))] = sum(1 for x in row["locality"] if x.get("correct"))
        locs = [
            json.loads(l)
            for l in (ROOT / "results/phase3_blind" / f"factual_{m}/locations.jsonl").read_text().splitlines()
            if l.strip()
        ]
        for r in locs:
            if r["method"] == "Witnessed-Smooth-F-PER":
                total_valid_entities += int(r["metadata"].get("witness_valid_count", 0))
                total_parsed_entities += len(r["metadata"].get("witness_entities", []))

    n_req = int(flow["requests"])
    n_with_w = int(flow["valid_witness"])
    n_flip = int(flow["top_flipped"])
    n_reroute = int(flow["reselected"])
    n_saved = int(prec["saved"])
    n_tied = sum(1 for e in events if abs(e["delta_loc_reg"]) < 1e-9)
    n_harmed = sum(1 for e in events if e["delta_loc_reg"] > 1e-9)
    assert n_saved + n_tied + n_harmed == n_reroute

    llama_ev = sorted([e for e in events if e["model"] == "llama3.1"], key=lambda e: (e["delta_loc_reg"], -e["delta_h"]))
    qwen_ev = sorted([e for e in events if e["model"] == "qwen3-8B"], key=lambda e: (e["delta_loc_reg"], -e["delta_h"]))
    ordered = llama_ev + qwen_ev

    l_saved = sum(1 for e in llama_ev if e["delta_loc_reg"] < -1e-9)
    l_harm = sum(1 for e in llama_ev if e["delta_loc_reg"] > 1e-9)
    q_saved = sum(1 for e in qwen_ev if e["delta_loc_reg"] < -1e-9)
    q_harm = sum(1 for e in qwen_ev if e["delta_loc_reg"] > 1e-9)

    fig = plt.figure(figsize=(7.7, 4.75))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.14, 2.35], wspace=0.58)
    ax_f = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    ax_f.set_xlim(0, 1)
    ax_f.set_ylim(0, 1)
    ax_f.axis("off")
    ax_f.set_title("Blind Audit Funnel", fontweight="bold", pad=8)

    pct_w = n_with_w / n_req * 100.0
    pct_e = total_valid_entities / total_parsed_entities * 100.0
    stages = [
        (0.83, f"{n_req} model-request pairs", f"{n_req//2} paired subjects × 2 models", "#EEF6FA", NAVY),
        (0.64, f"{n_with_w}/{n_req} pairs ({pct_w:.1f}%)",
         f"{total_valid_entities}/{total_parsed_entities} entities ({pct_e:.2f}%)", "#EEF6FA", NAVY),
        (0.45, f"{n_flip} top-1 flipped", "Witness flips in probe at $\\ell_1$", "#FDF6EC", AMBER),
        (0.26, f"{n_reroute} rerouted events", "Zero-flip layer on safe plateau", "#EDF7F6", TEAL),
    ]
    for y, main_t, sub_t, fc, ec in stages:
        patch = FancyBboxPatch((0.02, y - 0.062), 0.96, 0.124,
                               boxstyle="round,pad=0.0,rounding_size=0.03",
                               facecolor=fc, edgecolor=ec, linewidth=1.05)
        ax_f.add_patch(patch)
        ax_f.text(0.50, y + 0.020, main_t, ha="center", va="center", fontsize=7.5, fontweight="bold", color="#1A1A1A")
        ax_f.text(0.50, y - 0.024, sub_t, ha="center", va="center", fontsize=6.4, color="#444444")

    for y1, y2 in [(0.766, 0.704), (0.576, 0.514), (0.386, 0.324)]:
        ax_f.add_patch(FancyArrowPatch((0.50, y1), (0.50, y2),
                                       arrowstyle="-|>,head_length=0.4,head_width=0.22", lw=1.05, color=SLATE))

    lo, hi = prec["ci_95"]
    summary_box = FancyBboxPatch((0.02, 0.015), 0.96, 0.155,
                                 boxstyle="round,pad=0.0,rounding_size=0.03",
                                 facecolor="#FFFFFF", edgecolor=BORDER, linewidth=1.05)
    ax_f.add_patch(summary_box)
    ax_f.text(
        0.50, 0.092,
        f"Rescued: {n_saved}/{n_reroute} ({n_saved/n_reroute*100:.1f}%)\n"
        f"95% CI*: [{lo*100:.1f}%, {hi*100:.1f}%]\n"
        f"Tied: {n_tied}/{n_reroute}  |  Harmed: {n_harmed}/{n_reroute}\n"
        f"Subjects: {prec['subjects_saved']}/{prec['subjects_reselected']} improved",
        ha="center", va="center", fontsize=6.6, color="#222222", linespacing=1.35,
    )

    y_coords = np.array([i if i < len(llama_ev) else i + 0.9 for i in range(len(ordered))])
    deltas = [e["delta_loc_reg"] for e in ordered]
    colors = [
        TEAL if e["delta_loc_reg"] < -1e-9 else (CORAL if e["delta_loc_reg"] > 1e-9 else "#9AA5B1")
        for e in ordered
    ]

    ax_b.axvline(0.0, color="#333333", linewidth=0.9)
    ax_b.barh(y_coords, deltas, height=0.66, color=colors, edgecolor="white", linewidth=0.4)
    for yc, e in zip(y_coords, ordered):
        if abs(e["delta_loc_reg"]) < 1e-9:
            ax_b.plot(0.0, yc, "o", color="#64748B", markersize=3.5, zorder=5)

    ylabels = []
    for e in ordered:
        star = " ★" if e["natural_overlap"] else ""
        cid = str(e["case_id"])
        ylabels.append(f"#{cid} (L{e['veto_from']}→L{e['veto_to']}){star}")

    ax_b.set_yticks(y_coords)
    ax_b.set_yticklabels(ylabels, fontsize=6.7)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-1.12, 1.88)
    ax_b.set_xlabel("Per-Event Locality Regression Change $\\Delta$Loc-Reg (negative = rescued)", fontsize=8.0)
    ax_b.set_title(f"All {n_reroute} Rerouted Events (★ = natural witness overlap)", fontweight="bold", pad=8)
    ax_b.grid(axis="x", linestyle="--", alpha=0.35)
    ax_b.set_axisbelow(True)

    sep_y = len(llama_ev) - 0.05
    ax_b.axhline(sep_y, color=BORDER, linestyle="--", linewidth=0.95)
    ax_b.text(-1.08, 13.0, f"Llama-3.1\n{l_saved}/{len(llama_ev)} rescued\n{l_harm} harmed",
              fontsize=6.2, fontweight="bold", color=NAVY, va="bottom", ha="left",
              bbox=dict(boxstyle="round,pad=0.20", fc="#EEF6FA", ec=NAVY, lw=0.65))
    ax_b.text(-1.08, 22.8, f"Qwen3-8B\n{q_saved}/{len(qwen_ev)} rescued\n{q_harm} harmed",
              fontsize=6.2, fontweight="bold", color=PURPLE, va="bottom", ha="left",
              bbox=dict(boxstyle="round,pad=0.20", fc="#F7F2FA", ec=PURPLE, lw=0.65))

    for yc, e in zip(y_coords, ordered):
        cid = str(e["case_id"])
        dh = e["delta_h"]
        dloc = e["delta_loc_reg"]
        extra = ""
        if e["delta_loc_reg"] > 1e-9:
            denom = base_denoms[(e["model"], cid)]
            err_before = int(round(e["loc_reg"][0] * denom))
            err_after = int(round(e["loc_reg"][1] * denom))
            extra = f" [{err_before}/{denom}→{err_after}/{denom} err]"
        elif e["model"] == "llama3.1" and cid == "16619":
            extra = " (H drop!)"
        txt_x = max(dloc, 0.0) + 0.04
        color_txt = CORAL if dh < -0.05 else (TEAL if dh > 0.05 else "#555555")
        ax_b.text(txt_x, yc, f"$\\Delta H$={dh:+.2f}{extra}", va="center", ha="left",
                  fontsize=6.3, color=color_txt, fontweight=("bold" if extra else "normal"))

    save_fig(fig, "fig4_witness_audit")


def main() -> None:
    make_fig1()
    make_fig2_layer_scan()
    make_fig3_workflow()
    make_fig4()
    print("Regenerated all 4 figures cleanly in", FIG_DIR)


if __name__ == "__main__":
    main()
