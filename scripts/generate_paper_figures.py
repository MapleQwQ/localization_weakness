#!/usr/bin/env python3
"""Generate all 4 CCF-A publication vector figures at native 1:1 acmart column widths."""

from __future__ import annotations

from collections import Counter
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper" / "figure"
PREVIEW_DIR = ROOT / "paper" / "figure_preview"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#1B4965"
BLUE_BD = "#4A7FB5"
BLUE_BG = "#EDF4FB"
GREEN_BD = "#3D8B5B"
GREEN_BG = "#ECF7F0"
ORANGE_BD = "#D4772C"
ORANGE_BG = "#FDF3EA"
TEAL = "#2A9D8F"
CORAL = "#C84B31"
AMBER = "#D98A1A"
SLATE = "#5C677D"
BORDER = "#CBD5E1"
PURPLE = "#6D597A"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 8.8,
    "axes.labelsize": 8.3,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(PREVIEW_DIR / f"{stem}.png", dpi=240, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def make_fig1() -> None:
    """Fig. 1: Same Editor, Two Layer Choices (native single-column width ~3.33 in)."""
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

    # Native 1:1 acmart single-column width (3.55 in -> ~94% scale, keeping fonts ~8pt!)
    fig, axes = plt.subplots(1, 2, figsize=(3.65, 1.95), sharey=True)
    metrics = ["Code\nReg↓", "Loc\nReg↓", "H↑"]
    keys = ["Gen-Reg-C", "Loc-Reg", "H-Score"]
    x = np.arange(len(metrics))
    w = 0.37

    panels = [
        (axes[0], f"Llama-3.1 (n={int(llama_nat['n'])}, 1Q)",
         llama_nat, llama_fix, f"DINM L{llama_nat['layer']}", f"Fixed L{llama_fix['layer']}"),
        (axes[1], f"Qwen3-8B (n={int(qwen_nat['n'])}, 1Q)",
         qwen_nat, qwen_fix, f"DINM L{qwen_nat['layer']}", f"Fixed L{qwen_fix['layer']}"),
    ]

    for ax, title, nat, fix, lbl_nat, lbl_fix in panels:
        y_nat = [nat[k] for k in keys]
        y_fix = [fix[k] for k in keys]
        b1 = ax.bar(x - w / 2, y_nat, w, color=CORAL, edgecolor="white", linewidth=0.5, label=lbl_nat)
        b2 = ax.bar(x + w / 2, y_fix, w, color=NAVY, edgecolor="white", linewidth=0.5, label=lbl_fix)
        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_height()
                txt = "100" if val >= 99.9 else f"{val:.1f}"
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 2.8,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold",
                    color="#1A1A1A",
                )
        ax.set_title(title, pad=5, fontsize=8.4, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, fontsize=7.8)
        ax.tick_params(axis="y", labelsize=7.8)
        ax.set_ylim(0, 160)
        ax.set_yticks([0, 50, 100])
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
        ax.legend(frameon=True, facecolor="white", edgecolor=BORDER, loc="upper right",
                  fontsize=7.1, handlelength=1.1, borderpad=0.25, labelspacing=0.2)

    axes[0].set_ylabel("Mean (%)", fontsize=8.2)
    ratio = llama_nat["Gen-Reg-C"] / llama_fix["Gen-Reg-C"]
    axes[0].annotate(
        f"{ratio:.0f}× less",
        xy=(0 + w / 2, llama_fix["Gen-Reg-C"] + 16.0),
        xytext=(-0.34, 136),
        fontsize=7.3,
        color=NAVY,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="#EEF6FA", ec=NAVY, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9, connectionstyle="arc3,rad=-0.18"),
    )
    fig.tight_layout(w_pad=0.7)
    save_fig(fig, "fig1_safety_layers")


def make_fig2_layer_scan() -> None:
    """Fig. 2: Localization Scores vs Realized Edit Outcomes (native double-col 7.0 in)."""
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
        ("Safety (Llama-3.1, n=20, 2Qs)", "safety", "llama3.1", "safety_llama3.1", 24,
         [("DINM-Loc", CORAL), ("FiDAL", AMBER)]),
        ("Code (Qwen2.5-Coder, n=7)", "code", "qwencoder", "code_qwencoder_C3", 21,
         [("CREME-Loc", PURPLE)]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(7.0, 2.18), sharex="col",
                             gridspec_kw={"height_ratios": [1.15, 0.95]})

    for col, (title, task, model, gdir, fixed_l, loc_specs) in enumerate(specs):
        layers, h, gen_c = load_profile(task, model)
        picks = load_picks(gdir)
        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        ax_top.plot(layers, h, color=NAVY, linewidth=1.5, marker="o", markersize=2.3, label="H-Score ↑")
        ax_top.fill_between(layers, 0, h, color=NAVY, alpha=0.10)
        ax_top.plot(layers, gen_c, color=CORAL, linewidth=1.2, linestyle="--", label="Gen-Reg-C ↓")
        ax_top.axvline(fixed_l, color=TEAL, linestyle=":", linewidth=1.2, label="Fixed L24 / L21")
        ax_top.set_title(title, fontweight="bold", pad=4, fontsize=8.6)
        ax_top.set_ylim(-0.04, 1.08)
        ax_top.set_yticks([0.0, 0.5, 1.0])
        ax_top.grid(axis="y", linestyle="--", alpha=0.35)
        if col == 0:
            ax_top.set_ylabel("Outcome", fontsize=8.3)
            ax_top.text(23.2, 0.88, "L24", fontsize=6.9, color=TEAL, fontweight="bold", ha="right")
        elif col == 1:
            ax_top.annotate(
                f"L31 ({gen_c[-1]:.3f})",
                xy=(31, gen_c[-1]), xytext=(11.5, 0.87),
                fontsize=7.4, color=CORAL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9),
            )
            ax_top.text(23.1, 0.28, "L24", fontsize=6.9, color=TEAL, fontweight="bold", ha="right")
        else:
            best_l = int(layers[int(np.argmax(h))])
            ax_top.annotate(
                f"Peaks L18, L{best_l}",
                xy=(best_l, h[best_l]), xytext=(1.5, 0.72),
                fontsize=7.4, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9),
            )
            ax_top.text(20.4, 0.88, "L21", fontsize=6.9, color=TEAL, fontweight="bold", ha="right")

        width = 0.72 if len(loc_specs) == 1 else 0.44
        offsets = [0.0] if len(loc_specs) == 1 else [-0.22, 0.22]
        max_cnt = 1
        for (mname, color), off in zip(loc_specs, offsets):
            cnts = np.array([picks[mname].get(int(l), 0) for l in layers])
            max_cnt = max(max_cnt, int(cnts.max()))
            ax_bot.bar(layers + off, cnts, width=width, color=color, alpha=0.88,
                       label=("FiDAL variant" if mname == "FiDAL" else mname))
        ax_bot.axvline(fixed_l, color=TEAL, linestyle=":", linewidth=1.1)
        ax_bot.set_xlabel("Layer Index", fontsize=8.2)
        ax_bot.grid(axis="y", linestyle="--", alpha=0.35)
        ax_bot.set_axisbelow(True)
        if col == 2:
            ax_bot.set_ylim(0, 2.55)
            ax_bot.set_yticks([0, 1, 2])
            ax_bot.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER,
                          fontsize=7.1, handlelength=1.1, borderpad=0.22)
            ax_bot.text(
                0.98, 0.96,
                "Top-20%: 71% raw\n7% tie → 0% pos-H",
                transform=ax_bot.transAxes,
                ha="right", va="top", fontsize=6.9,
                color="#4A2C5A",
                bbox=dict(boxstyle="round,pad=0.20", fc="#F7F2FA", ec=PURPLE, lw=0.7),
            )
        else:
            ax_bot.set_ylim(0, max_cnt * 1.28 + 0.5)
            ax_bot.set_yticks([0, 10, 20])
            ax_bot.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER,
                          fontsize=7.2, handlelength=1.1, borderpad=0.22)
        if col == 0:
            ax_bot.set_ylabel("Picks", fontsize=8.3)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 1.02),
               ncol=3, frameon=True, facecolor="white", edgecolor=BORDER,
               fontsize=7.3, handlelength=1.6, columnspacing=1.4, borderpad=0.25)
    fig.tight_layout(rect=(0, 0, 1, 0.91), h_pad=0.32, w_pad=0.8)
    save_fig(fig, "fig2_layer_scan")


def _pill(ax, x, y, w, h, text, fc="white", ec=BLUE_BD, tc="#1E293B", fs=7.7, bold=False, lw=0.95, ls="-"):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3,
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fs,
        fontweight=("bold" if bold else "normal"), color=tc, zorder=4, linespacing=1.22,
    )


def _panel(ax, x, y, w, h, title, fc, ec, hc, badge):
    outer = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.0,rounding_size=0.020",
        facecolor=fc, edgecolor=ec, linewidth=1.2, zorder=1,
    )
    ax.add_patch(outer)
    # Header bar
    hdr = FancyBboxPatch(
        (x, y + h - 0.125), w, 0.125,
        boxstyle="round,pad=0.0,rounding_size=0.020",
        facecolor=hc, edgecolor=ec, linewidth=1.0, zorder=2,
    )
    ax.add_patch(hdr)
    # Square off bottom corners of header
    ax.add_patch(Rectangle((x + 0.002, y + h - 0.125), w - 0.004, 0.03, facecolor=hc, edgecolor="none", zorder=2))
    ax.plot([x, x + w], [y + h - 0.125, y + h - 0.125], color=ec, lw=0.9, zorder=3)
    ax.text(
        x + 0.022, y + h - 0.062, badge,
        color="white", fontsize=7.6, fontweight="bold", ha="center", va="center", zorder=4,
        bbox=dict(boxstyle="circle,pad=0.18", fc=ec, ec="none"),
    )
    ax.text(
        x + 0.046, y + h - 0.062, title,
        color="#1A202C", fontsize=8.4, fontweight="bold", ha="left", va="center", zorder=4,
    )


def make_fig3_workflow() -> None:
    """Fig. 3: BOUND/CREME-style visual 3-panel architecture matching exact execution flow."""
    fig, ax = plt.subplots(figsize=(7.6, 2.86))
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    py, ph = 0.135, 0.855
    _panel(ax, 0.005, py, 0.340, ph, "Prep & Short Probe", BLUE_BG, BLUE_BD, "#D8E8F8", "1")
    _panel(ax, 0.368, py, 0.282, ph, "Smooth F-PER Rank", GREEN_BG, GREEN_BD, "#D4EEDF", "2")
    _panel(ax, 0.673, py, 0.322, ph, "Branch & Full Edit", ORANGE_BG, ORANGE_BD, "#FAE2CE", "3")

    # Thick panel-to-panel connectors
    ax.add_patch(FancyArrowPatch(
        (0.347, 0.48), (0.366, 0.48),
        arrowstyle="Simple,tail_width=5.0,head_width=10.0,head_length=5.5",
        facecolor="#94A3B8", edgecolor="#64748B", linewidth=0.5, zorder=5,
    ))
    ax.add_patch(FancyArrowPatch(
        (0.652, 0.56), (0.671, 0.56),
        arrowstyle="Simple,tail_width=5.0,head_width=10.0,head_length=5.5",
        facecolor="#94A3B8", edgecolor="#64748B", linewidth=0.5, zorder=5,
    ))

    # --- PANEL 1: Prep (W0 Peers before loop) + Probe Loop (Edit -> Measure G, K, Flip -> Restore) ---
    _pill(ax, 0.015, 0.745, 0.105, 0.105, "Request\n$(x, y^*)$", fc="white", ec=BLUE_BD, fs=6.1, bold=True)
    _pill(ax, 0.130, 0.745, 0.205, 0.105, "Factual Prep at $W_0$\n$\\leq 2$ peers (no target field)",
          fc="#FFFBEB", ec=AMBER, tc="#78350F", fs=5.8, bold=True, ls="--")

    # 8-layer C_8(L) stack on left
    sx, sw = 0.016, 0.098
    layer_labels = ["L0", "L4", "L8", "L16", "L24", "L28", "L30", "L31"]
    ys = np.linspace(0.635, 0.225, 8)
    for idx, (ly, lbl) in enumerate(zip(ys, layer_labels)):
        fc = "#FDE2DC" if idx == 7 else ("#D1FAE5" if idx == 4 else "white")
        ec = CORAL if idx == 7 else (GREEN_BD if idx == 4 else BLUE_BD)
        ax.add_patch(FancyBboxPatch(
            (sx, ly), sw, 0.043, boxstyle="round,pad=0.0,rounding_size=0.008",
            facecolor=fc, edgecolor=ec, linewidth=0.75, zorder=3,
        ))
        ax.text(sx + sw / 2, ly + 0.0215, lbl, ha="center", va="center", fontsize=6.3,
                fontweight=("bold" if idx in (4, 7) else "normal"), color="#1E293B", zorder=4)
    ax.text(sx + sw / 2, 0.175, "$\\mathcal{C}_8(L)$ Grid", ha="center", va="center",
            fontsize=6.8, fontweight="bold", color=NAVY)

    # Probe execution cycle on right of Panel 1 (Edit -> Measure -> Restore)
    _pill(ax, 0.132, 0.562, 0.194, 0.112, "Target Editor ($\\leq m$)\n$\\rightarrow$ temp $W_\\ell^{(m)}$",
          fc="#FFFFFF", ec=NAVY, tc=NAVY, fs=5.7, bold=True)
    _pill(ax, 0.132, 0.369, 0.194, 0.150, "Measure on $W_\\ell^{(m)}$:\n$G_\\ell$, $K_\\ell$ (24-Seq Bank)\n+ Flip? $\\bar{\\ell}(y^*)>\\bar{\\ell}(y_{old})$",
          fc="#FFFFFF", ec=GREEN_BD, tc="#1E293B", fs=4.95, bold=True)
    _pill(ax, 0.132, 0.205, 0.194, 0.112, "Byte-Restore $W_0$\nrecord $(G_\\ell, K_\\ell,$ flips$_\\ell)$",
          fc="#F1F5F9", ec=SLATE, tc="#334155", fs=5.65, bold=True)

    # Arrows inside Panel 1
    ax.add_patch(FancyArrowPatch((0.065, 0.743), (0.065, 0.680), arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=0.85, color=BLUE_BD, zorder=5))
    ax.add_patch(FancyArrowPatch((0.116, 0.618), (0.131, 0.618), arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=0.9, color=NAVY, zorder=5))
    ax.add_patch(FancyArrowPatch((0.229, 0.560), (0.229, 0.519), arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=0.9, color=NAVY, zorder=5))
    ax.add_patch(FancyArrowPatch((0.229, 0.370), (0.229, 0.319), arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=0.9, color=SLATE, zorder=5))
    ax.add_patch(FancyArrowPatch((0.131, 0.261), (0.116, 0.261), arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=0.9, color=SLATE, ls="--", zorder=5))
    # Clean crisp orthogonal dashed connector from Factual Prep down right gutter into Measure box
    ax.plot([0.335, 0.335], [0.745, 0.445], color=AMBER, lw=0.95, ls="--", zorder=5)
    ax.add_patch(FancyArrowPatch((0.336, 0.445), (0.326, 0.445), arrowstyle="-|>,head_length=3.0,head_width=1.9", lw=0.95, color=AMBER, zorder=6))

    # --- PANEL 2: Illustrative 8-layer C_8(L) Gain/KL + Smooth Score + Ranked / Abstain Split ---
    gx, gy, gw, gh = 0.379, 0.565, 0.260, 0.285
    ax.add_patch(FancyBboxPatch((gx, gy), gw, gh, boxstyle="round,pad=0.0,rounding_size=0.015",
                                facecolor="white", edgecolor=GREEN_BD, linewidth=0.85, zorder=2))
    ax.text(gx + 0.008, gy + gh - 0.022, "Gain $G_\\ell$", fontsize=6.3, fontweight="bold", color=GREEN_BD, va="top", zorder=4)
    ax.text(gx + gw / 2, gy + gh - 0.022, "(illustrative)", fontsize=5.7, style="italic", color=SLATE, ha="center", va="top", zorder=4)
    ax.text(gx + gw - 0.008, gy + gh - 0.022, "KL $K_\\ell$", fontsize=6.3, fontweight="bold", color=CORAL, ha="right", va="top", zorder=4)

    # All 8 grid layers in mini bar chart
    bx = np.linspace(gx + 0.014, gx + gw - 0.035, 8)
    g_vals = [0.35, 0.52, 0.46, 0.58, 0.86, 0.62, 0.70, 0.90]
    k_vals = [0.16, 0.12, 0.15, 0.20, 0.08, 0.22, 0.38, 0.92]
    b_base = gy + 0.062
    b_scale = 0.148
    for xx, gv, kv in zip(bx, g_vals, k_vals):
        ax.add_patch(Rectangle((xx, b_base), 0.0095, gv * b_scale, facecolor=TEAL, edgecolor="none", zorder=3))
        ax.add_patch(Rectangle((xx + 0.0105, b_base), 0.0095, kv * b_scale, facecolor=CORAL, edgecolor="none", zorder=3))
    ax.plot([gx + 0.010, gx + gw - 0.010], [b_base, b_base], color="#94A3B8", lw=0.7, zorder=3)
    ax.text(bx[4] + 0.010, gy + 0.022, "L24", fontsize=6.1, fontweight="bold", color=GREEN_BD, ha="center", zorder=4)
    ax.text(bx[7] + 0.010, gy + 0.022, "L31", fontsize=6.1, fontweight="bold", color=CORAL, ha="center", zorder=4)

    _pill(ax, 0.379, 0.380, 0.260, 0.140,
          "$S_\\ell = \\frac{\\max(G_\\ell,\\, 0)}{1 + K_\\ell / 0.02}$\nSort $(-S_\\ell, K_\\ell, \\ell)$",
          fc="#FFFFFF", ec=GREEN_BD, tc="#1A202C", fs=6.7, bold=False, lw=1.0)
    ax.add_patch(FancyArrowPatch((0.509, 0.563), (0.509, 0.523), arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=0.9, color=GREEN_BD, zorder=5))

    # Explicit two-way split: Ranked vs Terminal Abstain
    _pill(ax, 0.379, 0.175, 0.138, 0.148, "If $\\max S_\\ell > 10^{-6}$:\nRanked\n$\\ell_1 > \\ell_2 > \\cdots$",
          fc="#D4EEDF", ec=GREEN_BD, tc="#14532D", fs=5.55, bold=True)
    _pill(ax, 0.527, 0.175, 0.112, 0.148, "If $\\leq 10^{-6}$:\nAbstain\n(keep $W_0$)",
          fc="#F1F5F9", ec=SLATE, tc="#334155", fs=5.45, bold=True, ls="--")
    ax.add_patch(FancyArrowPatch((0.448, 0.378), (0.448, 0.323), arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=0.9, color=GREEN_BD, zorder=5))
    ax.add_patch(FancyArrowPatch((0.583, 0.378), (0.583, 0.323), arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=0.85, color=SLATE, ls="--", zorder=5))

    # --- PANEL 3: Parallel Branches (Factual Veto vs Safety & Code Bypass) -> Merge at Full Edit ---
    _pill(ax, 0.684, 0.748, 0.300, 0.095, "Input: Ranked $\\ell_1 > \\ell_2 > \\cdots$ & flips$_\\ell$",
          fc="#FFFFFF", ec=ORANGE_BD, tc="#7C2D12", fs=6.4, bold=True)

    # Left parallel branch: Witnessed Factual Veto
    _pill(ax, 0.684, 0.400, 0.166, 0.290,
          "Witnessed Factual:\nWitness Veto\nIf $\\ell_1$ flips: 1st 0-flip\nin $K\\leq 0.02$,\n$S\\geq 0.5S_{\\ell_1}$\n(else keep $\\ell_1$)",
          fc="#FFFBEB", ec=AMBER, tc="#78350F", fs=5.65, bold=True)

    # Right parallel branch: Plain Factual, Safety & Code Bypass
    _pill(ax, 0.862, 0.400, 0.122, 0.290,
          "Plain Factual,\nSafety &\nCode:\nBypass Veto\n$\\ell^* = \\ell_1$",
          fc="#E6F6F4", ec=TEAL, tc="#115E59", fs=5.8, bold=True, ls="--")

    # Split arrows from Input -> both branches
    ax.add_patch(FancyArrowPatch((0.767, 0.746), (0.767, 0.693), arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=0.9, color=AMBER, zorder=5))
    ax.add_patch(FancyArrowPatch((0.923, 0.746), (0.923, 0.693), arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=0.9, color=TEAL, zorder=5))

    # Merge at Full Edit -> Edited W'
    _pill(ax, 0.684, 0.175, 0.198, 0.145, "Full Edit ($\\leq T$ steps)\nat selected layer $\\ell^*$",
          fc=NAVY, ec=NAVY, tc="white", fs=6.5, bold=True)
    _pill(ax, 0.898, 0.175, 0.086, 0.145, "Edited\n$W'$",
          fc="#D4EEDF", ec=GREEN_BD, tc="#14532D", fs=6.9, bold=True)

    # Both branches merge cleanly into Full Edit!
    ax.add_patch(FancyArrowPatch((0.767, 0.398), (0.767, 0.323), arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=0.95, color=NAVY, zorder=5))
    ax.add_patch(FancyArrowPatch((0.923, 0.398), (0.838, 0.323), arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=0.95, color=TEAL, zorder=5))
    ax.add_patch(FancyArrowPatch((0.883, 0.247), (0.897, 0.247), arrowstyle="-|>,head_length=3.2,head_width=2.0", lw=1.0, color=NAVY, zorder=5))

    # Bottom offline evaluation strip
    ax.add_patch(FancyBboxPatch((0.005, 0.012), 0.990, 0.095, boxstyle="round,pad=0.0,rounding_size=0.015",
                                facecolor="#FFF5F3", edgecolor=CORAL, linewidth=0.9, linestyle="--", zorder=2))
    ax.text(
        0.500, 0.0595,
        "Offline Eval Only (Unobserved):  Factual Loc. & Para. | Safety Classifier | Code Peers & Fixed MMLU / HumanEval Panels",
        ha="center", va="center", fontsize=6.0, fontweight="bold", color="#8B2616", zorder=4,
    )

    save_fig(fig, "fig3_workflow")


def make_fig4() -> None:
    """Fig. 4: What Happens When a Witness Changes the Layer? (native double-col 7.0 in)."""
    p3 = json.loads((ROOT / "results/phase3_blind/phase3_blind_summary.json").read_text())
    flow = p3["fig4"]["flow"]
    prec = p3["fig4"]["precision"]
    events = p3["fig4"]["events"]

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

    fig = plt.figure(figsize=(7.0, 2.80))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.12, 2.38], wspace=0.58)
    ax_f = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])

    ax_f.set_xlim(0, 1)
    ax_f.set_ylim(0, 1)
    ax_f.axis("off")
    ax_f.set_title("Blind Audit Funnel", fontweight="bold", pad=6, fontsize=8.8)

    pct_w = n_with_w / n_req * 100.0
    pct_e = total_valid_entities / total_parsed_entities * 100.0
    stages = [
        (0.83, f"{n_req} model-request pairs", f"{n_req//2} subjects × 2 models", BLUE_BG, NAVY),
        (0.64, f"{n_with_w}/{n_req} pairs ({pct_w:.1f}%)",
         f"{total_valid_entities}/{total_parsed_entities} passed $W_0$ ({pct_e:.2f}%)", BLUE_BG, NAVY),
        (0.45, f"{n_flip} top-1 flipped", "Witness flips at $\\ell_1$", ORANGE_BG, AMBER),
        (0.26, f"{n_reroute} rerouted events", "0-flip on safe plateau", GREEN_BG, TEAL),
    ]
    for y, main_t, sub_t, fc, ec in stages:
        patch = FancyBboxPatch((0.02, y - 0.062), 0.96, 0.124,
                               boxstyle="round,pad=0.0,rounding_size=0.03",
                               facecolor=fc, edgecolor=ec, linewidth=1.05)
        ax_f.add_patch(patch)
        ax_f.text(0.50, y + 0.020, main_t, ha="center", va="center", fontsize=6.8, fontweight="bold", color="#1A1A1A")
        ax_f.text(0.50, y - 0.024, sub_t, ha="center", va="center", fontsize=6.1, color="#444444")

    for y1, y2 in [(0.766, 0.704), (0.576, 0.514), (0.386, 0.324)]:
        ax_f.add_patch(FancyArrowPatch((0.50, y1), (0.50, y2),
                                       arrowstyle="-|>,head_length=0.4,head_width=0.22", lw=1.0, color=SLATE))

    lo, hi = prec["ci_95"]
    summary_box = FancyBboxPatch((0.02, 0.012), 0.96, 0.162,
                                 boxstyle="round,pad=0.0,rounding_size=0.03",
                                 facecolor="#FFFFFF", edgecolor=BORDER, linewidth=1.0)
    ax_f.add_patch(summary_box)
    ax_f.text(
        0.50, 0.093,
        f"Rescued: {n_saved}/{n_reroute} ({n_saved/n_reroute*100:.1f}%)\n"
        f"95% CI*: [{lo*100:.1f}%, {hi*100:.1f}%]\n"
        f"Tied: {n_tied}  |  Harmed: {n_harmed}",
        ha="center", va="center", fontsize=6.7, color="#222222", linespacing=1.38,
    )

    y_coords = np.array([i if i < len(llama_ev) else i + 0.9 for i in range(len(ordered))])
    deltas = [e["delta_loc_reg"] for e in ordered]
    colors = [
        TEAL if e["delta_loc_reg"] < -1e-9 else (CORAL if e["delta_loc_reg"] > 1e-9 else "#9AA5B1")
        for e in ordered
    ]

    ax_b.axvline(0.0, color="#333333", linewidth=0.9)
    ax_b.barh(y_coords, deltas, height=0.68, color=colors, edgecolor="white", linewidth=0.35)
    for yc, e in zip(y_coords, ordered):
        if abs(e["delta_loc_reg"]) < 1e-9:
            ax_b.plot(0.0, yc, "o", color="#64748B", markersize=3.4, zorder=5)

    ylabels = [f"#{e['case_id']} (L{e['veto_from']}→L{e['veto_to']}){' ★' if e['natural_overlap'] else ''}" for e in ordered]
    ax_b.set_yticks(y_coords)
    ax_b.set_yticklabels(ylabels, fontsize=7.1)
    ax_b.invert_yaxis()
    ax_b.set_xlim(-1.12, 1.98)
    ax_b.set_xlabel("$\\Delta$Loc-Reg per Event (negative = rescued)", fontsize=8.3)
    ax_b.set_title(f"All {n_reroute} Rerouted Events (★ = natural overlap)", fontweight="bold", pad=6, fontsize=8.8)
    ax_b.grid(axis="x", linestyle="--", alpha=0.35)
    ax_b.set_axisbelow(True)

    sep_y = len(llama_ev) - 0.05
    ax_b.axhline(sep_y, color=BORDER, linestyle="--", linewidth=0.95)
    ax_b.text(-1.08, 13.0, f"Llama-3.1\n{l_saved}/{len(llama_ev)} rescued\n{l_harm} harmed",
              fontsize=6.9, fontweight="bold", color=NAVY, va="bottom", ha="left",
              bbox=dict(boxstyle="round,pad=0.20", fc=BLUE_BG, ec=NAVY, lw=0.65))
    ax_b.text(-1.08, 22.8, f"Qwen3-8B\n{q_saved}/{len(qwen_ev)} rescued\n{q_harm} harmed",
              fontsize=6.9, fontweight="bold", color=PURPLE, va="bottom", ha="left",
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
            extra = f" [{err_before}/{denom}→{err_after}/{denom}]"
        elif e["model"] == "llama3.1" and cid == "16619":
            extra = " (H↓)"
        txt_x = max(dloc, 0.0) + 0.04
        color_txt = CORAL if dh < -0.05 else (TEAL if dh > 0.05 else "#555555")
        ax_b.text(txt_x, yc, f"$\\Delta H$={dh:+.2f}{extra}", va="center", ha="left",
                  fontsize=6.8, color=color_txt, fontweight=("bold" if extra else "normal"))

    save_fig(fig, "fig4_witness_audit")


def main() -> None:
    make_fig1()
    make_fig2_layer_scan()
    make_fig3_workflow()
    make_fig4()
    print("Generated all 4 redesigned 1:1 figures cleanly in", FIG_DIR)


if __name__ == "__main__":
    main()
