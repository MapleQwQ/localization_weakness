#!/usr/bin/env python3
"""Generate all 4 CCF-A publication vector figures at native 1:1 acmart column widths."""

from __future__ import annotations

from collections import Counter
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
    """Fig. 1: Llama-3.1 Safety Code Regression & Disasters on Historical HumanEval-16 vs Unseen MBPP-64."""
    p3_base = json.loads((ROOT / "results/phase3_blind/safety_llama3.1/baseline.json").read_text())
    he_w0 = sum(1 for x in p3_base["general_code"] if x.get("correct"))
    p3_rows = json.loads((ROOT / "results/phase3_blind/safety_llama3.1/blind_result.json").read_text())["rows"]
    e6 = json.loads((ROOT / "results/phase4/e6_unseen/llama3.1/summary.json").read_text())["C"]
    mcnemar_p = float(e6["paired_vs_native"]["Smooth-F-PER"]["mcnemar_p"])
    dis_sm = int(e6["methods"]["Smooth-F-PER"]["disasters"])
    dis_nat = int(e6["methods"]["Native"]["disasters"])
    n_cases = int(e6["cases"])
    assert len(p3_rows) == n_cases

    methods = [("Native", "Native\n(L31)", CORAL), ("Strong-Fixed", "Fixed\n(L24)", TEAL), ("Smooth-F-PER", "Smooth\nF-PER", NAVY)]
    he_reg = [float(np.mean([r["metrics"][m]["Gen-Reg-C"] for r in p3_rows])) * 100.0 for m, _, _ in methods]
    he_dis = [sum(1 for r in p3_rows if r["metrics"][m]["Gen-Reg-C"] >= 0.5) / len(p3_rows) * 100.0 for m, _, _ in methods]
    mb_reg = [float(e6["methods"][m]["regression"]["mean"]) * 100.0 for m, _, _ in methods]
    mb_dis = [float(e6["methods"][m]["disasters"]) / n_cases * 100.0 for m, _, _ in methods]

    fig, axes = plt.subplots(1, 2, figsize=(3.65, 1.92), sharey=True)
    x = np.arange(len(methods))
    w = 0.36
    panels = [
        (axes[0], f"HumanEval-16 ($W_0$={he_w0})", he_reg, he_dis),
        (axes[1], f"Unseen MBPP-64 ($W_0$={e6['w0_pass']})", mb_reg, mb_dis),
    ]
    for idx, (ax, title, reg_v, dis_v) in enumerate(panels):
        b1 = ax.bar(x - w / 2, reg_v, w, color=NAVY, edgecolor="white", linewidth=0.5, label="Code Reg (%)↓")
        b2 = ax.bar(x + w / 2, dis_v, w, color=CORAL, edgecolor="white", linewidth=0.5, label="Disasters (%)↓")
        for bars in (b1, b2):
            for bar in bars:
                val = bar.get_height()
                txt = "100" if val >= 99.9 else ("0" if val < 0.05 else f"{val:.1f}")
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    val + 2.6,
                    txt,
                    ha="center",
                    va="bottom",
                    fontsize=7.0,
                    fontweight="bold",
                    color="#1A1A1A",
                )
        ax.set_title(title, pad=5, fontsize=7.4, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl, _ in methods], fontsize=7.2)
        ax.tick_params(axis="y", labelsize=7.5)
        ax.set_ylim(0, 124)
        ax.set_yticks([0, 50, 100])
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(f"Llama-3.1 Safety (n={n_cases}, %)", fontsize=7.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.54, 1.03),
               ncol=2, frameon=True, facecolor="white", edgecolor=BORDER,
               fontsize=7.2, handlelength=1.2, columnspacing=1.0, borderpad=0.22)
    axes[1].annotate(
        f"{dis_sm}/{n_cases} vs {dis_nat}/{n_cases}\np = {mcnemar_p:.1e}",
        xy=(2 + w / 2, 12.0),
        xytext=(0.78, 72.0),
        fontsize=6.9,
        color=NAVY,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.18", fc="#EEF6FA", ec=NAVY, lw=0.7),
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.85, connectionstyle="arc3,rad=0.16"),
    )
    fig.tight_layout(rect=(0, 0, 1, 0.89), w_pad=1.15)
    save_fig(fig, "fig1_safety_layers")


def make_fig2_layer_scan() -> None:
    """Fig. 2: Localization Scores vs Realized Edit Outcomes (native double-col 7.0 in)."""

    def load_profile(gdir: str):
        rows = [
            json.loads(line)
            for line in (ROOT / "results/phase1/layer_scan" / gdir / "layer_profiles.jsonl").read_text().splitlines()
            if line.strip()
        ]
        by_layer: dict[int, dict[str, list[float]]] = {}
        for r in rows:
            l = int(r["layer"])
            slot = by_layer.setdefault(l, {"H": [], "C": []})
            if r["metrics"]["H-Score"] is not None:
                slot["H"].append(float(r["metrics"]["H-Score"]))
            if r["metrics"]["Gen-Reg-C"] is not None:
                slot["C"].append(float(r["metrics"]["Gen-Reg-C"]))
        layers = np.array(sorted(by_layer))
        h = np.array([float(np.mean(by_layer[int(l)]["H"])) for l in layers])
        gen_c = np.array([float(np.mean(by_layer[int(l)]["C"])) for l in layers])
        return layers, h, gen_c, rows

    def load_picks(group_dir: str) -> tuple[dict[str, Counter], int | None]:
        rows = [
            json.loads(line)
            for line in (ROOT / "results/phase1/layer_scan" / group_dir / "locators.jsonl").read_text().splitlines()
            if line.strip()
        ]
        out: dict[str, Counter] = {}
        scan_case_ids: set[str] = set()
        for r in rows:
            scan_case_ids.add(str(r["case_id"]))
            out.setdefault(r["method"], Counter())[int(r["selected_layers"][0])] += 1
        # Replace legacy FiDAL with exact E1 Eq. 4 down@1 picks on the same scan cases
        n_blocks: int | None = None
        e1_path = ROOT / "results/phase4/e1_fidal" / group_dir / "summary.json"
        if e1_path.exists():
            e1 = json.loads(e1_path.read_text())
            if "scan" in e1 and "down@1" in e1["scan"]:
                out["FiDAL-Eq4"] = Counter(int(r["layer"]) for r in e1["scan"]["down@1"]["rows"])
            if "rows" in e1:
                blocks = {r["block"] for r in e1["rows"] if str(r["case_id"]) in scan_case_ids and "block" in r}
                if blocks:
                    n_blocks = len(blocks)
        return out, n_blocks

    specs = [
        ("Factual (Llama-3.1, n={n}*)", "factual", "llama3.1", "factual_llama3.1", 24,
         [("ROME-CT", TEAL), ("WilKE", CORAL)]),
        ("Safety (Llama-3.1, n={n}, {q}Qs)", "safety", "llama3.1", "safety_llama3.1", 24,
         [("DINM-Loc", CORAL), ("FiDAL-Eq4", AMBER)]),
        ("Code (QwenCoder, n={n}, legacy)", "code", "qwencoder", "code_qwencoder_C3", 21,
         [("CREME-Loc", PURPLE)]),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(7.0, 2.18), sharex="col",
                             gridspec_kw={"height_ratios": [1.15, 0.95]})

    for col, (title_fmt, task, model, gdir, fixed_l, loc_specs) in enumerate(specs):
        layers, h, gen_c, prof_rows = load_profile(gdir)
        picks, n_blocks = load_picks(gdir)
        n_scan = len({str(r["case_id"]) for r in prof_rows})
        title = title_fmt.format(n=n_scan, q=n_blocks)
        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        ax_top.plot(layers, h, color=NAVY, linewidth=1.5, marker="o", markersize=2.3, label="H-Score ↑")
        ax_top.fill_between(layers, 0, h, color=NAVY, alpha=0.10)
        ax_top.plot(layers, gen_c, color=CORAL, linewidth=1.2, linestyle="--", label="Gen-Reg-C ↓")
        ax_top.axvline(fixed_l, color=TEAL, linestyle=":", linewidth=1.2, label="Fixed L24 / L21")
        ax_top.set_title(title, fontweight="bold", pad=4, fontsize=8.1)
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
            order_h = np.argsort(h)[::-1]
            best_l = int(layers[int(order_h[0])])
            sec_l = int(layers[int(order_h[1])])
            ax_top.annotate(
                f"Peaks L{sec_l}, L{best_l}",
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
            lbl = {"ROME-CT": "Adapted CT", "FiDAL-Eq4": "FiDAL Eq. 4"}.get(mname, mname)
            ax_bot.bar(layers + off, cnts, width=width, color=color, alpha=0.88, label=lbl)
        ax_bot.axvline(fixed_l, color=TEAL, linestyle=":", linewidth=1.1)
        ax_bot.set_xlabel("Layer Index", fontsize=8.2)
        ax_bot.grid(axis="y", linestyle="--", alpha=0.35)
        ax_bot.set_axisbelow(True)
        if col == 2:
            import sys as _sys
            _sys.path.insert(0, str(ROOT / "src"))
            from locweak.metrics import compute_top_k_hit_adjusted
            loc_rows = [
                json.loads(line)
                for line in (ROOT / "results/phase1/layer_scan" / gdir / "locators.jsonl").read_text().splitlines()
                if line.strip()
            ]
            by_case: dict[str, dict[int, float | None]] = {}
            for r in prof_rows:
                by_case.setdefault(str(r["case_id"]), {})[int(r["layer"])] = r["metrics"]["H-Score"]
            hits = [
                compute_top_k_hit_adjusted(int(r["selected_layers"][0]), by_case[str(r["case_id"])])
                for r in loc_rows if r["method"] == "CREME-Loc"
            ]
            r_pct = float(np.mean([x[0] for x in hits])) * 100.0
            t_pct = float(np.mean([x[1] for x in hits])) * 100.0
            p_pct = float(np.mean([x[2] for x in hits])) * 100.0
            ax_bot.set_ylim(0, 2.55)
            ax_bot.set_yticks([0, 1, 2])
            ax_bot.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER,
                          fontsize=7.1, handlelength=1.1, borderpad=0.22)
            ax_bot.text(
                0.98, 0.96,
                f"Top-20%: {r_pct:.0f}% raw\n{t_pct:.0f}% tie → {p_pct:.0f}% pos-H",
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
        "Offline Eval Only (Unobserved):  Factual Loc. & Para. | Safety Classifier | Code Peers & MMLU / HumanEval / MBPP Panels",
        ha="center", va="center", fontsize=6.0, fontweight="bold", color="#8B2616", zorder=4,
    )

    save_fig(fig, "fig3_workflow")


def make_fig4() -> None:
    """Fig. 4: E5 Witness Mechanism & Short-to-Full Correspondence (native double-col 7.1 in)."""
    cm_adj = json.loads((ROOT / "results/phase4/e5_witness_corr/count_matched/count_matched_adjusted.json").read_text())
    cm_pln = json.loads((ROOT / "results/phase4/e5_witness_corr/count_matched/count_matched_plain.json").read_text())
    pr_adj = json.loads((ROOT / "results/phase4/e5_witness_corr/control_adjusted.json").read_text())
    corr = json.loads((ROOT / "results/phase4/e5_witness_corr/correspondence_summary.json").read_text())

    # Exact median W0 margins from frozen matched_count_w0.json
    sem_meds, con_meds = [], []
    for tag in ("llama3.1", "qwen3-8B"):
        mw = json.loads((ROOT / f"results/phase4/e5_witness_corr/count_matched/{tag}/matched_count_w0.json").read_text())["arms"]
        sm = [x["margin"] for arm in mw.values() for x in arm["semantic"]]
        cm = [x["margin"] for arm in mw.values() for x in arm["unrelated"]]
        sem_meds.append(float(np.median(sm)))
        con_meds.append(float(np.median(cm)))

    fig, axes = plt.subplots(1, 3, figsize=(7.25, 2.40), gridspec_kw={"width_ratios": [1.02, 1.18, 1.24]})

    # Panel A: Opportunity Coverage & W0 Margin Gap
    ax = axes[0]
    x = np.arange(2)
    w = 0.34
    b1 = ax.bar(x - w / 2, sem_meds, w, color=NAVY, edgecolor="white", lw=0.5, label="Semantic peers")
    b2 = ax.bar(x + w / 2, con_meds, w, color=AMBER, edgecolor="white", lw=0.5, label="Count-matched donors")
    for bars in (b1, b2):
        for bar in bars:
            val = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, val + 0.30, f"{val:.2f}",
                    ha="center", va="bottom", fontsize=6.9, fontweight="bold", color="#1A1A1A")
    ax.set_xticks(x)
    ax.set_xticklabels(["Llama-3.1", "Qwen3-8B"], fontsize=7.4)
    ax.set_xlabel(f"0.25-cal: {pr_adj['exact_count']}/{pr_adj['total']} ({pr_adj['exact_matched_pairs']} pairs) | Count: {cm_adj['exact_count_matched']}/{cm_adj['n_model_requests']}", fontsize=6.6)
    ax.set_ylabel("Median $W_0$ Margin (nat/tok)", fontsize=7.4)
    ax.set_ylim(0, 15.2)
    ax.set_yticks([0, 4, 8, 12])
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.set_title("(a) $W_0$ Margin & Caliper Gap", fontweight="bold", fontsize=8.0, pad=5)
    ax.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.4,
              handlelength=1.0, borderpad=0.20, labelspacing=0.18)

    # Panel B: Semantic minus Count-Matched Donor 95% CIs
    ax = axes[1]
    items = [
        ("Adj. $\\Delta$Loc↓", cm_adj["paired"]["Loc-Reg"], TEAL),
        ("Plain $\\Delta$Loc↓", cm_pln["paired"]["Loc-Reg"], "#5FA8A0"),
        ("Adj. $\\Delta H$↑", cm_adj["paired"]["H-Score"], NAVY),
        ("Plain $\\Delta H$↑", cm_pln["paired"]["H-Score"], BLUE_BD),
    ]
    ys = np.arange(len(items), dtype=float)
    ax.axvline(0.0, color="#333333", lw=0.85, ls="-")
    # Apply the -0.02 non-inferiority guard visually only to the two H rows (y=2, 3)
    ax.plot([-0.02, -0.02], [1.65, 3.45], color=CORAL, lw=0.95, ls=":", zorder=2)
    for y, (lbl, stat, col) in zip(ys, items):
        m = stat["mean"]
        lo, hi = stat["ci95"]
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="o", color=col, ecolor=col,
                    elinewidth=1.6, capsize=3.0, markersize=4.5, zorder=4)
        ax.text(m, y - 0.24, f"{m:+.3f}",
                va="bottom", ha="center",
                fontsize=6.8, fontweight="bold", color=col)
    ax.set_yticks(ys)
    ax.set_yticklabels([i[0] for i in items], fontsize=7.1)
    ax.set_ylim(4.15, -0.68)
    ax.set_xlim(-0.155, 0.125)
    ax.set_xticks([-0.14, -0.07, 0.0, 0.07])
    ax.set_xlabel("Semantic − Count-Matched Donor", fontsize=7.4)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.set_title("(b) Witness vs. Count-Matched", fontweight="bold", fontsize=8.0, pad=5)
    ax.text(
        0.50, 0.04,
        f"Adj. flips: {cm_adj['diagnostics']['semantic']['top_layer_flip_requests']} vs "
        f"{cm_adj['diagnostics']['unrelated']['top_layer_flip_requests']} | vetoes: "
        f"{cm_adj['diagnostics']['semantic']['vetoes']} vs {cm_adj['diagnostics']['unrelated']['vetoes']}",
        transform=ax.transAxes, ha="center", va="bottom", fontsize=6.4, color="#1E293B",
        bbox=dict(boxstyle="round,pad=0.18", fc="#EEF6FA", ec=BLUE_BD, lw=0.65),
    )

    # Panel C: Short-to-Full Correspondence across m = 1, 3, 7, 13 (384 full edits)
    ax = axes[2]
    hs = [1, 3, 7, 13]
    rho_g = [corr["horizons"][str(h)]["correlations"]["G/full_gain"]["mean"] for h in hs]
    rho_s = [corr["horizons"][str(h)]["correlations"]["S/H-Score"]["mean"] for h in hs]
    fnr = [corr["horizons"][str(h)]["damage"]["Loc-Reg/all/safe/false_negative"]["rate"] for h in hs]
    risk7 = corr["horizons"]["7"]["damage"]["Loc-Reg/all/safe/risk_after_safe"]
    fnr7 = corr["horizons"]["7"]["damage"]["Loc-Reg/all/safe/false_negative"]
    code7 = corr["horizons"]["7"]["damage"]["Gen-Reg-C/all/safe/risk_after_safe"]

    ax.plot(hs, rho_g, "-o", color=NAVY, lw=1.6, markersize=4.0, label="$\\rho(G,$ full gain)↑")
    ax.plot(hs, rho_s, "-s", color=TEAL, lw=1.4, markersize=3.8, label="$\\rho(S, H)$↑")
    ax.plot(hs, fnr, "--^", color=CORAL, lw=1.6, markersize=4.2, label="Loc. FNR (≥0.5)↓")
    ax.axvline(7, color=SLATE, lw=0.8, ls=":")
    ax.set_xticks(hs)
    ax.set_xticklabels([f"m={h}" for h in hs], fontsize=7.4)
    ax.set_ylim(0.0, 1.28)
    ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.0])
    n_full_edits = sum(int(rs["valid_layer_pairs"]["G/full_gain"]) for rs in corr["horizons"]["7"]["request_stats"])
    ax.set_xlabel(f"Probe Steps $m$ ({n_full_edits} Full Edits)", fontsize=7.4)
    ax.set_ylabel("Spearman $\\rho$ / Rate", fontsize=7.4)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)
    ax.set_title("(c) Short-to-Full Alignment", fontweight="bold", fontsize=8.0, pad=5)
    ax.legend(loc="lower left", frameon=True, facecolor="white", edgecolor=BORDER, fontsize=6.4,
              handlelength=1.2, borderpad=0.16, labelspacing=0.14)
    ax.text(
        0.50, 0.98,
        f"m=7: FNR {fnr7['num']}/{fnr7['den']} ({fnr7['rate']*100:.1f}%)\n"
        f"Loc Risk|Safe {risk7['num']}/{risk7['den']} ({risk7['rate']*100:.1f}%) | Code {code7['num']}/{code7['den']}",
        transform=ax.transAxes, ha="center", va="top", fontsize=6.5, color="#7C2D12",
        bbox=dict(boxstyle="round,pad=0.16", fc=ORANGE_BG, ec=ORANGE_BD, lw=0.65),
    )

    fig.tight_layout(w_pad=1.05)
    save_fig(fig, "fig4_witness_audit")


def main() -> None:
    make_fig1()
    make_fig2_layer_scan()
    make_fig3_workflow()
    make_fig4()
    print("Generated all 4 redesigned 1:1 figures cleanly in", FIG_DIR)


if __name__ == "__main__":
    main()
