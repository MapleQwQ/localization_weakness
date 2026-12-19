#!/usr/bin/env python3
"""Generate publication-grade ACL 2027 vector figures (Figures 1-4) for OpRank.

All values are loaded dynamically from verified JSON/JSONL artifacts using repo-relative
paths (no hardcoded user paths). Designed for double-column ACL print legibility:
- Canvas width ~9.2 in -> scaled to 6.3 in textwidth (~0.68x), so 11-13 pt canvas
  fonts print at crisp 7.8-9.0 pt.
- Colorblind-safe Okabe-Ito palette combined with distinct markers, linestyles, and
  hatching for grayscale print distinguishability.
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
EMP_DIR = ROOT / "results/phase7_empirical"
REPORT_PATH = ROOT / "results/phase21_oprank/oprank_complete_report.json"
DEEP_PATH = ROOT / "results/phase21_oprank/deep_analysis_report.json"
EFF_DIR = ROOT / "results/phase21_oprank/efficiency"
LOC_DIR = ROOT / "results/phase21_oprank/locators"
FIG_DIR = ROOT / "paper_ACL/figures"
PREVIEW_DIR = ROOT / "results/phase21_oprank/fig_previews"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.6,
    "ytick.labelsize": 9.6,
    "legend.fontsize": 9.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito palette
C_OPRANK = "#0072B2"   # Blue
C_OPSTAT = "#009E73"   # Bluish green
C_SF     = "#2B2B2B"   # Charcoal
C_NATIVE = "#56B4E9"   # Sky blue
C_WILKE  = "#CC79A7"   # Reddish purple
C_CT     = "#7F7F7F"   # Mid gray
C_FIDAL  = "#D55E00"   # Vermilion
C_ROME   = "#0072B2"   # Blue
C_AE     = "#D55E00"   # Vermilion
C_GOLD   = "#E69F00"   # Orange/gold


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_path = FIG_DIR / f"{name}.pdf"
    png_path = PREVIEW_DIR / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[ok] Saved {pdf_path} and {png_path}")


def make_fig1_empirical_curves() -> None:
    """Figure 1: All-layer empirical H curves (ROME vs AlphaEdit), harmonized Mean H y-label."""
    s1 = json.loads((EMP_DIR / "study1_effectiveness.json").read_text())
    specs = [
        ("gpt-j-6b", "GPT-J-6B ($L=28$)", 28, [0, 7, 14, 21, 27], (2.2, 0.10)),
        ("llama3.1", "Llama-3.1-8B-Instruct ($L=32$)", 32, [0, 8, 16, 24, 31], (4.2, 0.10)),
        ("qwen3-8B", "Qwen3-8B ($L=36$)", 36, [0, 9, 18, 27, 35], (22.0, 0.72)),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.05), sharey=True)
    fig.subplots_adjust(wspace=0.14, top=0.77, bottom=0.18, left=0.07, right=0.99)

    for idx, (m_key, title, L, xticks, lga_xy) in enumerate(specs):
        ax = axes[idx]
        curves = {}
        for ed in ("rome", "alphaedit"):
            rows = []
            for p in sorted(glob.glob(str(EMP_DIR / f"scans/{m_key}_{ed}_empirical_shard*.jsonl"))):
                for line in open(p):
                    if line.strip():
                        rows.append(json.loads(line))
            by_l = {l: [] for l in range(L)}
            for r in rows:
                by_l[int(r["layer"])].append(float(r["h_score"]))
            means = np.array([np.mean(by_l[l]) for l in range(L)])
            ses = np.array([np.std(by_l[l], ddof=1) / np.sqrt(len(by_l[l])) for l in range(L)])
            curves[ed] = (means, ses)

        xs = np.arange(L)
        r_m, r_se = curves["rome"]
        a_m, a_se = curves["alphaedit"]
        rho, _ = spearmanr(r_m, a_m)

        ax.plot(xs, r_m, color=C_ROME, lw=2.1, ls="-", label="ROME" if idx == 0 else None, zorder=4)
        ax.fill_between(xs, r_m - r_se, r_m + r_se, color=C_ROME, alpha=0.14, zorder=2)
        ax.plot(xs, a_m, color=C_AE, lw=2.1, ls="--", label="Single-layer AlphaEdit" if idx == 0 else None, zorder=4)
        ax.fill_between(xs, a_m - a_se, a_m + a_se, color=C_AE, alpha=0.14, zorder=2)

        sf_r = s1["panels"][f"{m_key}/rome"]["policies"]["strong_fixed"]["selection"]["mode"]
        sf_a = s1["panels"][f"{m_key}/alphaedit"]["policies"]["strong_fixed"]["selection"]["mode"]
        lga_l = s1["panels"][f"{m_key}/rome"]["policies"]["lga"]["selection"]["mode"]

        ax.axvline(sf_r, color=C_ROME, ls=":", lw=1.25, zorder=3)
        ax.axvline(sf_a, color=C_AE, ls=":", lw=1.25, zorder=3)
        dx_r, dx_a = (-0.28, 0.28) if sf_r == sf_a else (0.0, 0.0)
        ax.scatter([sf_r + dx_r], [r_m[sf_r]], marker="^", s=70, color=C_ROME, edgecolor="white", lw=0.7, zorder=6)
        ax.scatter([sf_a + dx_a], [a_m[sf_a]], marker="^", s=70, color=C_AE, edgecolor="white", lw=0.7, zorder=6)
        ax.axvline(lga_l, color="#4A4A4A", ls="--", lw=1.35, zorder=3)

        ax.text(lga_xy[0], lga_xy[1], f"LGA L{lga_l}", fontsize=9.2, color="#4A4A4A", fontweight="bold")
        rho_str = f"$\\rho = {rho:+.3f}$".replace("-", "−")
        ax.text(0.50, 0.91, rho_str, transform=ax.transAxes, ha="center", va="center",
                fontsize=10.2, fontweight="bold", color="#222222" if rho > 0 else "#9E2A00")

        ax.set_title(title, pad=6, fontsize=11.0)
        ax.set_xticks(xticks)
        ax.set_xlim(-0.8, L - 0.2)
        ax.set_ylim(-0.02, 1.02)
        ax.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00])
        ax.grid(axis="y", linestyle=":", alpha=0.38, zorder=0)
        if idx == 0:
            ax.set_ylabel("Mean $H$", fontsize=11.0)

    fig.text(0.53, 0.02, "Transformer Layer Index $\\ell$", ha="center", va="center", fontsize=11.0)

    # Clean shared legend at top
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color=C_ROME, lw=2.2, ls="-", label="ROME"),
        Line2D([0], [0], color=C_AE, lw=2.2, ls="--", label="Single-layer AlphaEdit"),
        Line2D([0], [0], color="#333333", lw=1.2, ls=":", marker="^", markersize=7.5, label="Strong-Fixed (calibrated)"),
        Line2D([0], [0], color="#4A4A4A", lw=1.4, ls="--", label="LGA"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.99),
               ncol=4, frameon=False, fontsize=9.8, columnspacing=1.5, handlelength=2.2)

    save_fig(fig, "fig1_empirical_curves")


def make_fig2_overview(report: dict) -> None:
    """Figure 2: (a) Compact, large-font OpRank / OpRank-Static pipeline (no crossing arrows);
    (b) Llama-3.1 score curves (ddof=1, unobstructed legend below x-axis)."""
    fig = plt.figure(figsize=(9.4, 3.55))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.26, 1.0], wspace=0.22)

    # Read resident latency dynamically (prefer fixed_efficiency if present, else report)
    res_locs = []
    if all((EFF_DIR / f"fixed_efficiency_{m}.json").exists() for m in ("gpt-j-6b", "llama3.1", "qwen3-8B")):
        for m in ("gpt-j-6b", "llama3.1", "qwen3-8B"):
            ef = json.loads((EFF_DIR / f"fixed_efficiency_{m}.json").read_text())
            for ed in ("rome", "r_rome", "alphaedit"):
                res_locs.append(ef["oprank_resident"][ed]["median_s"])
    else:
        eff = report["unified_efficiency"]
        for m in ("gpt-j-6b", "llama3.1", "qwen3-8B"):
            for ed in ("rome", "r_rome", "alphaedit"):
                res_locs.append(eff[m]["oprank_resident"][ed]["median_s"])
    loc_lo, loc_hi = min(res_locs), max(res_locs)

    # ---- Panel (a): Clean, High-Legibility Schematic (no crossing arrows) ----
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 5.8)
    ax.axis("off")
    ax.set_title("(a) Forward-Only Operator-Aware Rank Selection", loc="left", pad=6, fontsize=11.0)

    def draw_box(x, y, w, h, title, body, fc, ec, title_color="#111111", lw=1.25, tfs=9.0, bfs=8.3):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.72, title, ha="center", va="center",
                fontsize=tfs, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.28, body, ha="center", va="center",
                fontsize=bfs, color="#222222", linespacing=1.18)

    def arrow(x1, y1, x2, y2, color="#444444", rad=0.0, lw=1.2):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.8,head_width=2.8",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=lw
        )
        ax.add_patch(arr)

    # Column 1 (ordered top->mid->bottom so arrows NEVER cross!):
    # Top: Prompt & Prefixes -> Transfer; Mid: Analytic Dual -> BOTH Transfer & Spillover; Bottom: 20 Bank -> Spillover
    draw_box(0.06, 4.02, 3.65, 1.46, "Prompt + Prefixes",
             r"$(x, s)$ + 2 $\mathcal{Q}^+$" + "\n" + r"No $y^*$, no grads",
             "#F3F8FC", "#5B8DB8", tfs=8.3, bfs=8.0)
    draw_box(0.06, 2.16, 3.65, 1.46, "Editor Dual $d_\\ell$",
             "ROME / r-ROME\nor AlphaEdit",
             "#FDF5EC", "#C98236", tfs=8.5, bfs=8.0)
    draw_box(0.06, 0.30, 3.65, 1.46, "Unlabeled Bank",
             r"20 raw $\mathcal{Q}^-$" + "\n" + "Cached once",
             "#F2FAF6", "#4D9A7E", tfs=8.5, bfs=8.0)

    # Column 2: Transfer (top) and Spillover (bottom)
    draw_box(4.28, 3.30, 3.45, 1.98, "Transfer $T_\\ell$",
             r"$\frac{1}{2}\sum_{q\in\mathcal{Q}^+} d_\ell^\top k_\ell(q)$" + "\n" + "Higher = better",
             "#EAF3FB", C_OPRANK, title_color=C_OPRANK, lw=1.35)
    draw_box(4.28, 0.62, 3.45, 1.98, "Spillover $B_\\ell$",
             r"$\frac{1}{20}\sum_{q\in\mathcal{Q}^-} |d_\ell^\top k_\ell(q)|$" + "\n" + "Lower = better",
             "#FFF2EA", C_AE, title_color="#A84700", lw=1.35)

    # Column 3: Rank Sum -> two independent modes
    draw_box(8.30, 3.55, 3.72, 1.88, "Rank Sum $S_\\ell$",
             r"$\widetilde{R}_\ell(T) + \widetilde{R}_\ell(-B)$" + "\n" + "All $L$ · 0 weights",
             "#EDF4FA", C_OPRANK, title_color=C_OPRANK, lw=1.45)

    draw_box(8.30, 1.86, 3.72, 1.18, "OpRank-AllL",
             f"$\\arg\\max_\\ell S_\\ell$ ({loc_lo:.2f}–{loc_hi:.2f}s)",
             "#E2EFF9", C_OPRANK, title_color=C_OPRANK, lw=1.25, tfs=8.6, bfs=7.4)
    draw_box(8.30, 0.30, 3.72, 1.18, "OpRank-Static",
             "Bank LOO (0.00s)",
             "#E5F5EE", C_OPSTAT, title_color="#006B4E", lw=1.25, tfs=8.6, bfs=7.8)

    # ZERO-CROSSING arrows Col1 -> Col2
    arrow(3.76, 4.65, 4.22, 4.48)               # Prompt -> Transfer
    arrow(3.76, 3.12, 4.22, 3.82)               # Dual -> Transfer
    arrow(3.76, 2.66, 4.22, 2.02)               # Dual -> Spillover
    arrow(3.76, 1.05, 4.22, 1.32)               # Bank -> Spillover
    # Col2 -> Col3
    arrow(7.78, 4.35, 8.24, 4.55)
    arrow(7.78, 1.68, 8.24, 3.92, rad=-0.10)
    # Independent branches: Rank Sum -> Dynamic (down) and Rank Sum -> Static (clean right channel)
    arrow(10.00, 3.50, 10.00, 3.10, color=C_OPRANK, lw=1.35)
    ax.plot([12.07, 12.56, 12.56], [4.38, 4.38, 0.89], color=C_OPSTAT, lw=1.35, solid_capstyle="round")
    arrow(12.56, 0.89, 12.07, 0.89, color=C_OPSTAT, lw=1.35)
    ax.text(12.46, 2.50, "LOO", ha="center", va="center", fontsize=7.6, color="#006B4E", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="#B2DFCE", lw=0.75))

    # ---- Panel (b): Real Llama-3.1 OpRank Score Curves (WikiCF, ddof=1) ----
    ax2 = fig.add_subplot(gs[1])
    rows = [json.loads(line) for line in open(LOC_DIR / "oprank_wiki_cf_llama3.1.jsonl")]
    rome_scores = np.array([r["editors"]["rome"]["oprank_scores"] for r in rows])
    ae_scores   = np.array([r["editors"]["alphaedit"]["oprank_scores"] for r in rows])

    layers = np.arange(rome_scores.shape[1])
    r_mean = rome_scores.mean(axis=0)
    r_se   = rome_scores.std(axis=0, ddof=1) / np.sqrt(len(rows))
    a_mean = ae_scores.mean(axis=0)
    a_se   = ae_scores.std(axis=0, ddof=1) / np.sqrt(len(rows))

    r_peak = int(np.argmax(r_mean))
    a_peak = int(np.argmax(a_mean))

    ax2.plot(layers, r_mean, color=C_ROME, lw=2.1, ls="-", marker="o", markevery=4, markersize=4.5, label="OpRank (ROME)")
    ax2.fill_between(layers, r_mean - r_se, r_mean + r_se, color=C_ROME, alpha=0.14)
    ax2.plot(layers, a_mean, color=C_AE, lw=2.1, ls="--", marker="s", markevery=4, markersize=4.3, label="OpRank (AlphaEdit)")
    ax2.fill_between(layers, a_mean - a_se, a_mean + a_se, color=C_AE, alpha=0.14)

    opstat_ae = report["oprank_static_layers"]["llama3.1"]["wiki_cf"]["alphaedit"]["oprank_static_layer"]
    opstat_r  = report["oprank_static_layers"]["llama3.1"]["wiki_cf"]["rome"]["oprank_static_layer"]

    ax2.axvline(opstat_r, color=C_ROME, ls=":", lw=1.4, label=f"OpRank-Static ROME (L{opstat_r})")
    ax2.axvline(opstat_ae, color=C_OPSTAT, ls="-.", lw=1.6, label=f"OpRank-Static / SF AE (L{opstat_ae})")

    ax2.annotate(f"ROME peak L{r_peak}\n({r_mean[r_peak]:.2f})",
                 xy=(r_peak, r_mean[r_peak]),
                 xytext=(4.8, 1.76), fontsize=8.4, color=C_ROME, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_ROME, lw=1.0))
    ax2.annotate(f"AE early L0–L4\n(~{a_mean[:5].mean():.2f})",
                 xy=(2.0, a_mean[2]),
                 xytext=(2.5, 0.36), fontsize=8.3, color="#8A3700", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#8A3700", lw=1.0))
    ax2.annotate(f"AE peak L{a_peak}\n({a_mean[a_peak]:.2f})",
                 xy=(a_peak, a_mean[a_peak]),
                 xytext=(22.4, 1.72), fontsize=8.4, color=C_AE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_AE, lw=1.0))

    ax2.set_title("(b) OpRank Score Profiles (Llama-3.1, WikiCF)", loc="left", pad=6, fontsize=11.2)
    ax2.set_xlabel("Transformer Layer Index $\\ell$")
    ax2.set_ylabel("Mean OpRank Score $S_\\ell$ ($\\pm 1$ SE)")
    ax2.set_xlim(-0.5, 31.5)
    ax2.set_ylim(0.10, 2.08)
    ax2.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax2.grid(axis="y", linestyle=":", alpha=0.35)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.20), ncol=2,
               frameon=False, fontsize=8.1, columnspacing=0.9, handlelength=1.9)

    save_fig(fig, "fig2_oprank_overview")


def make_fig3_editor_and_stability(report: dict, deep: dict) -> None:
    """Figure 3: (a) Editor Dependence (ROME vs AlphaEdit on CF-Conf and ZsRE-Conf);
    (b) Multi-Bank OpRank-Static Stability (10 disjoint banks) vs Bank 0, OpRank-AllL, SF, and WilKE."""
    fig = plt.figure(figsize=(9.8, 3.60))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.18, 1.0], wspace=0.25)

    # ---- Panel (a): Editor Dependence (ROME vs AlphaEdit) ----
    ax1 = fig.add_subplot(gs[0])
    by_ed = deep["editor_dependence_and_lomo"]["by_editor"]
    groups = [
        ("cf_confirm", "rome", "CF-Conf\nROME"),
        ("cf_confirm", "alphaedit", "CF-Conf\nAlphaEdit"),
        ("zsre_confirm", "rome", "ZsRE-Conf\nROME"),
        ("zsre_confirm", "alphaedit", "ZsRE-Conf\nAlphaEdit"),
    ]
    methods = [
        ("FiDAL-down@1", "FiDAL", C_FIDAL, "xx"),
        ("CT",           "CT",    C_CT,    ".."),
        ("WilKE",        "WilKE", C_WILKE, "\\\\"),
        ("Native",       "Native", C_NATIVE, None),
        ("OpRank-Static","OpRank-Static", C_OPSTAT, None),
        ("OpRank-AllL",  "OpRank-AllL",   C_OPRANK, None),
        ("Strong-Fixed", "Strong-Fixed*", C_SF,     "//"),
    ]
    x_pos = np.array([0.0, 1.0, 2.25, 3.25])
    n_m = len(methods)
    width = 0.116

    for i, (m_key, m_lbl, col, hatch) in enumerate(methods):
        vals = [by_ed[ds][ed]["means"][m_key] for ds, ed, _ in groups]
        offset = (i - (n_m - 1) / 2.0) * width
        ax1.bar(
            x_pos + offset, vals, width=width * 0.92,
            label=m_lbl, color=col, edgecolor="white",
            linewidth=0.4, hatch=hatch, alpha=0.92 if hatch is None else 0.84, zorder=3
        )

    ax1.axvline(1.625, color="#777777", ls="--", lw=1.0, zorder=2)
    ax1.text(0.54, 0.845, "CF-Conf ($n=200$)", ha="center", va="top", fontsize=9.2, fontweight="bold", color="#222222")
    ax1.text(2.75, 0.845, "ZsRE-Conf ($n=200$)", ha="center", va="top", fontsize=9.2, fontweight="bold", color="#222222")

    # Callout arrow emphasizing AlphaEdit drop for editor-agnostic localizers (clean open space below header)
    ax1.annotate("Editor-agnostic\nbaselines drop",
                 xy=(0.78, 0.545), xytext=(1.04, 0.72),
                 fontsize=8.0, color="#8A3700", fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#8A3700", lw=0.95))

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([g[2] for g in groups], fontsize=9.2)
    ax1.set_ylabel("Harmonic Score $H$ ($\\uparrow$)")
    ax1.set_xlim(-0.55, 3.80)
    ax1.set_ylim(0.0, 0.87)
    ax1.set_title("(a) Editor Dependence: ROME vs. AlphaEdit", loc="left", pad=6, fontsize=11.0)
    ax1.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.49, -0.17), ncol=4,
               frameon=False, fontsize=8.4, columnspacing=0.85, handletextpad=0.4)

    # ---- Panel (b): 10-Bank OpRank-Static Stability vs Dynamic & Baselines ----
    ax2 = fig.add_subplot(gs[1])
    mb_ds = deep["multibank_stability"]["by_dataset"]
    ds_spec = [
        ("cf_sealed",    "CF-150"),
        ("cf_confirm",   "CF-Conf"),
        ("zsre",         "ZsRE"),
        ("zsre_confirm", "ZsRE-Conf"),
    ]
    rng = np.random.default_rng(42)
    xs = np.arange(len(ds_spec))

    for i, (dk, _) in enumerate(ds_spec):
        b = mb_ds[dk]
        b10 = np.array(b["bank1_10_H"])
        jitter = rng.uniform(-0.11, 0.11, size=len(b10))
        # Individual 10 independent banks
        ax2.scatter(np.full_like(b10, i) + jitter, b10, color=C_OPSTAT, alpha=0.55,
                    s=26, marker="o", edgecolor="white", lw=0.3, zorder=3,
                    label="10 disjoint 20-prompt banks" if i == 0 else None)
        # 10-bank mean +/- SD
        ax2.errorbar([i], [b["mean_H"]], yerr=[b["sd_H"]], fmt="D", color="#005A40",
                     markersize=6.2, elinewidth=1.8, capsize=4.0, zorder=5,
                     label="10-bank mean $\\pm$ SD" if i == 0 else None)
        # Frozen Bank 0
        ax2.scatter([i - 0.17], [b["bank0_orig_H"]], marker="^", s=58, color=C_GOLD,
                    edgecolor="#333333", lw=0.6, zorder=6,
                    label="Frozen Bank 0 (Static)" if i == 0 else None)
        # OpRank-AllL (dynamic)
        ax2.scatter([i + 0.17], [b["alll_H"]], marker="s", s=52, color=C_OPRANK,
                    edgecolor="white", lw=0.6, zorder=6,
                    label="OpRank-AllL (Dynamic)" if i == 0 else None)
        # Strong-Fixed reference tick
        ax2.hlines(b["sf_H"], i - 0.27, i + 0.27, color=C_SF, lw=2.0, ls="--", zorder=4,
                   label="Strong-Fixed* (20-cal)" if i == 0 else None)
        # Best published dynamic comparator (WilKE)
        wil_h = report["summaries"][f"{dk}_2ed"]["WilKE"]["H"]
        ax2.hlines(wil_h, i - 0.24, i + 0.24, color=C_WILKE, lw=1.6, ls=":", zorder=4,
                   label="WilKE (best pub. dyn.)" if i == 0 else None)

    ax2.annotate("Bank 0 Llama ROME\nL23 outlier",
                 xy=(3 - 0.17, mb_ds["zsre_confirm"]["bank0_orig_H"] + 0.012),
                 xytext=(1.92, 0.535), fontsize=8.0, color="#8A5A00", fontweight="bold", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#8A5A00", lw=0.95))

    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl in ds_spec], fontsize=9.2)
    ax2.set_ylabel("Harmonic Score $H$ ($\\uparrow$)")
    ax2.set_xlim(-0.45, 3.45)
    ax2.set_ylim(0.18, 0.74)
    ax2.set_title("(b) 10-Bank Stability & Dynamic vs. Static", loc="left", pad=6, fontsize=11.0)
    ax2.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2,
               frameon=False, fontsize=8.3, columnspacing=0.9, handletextpad=0.4)

    save_fig(fig, "fig3_editor_and_stability")


def make_fig4_mechanism_efficiency(deep: dict) -> None:
    """Figure 4: (a) Editor-stratified mechanism ablations (ROME vs AlphaEdit on CF-Conf & ZsRE-Conf);
    (b) Bug-fixed measured latency & separate Loc/E2E peak VRAM + OpRank-Static setup callout."""
    eff_files = {m: EFF_DIR / f"fixed_efficiency_{m}.json" for m in ("gpt-j-6b", "llama3.1", "qwen3-8B")}
    if not all(p.exists() for p in eff_files.values()):
        print("[skip] Fig 4 waiting for fixed_efficiency_*.json:", [m for m, p in eff_files.items() if not p.exists()])
        return

    eff_data = {m: json.loads(p.read_text()) for m, p in eff_files.items()}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.55), gridspec_kw={"width_ratios": [1.06, 1.0], "wspace": 0.30})

    # ---- Panel (a): Editor-Stratified Mechanism Ablations ----
    abl_order = [
        ("OpRank-SpilloverOnly", "Spillover-Only\n(no Transfer)"),
        ("OpRank-Swapped-Raw",   "Swapped-Raw\n(wrong dual)"),
        ("OpRank-TransferOnly",  "Transfer-Only\n(no Spillover)"),
        ("OpRank-PlainKey-Unit", "PlainKey-Unit\n(match $d^\\top k_0$)"),
        ("OpRank-Swapped-Unit",  "Swapped-Unit\n(match $d^\\top k_0$)"),
    ]
    series = [
        ("cf_confirm",   "rome",      "CF-Conf ROME",      C_ROME, "o", "white"),
        ("cf_confirm",   "alphaedit", "CF-Conf AlphaEdit", C_AE,   "s", C_AE),
        ("zsre_confirm", "rome",      "ZsRE-Conf ROME",    C_OPSTAT, "^", "white"),
        ("zsre_confirm", "alphaedit", "ZsRE-Conf AlphaEdit", "#9E2A00", "D", "#9E2A00"),
    ]
    ax1.axvline(0.0, color="#444444", ls="--", lw=1.0, zorder=1)
    y_base = np.arange(len(abl_order))
    offsets = [-0.21, -0.07, 0.07, 0.21]

    ab_root = deep["ablations_by_editor"]
    for s_idx, (ds_k, ed_k, lbl, col, mk, mfc) in enumerate(series):
        deltas, lo_errs, hi_errs, ys = [], [], [], []
        for a_idx, (a_key, _) in enumerate(abl_order):
            st = ab_root[ds_k][ed_k][a_key]
            d = st["delta"]
            lo, hi = st["ci95"]
            deltas.append(d)
            lo_errs.append(d - lo)
            hi_errs.append(hi - d)
            ys.append(a_idx + offsets[s_idx])
        ax1.errorbar(
            deltas, ys, xerr=[lo_errs, hi_errs],
            fmt=mk, color=col, markerfacecolor=mfc, markeredgewidth=1.25,
            markersize=5.4, elinewidth=1.3, capsize=2.2, label=lbl, zorder=4
        )

    ax1.set_yticks(y_base)
    ax1.set_yticklabels([a[1] for a in abl_order], fontsize=8.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("$\\Delta H = H_{\\mathrm{OpRank}} - H_{\\mathrm{Abl}}$ (95% CI)")
    ax1.set_xlim(-0.07, 0.275)
    ax1.set_title("(a) Mechanism Ablations by Editor", loc="left", pad=6, fontsize=11.0)
    ax1.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#DDDDDD", fontsize=8.1)

    # ---- Panel (b): Bug-Fixed Latency & Separate Peak VRAM ----
    models = ("gpt-j-6b", "llama3.1", "qwen3-8B")

    def measured_stats(m_id: str):
        locs, e2es, lvrams, evrams = [], [], [], []
        for m in models:
            e = eff_data[m]
            if m_id == "OpRank-Res":
                for ed in ("rome", "alphaedit"):
                    locs.append(e["oprank_resident"][ed]["median_s"])
                    e2es.append(e["oprank_resident"][ed]["e2e_median_s"])
                    lvrams.append(e["oprank_resident"][ed]["loc_peak_vram_gib"])
                    evrams.append(e["oprank_resident"][ed]["e2e_peak_vram_gib"])
            else:
                b = e["baselines"][m_id]
                locs.extend([b["median_s"]] * 2)
                e2es.extend([b["e2e_rome_median_s"], b["e2e_alphaedit_median_s"]])
                lvrams.append(b["loc_peak_vram_gib"])
                evrams.extend([b["e2e_rome_peak_vram_gib"], b["e2e_alphaedit_peak_vram_gib"]])
        return (
            float(np.mean(locs)), float(np.mean(e2es)),
            min(lvrams), max(lvrams), min(evrams), max(evrams)
        )

    bar_spec = [
        ("OpRank-Res", "OpRank (Res.)", C_OPRANK),
        ("CT",         "CT (10-samp.)", C_CT),
        ("FiDAL",      "FiDAL (60-st.)", C_FIDAL),
        ("WilKE",      "WilKE (cached)", C_WILKE),
    ]
    yb = np.arange(len(bar_spec))
    bh = 0.35
    labels = []
    for idx, (m_id, base_lbl, col) in enumerate(bar_spec):
        mloc, me2e, lvlo, lvhi, evlo, evhi = measured_stats(m_id)
        labels.append(f"{base_lbl}\n(E2E {evlo:.0f}–{evhi:.0f} GiB)")
        ax2.barh(idx - bh / 2, mloc, height=bh, color=col, alpha=0.95, edgecolor="white", lw=0.4,
                 label="Loc median" if idx == 0 else None, zorder=3)
        ax2.barh(idx + bh / 2, me2e, height=bh, color=col, alpha=0.35, edgecolor=col, lw=0.8, hatch="//",
                 label="E2E median" if idx == 0 else None, zorder=3)
        loc_txt = f"{mloc:.2f}s" if mloc < 1.0 else f"{mloc:.1f}s"
        e2e_txt = f"{me2e:.2f}s" if me2e < 5.0 else f"{me2e:.1f}s"
        ax2.text(mloc + 0.45, idx - bh / 2, loc_txt, va="center", ha="left", fontsize=8.4,
                 fontweight="bold" if m_id == "OpRank-Res" else "normal", color="#111111")
        ax2.text(me2e + 0.45, idx + bh / 2, e2e_txt, va="center", ha="left", fontsize=8.4,
                 fontweight="bold" if m_id == "OpRank-Res" else "normal", color="#333333")

    # Offline OpRank-Static setup & Streaming callout (dynamically loaded)
    stat_res = [eff_data[m]["oprank_static_setup_resident"][ed]["time_s"] for m in models for ed in ("rome", "alphaedit")]
    stat_str = [eff_data[m]["oprank_static_setup_streaming"][ed]["time_s"] for m in models for ed in ("rome", "alphaedit")]
    stat_str_v = [eff_data[m]["oprank_static_setup_streaming"][ed]["peak_vram_gib"] for m in models for ed in ("rome", "alphaedit")]
    str_locs = [eff_data[m]["oprank_streaming"][ed]["median_s"] for m in models for ed in ("rome", "alphaedit")]
    str_vram = [eff_data[m]["oprank_streaming"][ed]["loc_peak_vram_gib"] for m in models for ed in ("rome", "alphaedit")]
    note_txt = (f"Offline & low-memory modes:\n"
                f"• OpRank-Static (0.00s online):\n"
                f"  {min(stat_res):.1f}–{max(stat_res):.1f}s warm res. / {min(stat_str):.1f}–{max(stat_str):.1f}s stream\n"
                f"  (<{max(stat_str_v):.0f} GiB alloc.; vs 560–720 SF edits)\n"
                f"• Dynamic stream: {min(str_locs):.1f}–{max(str_locs):.1f}s\n"
                f"  ({min(str_vram):.0f}–{max(str_vram):.0f} GiB alloc.)")
    ax2.text(9.8, 1.38, note_txt, fontsize=7.5, color="#222222", va="center", ha="left",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F7F9FB", edgecolor="#CCCCCC", lw=0.85))

    ax2.set_yticks(yb)
    ax2.set_yticklabels(labels, fontsize=8.7)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean of 6 Cell Medians (s/req)")
    ax2.set_xlim(0, 29.5)
    ax2.set_title("(b) Latency & Peak Tensor Alloc. (WikiCF)", loc="left", pad=6, fontsize=10.6)
    ax2.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#DDDDDD", fontsize=8.3)

    save_fig(fig, "fig4_mechanism_efficiency")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figs", nargs="*", default=["1", "2", "3", "4"])
    args = parser.parse_args()

    report = json.loads(REPORT_PATH.read_text())
    deep = json.loads(DEEP_PATH.read_text())

    if "1" in args.figs:
        make_fig1_empirical_curves()
    if "2" in args.figs:
        make_fig2_overview(report)
    if "3" in args.figs:
        make_fig3_editor_and_stability(report, deep)
    if "4" in args.figs:
        make_fig4_mechanism_efficiency(deep)


if __name__ == "__main__":
    main()
