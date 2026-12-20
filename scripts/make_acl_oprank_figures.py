#!/usr/bin/env python3
"""Generate publication-grade ACL 2027 vector figures (Figures 1-4) for OpRank.

Visual standards:
- Unified colorblind-safe Okabe-Ito palette + distinct markers/linestyles/hatching
  for grayscale print legibility.
- All quantitative panels loaded dynamically from verified JSON/JSONL artifacts
  using repo-relative paths (zero hardcoded user paths).
- Designed for crisp legibility at printed ACL double-column width (~6.3 in).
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
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[1]
EMP_DIR = ROOT / "results/phase7_empirical"
REPORT_PATH = ROOT / "results/phase21_oprank/oprank_complete_report.json"
DEEP_PATH = ROOT / "results/phase21_oprank/deep_analysis_report.json"
CTRL_PATH = ROOT / "results/phase21_oprank/controls/targeted_controls_report.json"
EFF_DIR = ROOT / "results/phase21_oprank/efficiency"
LOC_DIR = ROOT / "results/phase21_oprank/locators"
FIG_DIR = ROOT / "paper_ACL/figures"
PREVIEW_DIR = ROOT / "results/phase21_oprank/fig_previews"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.6,
    "ytick.labelsize": 9.6,
    "legend.fontsize": 9.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Unified Okabe-Ito publication palette
C_ROME   = "#0072B2"   # Deep Blue (ROME / OpRank-AllL)
C_AE     = "#D55E00"   # Vermilion (AlphaEdit / Spillover / FiDAL)
C_OPRANK = "#0072B2"   # Deep Blue
C_OPSTAT = "#009E73"   # Emerald Teal (OpRank-Static)
C_SF     = "#2B2B2B"   # Charcoal (Strong-Fixed)
C_NATIVE = "#56B4E9"   # Sky Blue
C_WILKE  = "#CC79A7"   # Muted Purple
C_CT     = "#7A7A7A"   # Slate Gray
C_GOLD   = "#E69F00"   # Amber Gold


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_path = FIG_DIR / f"{name}.pdf"
    png_path = PREVIEW_DIR / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"[ok] Saved {pdf_path} and {png_path}")


def make_fig1_empirical_curves() -> None:
    """Figure 1: Empirical Motivation — Where to edit depends on how we edit.
    Highlights Llama-3.1 early-layer reversal (L0: ROME .701 vs AlphaEdit .000)
    contrasted with aligned models (GPT-J, Qwen3).
    """
    s1 = json.loads((EMP_DIR / "study1_effectiveness.json").read_text())
    specs = [
        ("gpt-j-6b", "GPT-J-6B ($L=28$)", 28, [0, 7, 14, 21, 27], (2.2, 0.08), "Editors align"),
        ("llama3.1", "Llama-3.1-8B-Instruct ($L=32$)", 32, [0, 8, 16, 24, 31], (4.2, 0.77), "Early reversal"),
        ("qwen3-8B", "Qwen3-8B ($L=36$)", 36, [0, 9, 18, 27, 35], (21.5, 0.72), "Editors align"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 2.85), sharey=True)
    fig.subplots_adjust(wspace=0.14, top=0.76, bottom=0.19, left=0.07, right=0.99)

    for idx, (m_key, title, L, xticks, lga_xy, badge) in enumerate(specs):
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

        # Highlight reversal zone on Llama-3.1 (L0-L3 where AlphaEdit H < .35 while ROME > .63)
        if m_key == "llama3.1":
            ax.axvspan(-0.6, 3.5, color="#FDE8DC", alpha=0.65, zorder=1)
            ax.annotate(
                "L0: ROME .701\nvs. AE .000",
                xy=(0.2, 0.03), xytext=(7.2, 0.25),
                fontsize=8.3, fontweight="bold", color="#9E2A00",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#E6A17C", lw=0.8),
                arrowprops=dict(arrowstyle="->", color="#9E2A00", lw=1.0, connectionstyle="arc3,rad=-0.12"),
                zorder=7,
            )

        ax.plot(xs, r_m, color=C_ROME, lw=2.2, ls="-", zorder=4)
        ax.fill_between(xs, r_m - r_se, r_m + r_se, color=C_ROME, alpha=0.14, zorder=2)
        ax.plot(xs, a_m, color=C_AE, lw=2.2, ls="--", zorder=4)
        ax.fill_between(xs, a_m - a_se, a_m + a_se, color=C_AE, alpha=0.14, zorder=2)

        sf_r = s1["panels"][f"{m_key}/rome"]["policies"]["strong_fixed"]["selection"]["mode"]
        sf_a = s1["panels"][f"{m_key}/alphaedit"]["policies"]["strong_fixed"]["selection"]["mode"]
        lga_l = s1["panels"][f"{m_key}/rome"]["policies"]["lga"]["selection"]["mode"]

        ax.axvline(sf_r, color=C_ROME, ls=":", lw=1.25, zorder=3)
        ax.axvline(sf_a, color=C_AE, ls=":", lw=1.25, zorder=3)
        dx_r, dx_a = (-0.30, 0.30) if sf_r == sf_a else (0.0, 0.0)
        ax.scatter([sf_r + dx_r], [r_m[sf_r]], marker="^", s=74, color=C_ROME, edgecolor="white", lw=0.7, zorder=6)
        ax.scatter([sf_a + dx_a], [a_m[sf_a]], marker="^", s=74, color=C_AE, edgecolor="white", lw=0.7, zorder=6)
        ax.axvline(lga_l, color="#555555", ls="--", lw=1.25, zorder=3)

        ax.text(lga_xy[0], lga_xy[1], f"LGA L{lga_l}", fontsize=8.8, color="#4A4A4A", fontweight="bold")
        rho_str = f"$\\rho = {rho:+.3f}$ ({badge})".replace("-", "−")
        ax.text(0.54 if m_key == "llama3.1" else 0.50, 0.91, rho_str,
                transform=ax.transAxes, ha="center", va="center",
                fontsize=9.3, fontweight="bold",
                color="#1E4A6E" if rho > 0 else "#9E2A00",
                bbox=dict(boxstyle="round,pad=0.18", facecolor="#F4F8FC" if rho > 0 else "#FFF4EE",
                          edgecolor="#C9DCEF" if rho > 0 else "#F2B89B", lw=0.7))

        ax.set_title(title, pad=7, fontsize=10.8)
        ax.set_xticks(xticks)
        ax.set_xlim(-0.8, L - 0.2)
        ax.set_ylim(-0.02, 1.03)
        ax.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00])
        ax.grid(axis="y", linestyle=":", alpha=0.38, zorder=0)
        if idx == 0:
            ax.set_ylabel("Mean $H$", fontsize=11.0)

    fig.text(0.53, 0.02, "Transformer Layer Index $\\ell$", ha="center", va="center", fontsize=11.0)

    handles = [
        Line2D([0], [0], color=C_ROME, lw=2.3, ls="-", label="ROME"),
        Line2D([0], [0], color=C_AE, lw=2.3, ls="--", label="Single-layer AlphaEdit"),
        Line2D([0], [0], color="#333333", lw=1.2, ls=":", marker="^", markersize=7.5, label="Strong-Fixed (calibrated)"),
        Line2D([0], [0], color="#555555", lw=1.3, ls="--", label="LGA"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 0.99),
               ncol=4, frameon=False, fontsize=9.6, columnspacing=1.5, handlelength=2.2)

    save_fig(fig, "fig1_empirical_curves")


def make_fig2_concept(report: dict) -> None:
    """Figure 2: Conceptual Illustration of OpRank (concrete natural-language example +
    editor-conditioned coupling intuition) paired with real Llama-3.1 OpRank score curves.
    """
    fig = plt.figure(figsize=(11.2, 3.65))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.52, 1.0], wspace=0.22)

    # ---- Panel (a): Conceptual Illustration with Concrete Factual Example ----
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 14.0)
    ax.set_ylim(0, 6.45)
    ax.axis("off")
    ax.set_title("(a) Intuition: Rank-One Coupling Before Editing", loc="left", pad=6, fontsize=11.4)

    def rbox(x, y, w, h, fc, ec, lw=1.2, r=0.16, ls="-"):
        p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.04,rounding_size={r}",
                           facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls)
        ax.add_patch(p)

    # Top strip: Concrete Example Inputs (no target y*, no gradients)
    rbox(0.08, 4.82, 13.84, 1.50, "#F7FAFD", "#B8CCE0", lw=1.15)
    ax.text(0.32, 6.00, "Pre-Edit Inputs (no target $y^*$, no gradients):", fontsize=9.2, fontweight="bold", color="#1A3B5C", va="center")
    ax.text(0.32, 5.50, "• Shifted context ($\\mathcal{Q}^+$): \"In an encyclopedia entry, Eiffel Tower...\"",
            fontsize=8.6, color=C_ROME, fontweight="bold", va="center")
    ax.text(0.32, 5.06, "• Unrelated bank ($\\mathcal{Q}^-$): 20 raw prompts (\"Capital of Japan...\")",
            fontsize=8.6, color="#006B4E", fontweight="bold", va="center")

    # Core rank-one identity banner
    rbox(1.10, 4.04, 11.80, 0.56, "#FFF8EE", "#D9A462", lw=1.05, r=0.12)
    ax.text(7.00, 4.32, r"Rank-one update $\Delta W_\ell = v_\ell d_\ell^\top \;\Rightarrow\; \Delta h_\ell(q) = v_\ell\,\mathbf{[d_\ell^\top k_\ell(q)]}$",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#6B3A00")

    ax.annotate("", xy=(7.00, 4.64), xytext=(7.00, 4.80),
                arrowprops=dict(arrowstyle="-|>", color="#666666", lw=1.1))

    # Left Card: ROME (d^T k0 = 1 -> early L1 works cleanly)
    rbox(0.08, 1.28, 6.66, 2.54, "#F2F7FC", C_ROME, lw=1.35)
    ax.text(3.41, 3.57, "ROME  ($d_\\ell^\\top k_0 = 1$)", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color=C_ROME)

    # ROME L1 sub-panel
    rbox(0.28, 1.48, 3.04, 1.82, "white", "#8BBCE0", lw=1.1, r=0.12)
    ax.text(1.80, 3.09, "Early L1  ✓", ha="center", va="center", fontsize=9.0, fontweight="bold", color=C_ROME)
    ax.add_patch(Rectangle((0.86, 2.02), 0.76, 0.80, facecolor=C_ROME, edgecolor="none", alpha=0.92))
    ax.add_patch(Rectangle((1.96, 2.02), 0.76, 0.18, facecolor=C_AE, edgecolor="none", alpha=0.88))
    ax.text(1.24, 1.74, "Trans.\n(high)", ha="center", va="center", fontsize=8.3, color=C_ROME, fontweight="bold")
    ax.text(2.34, 1.74, "Spill.\n(low)", ha="center", va="center", fontsize=8.3, color=C_AE, fontweight="bold")

    # ROME L24 sub-panel
    rbox(3.50, 1.48, 3.04, 1.82, "white", "#D0D7DE", lw=0.9, r=0.12, ls="--")
    ax.text(5.02, 3.09, "Deeper L24", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#555555")
    ax.add_patch(Rectangle((4.08, 2.02), 0.76, 0.44, facecolor=C_ROME, edgecolor="none", alpha=0.45))
    ax.add_patch(Rectangle((5.18, 2.02), 0.76, 0.46, facecolor=C_AE, edgecolor="none", alpha=0.55))
    ax.text(4.46, 1.74, "Trans.\n(mid)", ha="center", va="center", fontsize=8.3, color="#555555")
    ax.text(5.56, 1.74, "Spill.\n(higher)", ha="center", va="center", fontsize=8.3, color="#555555")

    # Right Card: AlphaEdit (Null-space P_l suppresses early L1 -> deeper L24 wins!)
    rbox(7.26, 1.28, 6.66, 2.54, "#FFF6F0", C_AE, lw=1.35)
    ax.text(10.59, 3.57, "AlphaEdit  (null-space $P_\\ell$)", ha="center", va="center",
            fontsize=9.5, fontweight="bold", color="#A84300")

    # AE L1 sub-panel (suppressed)
    rbox(7.46, 1.48, 3.04, 1.82, "white", "#D0D7DE", lw=0.9, r=0.12, ls="--")
    ax.text(8.98, 3.09, "Early L1  ✗", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#8A3700")
    ax.add_patch(Rectangle((8.04, 2.02), 0.76, 0.14, facecolor=C_ROME, edgecolor="none", alpha=0.40))
    ax.add_patch(Rectangle((9.14, 2.02), 0.76, 0.08, facecolor=C_AE, edgecolor="none", alpha=0.40))
    ax.text(8.98, 2.55, "$P_\\ell$ shrinks $d_\\ell$", ha="center", va="center", fontsize=8.5, color="#8A3700", style="italic")
    ax.text(8.42, 1.74, "Trans.\n(tiny)", ha="center", va="center", fontsize=8.3, color="#555555")
    ax.text(9.52, 1.74, "Spill.\n(tiny)", ha="center", va="center", fontsize=8.3, color="#555555")

    # AE L24 sub-panel (selected)
    rbox(10.68, 1.48, 3.04, 1.82, "white", "#E5A580", lw=1.1, r=0.12)
    ax.text(12.20, 3.09, "Deeper L24 ✓", ha="center", va="center", fontsize=9.0, fontweight="bold", color="#A84300")
    ax.add_patch(Rectangle((11.26, 2.02), 0.76, 0.74, facecolor=C_ROME, edgecolor="none", alpha=0.92))
    ax.add_patch(Rectangle((12.36, 2.02), 0.76, 0.22, facecolor=C_AE, edgecolor="none", alpha=0.88))
    ax.text(11.64, 1.74, "Trans.\n(high)", ha="center", va="center", fontsize=8.3, color=C_ROME, fontweight="bold")
    ax.text(12.74, 1.74, "Spill.\n(low)", ha="center", va="center", fontsize=8.3, color=C_AE, fontweight="bold")

    # Bottom unified selection bar
    rbox(0.08, 0.08, 13.84, 0.96, "#EEF8F4", C_OPSTAT, lw=1.25, r=0.14)
    ax.text(7.00, 0.77, r"Scale-Free Rank Sum:   $S_\ell = \widetilde{R}_\ell(\mathrm{Transfer}) + \widetilde{R}_\ell(-\mathrm{Spillover})$",
            ha="center", va="center", fontsize=9.2, fontweight="bold", color="#005A40")
    ax.text(7.00, 0.36, "OpRank-AllL: per-request $\\arg\\max_\\ell S_\\ell$  |  OpRank-Static: bank LOO mode",
            ha="center", va="center", fontsize=8.4, color="#222222")

    ax.annotate("", xy=(3.41, 1.06), xytext=(3.41, 1.26), arrowprops=dict(arrowstyle="-|>", color=C_ROME, lw=1.25))
    ax.annotate("", xy=(10.59, 1.06), xytext=(10.59, 1.26), arrowprops=dict(arrowstyle="-|>", color=C_AE, lw=1.25))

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

    ax2.axvspan(-0.5, 4.5, color="#FDE8DC", alpha=0.55, zorder=1)
    ax2.plot(layers, r_mean, color=C_ROME, lw=2.2, ls="-", marker="o", markevery=4, markersize=4.6, label="OpRank (ROME)", zorder=4)
    ax2.fill_between(layers, r_mean - r_se, r_mean + r_se, color=C_ROME, alpha=0.14, zorder=2)
    ax2.plot(layers, a_mean, color=C_AE, lw=2.2, ls="--", marker="s", markevery=4, markersize=4.4, label="OpRank (AlphaEdit)", zorder=4)
    ax2.fill_between(layers, a_mean - a_se, a_mean + a_se, color=C_AE, alpha=0.14, zorder=2)

    opstat_ae = report["oprank_static_layers"]["llama3.1"]["wiki_cf"]["alphaedit"]["oprank_static_layer"]
    opstat_r  = report["oprank_static_layers"]["llama3.1"]["wiki_cf"]["rome"]["oprank_static_layer"]

    ax2.axvline(opstat_r, color=C_ROME, ls=":", lw=1.45, label=f"OpRank-Static ROME (L{opstat_r})", zorder=3)
    ax2.axvline(opstat_ae, color=C_OPSTAT, ls="-.", lw=1.65, label=f"OpRank-Static / SF AE (L{opstat_ae})", zorder=3)

    ax2.annotate(f"ROME peak L{r_peak} ({r_mean[r_peak]:.2f})",
                 xy=(r_peak, r_mean[r_peak]), xytext=(5.0, 1.84),
                 fontsize=8.6, color=C_ROME, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_ROME, lw=1.0))
    ax2.annotate(f"AE flat in L0–L4\n(~{a_mean[:5].mean():.2f})",
                 xy=(2.2, a_mean[2]), xytext=(2.8, 0.34),
                 fontsize=8.4, color="#8A3700", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#8A3700", lw=1.0))
    ax2.annotate(f"AE peak L{a_peak}\n({a_mean[a_peak]:.2f})",
                 xy=(a_peak, a_mean[a_peak]), xytext=(23.1, 1.72),
                 fontsize=8.6, color=C_AE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_AE, lw=1.0))

    ax2.set_title("(b) Measured Scores (Llama-3.1, WikiCF)", loc="left", pad=6, fontsize=11.2)
    ax2.set_xlabel("Transformer Layer Index $\\ell$")
    ax2.set_ylabel("Mean OpRank Score $S_\\ell$ ($\\pm 1$ SE)")
    ax2.set_xlim(-0.5, 31.5)
    ax2.set_ylim(0.10, 2.08)
    ax2.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax2.grid(axis="y", linestyle=":", alpha=0.35)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.19), ncol=2,
               frameon=False, fontsize=8.3, columnspacing=0.9, handlelength=1.9)

    save_fig(fig, "fig2_oprank_overview")


def make_fig3_slope_and_stability(report: dict, deep: dict, ctrl: dict | None) -> None:
    """Figure 3: (a) Slope charts showing ROME -> AlphaEdit sensitivity on CF-Conf & ZsRE-Conf;
    (b) 10-Bank OpRank-Static stability vs Same-Bank 10-bank OpRank-AllL, SF, and WilKE.
    """
    fig = plt.figure(figsize=(10.6, 3.20))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.82, 0.82, 1.18], wspace=0.40)

    by_ed = deep["editor_dependence_and_lomo"]["by_editor"]
    slope_methods = [
        ("Strong-Fixed",  "SF*",          C_SF,     "--", "D", 1.8),
        ("OpRank-Static", "OpStatic",     C_OPSTAT, "-",  "^", 2.3),
        ("OpRank-AllL",   "OpRank-AllL",  C_OPRANK, "-",  "o", 2.3),
        ("Native",        "Native",       C_NATIVE, "-.", "v", 1.5),
        ("WilKE",         "WilKE",        C_WILKE,  ":",  "s", 1.7),
        ("CT",            "CT",           C_CT,     ":",  "P", 1.6),
        ("FiDAL-down@1",  "FiDAL",        C_AE,     ":",  "X", 1.7),
    ]

    # Small manual vertical label nudges to prevent overlapping right-side endpoint labels
    nudges = {
        "cf_confirm": {
            "Strong-Fixed": +0.022, "OpRank-AllL": +0.002, "OpRank-Static": -0.018,
            "Native": -0.038, "WilKE": +0.012, "CT": -0.015, "FiDAL-down@1": 0.0,
        },
        "zsre_confirm": {
            "Strong-Fixed": 0.0, "OpRank-AllL": +0.010, "OpRank-Static": -0.012,
            "Native": +0.014, "CT": -0.004, "WilKE": -0.024, "FiDAL-down@1": 0.0,
        },
    }

    for p_idx, (ds_k, ttl, ylim) in enumerate([
        ("cf_confirm", "(a1) CF-Conf: ROME → AE", (0.36, 0.76)),
        ("zsre_confirm", "(a2) ZsRE-Conf: ROME → AE", (0.12, 0.51)),
    ]):
        ax = fig.add_subplot(gs[p_idx])
        for m_key, lbl, col, ls, mk, lw in slope_methods:
            y_r = by_ed[ds_k]["rome"]["means"][m_key]
            y_a = by_ed[ds_k]["alphaedit"]["means"][m_key]
            z = 6 if "OpRank" in m_key or m_key == "Strong-Fixed" else 4
            ax.plot([0, 1], [y_r, y_a], color=col, ls=ls, lw=lw, marker=mk,
                    markersize=5.6 if z == 6 else 4.8, markeredgecolor="white", markeredgewidth=0.5, zorder=z)
            dy = nudges[ds_k].get(m_key, 0.0)
            if abs(dy) > 0.002:
                ax.plot([1.02, 1.075], [y_a, y_a + dy], color=col, lw=0.65, alpha=0.65, zorder=3)
            ax.text(1.09, y_a + dy, lbl, va="center", ha="left",
                    fontsize=8.2, color=col,
                    fontweight="bold" if ("OpRank" in m_key or m_key == "Strong-Fixed") else "normal")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["ROME", "AlphaEdit"], fontsize=9.6, fontweight="bold")
        ax.set_xlim(-0.14, 1.72)
        ax.set_ylim(*ylim)
        ax.set_title(ttl, loc="left", pad=6, fontsize=10.5)
        ax.grid(axis="y", linestyle=":", alpha=0.38, zorder=0)
        if p_idx == 0:
            ax.set_ylabel("Harmonic Score $H$ ($\\uparrow$)")

    # ---- Panel (b): 10-Bank Stability & Same-Bank Dynamic vs. Static ----
    ax3 = fig.add_subplot(gs[2])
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
        b10_stat = np.array(b["bank1_10_H"])
        jitter_s = rng.uniform(-0.08, 0.08, size=len(b10_stat))
        # 10 disjoint bank static points + mean±SD (left of tick)
        ax3.scatter(np.full_like(b10_stat, i - 0.14) + jitter_s, b10_stat, color=C_OPSTAT, alpha=0.45,
                    s=22, marker="o", edgecolor="white", lw=0.25, zorder=3,
                    label="10-bank Static (individual)" if i == 0 else None)
        ax3.errorbar([i - 0.14], [b["mean_H"]], yerr=[b["sd_H"]], fmt="D", color="#005A40",
                     markersize=5.8, elinewidth=1.7, capsize=3.5, zorder=5,
                     label="10-bank Static mean ± SD" if i == 0 else None)

        # Same-bank 10-bank OpRank-AllL (right of tick) if ctrl available, else Bank-0 AllL
        if ctrl is not None and dk in ctrl["control_a_same_bank_dynamic_vs_static"]:
            ca = ctrl["control_a_same_bank_dynamic_vs_static"][dk]
            b10_alll = np.array([x["alll_H"] for x in ca["per_bank"]])
            jitter_a = rng.uniform(-0.08, 0.08, size=len(b10_alll))
            ax3.scatter(np.full_like(b10_alll, i + 0.14) + jitter_a, b10_alll, color=C_OPRANK, alpha=0.45,
                        s=22, marker="s", edgecolor="white", lw=0.25, zorder=3,
                        label="Same-bank AllL (individual)" if i == 0 else None)
            ax3.errorbar([i + 0.14], [ca["alll_10bk_mean_H"]], yerr=[ca["alll_10bk_sd_H"]], fmt="s", color="#004C7A",
                         markersize=5.6, elinewidth=1.7, capsize=3.5, zorder=5,
                         label="Same-bank AllL mean ± SD" if i == 0 else None)
        else:
            ax3.scatter([i + 0.14], [b["alll_H"]], marker="s", s=50, color=C_OPRANK,
                        edgecolor="white", lw=0.6, zorder=6, label="OpRank-AllL" if i == 0 else None)

        # Strong-Fixed & WilKE reference bars
        ax3.hlines(b["sf_H"], i - 0.30, i + 0.30, color=C_SF, lw=1.9, ls="--", zorder=4,
                   label="Strong-Fixed* (20-cal)" if i == 0 else None)
        wil_h = report["summaries"][f"{dk}_2ed"]["WilKE"]["H"]
        ax3.hlines(wil_h, i - 0.26, i + 0.26, color=C_WILKE, lw=1.6, ls=":", zorder=4,
                   label="WilKE (best pub. dyn.)" if i == 0 else None)

    ax3.set_xticks(xs)
    ax3.set_xticklabels([lbl for _, lbl in ds_spec], fontsize=9.1)
    ax3.set_ylabel("Harmonic Score $H$ ($\\uparrow$)")
    ax3.set_xlim(-0.48, 3.48)
    ax3.set_ylim(0.18, 0.74)
    ax3.set_title("(b) 10-Bank Stability & Same-Bank Dynamic", loc="left", pad=6, fontsize=10.5)
    ax3.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.46, -0.17), ncol=2,
               frameon=False, fontsize=8.0, columnspacing=0.8, handletextpad=0.35)

    save_fig(fig, "fig3_editor_and_stability")


def make_fig4_mechanism_efficiency(deep: dict, ctrl: dict | None) -> None:
    """Figure 4: (a) Editor-stratified ablations including Bare-Delivery-Only (AlphaEdit);
    (b) Clean, uncluttered Localization & E2E Latency comparison (no dense text box).
    """
    eff_files = {m: EFF_DIR / f"fixed_efficiency_{m}.json" for m in ("gpt-j-6b", "llama3.1", "qwen3-8B")}
    if not all(p.exists() for p in eff_files.values()):
        print("[skip] Fig 4 waiting for fixed_efficiency_*.json")
        return
    eff_data = {m: json.loads(p.read_text()) for m, p in eff_files.items()}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.8, 3.25), gridspec_kw={"width_ratios": [1.14, 1.0], "wspace": 0.34})

    # ---- Panel (a): Editor-Stratified Mechanism Ablations (with Bare-Delivery-Only!) ----
    abl_order = [
        ("OpRank-SpilloverOnly", "Spillover-Only\n(no Transfer)"),
        ("OpRank-Swapped-Raw",   "Swapped-Raw\n(wrong dual)"),
        ("OpRank-TransferOnly",  "Transfer-Only\n(no Spillover)"),
        ("BareDelivery-Only",    "Bare-Delivery\n($d_\\ell^\\top k_0$ only, AE)"),
        ("OpRank-PlainKey-Unit", "PlainKey-Unit\n(match $d_\\ell^\\top k_0$)"),
        ("OpRank-Swapped-Unit",  "Swapped-Unit\n(match $d_\\ell^\\top k_0$)"),
    ]
    series = [
        ("cf_confirm",   "rome",      "CF-Conf ROME",        C_ROME,   "o", "white"),
        ("cf_confirm",   "alphaedit", "CF-Conf AlphaEdit",   C_AE,     "s", C_AE),
        ("zsre_confirm", "rome",      "ZsRE-Conf ROME",      C_OPSTAT, "^", "white"),
        ("zsre_confirm", "alphaedit", "ZsRE-Conf AlphaEdit", "#9E2A00","D", "#9E2A00"),
    ]
    ax1.axvline(0.0, color="#444444", ls="--", lw=1.0, zorder=1)
    y_base = np.arange(len(abl_order))
    offsets = [-0.22, -0.075, 0.075, 0.22]

    ab_root = deep["ablations_by_editor"]
    for s_idx, (ds_k, ed_k, lbl, col, mk, mfc) in enumerate(series):
        deltas, lo_errs, hi_errs, ys = [], [], [], []
        for a_idx, (a_key, _) in enumerate(abl_order):
            if a_key == "BareDelivery-Only":
                if ed_k != "alphaedit" or ctrl is None:
                    continue
                st = ctrl["control_b_bare_delivery_only_alphaedit"][ds_k]["oprank_minus_bare_delivery"]
            else:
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
            markersize=5.2, elinewidth=1.3, capsize=2.1, label=lbl, zorder=4
        )

    ax1.set_yticks(y_base)
    ax1.set_yticklabels([a[1] for a in abl_order], fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlabel("$\\Delta H = H_{\\mathrm{OpRank}} - H_{\\mathrm{Abl}}$ (95% CI)")
    ax1.set_xlim(-0.07, 0.49)
    ax1.set_xticks([0.0, 0.1, 0.2, 0.3, 0.4])
    ax1.set_title("(a) Mechanism Ablations by Editor", loc="left", pad=6, fontsize=10.8)
    ax1.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#DDDDDD", fontsize=8.0)

    # ---- Panel (b): Clean Uncluttered Latency Comparison (Loc & E2E only!) ----
    models = ("gpt-j-6b", "llama3.1", "qwen3-8B")

    def measured_stats(m_id: str):
        locs, e2es = [], []
        for m in models:
            e = eff_data[m]
            if m_id == "OpRank-Res":
                for ed in ("rome", "alphaedit"):
                    locs.append(e["oprank_resident"][ed]["median_s"])
                    e2es.append(e["oprank_resident"][ed]["e2e_median_s"])
            else:
                b = e["baselines"][m_id]
                locs.extend([b["median_s"]] * 2)
                e2es.extend([b["e2e_rome_median_s"], b["e2e_alphaedit_median_s"]])
        return float(np.mean(locs)), float(np.mean(e2es))

    bar_spec = [
        ("OpRank-Res",    "OpRank-AllL\n(resident)",        C_OPRANK),
        ("CT",            "CT\n(10 samples)",                C_CT),
        ("FiDAL",         "FiDAL\n(60 steps)",               C_AE),
        ("WilKE",         "WilKE\n(cached $W_0$)",           C_WILKE),
    ]
    yb = np.arange(len(bar_spec))
    bh = 0.36
    for idx, (m_id, lbl, col) in enumerate(bar_spec):
        mloc, me2e = measured_stats(m_id)
        ax2.barh(idx - bh / 2, mloc, height=bh, color=col, alpha=0.95, edgecolor="white", lw=0.4,
                 label="Localization" if idx == 0 else None, zorder=3)
        ax2.barh(idx + bh / 2, me2e, height=bh, color=col, alpha=0.35, edgecolor=col, lw=0.85, hatch="//",
                 label="End-to-End (Loc + Edit)" if idx == 0 else None, zorder=3)
        loc_txt = f"{mloc:.2f}s" if mloc < 1.0 else f"{mloc:.1f}s"
        e2e_txt = f"{me2e:.2f}s" if me2e < 5.0 else f"{me2e:.1f}s"
        is_ours = m_id.startswith("OpRank")
        ax2.text(mloc + 0.45, idx - bh / 2, loc_txt, va="center", ha="left", fontsize=8.6,
                 fontweight="bold" if is_ours else "normal", color="#111111")
        ax2.text(me2e + 0.45, idx + bh / 2, e2e_txt, va="center", ha="left", fontsize=8.6,
                 fontweight="bold" if is_ours else "normal", color="#333333")

    ax2.set_yticks(yb)
    ax2.set_yticklabels([x[1] for x in bar_spec], fontsize=8.7)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean of 6 Cell Medians (s / request)")
    ax2.set_xlim(0, 28.5)
    ax2.set_title("(b) Localization & End-to-End Latency", loc="left", pad=6, fontsize=10.8)
    ax2.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#DDDDDD", fontsize=8.5)

    save_fig(fig, "fig4_mechanism_efficiency")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--figs", nargs="*", default=["1", "2", "3", "4"])
    args = parser.parse_args()

    report = json.loads(REPORT_PATH.read_text())
    deep = json.loads(DEEP_PATH.read_text())
    ctrl = json.loads(CTRL_PATH.read_text()) if CTRL_PATH.exists() else None

    if "1" in args.figs:
        make_fig1_empirical_curves()
    if "2" in args.figs:
        make_fig2_concept(report)
    if "3" in args.figs:
        make_fig3_slope_and_stability(report, deep, ctrl)
    if "4" in args.figs:
        make_fig4_mechanism_efficiency(deep, ctrl)


if __name__ == "__main__":
    main()
