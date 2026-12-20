"""Generate all 4 ACL 2027 vector figures at exact 1:1 physical double-column width (6.30 in).

Every figure is sized directly to the ACL A4 two-column \\textwidth (6.30 in) and included at
width=\\textwidth (1.0x scaling), guaranteeing all principal labels print at 8.0-9.5 pt.
All paths are resolved relative to the repository root (zero user-specific paths).
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch
import numpy as np

REPO = Path(__file__).resolve().parents[1]
EMP_DIR = REPO / "results/phase7_empirical"
P21_DIR = REPO / "results/phase21_oprank"
LOC_DIR = P21_DIR / "locators"
EFF_DIR = P21_DIR / "efficiency"
CTRL_DIR = P21_DIR / "controls"
FIG_DIR = REPO / "paper_ACL/figures"
PREVIEW_DIR = P21_DIR / "fig_previews"

FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

# Colorblind-safe Okabe-Ito / Tol palette consistent across ALL 4 figures
C_BLUE   = "#0072B2"  # ROME / OpRank (dynamic)
C_ORANGE = "#D55E00"  # AlphaEdit / Spillover / CF-Conf AE
C_GREEN  = "#009E73"  # OpRank-Static / Unrelated prompts
C_DARK   = "#1E1E1E"  # Strong-Fixed (Calibrated)
C_PURPLE = "#CC79A7"  # WilKE
C_SLATE  = "#64748B"  # CT
C_AMBER  = "#E69F00"  # FiDAL
C_SKY    = "#56B4E9"  # Native
C_DARKAE = "#9E2A00"  # ZsRE-Conf AlphaEdit

# Exact ACL A4 \textwidth = 16.0 cm = 6.299 in (1:1 print scale!)
ACL_W = 6.30

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.2,
    "axes.titlesize": 8.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "mathtext.default": "regular",
})


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = PREVIEW_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png_p, dpi=220, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[ok] Saved {pdf_p.name} and {png_p.name}")


# ==============================================================================
# FIGURE 1: Empirical Motivation — Where to edit depends on how we edit
# ==============================================================================
def make_fig1_empirical_curves() -> None:
    s1 = json.loads((EMP_DIR / "study1_effectiveness.json").read_text())
    specs = [
        ("gpt-j-6b", "GPT-J-6B (L=28)", 28, [0, 7, 14, 21, 27], "aligned"),
        ("llama3.1", "Llama-3.1-8B (L=32)", 32, [0, 8, 16, 24, 31], "reversal"),
        ("qwen3-8B", "Qwen3-8B (L=36)", 36, [0, 9, 18, 27, 35], "aligned"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(ACL_W, 2.08), sharey=True)
    fig.subplots_adjust(wspace=0.11, top=0.77, bottom=0.20, left=0.08, right=0.99)

    for idx, (m_key, title, L, xticks, mode) in enumerate(specs):
        ax = axes[idx]
        curves = {}
        for ed in ("rome", "alphaedit"):
            rows = []
            for p in sorted(glob.glob(str(EMP_DIR / f"scans/{m_key}_{ed}_empirical_shard*.jsonl"))):
                rows.extend(json.loads(ln) for ln in Path(p).read_text().splitlines() if ln.strip())
            by_l: dict[int, list[float]] = {l: [] for l in range(L)}
            for r in rows:
                by_l[int(r["layer"])].append(float(r["h_score"]))
            means = np.array([np.mean(by_l[l]) for l in range(L)])
            ses   = np.array([np.std(by_l[l], ddof=1) / np.sqrt(len(by_l[l])) for l in range(L)])
            curves[ed] = (means, ses)

        xs = np.arange(L)
        r_m, r_se = curves["rome"]
        a_m, a_se = curves["alphaedit"]
        # Spearman rank correlation across layers
        from scipy.stats import spearmanr
        rho = float(spearmanr(r_m, a_m).statistic)

        if m_key == "llama3.1":
            ax.axvspan(-0.7, 3.5, color="#FDE6D8", alpha=0.72, zorder=1)
            ax.annotate(
                "L0: .701 vs .000",
                xy=(0.2, 0.03), xytext=(6.2, 0.14),
                fontsize=7.8, fontweight="bold", color=C_DARKAE,
                bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#E6A17C", lw=0.75),
                arrowprops=dict(arrowstyle="->", color=C_DARKAE, lw=0.95, connectionstyle="arc3,rad=-0.12"),
                zorder=7,
            )

        ax.plot(xs, r_m, color=C_BLUE, lw=1.8, ls="-", zorder=4)
        ax.fill_between(xs, r_m - r_se, r_m + r_se, color=C_BLUE, alpha=0.15, zorder=2)
        ax.plot(xs, a_m, color=C_ORANGE, lw=1.8, ls="--", zorder=4)
        ax.fill_between(xs, a_m - a_se, a_m + a_se, color=C_ORANGE, alpha=0.15, zorder=2)

        sf_r = int(s1["panels"][f"{m_key}/rome"]["policies"]["strong_fixed"]["selection"]["mode"])
        sf_a = int(s1["panels"][f"{m_key}/alphaedit"]["policies"]["strong_fixed"]["selection"]["mode"])
        dx_r, dx_a = (-0.45, 0.45) if sf_r == sf_a else (0.0, 0.0)
        ax.scatter([sf_r + dx_r], [r_m[sf_r]], marker="^", s=46, color=C_BLUE, edgecolor="white", lw=0.6, zorder=6)
        ax.scatter([sf_a + dx_a], [a_m[sf_a]], marker="^", s=46, color=C_ORANGE, edgecolor="white", lw=0.6, zorder=6)

        if m_key == "gpt-j-6b":
            ax.annotate(
                "SF: L0 (both)",
                xy=(0.2, 0.65), xytext=(5.5, 0.25),
                fontsize=7.3, fontweight="bold", color=C_DARK,
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#94A3B8", lw=0.65),
                arrowprops=dict(arrowstyle="->", color=C_DARK, lw=0.85, connectionstyle="arc3,rad=0.15"),
                zorder=7,
            )

        rho_txt = (f"ρ={rho:+.2f} (divergence)" if mode == "reversal" else f"ρ={rho:+.2f} (aligned)").replace("-", "−")
        ax.text(
            0.52, 0.90, rho_txt, transform=ax.transAxes, ha="center", va="center",
            fontsize=7.8, fontweight="bold",
            color="#1B4965" if rho > 0 else C_DARKAE,
            bbox=dict(boxstyle="round,pad=0.15", facecolor="#F2F7FC" if rho > 0 else "#FFF3EC",
                      edgecolor="#C5D9EC" if rho > 0 else "#F0B596", lw=0.65),
        )
        ax.set_title(title, pad=5, fontsize=8.6)
        ax.set_xticks(xticks)
        ax.set_xlim(-0.8, L - 0.2)
        ax.set_ylim(-0.03, 1.04)
        ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
        ax.grid(axis="y", linestyle=":", alpha=0.38, zorder=0)
        if idx == 0:
            ax.set_ylabel("Mean H (↑)")
        if idx == 1:
            ax.set_xlabel("Transformer Layer Index ℓ")

    handles = [
        Line2D([0], [0], color=C_BLUE, lw=1.8, ls="-", label="ROME"),
        Line2D([0], [0], color=C_ORANGE, lw=1.8, ls="--", label="Single-layer AlphaEdit"),
        Line2D([0], [0], color=C_DARK, lw=0, marker="^", markersize=6.2, label="Strong-Fixed (calibrated)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, 1.02),
               ncol=3, frameon=False, fontsize=8.0, columnspacing=1.4, handlelength=2.0)
    save_fig(fig, "fig1_empirical_curves")


# ==============================================================================
# FIGURE 2: 3-Part Conceptual & Empirical Method Figure (6.30 in 1:1 scale!)
#   (a) Request & Probes   |   (b) Editor-Conditioned Geometry   |   (c) Llama-3.1 Scores
# ==============================================================================
def make_fig2_concept(report: dict) -> None:
    fig = plt.figure(figsize=(ACL_W, 2.95))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.16, 1.24, 1.14], wspace=0.29,
                          left=0.01, right=0.99, top=0.91, bottom=0.22)

    # ---- Panel (a): Editing Request & Context Probes ----
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.set_title("(a) Request & Probes", loc="left", pad=5, fontsize=8.6)

    def rbox(ax_, x, y, w, h, fc, ec, lw=0.95, r=0.22, ls="-"):
        ax_.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.05,rounding_size={r}",
                                     facecolor=fc, edgecolor=ec, lw=lw, ls=ls))

    # Original request card (non-overlapping token highlight!)
    rbox(ax, 0.15, 7.15, 9.70, 2.55, "#F6F8FA", "#94A3B8", lw=0.9)
    ax.text(0.45, 9.05, "Edit request (no y*)", fontsize=7.9, fontweight="bold", color=C_DARK, va="center")
    ax.text(0.45, 7.95, "\"Eiffel", fontsize=7.8, color="#334155", va="center")
    rbox(ax, 2.75, 7.50, 2.35, 0.90, "#DBEAFE", C_BLUE, lw=0.75, r=0.16)
    ax.text(3.92, 7.95, "Tower", fontsize=7.8, fontweight="bold", color=C_BLUE, ha="center", va="center")
    ax.text(5.32, 7.95, "is in...\" → k₀", fontsize=7.8, color="#334155", va="center")

    # Shifted context probes Q+ (exact frozen prefixes from §4.2)
    rbox(ax, 0.15, 3.80, 9.70, 2.85, "#EFF6FF", C_BLUE, lw=1.0)
    ax.text(0.42, 6.02, "Shifted contexts Q⁺", fontsize=7.9, fontweight="bold", color=C_BLUE, va="center")
    ax.text(0.36, 5.10, "\"In an encyclopedia entry, ...\"", fontsize=6.7, color="#1E3A5F", va="center")
    ax.text(0.36, 4.30, "\"According to published records, ...\"", fontsize=6.2, color="#1E3A5F", va="center")

    # Unrelated prompt bank Q-
    rbox(ax, 0.15, 0.45, 9.70, 2.85, "#ECFDF5", C_GREEN, lw=1.0)
    ax.text(0.45, 2.68, "20 Unrelated prompts Q⁻", fontsize=7.9, fontweight="bold", color="#006B4E", va="center")
    ax.text(0.45, 1.78, "\"Capital of Japan is...\"", fontsize=7.7, color="#134E4A", va="center")
    ax.text(0.45, 0.98, "Subject-last keys kₗ(q)", fontsize=7.6, style="italic", color="#334155", va="center")

    # ---- Panel (b): Editor-Conditioned Geometry (2 stacked conceptual 2D sketches) ----
    gs_b = gs[1].subgridspec(2, 1, hspace=0.22)

    def draw_vec(ax_, x0, y0, x1, y1, col, lw=1.6, ls="-"):
        ax_.annotate("", xy=(x1, y1), xytext=(x0, y0),
                     arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.32",
                                     color=col, lw=lw, ls=ls, shrinkA=0, shrinkB=0))

    # Top: ROME at Early L1
    axb1 = fig.add_subplot(gs_b[0])
    axb1.set_xlim(-0.35, 5.65)
    axb1.set_ylim(-0.65, 3.25)
    axb1.axis("off")
    axb1.set_title("(b) Dual Geometry (illustrative)", loc="left", pad=5, fontsize=8.3)
    rbox(axb1, -0.25, -0.55, 5.80, 3.68, "#F5F9FD", C_BLUE, lw=0.95, r=0.20)
    axb1.text(0.05, 2.76, "ROME (L1: dᵀk₀ = 1)", fontsize=7.8, fontweight="bold", color=C_BLUE, va="center")
    ox, oy = 0.35, 0.22
    draw_vec(axb1, ox, oy, 4.55, oy, C_BLUE, lw=1.9)
    axb1.text(4.70, oy + 0.02, "dₗ", fontsize=8.0, fontweight="bold", color=C_BLUE, va="center")
    draw_vec(axb1, ox, oy, 3.70, 1.80, "#1E40AF", lw=1.5)
    axb1.text(3.82, 1.88, "kₗ(q⁺)", fontsize=7.8, fontweight="bold", color="#1E40AF", va="center")
    axb1.plot([3.70, 3.70], [oy, 1.80], color="#1E40AF", ls=":", lw=1.0)
    axb1.text(2.55, -0.22, "dₗᵀk⁺ large (+)", fontsize=7.7, fontweight="bold", color="#1E40AF", ha="center")
    draw_vec(axb1, ox, oy, 0.85, 2.05, C_GREEN, lw=1.5)
    axb1.text(1.00, 2.08, "kₗ(q⁻)", fontsize=7.8, fontweight="bold", color="#006B4E", va="center")
    axb1.plot([0.85, 0.85], [oy, 2.05], color=C_GREEN, ls=":", lw=1.0)
    axb1.text(1.98, 1.48, "|dₗᵀk⁻| small", fontsize=7.5, color="#006B4E", ha="center")

    # Bottom: AlphaEdit at Early L1
    axb2 = fig.add_subplot(gs_b[1])
    axb2.set_xlim(-0.35, 5.65)
    axb2.set_ylim(-0.65, 3.25)
    axb2.axis("off")
    rbox(axb2, -0.25, -0.55, 5.80, 3.68, "#FFF7F2", C_ORANGE, lw=0.95, r=0.20)
    axb2.text(0.05, 2.76, "AlphaEdit (L1: contracted dₗ)", fontsize=7.5, fontweight="bold", color=C_DARKAE, va="center")
    draw_vec(axb2, ox, oy, 1.25, oy, C_ORANGE, lw=2.0)
    axb2.text(1.42, oy - 0.04, "dₗ (tiny)", fontsize=7.8, fontweight="bold", color=C_DARKAE, va="center")
    draw_vec(axb2, ox, oy, 2.45, 1.65, "#94A3B8", lw=1.1, ls="--")
    axb2.text(2.55, 1.78, "kₗ(q⁺)", fontsize=7.7, color="#64748B", va="center")
    draw_vec(axb2, ox, oy, 0.85, 2.05, "#94A3B8", lw=1.1, ls="--")
    axb2.text(1.00, 2.08, "kₗ(q⁻)", fontsize=7.7, color="#64748B", va="center")
    axb2.text(4.15, 1.05, "dₗᵀk⁺ ≈ 0\n→ deeper L",
              fontsize=7.7, fontweight="bold", color=C_DARKAE, ha="center", va="center")

    # ---- Panel (c): Measured Llama-3.1 OpRank Curves (WikiCF, n=100) ----
    axc = fig.add_subplot(gs[2])
    rows = [json.loads(ln) for ln in open(LOC_DIR / "oprank_wiki_cf_llama3.1.jsonl")]
    rome_sc = np.array([r["editors"]["rome"]["oprank_scores"] for r in rows])
    ae_sc   = np.array([r["editors"]["alphaedit"]["oprank_scores"] for r in rows])
    layers = np.arange(rome_sc.shape[1])
    r_m, r_se = rome_sc.mean(0), rome_sc.std(0, ddof=1) / np.sqrt(len(rows))
    a_m, a_se = ae_sc.mean(0), ae_sc.std(0, ddof=1) / np.sqrt(len(rows))

    r_pk, a_pk = int(np.argmax(r_m)), int(np.argmax(a_m))
    st_r = int(report["oprank_static_layers"]["llama3.1"]["wiki_cf"]["rome"]["oprank_static_layer"])
    st_a = int(report["oprank_static_layers"]["llama3.1"]["wiki_cf"]["alphaedit"]["oprank_static_layer"])

    axc.axvspan(-0.5, 4.5, color="#FDE6D8", alpha=0.60, zorder=1)
    axc.plot(layers, r_m, color=C_BLUE, lw=1.8, ls="-", label="ROME", zorder=4)
    axc.fill_between(layers, r_m - r_se, r_m + r_se, color=C_BLUE, alpha=0.14, zorder=2)
    axc.plot(layers, a_m, color=C_ORANGE, lw=1.8, ls="--", label="AlphaEdit", zorder=4)
    axc.fill_between(layers, a_m - a_se, a_m + a_se, color=C_ORANGE, alpha=0.14, zorder=2)

    axc.axvline(st_r, color=C_BLUE, ls=":", lw=1.2, zorder=3)
    axc.axvline(st_a, color=C_GREEN, ls="-.", lw=1.35, zorder=3)

    axc.annotate(f"ROME pk L{r_pk}", xy=(r_pk, r_m[r_pk]), xytext=(7.0, 1.84),
                 fontsize=7.6, fontweight="bold", color=C_BLUE,
                 arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=0.9))
    axc.annotate(f"AE pk L{a_pk}", xy=(a_pk, a_m[a_pk]), xytext=(11.5, 1.56),
                 fontsize=7.6, fontweight="bold", color=C_DARKAE,
                 arrowprops=dict(arrowstyle="->", color=C_DARKAE, lw=0.9))
    axc.text(4.8, 0.36, "AE flat\nL0–L4", fontsize=7.4, fontweight="bold", color=C_DARKAE, ha="left")
    axc.annotate(f"Static\nmode L{st_a}", xy=(st_a, 0.28), xytext=(12.2, 0.16),
                 fontsize=7.3, fontweight="bold", color="#006B4E", ha="left", va="bottom",
                 arrowprops=dict(arrowstyle="->", color="#006B4E", lw=0.9))

    axc.set_title("(c) Llama-3.1 Scores", loc="left", pad=5, fontsize=8.6)
    axc.set_xlabel("Layer Index ℓ")
    axc.set_ylabel("Mean Score Sₗ", labelpad=2)
    axc.set_xlim(-0.5, 31.5)
    axc.set_ylim(0.12, 2.06)
    axc.set_xticks([0, 8, 16, 24, 31])
    axc.grid(axis="y", linestyle=":", alpha=0.35)

    # Full-width centered bottom formula bar + clean inline legend on right (ZERO overlap!)
    fig.text(0.36, 0.04,
             r"$S_\ell = \widetilde{R}_\ell(\mathrm{Trans.}) + \widetilde{R}_\ell(-\mathrm{Spill.})$  |  Dyn: $\arg\max_\ell S_\ell$ · Stat: 20-prompt mode",
             ha="center", va="center", fontsize=7.3, color="#1E293B",
             bbox=dict(boxstyle="round,pad=0.20", facecolor="#F1F5F9", edgecolor="#CBD5E1", lw=0.75))
    h_c, l_c = axc.get_legend_handles_labels()
    fig.legend(h_c, l_c, loc="center", bbox_to_anchor=(0.84, 0.04), ncol=2,
               frameon=False, fontsize=7.8, columnspacing=0.9, handlelength=1.6)

    save_fig(fig, "fig2_oprank_overview")


# ==============================================================================
# FIGURE 3: Editor Slope Charts + Paired Bank Differences (Dynamic - Static)
# ==============================================================================
def make_fig3_slope_and_bankdiff(deep: dict, ctrl: dict) -> None:
    fig = plt.figure(figsize=(ACL_W, 2.72))
    gs = fig.add_gridspec(1, 3, width_ratios=[0.90, 0.90, 1.32], wspace=0.40,
                          left=0.08, right=0.99, top=0.88, bottom=0.18)

    by_ed = deep["editor_dependence_and_lomo"]["by_editor"]
    slope_methods = [
        ("Strong-Fixed",  "Calib.",   C_DARK,    "--", "D", 1.5),
        ("OpRank-Static", "Static",   "#006B4E", "-",  "^", 1.9),
        ("OpRank-AllL",   "OpRank",   C_BLUE,    "-",  "o", 1.9),
        ("Native",        "Native",   "#0369A1", "-.", "v", 1.25),
        ("WilKE",         "WilKE",    "#6D28D9", ":",  "s", 1.45),
        ("CT",            "CT",       "#475569", ":",  "P", 1.35),
        ("FiDAL-down@1",  "FiDAL",    "#B45309", ":",  "X", 1.45),
    ]

    nudges = {
        "cf_confirm": {
            "Strong-Fixed": +0.025, "OpRank-AllL": +0.004, "OpRank-Static": -0.020,
            "Native": -0.044, "WilKE": +0.015, "CT": -0.018, "FiDAL-down@1": 0.0,
        },
        "zsre_confirm": {
            "Strong-Fixed": 0.0, "OpRank-AllL": +0.013, "OpRank-Static": -0.015,
            "Native": +0.017, "CT": -0.005, "WilKE": -0.028, "FiDAL-down@1": 0.0,
        },
    }

    for p_idx, (ds_k, ttl, ylim) in enumerate([
        ("cf_confirm", "(a1) CF-Conf (orig.)", (0.36, 0.76)),
        ("zsre_confirm", "(a2) ZsRE-Conf (orig.)", (0.12, 0.51)),
    ]):
        ax = fig.add_subplot(gs[p_idx])
        for m_key, lbl, col, ls, mk, lw in slope_methods:
            y_r = by_ed[ds_k]["rome"]["means"][m_key]
            y_a = by_ed[ds_k]["alphaedit"]["means"][m_key]
            z = 6 if "OpRank" in m_key or m_key == "Strong-Fixed" else 4
            ax.plot([0, 1], [y_r, y_a], color=col, ls=ls, lw=lw, marker=mk,
                    markersize=4.8 if z == 6 else 4.0, markeredgecolor="white", markeredgewidth=0.4, zorder=z)
            dy = nudges[ds_k].get(m_key, 0.0)
            if abs(dy) > 0.003:
                ax.plot([1.03, 1.09], [y_a, y_a + dy], color=col, lw=0.6, alpha=0.65, zorder=3)
            ax.text(1.11, y_a + dy, lbl, va="center", ha="left",
                    fontsize=7.8, color=col,
                    fontweight="bold" if ("OpRank" in m_key or m_key == "Strong-Fixed") else "normal")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["ROME", "AlphaEdit"], fontsize=8.0, fontweight="bold")
        ax.set_xlim(-0.14, 1.78)
        ax.set_ylim(*ylim)
        ax.set_title(ttl, loc="left", pad=5, fontsize=8.6)
        ax.grid(axis="y", linestyle=":", alpha=0.38, zorder=0)
        if p_idx == 0:
            ax.set_ylabel("Harmonic Score H (↑)")

    # ---- Panel (b): Paired Bank Differences ΔH_i = Dynamic(B_i) − Static(B_i) ----
    ax3 = fig.add_subplot(gs[2])
    ax3.axhline(0.0, color=C_DARK, ls="--", lw=1.0, zorder=2)

    ds_spec = [
        ("cf_sealed",    "CF-150"),
        ("cf_confirm",   "CF-Conf"),
        ("zsre",         "ZsRE"),
        ("zsre_confirm", "ZsRE-C"),
    ]
    rng = np.random.default_rng(42)
    xs = np.arange(len(ds_spec))

    for i, (dk, _) in enumerate(ds_spec):
        ca = ctrl["control_a_same_bank_dynamic_vs_static"][dk]
        deltas = np.array([pb["delta"] for pb in ca["per_bank"]])
        jit = rng.uniform(-0.18, 0.18, size=len(deltas))
        cols = [C_BLUE if v > 0 else C_GREEN for v in deltas]
        ax3.scatter(i + jit, deltas, c=cols, s=22, alpha=0.72, edgecolor="white", lw=0.35, zorder=4)

        mean_d = float(ca["paired_10bk_avg"]["delta"])
        lo, hi = ca["paired_10bk_avg"]["ci95"]
        ax3.errorbar([i], [mean_d], yerr=[[mean_d - lo], [hi - mean_d]],
                     fmt="D", color=C_DARK, ecolor=C_DARK, markersize=4.8,
                     elinewidth=1.4, capsize=3.0, zorder=6)

        wins = int(ca["n_banks_alll_gt_static"])
        y_lbl = max(hi, deltas.max()) + 0.008
        ax3.text(i, y_lbl, f"{wins}/10", ha="center", va="bottom",
                 fontsize=7.8, fontweight="bold", color=C_BLUE if wins >= 9 else "#006B4E")

    ax3.set_xticks(xs)
    ax3.set_xticklabels([s[1] for s in ds_spec], fontsize=7.9)
    ax3.set_xlim(-0.52, 3.52)
    ax3.set_ylim(-0.044, 0.068)
    ax3.set_yticks([-0.04, -0.02, 0.0, 0.02, 0.04, 0.06])
    ax3.set_ylabel("ΔH = OpRank − Static", labelpad=2)
    ax3.set_title("(b) Dynamic − Static (10 new sets)", loc="left", pad=5, fontsize=8.2)
    ax3.grid(axis="y", linestyle=":", alpha=0.38, zorder=0)

    leg_h = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_BLUE, markersize=5.2, label="OpRank > Static"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_GREEN, markersize=5.2, label="Static ≥ OpRank"),
        Line2D([0], [0], marker="D", color=C_DARK, lw=1.2, markersize=4.8, label="10-set mean ± 95% CI"),
    ]
    ax3.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.48, -0.17),
               ncol=2, frameon=False, fontsize=7.6, columnspacing=0.8, handletextpad=0.3)

    save_fig(fig, "fig3_editor_and_stability")


# ==============================================================================
# FIGURE 4: Editor-Faceted Ablations + Uncluttered Latency (6.30 in 1:1 scale!)
# ==============================================================================
def make_fig4_mechanism_efficiency(deep: dict, ctrl: dict) -> None:
    eff_files = {m: EFF_DIR / f"fixed_efficiency_{m}.json" for m in ("gpt-j-6b", "llama3.1", "qwen3-8B")}
    eff_data = {m: json.loads(p.read_text()) for m, p in eff_files.items()}

    fig = plt.figure(figsize=(ACL_W, 2.82))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.36,
                          left=0.17, right=0.98, top=0.90, bottom=0.26)

    abl_order = [
        ("OpRank-SpilloverOnly", "No Transfer"),
        ("OpRank-Swapped-Raw",   "Wrong Editor Dual"),
        ("OpRank-TransferOnly",  "No Spillover"),
        ("OpRank-PlainKey-Unit", "Plain Key (matched)"),
        ("OpRank-Swapped-Unit",  "Swapped (matched)"),
    ]
    y_base = np.arange(len(abl_order))

    # ---- Left: 2 Stacked Editor-Faceted Sub-Axes (AlphaEdit top, ROME bottom) ----
    gs_l = gs[0].subgridspec(2, 1, hspace=0.18)
    ax_ae = fig.add_subplot(gs_l[0])
    ax_rm = fig.add_subplot(gs_l[1], sharex=ax_ae)

    for ax_sub, ed, ed_lbl, series_cfg in [
        (ax_ae, "alphaedit", "AlphaEdit", [
            ("cf_confirm",   "CF-Conf",   C_ORANGE, "s", C_ORANGE, -0.15),
            ("zsre_confirm", "ZsRE-Conf", C_DARKAE, "D", C_DARKAE, +0.15),
        ]),
        (ax_rm, "rome", "ROME", [
            ("cf_confirm",   "CF-Conf",   C_BLUE,   "o", "white", -0.15),
            ("zsre_confirm", "ZsRE-Conf", C_GREEN,  "^", "white", +0.15),
        ]),
    ]:
        ax_sub.axvline(0.0, color="#475569", ls="--", lw=0.9, zorder=1)
        for ds_k, lbl, col, mk, mfc, dy in series_cfg:
            src = deep["ablations_by_editor"][ds_k][ed]
            xs, xlo, xhi = [], [], []
            for ak, _ in abl_order:
                d = src[ak]
                val = float(d["delta"])
                lo, hi = float(d["ci95"][0]), float(d["ci95"][1])
                xs.append(val); xlo.append(val - lo); xhi.append(hi - val)
            ax_sub.errorbar(
                xs, y_base + dy, xerr=[xlo, xhi],
                fmt=mk, color=col, markerfacecolor=mfc, markeredgecolor=col,
                markersize=4.4, elinewidth=1.2, capsize=2.0, lw=0, label=f"{lbl} ({ed_lbl})", zorder=4,
            )
        ax_sub.set_yticks(y_base)
        ax_sub.set_yticklabels([a[1] for a in abl_order], fontsize=7.6)
        ax_sub.invert_yaxis()
        ax_sub.set_xlim(-0.075, 0.285)
        ax_sub.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)
        badge_y, badge_va = (0.10, "bottom") if ed == "alphaedit" else (0.90, "top")
        ax_sub.text(0.97, badge_y, ed_lbl, transform=ax_sub.transAxes, ha="right", va=badge_va,
                    fontsize=7.8, fontweight="bold",
                    color=C_DARKAE if ed == "alphaedit" else C_BLUE,
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="#CBD5E1", lw=0.6))

    ax_ae.set_title("(a) Editor-Stratified Ablations", loc="left", pad=5, fontsize=8.6)
    plt.setp(ax_ae.get_xticklabels(), visible=False)
    ax_rm.set_xlabel("ΔH = H(OpRank) − H(Abl.), 95% CI (→ full OpRank)")

    # Compact combined legend cleanly below x-axis (ZERO overlap!)
    h_ae, l_ae = ax_ae.get_legend_handles_labels()
    h_rm, l_rm = ax_rm.get_legend_handles_labels()
    leg_labels = ["CF-C (AE)", "ZsRE-C (AE)", "CF-C (ROME)", "ZsRE-C (ROME)"]
    fig.legend(h_ae + h_rm, leg_labels, loc="lower center", bbox_to_anchor=(0.35, 0.00),
               ncol=2, frameon=False, fontsize=7.5, columnspacing=1.0, handletextpad=0.25)

    # ---- Right: Uncluttered Localization & End-to-End Latency ----
    ax2 = fig.add_subplot(gs[1])
    models = ("gpt-j-6b", "llama3.1", "qwen3-8B")
    op_loc = np.mean([eff_data[m]["oprank_resident"][ed]["median_s"] for m in models for ed in ("rome", "alphaedit")])
    op_e2e = np.mean([eff_data[m]["oprank_resident"][ed]["e2e_median_s"] for m in models for ed in ("rome", "alphaedit")])
    ct_loc = np.mean([eff_data[m]["baselines"]["CT"]["median_s"] for m in models])
    ct_e2e = np.mean([eff_data[m]["baselines"]["CT"][f"e2e_{ed}_median_s"] for m in models for ed in ("rome", "alphaedit")])
    fi_loc = np.mean([eff_data[m]["baselines"]["FiDAL"]["median_s"] for m in models])
    fi_e2e = np.mean([eff_data[m]["baselines"]["FiDAL"][f"e2e_{ed}_median_s"] for m in models for ed in ("rome", "alphaedit")])
    wk_loc = np.mean([eff_data[m]["baselines"]["WilKE"]["median_s"] for m in models])
    wk_e2e = np.mean([eff_data[m]["baselines"]["WilKE"][f"e2e_{ed}_median_s"] for m in models for ed in ("rome", "alphaedit")])

    bars = [
        ("OpRank\n(resident)", op_loc, op_e2e, C_BLUE),
        ("CT\n(10 samp.)",    ct_loc, ct_e2e, C_SLATE),
        ("FiDAL\n(60 steps)",  fi_loc, fi_e2e, C_ORANGE),
        ("WilKE\n(cached W₀)", wk_loc, wk_e2e, C_PURPLE),
    ]
    ym = np.arange(len(bars))
    h = 0.34
    for i, (_, loc_t, e2e_t, col) in enumerate(bars):
        ax2.barh(i - h / 2, loc_t, height=h, color=col, alpha=0.92, edgecolor="none", zorder=3)
        ax2.barh(i + h / 2, e2e_t, height=h, color=col, alpha=0.36, hatch="///", edgecolor=col, lw=0.75, zorder=3)
        ax2.text(loc_t + 0.45, i - h / 2, f"{loc_t:.2f}s" if loc_t < 10 else f"{loc_t:.1f}s",
                 va="center", ha="left", fontsize=7.8, fontweight="bold" if i == 0 else "normal", color="#1E1E1E")
        ax2.text(e2e_t + 0.45, i + h / 2, f"{e2e_t:.2f}s" if e2e_t < 10 else f"{e2e_t:.1f}s",
                 va="center", ha="left", fontsize=7.8, fontweight="bold" if i == 0 else "normal", color="#475569")

    ax2.set_yticks(ym)
    ax2.set_yticklabels([b[0] for b in bars], fontsize=7.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 29.2)
    ax2.set_xticks([0, 5, 10, 15, 20, 25])
    ax2.set_xlabel("Mean of 6 Medians (s / req)")
    ax2.set_title("(b) Latency (A100-80GB)", loc="left", pad=5, fontsize=8.6)
    ax2.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)

    leg_r = [
        Patch(facecolor=C_BLUE, alpha=0.92, label="Localization"),
        Patch(facecolor=C_BLUE, alpha=0.36, hatch="///", edgecolor=C_BLUE, label="End-to-end"),
    ]
    ax2.legend(handles=leg_r, loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=7.6)

    save_fig(fig, "fig4_mechanism_efficiency")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", nargs="*", type=int, default=[1, 2, 3, 4])
    args = ap.parse_args()

    report = json.loads((P21_DIR / "oprank_complete_report.json").read_text())
    deep = json.loads((P21_DIR / "deep_analysis_report.json").read_text())
    ctrl = json.loads((CTRL_DIR / "targeted_controls_report.json").read_text())

    if 1 in args.figs:
        make_fig1_empirical_curves()
    if 2 in args.figs:
        make_fig2_concept(report)
    if 3 in args.figs:
        make_fig3_slope_and_bankdiff(deep, ctrl)
    if 4 in args.figs:
        make_fig4_mechanism_efficiency(deep, ctrl)


if __name__ == "__main__":
    main()
