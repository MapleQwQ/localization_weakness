#!/usr/bin/env python3
"""Generate all 4 ACL 2027 vector figures at exact 1:1 physical double-column width (6.30 in = 453.6 pt).

Shared Visual System (ACL 2027 Main Track — Round 2 Redesign):
  - Fixed 6.30 in canvas (NO bbox_inches='tight' shrinkage -> exact 8.1-9.0 pt printed typography)
  - Palette:
      ROME          : #0072B2 (solid)
      AlphaEdit     : #D55E00 (dashed), text #A54500
      OpRank-Static : #00735C (fill #EEF8F4)
      Dynamic OpRank: #68429C (fill #F5F1FA)
      Primary ink   : #202B38, Secondary ink: #526172, Rules: #CAD3DC
  - Consistent dataset markers across Figures 3 & 4:
      CF-Conf   -> filled circle ('o')
      ZsRE-Conf -> hollow square ('s', white face)
  - Outputs:
      paper_ACL/figures/fig1_empirical_curves.pdf   (6.30 x 2.03 in)
      paper_ACL/figures/fig2_oprank_overview.pdf    (6.30 x 2.58 in Option A, or 3.06 in Option B)
      paper_ACL/figures/fig3_editor_and_stability.pdf (6.30 x 2.37 in)
      paper_ACL/figures/fig4_mechanism_efficiency.pdf (6.30 x 2.68 in)
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from scipy.stats import spearmanr

REPO = Path(__file__).resolve().parents[1]
P21 = REPO / "results/phase21_oprank"
P7 = REPO / "results/phase7_empirical"
OUT_DIR = REPO / "paper_ACL/figures"
PREVIEW_DIR = P21 / "fig_previews"

# Exact ACL \textwidth = 6.30 in = 453.6 pt
ACL_W = 6.30

# Shared high-contrast colorblind-safe palette
C_ROME = "#0072B2"
C_AE = "#D55E00"
C_AE_TXT = "#A54500"
C_STATIC = "#00735C"
C_STATIC_BG = "#EEF8F4"
C_DYN = "#68429C"
C_DYN_BG = "#F5F1FA"
C_INK = "#202B38"
C_MUTED = "#526172"
C_RULE = "#CAD3DC"
C_LIGHTBG = "#F7F9FB"
C_LLAMA_SHADE = "#FFF0E5"

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Liberation Sans", "DejaVu Sans", "Arial"],
    "mathtext.fontset": "stix",
    "font.size": 8.3,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.3,
    "xtick.labelsize": 8.1,
    "ytick.labelsize": 8.1,
    "legend.fontsize": 8.1,
    "axes.edgecolor": C_INK,
    "axes.linewidth": 0.65,
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.color": C_INK,
    "ytick.color": C_INK,
    "text.color": C_INK,
    "axes.labelcolor": C_INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
})


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def save_fig(fig: plt.Figure, stem: str, preview_only: bool = False) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    # Fixed canvas: NO bbox_inches="tight" so printed width is EXACTLY 453.6 pt (6.30 in)!
    if not preview_only:
        fig.savefig(OUT_DIR / f"{stem}.pdf", format="pdf")
    fig.savefig(PREVIEW_DIR / f"{stem}.png", dpi=240)
    plt.close(fig)
    print(f"[ok] Saved {stem}" + (" (preview only)" if preview_only else ".pdf + .png"))


def _rbox(ax, x, y, w, h, fc, ec, lw=0.75, r=0.045, ls="-", zorder=2):
    """Draw rounded box in figure-inch coords (origin bottom-left)."""
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    ))


def _arrow(ax, x0, y0, x1, y1, col=C_MUTED, lw=0.95, zorder=5):
    ax.annotate(
        "", xy=(x1, y1), xytext=(x0, y0),
        arrowprops=dict(arrowstyle="-|>,head_width=0.18,head_length=0.28",
                        color=col, lw=lw, shrinkA=0, shrinkB=0),
        zorder=zorder,
    )


# ==============================================================================
# FIGURE 1: Clean 3-Panel Empirical Curves (6.30 x 2.03 in)
# ==============================================================================
def make_fig1_empirical() -> None:
    s1 = load_json(P7 / "study1_effectiveness.json")
    H_IN = 2.03
    fig = plt.figure(figsize=(ACL_W, H_IN))

    specs = [
        ("gpt-j-6b", "GPT-J-6B", 28, [0, 7, 14, 21, 27], 0.50),
        ("llama3.1", "Llama-3.1-8B", 32, [0, 8, 16, 24, 31], 2.45),
        ("qwen3-8B", "Qwen3-8B", 36, [0, 9, 18, 27, 35], 4.40),
    ]
    ax_w = 1.80 / ACL_W
    ax_b = 0.40 / H_IN
    ax_h = 1.13 / H_IN

    for idx, (m_key, m_name, L, xticks, x_left_in) in enumerate(specs):
        ax = fig.add_axes([x_left_in / ACL_W, ax_b, ax_w, ax_h])
        curves = {}
        for ed in ("rome", "alphaedit"):
            by_l: dict[int, list[float]] = {l: [] for l in range(L)}
            for fp in sorted(glob.glob(str(P7 / f"scans/{m_key}_{ed}_empirical_shard*.jsonl"))):
                for ln in Path(fp).read_text().splitlines():
                    if ln.strip():
                        r = json.loads(ln)
                        by_l[int(r["layer"])].append(float(r["h_score"]))
            means = np.array([np.mean(by_l[l]) for l in range(L)])
            ses = np.array([np.std(by_l[l], ddof=1) / np.sqrt(len(by_l[l])) for l in range(L)])
            curves[ed] = (means, ses)

        xs = np.arange(L)
        r_m, r_se = curves["rome"]
        a_m, a_se = curves["alphaedit"]
        rho = float(spearmanr(r_m, a_m).statistic)

        if m_key == "llama3.1":
            ax.axvspan(-0.7, 3.5, color=C_LLAMA_SHADE, alpha=0.95, zorder=1)
            ax.text(2.15, 0.96, "L0–L3", ha="center", va="top", fontsize=7.6,
                    fontweight="bold", color=C_AE_TXT, zorder=6)

        ax.plot(xs, r_m, color=C_ROME, lw=1.45, ls="-", zorder=4)
        ax.fill_between(xs, r_m - r_se, r_m + r_se, color=C_ROME, alpha=0.14, zorder=2)
        ax.plot(xs, a_m, color=C_AE, lw=1.45, ls="--", zorder=4)
        ax.fill_between(xs, a_m - a_se, a_m + a_se, color=C_AE, alpha=0.14, zorder=2)

        # Dedicated top lane for calibrated Strong-Fixed layer triangles (zero displacement!)
        sf_r = int(s1["panels"][f"{m_key}/rome"]["policies"]["strong_fixed"]["selection"]["mode"])
        sf_a = int(s1["panels"][f"{m_key}/alphaedit"]["policies"]["strong_fixed"]["selection"]["mode"])
        y_tri = 1.035
        if sf_r == sf_a:
            ax.scatter([sf_r], [y_tri], marker="v", s=34, color=C_INK, edgecolor="white",
                       lw=0.4, clip_on=False, zorder=7)
        else:
            ax.scatter([sf_r], [y_tri], marker="v", s=34, color=C_ROME, edgecolor="white",
                       lw=0.4, clip_on=False, zorder=7)
            ax.scatter([sf_a], [y_tri], marker="v", s=34, color=C_AE, edgecolor="white",
                       lw=0.4, clip_on=False, zorder=7)

        rho_s = f"{rho:+.2f}".replace("-", "−")
        ax.set_title(f"{m_name}  ($\\rho$={rho_s})", pad=9, fontsize=8.8,
                     color=C_AE_TXT if rho < 0 else C_INK)
        ax.set_xticks(xticks)
        ax.set_xlim(-0.8, L - 0.2)
        ax.set_ylim(-0.03, 1.03)
        ax.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
        ax.grid(axis="y", color=C_RULE, linestyle=":", linewidth=0.45, alpha=0.8, zorder=0)
        if idx == 0:
            ax.set_ylabel("Mean H (↑)", labelpad=3)
        else:
            ax.set_yticklabels([])
        if idx == 1:
            ax.set_xlabel("Transformer Layer Index $\\ell$", labelpad=2)

    handles = [
        Line2D([0], [0], color=C_ROME, lw=1.55, ls="-", label="ROME"),
        Line2D([0], [0], color=C_AE, lw=1.55, ls="--", label="Single-layer AlphaEdit"),
        Line2D([0], [0], color=C_INK, lw=0, marker="v", markersize=5.5, label="Calibrated Strong-Fixed (shared: black)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 1.00),
               ncol=3, frameon=False, fontsize=8.1, columnspacing=1.2, handlelength=1.8, handletextpad=0.4)
    save_fig(fig, "fig1_empirical_curves")


# ==============================================================================
# FIGURE 2 OPTION A (Recommended): 4-Stage Pipeline + Embedded Geometry + Fork
#   Canvas: 6.30 x 2.58 in (1:1 physical print scale!)
# ==============================================================================
def make_fig2_option_a(preview_only: bool = False, stem: str = "fig2_oprank_overview") -> None:
    H = 2.58
    fig = plt.figure(figsize=(ACL_W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, ACL_W)
    ax.set_ylim(0, H)
    ax.axis("off")

    # Helper converting top-down y_top -> matplotlib bottom-up y
    def ty(y_top: float) -> float:
        return H - y_top

    # Four equal-height white modules spanning y_top = 0.04 .. 1.69 (height = 1.65 in)
    mod_h = 1.65
    mod_yb = ty(1.69)
    mods = [
        (0.04, 1.24, "1. Inputs (no $y^*$)"),
        (1.41, 1.56, "2. Keys & Editor Dual"),
        (3.14, 1.68, "3. Transfer & Spillover"),
        (4.99, 1.27, "4. Layer Ranking"),
    ]
    for x0, w, title in mods:
        _rbox(ax, x0, mod_yb, w, mod_h, "#FFFFFF", C_RULE, lw=0.80, r=0.048, zorder=2)
        # Subtle tinted header strip
        _rbox(ax, x0, ty(0.32), w, 0.28, C_LIGHTBG, C_RULE, lw=0.65, r=0.048, zorder=2)
        ax.plot([x0 + 0.01, x0 + w - 0.01], [ty(0.32), ty(0.32)], color=C_RULE, lw=0.65, zorder=3)
        ax.text(x0 + w / 2, ty(0.18), title, ha="center", va="center",
                fontsize=8.3, fontweight="bold", color=C_INK, zorder=4)

    # Straight connecting arrows between stages at y_top = 0.98
    y_arr = ty(0.98)
    _arrow(ax, 1.28, y_arr, 1.40, y_arr)
    _arrow(ax, 2.97, y_arr, 3.13, y_arr)
    _arrow(ax, 4.82, y_arr, 4.98, y_arr)

    # ---- Module 1: Inputs ----
    ax.text(0.12, ty(0.47), "Edit request $(x, s)$", fontsize=8.1, fontweight="bold", color=C_INK, va="center", zorder=4)
    ax.text(0.12, ty(0.67), "\"Eiffel ", fontsize=7.9, color=C_MUTED, va="center", zorder=4)
    ax.text(0.47, ty(0.67), "Tower", fontsize=7.9, fontweight="bold", color=C_ROME, va="center", zorder=4)
    ax.plot([0.47, 0.79], [ty(0.75), ty(0.75)], color=C_ROME, lw=0.95, zorder=4)
    ax.text(0.81, ty(0.67), " is in…\"", fontsize=7.9, color=C_MUTED, va="center", zorder=4)

    ax.plot([0.12, 1.20], [ty(0.88), ty(0.88)], color="#E2E8F0", lw=0.6, zorder=3)
    ax.text(0.12, ty(1.03), "Unlabeled probes", fontsize=8.1, fontweight="bold", color=C_INK, va="center", zorder=4)
    ax.text(0.12, ty(1.24), "$\\mathcal{Q}^+$: 2 prefixed $x$", fontsize=7.9, color=C_ROME, va="center", zorder=4)
    ax.text(0.12, ty(1.47), "$\\mathcal{Q}^-$: 20 unrelated", fontsize=7.9, color=C_STATIC, va="center", zorder=4)

    # ---- Module 2: Keys & Editor Dual ----
    ax.text(2.19, ty(0.47), "Subject-last keys $k_\\ell(q)$", ha="center", va="center",
            fontsize=8.1, fontweight="bold", color=C_INK, zorder=4)
    ax.text(2.19, ty(0.67), "Original key $k_0 = k_\\ell(x)$", ha="center", va="center",
            fontsize=7.9, color=C_MUTED, zorder=4)
    ax.plot([1.50, 2.88], [ty(0.81), ty(0.81)], color="#E2E8F0", lw=0.6, zorder=3)
    ax.text(1.49, ty(0.92), "ROME", ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_ROME, zorder=4)
    ax.text(2.19, ty(1.10), r"$d_\ell = u_\ell \,/\, (k_0^\top u_\ell)$", ha="center", va="center",
            fontsize=8.3, color=C_ROME, zorder=4)
    ax.text(1.49, ty(1.33), "AlphaEdit  (Eq. 4)", ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_AE_TXT, zorder=4)
    ax.text(2.19, ty(1.52), r"$d_\ell \propto P_\ell \bar{k}_\ell^{\mathrm{A}}$  (ridge $\lambda$)",
            ha="center", va="center", fontsize=8.2, color=C_AE_TXT, zorder=4)

    # ---- Module 3: Transfer & Spillover + Unified Geometry ----
    ax.text(3.98, ty(0.46), r"Coupling $g_\ell(q) = d_\ell^\top k_\ell(q)$", ha="center", va="center",
            fontsize=8.2, color=C_INK, zorder=4)

    # Unified neutral geometry diagram (single layer, ANY configured editor!)
    ox, oy = 3.92, ty(1.00)
    # Horizontal axis along dual direction
    ax.plot([3.30, 4.56], [oy, oy], color=C_RULE, lw=0.85, zorder=3)
    _arrow(ax, ox, oy, 4.62, oy, col=C_INK, lw=1.25, zorder=5)
    ax.text(4.65, oy, r"$d_\ell$", ha="left", va="center", fontsize=8.2, fontweight="bold", color=C_INK, zorder=5)
    # Positive probe vector k(q+)
    px, py = 4.38, ty(0.68)
    _arrow(ax, ox, oy, px, py, col=C_ROME, lw=1.15, zorder=5)
    ax.plot([px, px], [oy, py], color=C_ROME, ls=":", lw=0.85, zorder=4)
    ax.text(4.42, py + 0.02, r"$k_\ell(q^+)$", ha="left", va="center", fontsize=7.9, fontweight="bold", color=C_ROME, zorder=5)
    # Negative probe vector k(q-)
    nx, ny = 3.60, ty(0.71)
    _arrow(ax, ox, oy, nx, ny, col=C_STATIC, lw=1.15, zorder=5)
    ax.plot([nx, nx], [oy, ny], color=C_STATIC, ls=":", lw=0.85, zorder=4)
    ax.text(3.55, ny + 0.02, r"$k_\ell(q^-)$", ha="right", va="center", fontsize=7.9, fontweight="bold", color=C_STATIC, zorder=5)
    # Axis sign markers (-, 0, +)
    ax.text(3.38, ty(1.10), "−", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_MUTED, zorder=4)
    ax.text(ox,   ty(1.10), "0", ha="center", va="center", fontsize=7.7, color=C_MUTED, zorder=4)
    ax.text(4.46, ty(1.10), "+", ha="center", va="center", fontsize=8.2, fontweight="bold", color=C_MUTED, zorder=4)

    # Embedded Transfer & Spillover equations directly beneath geometry
    ax.text(3.98, ty(1.32), r"$T_\ell = \mathrm{mean}_{\mathcal{Q}^+}\, g_\ell(q)$  (signed)",
            ha="center", va="center", fontsize=8.0, color=C_ROME, zorder=4)
    ax.text(3.98, ty(1.54), r"$B_\ell = \mathrm{mean}_{\mathcal{Q}^-}\, |g_\ell(q)|$  (absolute)",
            ha="center", va="center", fontsize=8.0, color=C_STATIC, zorder=4)

    # ---- Module 4: Layer Ranking ----
    ax.text(5.625, ty(0.49), "Across valid layers", ha="center", va="center",
            fontsize=8.0, color=C_MUTED, zorder=4)
    ax.text(5.625, ty(0.69), r"Ordinal rank $\widetilde{R}_\ell \in [0, 1]$", ha="center", va="center",
            fontsize=8.0, color=C_INK, zorder=4)
    _rbox(ax, 5.07, ty(1.11), 1.11, 0.30, C_LIGHTBG, C_RULE, lw=0.65, r=0.04, zorder=3)
    ax.text(5.625, ty(0.96), r"$S_\ell = \widetilde{R}_\ell(T) + \widetilde{R}_\ell(-B)$",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color=C_INK, zorder=4)
    ax.text(5.625, ty(1.31), "↑ Higher transfer", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=C_ROME, zorder=4)
    ax.text(5.625, ty(1.52), "↓ Lower spillover", ha="center", va="center",
            fontsize=7.9, fontweight="bold", color=C_STATIC, zorder=4)

    # ---- Explicit Fork to Two Deployment Modes (Static vs Dynamic) ----
    y_bus = ty(1.81)
    ax.plot([5.625, 5.625], [mod_yb, y_bus], color=C_MUTED, lw=0.95, zorder=4)
    ax.plot([1.55, 5.625], [y_bus, y_bus], color=C_MUTED, lw=0.95, zorder=4)
    _arrow(ax, 1.55, y_bus, 1.55, ty(1.94), col=C_STATIC, lw=1.05)
    _arrow(ax, 4.75, y_bus, 4.75, ty(1.94), col=C_DYN, lw=1.05)

    # Left Card: OpRank-Static
    _rbox(ax, 0.04, ty(2.54), 3.02, 0.60, C_STATIC_BG, C_STATIC, lw=0.95, r=0.05, zorder=2)
    ax.text(0.14, ty(2.11), "OpRank-Static", ha="left", va="center",
            fontsize=8.6, fontweight="bold", color=C_STATIC, zorder=4)
    ax.text(2.96, ty(2.11), r"$\mathrm{mode}_{i=1\dots 20}\;\arg\max_\ell\; S_\ell^{(-i)}(q_i)$",
            ha="right", va="center", fontsize=8.1, color=C_INK, zorder=4)
    ax.text(1.55, ty(2.38), "20 offline runs · 19 background prompts · 0 s online search",
            ha="center", va="center", fontsize=7.9, color=C_MUTED, zorder=4)

    # Right Card: Dynamic OpRank
    _rbox(ax, 3.24, ty(2.54), 3.02, 0.60, C_DYN_BG, C_DYN, lw=0.95, r=0.05, zorder=2)
    ax.text(3.34, ty(2.11), "Dynamic OpRank", ha="left", va="center",
            fontsize=8.6, fontweight="bold", color=C_DYN, zorder=4)
    ax.text(6.16, ty(2.11), r"$\ell^*(r) = \arg\max_\ell\; S_\ell(r)$",
            ha="right", va="center", fontsize=8.3, color=C_INK, zorder=4)
    ax.text(4.75, ty(2.38), "Per request · 20 unrelated · 0.11–0.34 s res.",
            ha="center", va="center", fontsize=7.9, color=C_MUTED, zorder=4)

    save_fig(fig, stem, preview_only=preview_only)


# ==============================================================================
# FIGURE 2 OPTION B (Alternative Comparison): Top Flow + Bottom Geometry & CF-Conf Curves
#   Canvas: 6.30 x 3.04 in
# ==============================================================================
def make_fig2_option_b(preview_only: bool = True, stem: str = "fig2_option_b_preview") -> None:
    H = 3.04
    fig = plt.figure(figsize=(ACL_W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, ACL_W)
    ax.set_ylim(0, H)
    ax.axis("off")

    def ty(y_top: float) -> float:
        return H - y_top

    # Top row: 4 compact stages spanning y_top = 0.04 .. 1.38
    mod_h = 1.34
    mod_yb = ty(1.38)
    mods = [
        (0.04, 1.24, "1. Inputs"),
        (1.40, 1.54, "2. Keys & Dual"),
        (3.06, 1.58, "3. Score & Rank"),
        (4.76, 1.50, "4. Two Policies"),
    ]
    for x0, w, title in mods:
        _rbox(ax, x0, mod_yb, w, mod_h, "#FFFFFF", C_RULE, lw=0.80, r=0.045, zorder=2)
        _rbox(ax, x0, ty(0.30), w, 0.26, C_LIGHTBG, C_RULE, lw=0.60, r=0.045, zorder=2)
        ax.text(x0 + w / 2, ty(0.17), title, ha="center", va="center",
                fontsize=8.2, fontweight="bold", color=C_INK, zorder=4)

    y_a = ty(0.84)
    _arrow(ax, 1.28, y_a, 1.39, y_a)
    _arrow(ax, 2.94, y_a, 3.05, y_a)
    _arrow(ax, 4.64, y_a, 4.75, y_a)

    ax.text(0.12, ty(0.50), "Request $(x,s)$", fontsize=8.0, fontweight="bold", va="center", zorder=4)
    ax.text(0.12, ty(0.71), "no target $y^*$", fontsize=7.7, color=C_MUTED, va="center", zorder=4)
    ax.text(0.12, ty(0.95), r"$\mathcal{Q}^+$: 2 prefixes", fontsize=7.9, color=C_ROME, va="center", zorder=4)
    ax.text(0.12, ty(1.18), r"$\mathcal{Q}^-$: 20 unrelated", fontsize=7.9, color=C_STATIC, va="center", zorder=4)

    ax.text(2.17, ty(0.48), r"Subject-last $k_\ell(q)$", ha="center", va="center", fontsize=8.0, fontweight="bold", zorder=4)
    ax.text(2.17, ty(0.82), r"ROME: $d_\ell = u_\ell / (k_0^\top u_\ell)$", ha="center", va="center", fontsize=8.1, color=C_ROME, zorder=4)
    ax.text(2.17, ty(1.15), r"AE: $d_\ell = \frac{P_\ell \bar{k}_\ell^{\mathrm{A}}}{\lambda+(\bar{k}_\ell^{\mathrm{A}})^\top P_\ell \bar{k}_\ell^{\mathrm{A}}}$",
            ha="center", va="center", fontsize=7.9, color=C_AE_TXT, zorder=4)

    ax.text(3.85, ty(0.49), r"$T_\ell = \mathrm{mean}_{\mathcal{Q}^+}\, d_\ell^\top k_\ell(q)$", ha="center", va="center", fontsize=7.9, color=C_ROME, zorder=4)
    ax.text(3.85, ty(0.74), r"$B_\ell = \mathrm{mean}_{\mathcal{Q}^-}\, |d_\ell^\top k_\ell(q)|$", ha="center", va="center", fontsize=7.9, color=C_STATIC, zorder=4)
    _rbox(ax, 3.16, ty(1.26), 1.38, 0.34, C_LIGHTBG, C_RULE, lw=0.6, r=0.04, zorder=3)
    ax.text(3.85, ty(1.09), r"$S_\ell = \widetilde{R}_\ell(T) + \widetilde{R}_\ell(-B)$", ha="center", va="center", fontsize=8.2, fontweight="bold", zorder=4)

    _rbox(ax, 4.84, ty(0.82), 1.34, 0.44, C_STATIC_BG, C_STATIC, lw=0.85, r=0.04, zorder=3)
    ax.text(5.51, ty(0.51), "OpRank-Static", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_STATIC, zorder=4)
    ax.text(5.51, ty(0.70), "20-prompt mode · 0s", ha="center", va="center", fontsize=7.5, color=C_MUTED, zorder=4)
    _rbox(ax, 4.84, ty(1.31), 1.34, 0.43, C_DYN_BG, C_DYN, lw=0.85, r=0.04, zorder=3)
    ax.text(5.51, ty(1.00), "Dynamic OpRank", ha="center", va="center", fontsize=8.0, fontweight="bold", color=C_DYN, zorder=4)
    ax.text(5.51, ty(1.19), r"Per req. $\arg\max_\ell S_\ell$", ha="center", va="center", fontsize=7.5, color=C_MUTED, zorder=4)

    # Bottom-left: Unified geometry box
    _rbox(ax, 0.04, ty(2.98), 2.86, 1.46, "#FFFFFF", C_RULE, lw=0.75, r=0.045, zorder=2)
    ax.text(0.14, ty(1.66), "(a) Single-Layer Coupling Geometry (illustrative)", fontsize=8.1, fontweight="bold", color=C_INK, va="center", zorder=4)
    ox, oy = 1.40, ty(2.50)
    ax.plot([0.32, 2.52], [oy, oy], color=C_RULE, lw=0.9, zorder=3)
    _arrow(ax, ox, oy, 2.58, oy, col=C_INK, lw=1.35, zorder=5)
    ax.text(2.63, oy, r"$d_\ell$", ha="left", va="center", fontsize=8.4, fontweight="bold", zorder=5)
    _arrow(ax, ox, oy, 2.26, ty(1.94), col=C_ROME, lw=1.25, zorder=5)
    ax.plot([2.26, 2.26], [oy, ty(1.94)], color=C_ROME, ls=":", lw=0.9, zorder=4)
    ax.text(2.30, ty(1.92), r"$k_\ell(q^+)$", fontsize=8.1, fontweight="bold", color=C_ROME, va="center", zorder=5)
    _arrow(ax, ox, oy, 0.85, ty(2.00), col=C_STATIC, lw=1.25, zorder=5)
    ax.plot([0.85, 0.85], [oy, ty(2.00)], color=C_STATIC, ls=":", lw=0.9, zorder=4)
    ax.text(0.79, ty(1.98), r"$k_\ell(q^-)$", ha="right", fontsize=8.1, fontweight="bold", color=C_STATIC, va="center", zorder=5)
    ax.text(1.83, ty(2.68), r"$d_\ell^\top k^+$ large (+)", ha="center", fontsize=7.9, color=C_ROME, zorder=4)
    ax.text(0.84, ty(2.68), r"$|d_\ell^\top k^-|$ small", ha="center", fontsize=7.9, color=C_STATIC, zorder=4)
    ax.text(1.46, ty(2.86), "Same signed-transfer / absolute-spillover rule for any editor",
            ha="center", fontsize=7.5, color=C_MUTED, zorder=4)

    # Bottom-right: CounterFact Llama-3.1 OpRank score curves (echoing Fig 1!)
    axc = fig.add_axes([3.46 / ACL_W, 0.34 / H, 2.76 / ACL_W, 1.00 / H])
    rows = [json.loads(ln) for ln in open(P21 / "locators/oprank_cf_confirm_llama3.1.jsonl")]
    r_sc = np.array([r["editors"]["rome"]["oprank_scores"] for r in rows])
    a_sc = np.array([r["editors"]["alphaedit"]["oprank_scores"] for r in rows])
    xs = np.arange(r_sc.shape[1])
    rm, rse = r_sc.mean(0), r_sc.std(0, ddof=1) / np.sqrt(len(rows))
    am, ase = a_sc.mean(0), a_sc.std(0, ddof=1) / np.sqrt(len(rows))
    axc.axvspan(-0.5, 3.5, color=C_LLAMA_SHADE, alpha=0.9, zorder=1)
    axc.plot(xs, rm, color=C_ROME, lw=1.45, ls="-", label="ROME", zorder=4)
    axc.fill_between(xs, rm - rse, rm + rse, color=C_ROME, alpha=0.14, zorder=2)
    axc.plot(xs, am, color=C_AE, lw=1.45, ls="--", label="AlphaEdit", zorder=4)
    axc.fill_between(xs, am - ase, am + ase, color=C_AE, alpha=0.14, zorder=2)
    axc.annotate("ROME L1", xy=(1, rm[1]), xytext=(6.5, 1.78), fontsize=7.7, fontweight="bold", color=C_ROME,
                 arrowprops=dict(arrowstyle="->", color=C_ROME, lw=0.85))
    axc.annotate("AE L24", xy=(24, am[24]), xytext=(14.5, 1.58), fontsize=7.7, fontweight="bold", color=C_AE_TXT,
                 arrowprops=dict(arrowstyle="->", color=C_AE_TXT, lw=0.85))
    axc.set_title("(b) Llama-3.1 OpRank Scores (CF-Conf, n=200)", loc="left", pad=4, fontsize=8.1)
    axc.set_xlabel("Layer Index $\\ell$", labelpad=1.5, fontsize=7.9)
    axc.set_ylabel("Mean $S_\\ell$", labelpad=2, fontsize=7.9)
    axc.set_xlim(-0.5, 31.5)
    axc.set_ylim(0.0, 2.02)
    axc.set_yticks([0, 1, 2])
    axc.set_xticks([0, 8, 16, 24, 31])
    axc.grid(axis="y", color=C_RULE, ls=":", lw=0.45)

    save_fig(fig, stem, preview_only=preview_only)


# ==============================================================================
# FIGURE 3: (a) Paired Editor Interaction Forest Plot + (b) Dynamic - Static (10 Sets)
#   Canvas: 6.30 x 2.37 in (exact 1:1 print scale!)
# ==============================================================================
def make_fig3_forest_and_bankdiff(polish: dict, ctrl: dict) -> None:
    H = 2.37
    fig = plt.figure(figsize=(ACL_W, H))

    # Shared vertical alignment (both panels have 4 rows)
    ax_b = 0.48 / H
    ax_h = 1.40 / H

    # ---- Panel (a): Paired Editor Interaction Forest Plot ----
    ax1 = fig.add_axes([0.56 / ACL_W, ax_b, 1.94 / ACL_W, ax_h])
    ax1.axvline(0.0, color=C_INK, ls="--", lw=0.90, zorder=2)

    agg_i = polish["editor_interactions"]["aggregate"]
    bases = [("CT", "CT"), ("WilKE", "WilKE"), ("FiDAL-down@1", "FiDAL"), ("LGA", "LGA")]
    ys = np.arange(len(bases))
    off = 0.165

    for idx, (b_key, _lbl) in enumerate(bases):
        # CF-Conf (above, filled circle — neutral charcoal so orange/blue stay reserved for editors!)
        vc = agg_i["cf_confirm"][b_key]
        mc, (loc, hic) = float(vc["I"]), vc["ci95"]
        ax1.errorbar([mc], [idx - off], xerr=[[mc - loc], [hic - mc]],
                     fmt="o", color=C_INK, ecolor=C_INK, markersize=4.3,
                     elinewidth=1.15, capsize=2.3, zorder=5)
        ax1.text(0.193, idx - off, f"+.{int(round(mc*1000)):03d}",
                 va="center", ha="right", fontsize=7.9, fontweight="bold", color=C_INK, clip_on=False)

        # ZsRE-Conf (below, hollow square — slate)
        vz = agg_i["zsre_confirm"][b_key]
        mz, (loz, hiz) = float(vz["I"]), vz["ci95"]
        ax1.errorbar([mz], [idx + off], xerr=[[mz - loz], [hiz - mz]],
                     fmt="s", color=C_MUTED, ecolor=C_MUTED, markerfacecolor="white",
                     markeredgewidth=1.15, markersize=4.3, elinewidth=1.15, capsize=2.3, zorder=5)
        ax1.text(0.193, idx + off, f"+.{int(round(mz*1000)):03d}",
                 va="center", ha="right", fontsize=7.9, color=C_MUTED, clip_on=False)

    ax1.set_yticks(ys)
    ax1.set_yticklabels([b[1] for b in bases], fontsize=8.3, fontweight="bold")
    ax1.invert_yaxis()
    ax1.set_xlim(-0.012, 0.178)
    ax1.set_xticks([0.00, 0.04, 0.08, 0.12, 0.16])
    ax1.set_xticklabels(["0", ".04", ".08", ".12", ".16"])
    ax1.set_ylim(3.55, -0.55)
    ax1.grid(axis="x", color=C_RULE, ls=":", lw=0.45, zorder=0)
    ax1.set_xlabel("Interaction $I$ (95% CI, $\\rightarrow$ AlphaEdit)", labelpad=3)
    ax1.set_title("(a) Editor Interaction (orig. set)", loc="left", pad=22, fontsize=8.9)

    leg1 = [
        Line2D([0], [0], marker="o", color=C_INK, lw=1.1, markersize=4.4, label="CF-Conf"),
        Line2D([0], [0], marker="s", color=C_MUTED, markerfacecolor="white", markeredgewidth=1.1, lw=1.1, markersize=4.4, label="ZsRE-Conf"),
    ]
    ax1.legend(handles=leg1, loc="lower left", bbox_to_anchor=(-0.03, 1.01),
               ncol=2, frameon=False, fontsize=8.0, columnspacing=0.9, handletextpad=0.35)

    # ---- Panel (b): Horizontal Dynamic - Static Distributions across 10 Additional Sets ----
    ax2 = fig.add_axes([3.84 / ACL_W, ax_b, 1.88 / ACL_W, ax_h])
    ax2.axvline(0.0, color=C_INK, ls="--", lw=0.90, zorder=2)
    ax2.axhline(1.5, color=C_RULE, ls="-", lw=0.70, zorder=1)

    ds_rows = [
        ("cf_sealed", "CF-150"),
        ("cf_confirm", "CF-Conf"),
        ("zsre", "ZsRE"),
        ("zsre_confirm", "ZsRE-Conf"),
    ]
    ax2.text(0.068, -0.45, "Wins", ha="right", va="bottom", fontsize=7.7,
             fontweight="bold", color=C_MUTED, clip_on=False)

    for idx, (dk, _lbl) in enumerate(ds_rows):
        ca = ctrl["control_a_same_bank_dynamic_vs_static"][dk]
        deltas = np.sort(np.array([float(pb["delta"]) for pb in ca["per_bank"]]))
        # Deterministic vertical-only beeswarm + redundant shape (circle >0, square <=0)
        y_dots = np.full(len(deltas), idx - 0.17, dtype=float)
        lanes = [idx - 0.28, idx - 0.17, idx - 0.06]
        for j in range(1, len(deltas)):
            if abs(deltas[j] - deltas[j - 1]) < 0.0045:
                y_dots[j] = lanes[(j % 3)]
        pos_m = deltas > 0
        if pos_m.any():
            ax2.scatter(deltas[pos_m], y_dots[pos_m], marker="o", c=C_DYN, s=16, alpha=0.88, edgecolor="white", lw=0.3, zorder=4)
        if (~pos_m).any():
            ax2.scatter(deltas[~pos_m], y_dots[~pos_m], marker="s", c=C_STATIC, s=15, alpha=0.88, edgecolor="white", lw=0.3, zorder=4)

        mean_d = float(ca["paired_10bk_avg"]["delta"])
        lo, hi = ca["paired_10bk_avg"]["ci95"]
        ax2.errorbar([mean_d], [idx + 0.18], xerr=[[mean_d - lo], [hi - mean_d]],
                     fmt="D", color=C_INK, ecolor=C_INK, markersize=4.1,
                     elinewidth=1.15, capsize=2.3, zorder=6)

        wins = int(ca["n_banks_alll_gt_static"])
        ax2.text(0.068, idx, f"{wins}/10", va="center", ha="right", fontsize=8.0,
                 fontweight="bold", color=C_DYN if wins >= 9 else C_STATIC, clip_on=False)

    ax2.set_yticks(np.arange(len(ds_rows)))
    ax2.set_yticklabels([r[1] for r in ds_rows], fontsize=8.2, fontweight="bold")
    ax2.invert_yaxis()
    ax2.set_xlim(-0.040, 0.056)
    ax2.set_xticks([-0.04, -0.02, 0.00, 0.02, 0.04])
    ax2.set_xticklabels(["−.04", "−.02", "0", ".02", ".04"])
    ax2.set_ylim(3.55, -0.55)
    ax2.grid(axis="x", color=C_RULE, ls=":", lw=0.45, zorder=0)
    ax2.set_xlabel(r"$\Delta H = \mathrm{Dynamic} - \mathrm{Static}$ (95% CI)", labelpad=3)
    ax2.set_title("(b) Dynamic − Static (10 new sets)", loc="left", pad=22, fontsize=8.9)

    leg2 = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_DYN, markersize=4.8, label="Dyn > Stat"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_STATIC, markersize=4.5, label="Stat ≥ Dyn"),
        Line2D([0], [0], marker="D", color=C_INK, lw=1.0, markersize=4.0, label="Mean ± CI"),
    ]
    ax2.legend(handles=leg2, loc="lower left", bbox_to_anchor=(-0.18, 1.02),
               ncol=3, frameon=False, fontsize=7.6, columnspacing=0.65, handletextpad=0.25)

    save_fig(fig, "fig3_editor_and_stability")


# ==============================================================================
# FIGURE 4: (a) Editor-Faceted Ablations + (b) Log Paired-Dot Latency & Static Card
#   Canvas: 6.30 x 2.68 in (exact 1:1 print scale!)
# ==============================================================================
def make_fig4_ablation_latency(deep: dict, eff: dict) -> None:
    H = 2.68
    fig = plt.figure(figsize=(ACL_W, H))

    # ---- Left: Stacked AlphaEdit & ROME Ablation Facets ----
    ab_ed = deep["ablations_by_editor"]
    abl_rows = [
        ("OpRank-SpilloverOnly", "No transfer"),
        ("OpRank-Swapped-Raw",   "Raw swap"),
        ("OpRank-TransferOnly",  "No spillover"),
        ("OpRank-PlainKey-Unit", "Matched key"),
        ("OpRank-Swapped-Unit",  "Matched swap"),
    ]

    x_left_a = 0.90 / ACL_W
    w_a = 2.40 / ACL_W
    ax_ae = fig.add_axes([x_left_a, 1.38 / H, w_a, 0.87 / H])
    ax_rm = fig.add_axes([x_left_a, 0.42 / H, w_a, 0.87 / H], sharex=ax_ae)

    for ax_p, ed_key, ed_lbl, col in [
        (ax_ae, "alphaedit", "AlphaEdit", C_AE),
        (ax_rm, "rome", "ROME", C_ROME),
    ]:
        ax_p.axvline(0.0, color=C_INK, ls="--", lw=0.85, zorder=2)
        for i, (k, _lbl) in enumerate(abl_rows):
            # CF-Conf (filled circle)
            vc = ab_ed["cf_confirm"][ed_key][k]
            mc, (loc, hic) = float(vc["delta"]), vc["ci95"]
            ax_p.errorbar([mc], [i - 0.16], xerr=[[mc - loc], [hic - mc]],
                          fmt="o", color=col, ecolor=col, markersize=4.0,
                          elinewidth=1.05, capsize=2.0, zorder=5)
            # ZsRE-Conf (hollow square)
            vz = ab_ed["zsre_confirm"][ed_key][k]
            mz, (loz, hiz) = float(vz["delta"]), vz["ci95"]
            ax_p.errorbar([mz], [i + 0.16], xerr=[[mz - loz], [hiz - mz]],
                          fmt="s", color=col, ecolor=col, markerfacecolor="white",
                          markeredgewidth=1.05, markersize=4.0, elinewidth=1.05, capsize=2.0, zorder=5)

        ax_p.set_yticks(np.arange(len(abl_rows)))
        ax_p.set_yticklabels([r[1] for r in abl_rows], fontsize=8.0)
        ax_p.invert_yaxis()
        ax_p.set_xlim(-0.072, 0.275)
        ax_p.set_ylim(4.55, -0.55)
        ax_p.grid(axis="x", color=C_RULE, ls=":", lw=0.45, zorder=0)
        ax_p.text(0.97, 0.11 if ed_key == "alphaedit" else 0.87, ed_lbl,
                  transform=ax_p.transAxes, ha="right", va="center",
                  fontsize=8.1, fontweight="bold", color=C_AE_TXT if ed_key == "alphaedit" else C_ROME,
                  bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=col, lw=0.65, alpha=0.92))

    plt.setp(ax_ae.get_xticklabels(), visible=False)
    ax_rm.set_xticks([0.0, 0.1, 0.2])
    ax_rm.set_xticklabels(["0", "0.1", "0.2"])
    ax_rm.set_xlabel(r"$\Delta H = H_{\mathrm{OpRank}} - H_{\mathrm{Abl}}$ (95% CI)", labelpad=2.5)
    ax_ae.set_title("(a) Editor-Faceted Ablations", loc="left", pad=17, fontsize=8.9)

    leg_a = [
        Line2D([0], [0], marker="o", color=C_INK, lw=1.0, markersize=4.2, label="CF-Conf"),
        Line2D([0], [0], marker="s", color=C_INK, markerfacecolor="white", markeredgewidth=1.05, lw=1.0, markersize=4.2, label="ZsRE-Conf"),
    ]
    ax_ae.legend(handles=leg_a, loc="lower left", bbox_to_anchor=(-0.03, 1.01),
                 ncol=2, frameon=False, fontsize=7.9, columnspacing=1.0, handletextpad=0.3)

    # ---- Right Top: Logarithmic Paired-Dot Latency Plot ----
    models = ("gpt-j-6b", "llama3.1", "qwen3-8B")
    op_res_loc = float(np.mean([eff[m]["oprank_resident"][ed]["median_s"] for m in models for ed in ("rome", "alphaedit")]))
    op_res_e2e = float(np.mean([eff[m]["oprank_resident"][ed]["e2e_median_s"] for m in models for ed in ("rome", "alphaedit")]))
    op_str_loc = float(np.mean([eff[m]["oprank_streaming"][ed]["median_s"] for m in models for ed in ("rome", "alphaedit")]))
    ct_loc = float(np.mean([eff[m]["baselines"]["CT"]["median_s"] for m in models]))
    ct_e2e = float(np.mean([eff[m]["baselines"]["CT"][f"e2e_{ed}_median_s"] for m in models for ed in ("rome", "alphaedit")]))
    fi_loc = float(np.mean([eff[m]["baselines"]["FiDAL"]["median_s"] for m in models]))
    fi_e2e = float(np.mean([eff[m]["baselines"]["FiDAL"][f"e2e_{ed}_median_s"] for m in models for ed in ("rome", "alphaedit")]))
    wk_loc = float(np.mean([eff[m]["baselines"]["WilKE"]["median_s"] for m in models]))
    wk_e2e = float(np.mean([eff[m]["baselines"]["WilKE"][f"e2e_{ed}_median_s"] for m in models for ed in ("rome", "alphaedit")]))

    lat_rows = [
        ("OpRank (res.)", op_res_loc, op_res_e2e, C_DYN),
        ("CT (10 samp.)", ct_loc, ct_e2e, C_MUTED),
        ("FiDAL (60 st.)", fi_loc, fi_e2e, C_MUTED),
        ("OpRank (str.)", op_str_loc, None, C_DYN),
        ("WilKE (cached)", wk_loc, wk_e2e, C_MUTED),
    ]

    ax2 = fig.add_axes([4.34 / ACL_W, 1.07 / H, 1.24 / ACL_W, 1.18 / H])
    ax2.set_xscale("log")
    for i, (_lbl, lt, et, col) in enumerate(lat_rows):
        # Slightly offset WilKE/FiDAL vertically when Loc and E2E are nearly adjacent on log scale
        dy = 0.11 if (et is not None and abs(np.log10(et) - np.log10(lt)) < 0.12) else 0.0
        if et is not None:
            ax2.plot([lt, et], [i - dy, i + dy], color=col, lw=1.15, alpha=0.65, zorder=3)
            ax2.scatter([et], [i + dy], s=26, facecolor="white", edgecolor=col, lw=1.15, zorder=5)
        ax2.scatter([lt], [i - dy], s=28, facecolor=col, edgecolor=col, lw=0.6, zorder=6)

        # Two right-aligned numeric columns outside axis
        lt_s = f"{lt:.2f}" if lt < 10 else f"{lt:.1f}"
        et_s = (f"{et:.2f}" if et < 10 else f"{et:.1f}") if et is not None else "—"
        ax2.text(1.06, i, lt_s, transform=ax2.get_yaxis_transform(), ha="left", va="center",
                 fontsize=7.6, fontweight="bold" if col == C_DYN else "normal", color=col, clip_on=False)
        ax2.text(1.36, i, et_s, transform=ax2.get_yaxis_transform(), ha="left", va="center",
                 fontsize=7.6, color=C_MUTED, clip_on=False)

    ax2.text(1.06, -0.68, "Loc", transform=ax2.get_yaxis_transform(), ha="left", va="bottom",
             fontsize=7.4, fontweight="bold", color=C_MUTED, clip_on=False)
    ax2.text(1.36, -0.68, "E2E", transform=ax2.get_yaxis_transform(), ha="left", va="bottom",
             fontsize=7.4, fontweight="bold", color=C_MUTED, clip_on=False)

    ax2.set_yticks(np.arange(len(lat_rows)))
    ax2.set_yticklabels([r[0] for r in lat_rows], fontsize=7.9)
    ax2.invert_yaxis()
    ax2.set_xlim(0.14, 34.0)
    ax2.set_xticks([0.2, 1.0, 5.0, 25.0])
    ax2.set_xticklabels(["0.2", "1", "5", "25"])
    ax2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax2.set_ylim(4.55, -0.55)
    ax2.grid(axis="x", color=C_RULE, ls=":", lw=0.45, zorder=0)
    ax2.set_xlabel("Mean of medians (s/req, log)", labelpad=2, fontsize=7.9)
    ax2.set_title("(b) Latency (A100-80GB)", loc="left", pad=17, fontsize=8.9)

    leg_b = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_INK, markersize=4.6, label="Loc."),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=C_INK, markeredgewidth=1.05, markersize=4.6, label="End-to-end"),
    ]
    ax2.legend(handles=leg_b, loc="lower left", bbox_to_anchor=(-0.06, 1.01),
               ncol=2, frameon=False, fontsize=7.6, columnspacing=0.6, handletextpad=0.2)

    # ---- Right Bottom: Dedicated Pale-Green OpRank-Static Card ----
    ax_card = fig.add_axes([0, 0, 1, 1], zorder=-1)
    ax_card.set_xlim(0, ACL_W)
    ax_card.set_ylim(0, H)
    ax_card.axis("off")
    _rbox(ax_card, 3.56, 0.06, 2.70, 0.64, C_STATIC_BG, C_STATIC, lw=0.85, r=0.045, zorder=2)
    ax_card.text(3.66, 0.56, "OpRank-Static · 0 s online localization",
                 ha="left", va="center", fontsize=8.0, fontweight="bold", color=C_STATIC, zorder=4)
    ax_card.text(3.66, 0.36, "One-time setup (res., 30–49 GiB):", ha="left", va="center", fontsize=7.5, color=C_MUTED, zorder=4)
    ax_card.text(6.18, 0.36, "2.1–6.4 s", ha="right", va="center", fontsize=7.6, fontweight="bold", color=C_INK, zorder=4)
    ax_card.text(3.66, 0.18, "One-time setup (str., <19 GiB):", ha="left", va="center", fontsize=7.5, color=C_MUTED, zorder=4)
    ax_card.text(6.18, 0.18, "10.1–25.8 s", ha="right", va="center", fontsize=7.6, fontweight="bold", color=C_INK, zorder=4)

    save_fig(fig, "fig4_mechanism_efficiency")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", nargs="*", type=int, default=[1, 2, 3, 4])
    ap.add_argument("--fig2-opt", choices=["A", "B", "both"], default="A")
    args = ap.parse_args()

    polish = load_json(P21 / "polish_analyses_report.json")
    deep = load_json(P21 / "deep_analysis_report.json")
    ctrl = load_json(P21 / "controls/targeted_controls_report.json")
    eff = {m: load_json(P21 / f"efficiency/fixed_efficiency_{m}.json") for m in ("gpt-j-6b", "llama3.1", "qwen3-8B")}

    if 1 in args.figs:
        make_fig1_empirical()
    if 2 in args.figs:
        if args.fig2_opt == "A":
            make_fig2_option_a(preview_only=False, stem="fig2_oprank_overview")
        elif args.fig2_opt == "B":
            make_fig2_option_b(preview_only=False, stem="fig2_oprank_overview")
        else:
            make_fig2_option_a(preview_only=False, stem="fig2_oprank_overview")
            make_fig2_option_b(preview_only=True, stem="fig2_option_b_preview")
    if 3 in args.figs:
        make_fig3_forest_and_bankdiff(polish, ctrl)
    if 4 in args.figs:
        make_fig4_ablation_latency(deep, eff)


if __name__ == "__main__":
    main()
