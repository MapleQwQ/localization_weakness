#!/usr/bin/env python3
"""Generate publication-grade ACL 2027 vector figures for OpRank (Figures 2-4).

All quantitative values, annotations, peaks, and VRAM ranges are loaded dynamically
from Phase 21 JSON/JSONL artifacts. Figure 1 (fig1_empirical_curves.pdf) is retained
from the verified Phase 7 empirical scan generator.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "results/phase21_oprank/oprank_complete_report.json"
LOC_DIR = ROOT / "results/phase21_oprank/locators"
FIG_DIR = ROOT / "paper_ACL/figures"
PREVIEW_DIR = ROOT / "results/phase21_oprank/fig_previews"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PREVIEW_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.6,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito publication palette
C_OPRANK = "#0072B2"
C_OPSTAT = "#009E73"
C_SF     = "#333333"
C_ROS    = "#E69F00"
C_NATIVE = "#56B4E9"
C_WILKE  = "#CC79A7"
C_RAND   = "#BBBBBB"
C_CT     = "#888888"
C_FIDAL  = "#D55E00"
C_ROME   = "#0072B2"
C_AE     = "#D55E00"


def save_fig(fig: plt.Figure, name: str) -> None:
    pdf_path = FIG_DIR / f"{name}.pdf"
    png_path = PREVIEW_DIR / f"{name}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, dpi=220, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_path} and {png_path}")


def make_fig2_overview(report: dict) -> None:
    """Figure 2: (a) Exact OpRank / OpRank-Static pipeline; (b) Llama-3.1 real score profiles (ddof=1)."""
    fig = plt.figure(figsize=(10.8, 3.45))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.22, 1.0], wspace=0.22)

    # Dynamic latency range for resident OpRank across all 9 model-editor cells
    eff = report["unified_efficiency"]
    res_locs = [eff[m]["oprank_resident"][ed]["median_s"]
                for m in ("gpt-j-6b", "llama3.1", "qwen3-8B")
                for ed in ("rome", "r_rome", "alphaedit")]
    loc_lo, loc_hi = min(res_locs), max(res_locs)

    # ---- Panel (a): Clean Schematic ----
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    ax.set_title("(a) Forward-Only Operator-Aware Rank Selection", loc="left", pad=6)

    def draw_box(x, y, w, h, title, body, fc, ec, title_color="#111111", lw=1.1, tfs=6.8, bfs=6.2):
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * 0.73, title, ha="center", va="center",
                fontsize=tfs, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center",
                fontsize=bfs, color="#222222", linespacing=1.22)

    def arrow(x1, y1, x2, y2, color="#444444", rad=0.0):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.2,head_width=2.5",
            connectionstyle=f"arc3,rad={rad}",
            color=color, linewidth=1.05
        )
        ax.add_patch(arr)

    # Column 1: Inputs (strictly pre-edit)
    draw_box(0.08, 3.68, 3.55, 1.38, "Prompt & 2 Prefixes",
             r"$(x, s)$ + 2 generic prefixes $\mathcal{Q}^+$" + "\n" + r"No target $y^*$, no gradients",
             "#F4F8FC", "#5B8DB8")
    draw_box(0.08, 1.98, 3.55, 1.34, "Unlabeled Bank (20)",
             r"20 raw prompts $\mathcal{Q}^-$ (1-time)" + "\n" + r"No labels, no extra $\Sigma_\ell$",
             "#F4FAF7", "#4D9A7E")
    draw_box(0.08, 0.28, 3.55, 1.34, "Editor Analytic Dual",
             r"ROME: $d_\ell = u_\ell / (k_0^\top u_\ell)$" + "\n" + r"AE: $d_\ell = P_\ell \bar{k}^{\mathrm{A}} / (\lambda + \dots)$",
             "#FDF6EE", "#C98236")

    # Column 2: Forward scalar couplings (Transfer T_l, Background Spillover B_l)
    draw_box(4.20, 3.12, 3.20, 1.88, "Transfer Coupling",
             r"$T_\ell = \frac{1}{2}\sum_{q\in\mathcal{Q}^+} d_\ell^\top k_\ell(q)$" + "\n" + "Higher = stronger trigger",
             "#EBF3FA", C_OPRANK, title_color=C_OPRANK, lw=1.2)
    draw_box(4.20, 0.72, 3.20, 1.88, "Background Spillover",
             r"$B_\ell = \frac{1}{20}\sum_{q\in\mathcal{Q}^-} |d_\ell^\top k_\ell(q)|$" + "\n" + "Lower = less drift",
             "#FFF3EC", C_AE, title_color="#A84700", lw=1.2)

    # Column 3: Stable ordinal rank sum + two modes
    draw_box(8.00, 2.86, 3.88, 2.14, "Cross-Layer Rank Sum",
             r"$S_\ell = \widetilde{R}(T_\ell) + \widetilde{R}(-B_\ell)$" + "\n"
             + "Stable ordinal ranks in $[0,1]$\n"
             + "No tuned weights · All $L$ layers",
             "#EDF4FA", C_OPRANK, title_color=C_OPRANK, lw=1.35)

    draw_box(8.00, 1.50, 3.88, 0.96, "Dynamic: OpRank-AllL",
             f"$\\ell^*(r)=\\arg\\max_\\ell S_\\ell$ ({loc_lo:.2f}–{loc_hi:.2f}s)",
             "#E2EFF9", C_OPRANK, title_color=C_OPRANK, lw=1.15)
    draw_box(8.00, 0.24, 3.88, 0.96, "Zero-Label: OpRank-Static",
             "LOO mode on 20 bank (0.00s loc)",
             "#E6F5F0", C_OPSTAT, title_color="#006B4E", lw=1.15)

    arrow(3.68, 4.35, 4.16, 4.22)
    arrow(3.68, 2.65, 4.16, 2.02)
    arrow(3.68, 0.95, 4.16, 1.42)
    arrow(3.68, 1.22, 4.16, 3.55, rad=-0.08)
    arrow(7.45, 4.10, 7.95, 4.02)
    arrow(7.45, 1.68, 7.95, 3.38, rad=-0.10)
    arrow(9.94, 2.82, 9.94, 2.50, color=C_OPRANK)
    arrow(9.94, 1.46, 9.94, 1.24, color=C_OPSTAT)

    # ---- Panel (b): Real Llama-3.1 OpRank score curves (WikiCF, ddof=1) ----
    ax2 = fig.add_subplot(gs[1])
    rows = [json.loads(line) for line in open(LOC_DIR / "oprank_wiki_cf_llama3.1.jsonl")]
    rome_scores = np.array([r["editors"]["rome"]["oprank_scores"] for r in rows])
    ae_scores   = np.array([r["editors"]["alphaedit"]["oprank_scores"] for r in rows])
    ae_ros_picks = [r["editors"]["alphaedit"]["picks"]["ROS-Unit-AllL"] for r in rows]

    layers = np.arange(rome_scores.shape[1])
    r_mean = rome_scores.mean(axis=0)
    r_se   = rome_scores.std(axis=0, ddof=1) / np.sqrt(len(rows))
    a_mean = ae_scores.mean(axis=0)
    a_se   = ae_scores.std(axis=0, ddof=1) / np.sqrt(len(rows))

    r_peak = int(np.argmax(r_mean))
    a_peak = int(np.argmax(a_mean))

    ax2.plot(layers, r_mean, color=C_ROME, lw=1.9, label="OpRank score (ROME)")
    ax2.fill_between(layers, r_mean - r_se, r_mean + r_se, color=C_ROME, alpha=0.14)
    ax2.plot(layers, a_mean, color=C_AE, lw=1.9, linestyle="-", label="OpRank score (AlphaEdit)")
    ax2.fill_between(layers, a_mean - a_se, a_mean + a_se, color=C_AE, alpha=0.14)

    opstat_ae = report["oprank_static_layers"]["llama3.1"]["wiki_cf"]["alphaedit"]["oprank_static_layer"]
    opstat_r  = report["oprank_static_layers"]["llama3.1"]["wiki_cf"]["rome"]["oprank_static_layer"]
    sf_ae_l   = int(round(report["per_cell"]["wiki_cf"]["llama3.1__alphaedit"]["Strong-Fixed"]["mean_layer"]))
    ros_ae_l  = float(np.mean(ae_ros_picks))

    ae_lbl = (f"OpRank-Static AE (L{opstat_ae}); SF (L{sf_ae_l})"
              if opstat_ae != sf_ae_l
              else f"OpRank-Static AE (L{opstat_ae}), SF (L{sf_ae_l})")
    ax2.axvline(opstat_r, color=C_ROME, ls=":", lw=1.3)
    ax2.axvline(opstat_ae, color=C_OPSTAT, ls="--", lw=1.5, label=ae_lbl)
    ax2.axvline(ros_ae_l, color=C_ROS, ls="-.", lw=1.5, label=f"ROS mean depth AE (L{ros_ae_l:.1f})")

    ax2.annotate(f"ROME peak L{r_peak}\n({r_mean[r_peak]:.2f}); Static L{opstat_r}",
                 xy=(r_peak, r_mean[r_peak]),
                 xytext=(4.0, 1.78), fontsize=7.1, color=C_ROME, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_ROME, lw=0.9))
    ax2.annotate(f"AE early mean\n~{a_mean[:5].mean():.2f} (L0–L4)",
                 xy=(2.0, a_mean[2]),
                 xytext=(1.0, 0.30), fontsize=7.0, color="#8A3700",
                 arrowprops=dict(arrowstyle="->", color="#8A3700", lw=0.9))
    ax2.annotate(f"AE peak L{a_peak}\n({a_mean[a_peak]:.2f})",
                 xy=(a_peak, a_mean[a_peak]),
                 xytext=(24.3, 1.68), fontsize=7.1, color=C_AE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=C_AE, lw=0.9))

    ax2.set_title("(b) Empirical Score Profiles (Llama-3.1, WikiCF)", loc="left", pad=6)
    ax2.set_xlabel("Transformer Layer Index $\\ell$")
    ax2.set_ylabel("Mean OpRank Score $S_\\ell$ ($\\pm 1$ SE)")
    ax2.set_xlim(-0.5, 31.5)
    ax2.set_ylim(0.10, 2.04)
    ax2.set_xticks([0, 5, 10, 15, 20, 25, 30])
    ax2.grid(axis="y", linestyle=":", alpha=0.35)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#DDDDDD", fontsize=6.9)

    save_fig(fig, "fig2_oprank_overview")


def make_fig3_main_and_confirm(report: dict) -> None:
    """Figure 3: (a) H across all 4 benchmarks + 2 confirmation sets (including Random);
    (b) Selected layer depth comparison."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.45), gridspec_kw={"width_ratios": [1.42, 1.0], "wspace": 0.28})

    ds_keys = ["cf_sealed_2ed", "wiki_cf_2ed", "wiki_recent_2ed", "zsre_2ed", "cf_confirm_2ed", "zsre_confirm_2ed"]
    ds_labels = ["CF-150", "WikiCF", "WikiRec", "ZsRE", "CF-Conf", "ZsRE-Conf"]

    methods = [
        ("Random", "Random", C_RAND, None),
        ("FiDAL-down@1", "FiDAL", C_FIDAL, None),
        ("WilKE", "WilKE", C_WILKE, None),
        ("Native", "Native", C_NATIVE, None),
        ("ROS-Unit-AllL", "ROS", C_ROS, None),
        ("OpRank-Static", "OpRank-Static", C_OPSTAT, None),
        ("OpRank-AllL", "OpRank-AllL", C_OPRANK, None),
        ("Strong-Fixed", "Strong-Fixed*", C_SF, "//"),
    ]

    x_pos = np.array([0.0, 1.0, 2.0, 3.0, 4.25, 5.25])
    n_m = len(methods)
    width = 0.102

    for i, (m_key, m_lbl, col, hatch) in enumerate(methods):
        vals = [report["summaries"][dk][m_key]["H"] for dk in ds_keys]
        offset = (i - (n_m - 1) / 2.0) * width
        ax1.bar(
            x_pos + offset, vals, width=width * 0.93,
            label=m_lbl, color=col, edgecolor="white",
            linewidth=0.35, hatch=hatch, alpha=0.92 if hatch is None else 0.78, zorder=3
        )

    ax1.axvline(3.625, color="#666666", ls="--", lw=1.0, zorder=2)
    ax1.text(1.5, 0.755, "Primary Benchmarks (4 datasets)", ha="center", va="top",
             fontsize=7.6, color="#333333", fontweight="bold")
    ax1.text(4.75, 0.755, "Confirmation Sets", ha="center", va="top",
             fontsize=7.6, color="#111111", fontweight="bold")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(ds_labels, fontsize=7.6)
    ax1.set_ylabel("Harmonic Score $H$ ($\\uparrow$)")
    ax1.set_ylim(0.0, 0.78)
    ax1.set_title("(a) Performance Across Primary & Confirmation Sets", loc="left", pad=6)
    ax1.grid(axis="y", linestyle=":", alpha=0.35, zorder=0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=4, frameon=False, fontsize=7.4, columnspacing=0.9)

    # ---- Panel (b): Mean Selected Layer Depth Across Regimes ----
    depth_groups = [
        ("CF-Conf\n(All 6)", "cf_confirm", None),
        ("CF-Conf\n(Llama AE)", "cf_confirm", "llama3.1__alphaedit"),
        ("KnowEdit\n(All 18)", "knowedit", None),
        ("ZsRE-Conf\n(All 6)", "zsre_confirm", None),
        ("ZsRE-Conf\n(Llama AE)", "zsre_confirm", "llama3.1__alphaedit"),
    ]
    d_methods = [
        ("ROS-Unit-AllL", "ROS", C_ROS, "s"),
        ("OpRank-Static", "OpRank-Static", C_OPSTAT, "^"),
        ("OpRank-AllL", "OpRank-AllL", C_OPRANK, "o"),
        ("Strong-Fixed", "Strong-Fixed*", C_SF, "D"),
    ]

    y = np.arange(len(depth_groups))
    for j, (m_key, m_lbl, col, mk) in enumerate(d_methods):
        vals = []
        for _, ds_k, cell_k in depth_groups:
            if cell_k is not None:
                vals.append(report["per_cell"][ds_k][cell_k][m_key]["mean_layer"])
            else:
                vals.append(report["summaries"][f"{ds_k}_2ed"][m_key]["mean_layer"])
        yj = y + (j - 1.5) * 0.14
        ax2.scatter(vals, yj, color=col, marker=mk, s=42, label=m_lbl, zorder=4, edgecolors="white", linewidths=0.4)
        for xv, yv in zip(vals, yj):
            ax2.hlines(yv, 0, xv, color=col, alpha=0.22, lw=1.0, zorder=2)

    ax2.set_yticks(y)
    ax2.set_yticklabels([g[0] for g in depth_groups], fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean Selected Layer Depth ($\\ell$)")
    ax2.set_xlim(0, 27.5)
    ax2.set_title("(b) Depth Regions vs. Same-Subject Shift", loc="left", pad=6)
    ax2.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.16), ncol=2, frameon=False, fontsize=7.4, columnspacing=0.9)

    save_fig(fig, "fig3_main_and_confirm")


def make_fig4_ablations_efficiency(report: dict) -> None:
    """Figure 4: (a) 5-ablation forest plot; (b) Strictly measured Loc & E2E medians (no proxies)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.45), gridspec_kw={"width_ratios": [1.06, 1.0], "wspace": 0.30})

    # ---- Panel (a): 5 Mechanism Ablations ----
    abl_order = [
        ("OpRank-SpilloverOnly", "Spillover-Only\n(no Transfer)"),
        ("OpRank-Swapped-Raw",   "Swapped-Raw\n(wrong dual)"),
        ("OpRank-TransferOnly",  "Transfer-Only\n(no Spillover)"),
        ("OpRank-PlainKey-Unit", "PlainKey-Unit\n(bare-delivery)"),
        ("OpRank-Swapped-Unit",  "Swapped-Unit\n(bare-delivery)"),
    ]
    regimes = [
        ("cf_sealed",    "CF-150",       "#0072B2", "o"),
        ("knowedit",     "KnowEdit-300", "#E69F00", "s"),
        ("cf_confirm",   "CF-Conf",      "#009E73", "^"),
        ("zsre_confirm", "ZsRE-Conf",    "#D55E00", "D"),
    ]

    ax1.axvline(0.0, color="#444444", ls="--", lw=1.0, zorder=1)
    y_base = np.arange(len(abl_order))
    offsets = [-0.21, -0.07, 0.07, 0.21]

    for r_idx, (r_key, r_lbl, col, mk) in enumerate(regimes):
        deltas, lo_errs, hi_errs, ys = [], [], [], []
        for a_idx, (a_key, _) in enumerate(abl_order):
            st = report["paired_ablations"][r_key][a_key]
            d = st["delta"]
            lo, hi = st["ci95"]
            deltas.append(d)
            lo_errs.append(d - lo)
            hi_errs.append(hi - d)
            ys.append(a_idx + offsets[r_idx])
        ax1.errorbar(
            deltas, ys, xerr=[lo_errs, hi_errs],
            fmt=mk, color=col, markersize=4.8, elinewidth=1.25, capsize=2.0,
            label=r_lbl, zorder=4
        )

    ax1.set_yticks(y_base)
    ax1.set_yticklabels([a[1] for a in abl_order], fontsize=7.6)
    ax1.invert_yaxis()
    ax1.set_xlabel("$\\Delta H = H_{\\mathrm{OpRank}} - H_{\\mathrm{Ablation}}$ (95% CI)")
    ax1.set_xlim(-0.025, 0.160)
    ax1.set_title("(a) Mechanism Ablations (Primary & Confirmation)", loc="left", pad=6)
    ax1.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)
    ax1.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#DDDDDD", fontsize=7.4)

    # ---- Panel (b): Strictly Measured Localization vs End-to-End Medians ----
    eff = report["unified_efficiency"]
    models = ("gpt-j-6b", "llama3.1", "qwen3-8B")

    def measured_stats(m_id: str):
        locs, e2es, vrams = [], [], []
        for m in models:
            e = eff[m]
            if m_id == "OpRank-Res":
                for ed in ("rome", "alphaedit"):
                    locs.append(e["oprank_resident"][ed]["median_s"])
                    e2es.append(e["oprank_resident"][ed]["e2e_median_s"])
                    vrams.append(e["oprank_resident"][ed]["peak_vram_gib"])
            elif m_id == "ROS-Res":
                for ed in ("rome", "alphaedit"):
                    locs.append(e["ros_resident"][ed]["median_s"])
                    e2es.append(e["ros_resident"][ed]["e2e_median_s"])
                    vrams.append(e["ros_resident"][ed]["peak_vram_gib"])
            else:
                locs.extend([e["baselines"][m_id]["median_s"]] * 2)
                e2es.extend([e["baselines"][m_id]["e2e_rome_median_s"],
                             e["baselines"][m_id]["e2e_alphaedit_median_s"]])
                vrams.append(e["baselines"][m_id]["peak_vram_gib"])
        return float(np.mean(locs)), float(np.mean(e2es)), min(vrams), max(vrams)

    bar_spec = [
        ("OpRank-Res", "OpRank (Res.)", C_OPRANK),
        ("ROS-Res",    "ROS (Res.)",    C_ROS),
        ("CT",         "CT (10-samp.)", C_CT),
        ("FiDAL",      "FiDAL (60-st.)", C_FIDAL),
        ("WilKE",      "WilKE (cached)", C_WILKE),
    ]

    yb = np.arange(len(bar_spec))
    bh = 0.34
    labels = []
    for idx, (m_id, base_lbl, col) in enumerate(bar_spec):
        mloc, me2e, vlo, vhi = measured_stats(m_id)
        labels.append(f"{base_lbl}\n({vlo:.0f}–{vhi:.0f} GiB)")
        ax2.barh(idx - bh / 2, mloc, height=bh, color=col, alpha=0.95, edgecolor="white", lw=0.4,
                 label="Measured Loc median" if idx == 0 else None, zorder=3)
        ax2.barh(idx + bh / 2, me2e, height=bh, color=col, alpha=0.38, edgecolor=col, lw=0.7,
                 label="Measured E2E median" if idx == 0 else None, zorder=3)
        loc_txt = f"{mloc:.2f}s" if mloc < 1.0 else f"{mloc:.1f}s"
        e2e_txt = f"{me2e:.2f}s" if me2e < 5.0 else f"{me2e:.1f}s"
        ax2.text(mloc + 0.45, idx - bh / 2, loc_txt, va="center", ha="left", fontsize=7.1,
                 fontweight="bold" if m_id == "OpRank-Res" else "normal", color="#111111")
        ax2.text(me2e + 0.45, idx + bh / 2, e2e_txt, va="center", ha="left", fontsize=7.1,
                 fontweight="bold" if m_id == "OpRank-Res" else "normal", color="#333333")

    # Dynamically derived streaming & static callout (explicitly separate from measured E2E bars)
    str_locs = [eff[m]["oprank_streaming"][ed]["median_s"] for m in models for ed in ("rome", "alphaedit")]
    str_vram = [eff[m]["oprank_streaming"][ed]["peak_vram_gib"] for m in models for ed in ("rome", "alphaedit")]
    note_txt = (f"Not shown (E2E unmeasured):\n"
                f"• OpRank-Static: 0.00s online loc\n"
                f"• OpRank Stream: {min(str_locs):.1f}–{max(str_locs):.1f}s loc\n"
                f"  ({min(str_vram):.1f}–{max(str_vram):.1f} GiB VRAM)")
    ax2.text(13.2, 1.55, note_txt, fontsize=6.9, color="#333333", va="center", ha="left",
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#F7F9FB", edgecolor="#CCCCCC", lw=0.8))

    ax2.set_yticks(yb)
    ax2.set_yticklabels(labels, fontsize=7.5)
    ax2.invert_yaxis()
    ax2.set_xlabel("Mean of 6 Cell Medians (s/req, 3 models × 2 editors)")
    ax2.set_xlim(0, 29.5)
    ax2.set_title("(b) Measured Localization & E2E Latency (WikiCF)", loc="left", pad=6)
    ax2.grid(axis="x", linestyle=":", alpha=0.35, zorder=0)
    ax2.legend(loc="upper right", frameon=True, framealpha=0.95, edgecolor="#DDDDDD", fontsize=7.3)

    save_fig(fig, "fig4_ablations_efficiency")


def main() -> None:
    report = json.loads(REPORT_PATH.read_text())
    make_fig2_overview(report)
    make_fig3_main_and_confirm(report)
    make_fig4_ablations_efficiency(report)


if __name__ == "__main__":
    main()
