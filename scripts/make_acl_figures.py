#!/usr/bin/env python3
"""Generate publication-grade ACL 2027 Main vector PDF figures (Figures 2-4) from exact artifacts.
Note: Figure 1 (fig1_empirical_curves.pdf) is generated directly from results/phase7_empirical/
full-layer scans by the empirical plotting script and kept unmodified in paper_ACL/figures/.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "paper_ACL/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Harmonized Okabe-Ito / Nord colorblind-safe palette
C_BLUE = "#1F5A96"     # ROS / primary
C_ORANGE = "#D95F02"   # Strong-Fixed / AlphaEdit
C_TEAL = "#1B9E77"     # CF-Sealed
C_PURPLE = "#7570B3"   # Secondary comparator
C_RED = "#C0392B"      # Negative / failure
C_GRAY = "#5C6670"     # Neutral / baseline
C_LGRAY = "#D8DFE6"
C_BG = "#F8FAFC"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 10.0,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.8,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 8.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.85,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def make_fig1_method_concept():
    """Figure 2: Clean two-panel schematic diagram of ROS-Unit-AllL (illustrative geometry)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.55), gridspec_kw={"width_ratios": [1.30, 1.0]})
    fig.subplots_adjust(wspace=0.40, left=0.01, right=0.99, top=0.87, bottom=0.16)

    # --- Panel A: Operator-Conditioned Pre-Edit Pipeline ---
    ax1.set_xlim(0, 11.4)
    ax1.set_ylim(0, 5.2)
    ax1.axis("off")
    ax1.set_title("(a) Forward-Only ROS Pipeline", fontweight="bold", pad=8, fontsize=10.2)

    def box(ax, x, y, w, h, text, fc=C_BG, ec=C_GRAY, lw=1.0, tc="#111111", bold=False, fs=8.0):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=fs, color=tc, fontweight="bold" if bold else "normal", linespacing=1.25)

    box(ax1, 0.12, 3.60, 3.35, 1.22, "Request $x$ + Gen3\n3 contexts $\\mathcal{Q}^+$\n(no target $y^*$)", fc="#EDF4FA", ec=C_BLUE, fs=7.9)
    box(ax1, 0.12, 1.95, 3.35, 1.22, "20-Entity Bank\nUnlabeled Gen3\n$\\Sigma_\\ell,\\ \\mathcal{Q}^-$ (once)", fc="#F2F7F4", ec=C_TEAL, fs=7.9)
    box(ax1, 0.12, 0.30, 3.35, 1.22, "Target Editor $\\mathcal{E}$\nAnalytic dual $d_\\ell$\n(ROME/r-ROME/AE)", fc="#FFF4EC", ec=C_ORANGE, fs=7.8)

    box(ax1, 4.05, 1.28, 3.78, 2.60,
        "Rank-One Projections\n$\\Delta h_\\ell(q) = v_\\ell\\,(d_\\ell^\\top k_\\ell(q))$\n$a_\\ell = \\min_{q\\in\\mathcal{Q}^+} d_\\ell^\\top k_\\ell(q)$\n$b_\\ell = \\max_{q\\in\\mathcal{Q}^-} |d_\\ell^\\top k_\\ell(q)|$\n$\\sigma_\\ell = \\sqrt{d_\\ell^\\top \\Sigma_\\ell d_\\ell}$",
        fc="#FFFFFF", ec="#2C3E50", lw=1.1, fs=7.8)

    box(ax1, 8.38, 1.55, 2.92, 2.05,
        "ROS-Unit\n$\\ell^* = \\arg\\max_\\ell R_\\ell^{\\mathrm{unit}}$\nAll legal layers\nZero gradients",
        fc="#1F5A96", ec="#163F6B", tc="#FFFFFF", bold=True, fs=7.9)

    akw = dict(arrowstyle="-|>", color="#34495E", lw=1.1, mutation_scale=10)
    ax1.annotate("", xy=(3.97, 3.15), xytext=(3.50, 4.20), arrowprops=akw)
    ax1.annotate("", xy=(3.97, 2.56), xytext=(3.50, 2.56), arrowprops=akw)
    ax1.annotate("", xy=(3.97, 1.95), xytext=(3.50, 0.90), arrowprops=akw)
    ax1.annotate("", xy=(8.27, 2.57), xytext=(7.86, 2.57), arrowprops=dict(arrowstyle="-|>", color=C_BLUE, lw=1.4, mutation_scale=11))

    # --- Panel B: Illustrative Unit-Delivery Separation Geometry ---
    ax2.set_xlim(-0.08, 1.24)
    ax2.set_ylim(0, 3.60)
    ax2.set_yticks([0.92, 2.42])
    ax2.set_yticklabels(["Under-delivering\nlayer (schematic)", "Well-separated\nlayer (schematic)"], fontsize=8.3)
    ax2.set_xlabel("Scalar trigger gain $g_\\ell(q) = d_\\ell^\\top k_\\ell(q)$", fontsize=9.0)
    ax2.set_title("(b) Illustrative Fixed 0.5 Boundary", fontweight="bold", pad=8, fontsize=10.2)
    ax2.axvline(0.5, color=C_RED, linestyle="--", linewidth=1.35, zorder=2)
    ax2.text(0.53, 3.24, "Unit boundary $0.5$", color=C_RED, fontsize=8.3, fontweight="bold")
    ax2.axvline(1.0, color=C_LGRAY, linestyle=":", linewidth=1.0, zorder=1)
    ax2.axvline(0.0, color=C_LGRAY, linestyle=":", linewidth=1.0, zorder=1)

    # Row 1 (top): Well-separated illustrative layer (a=0.88, b=0.12, sigma=0.11 -> symmetric limiting margin 0.38)
    y_top = 2.42
    ax2.errorbar([0.88], [y_top], xerr=[0.11], fmt="o", color=C_BLUE, ecolor=C_BLUE, elinewidth=2.0, capsize=3.5, markersize=5.4, zorder=4)
    ax2.errorbar([0.12], [y_top], xerr=[0.11], fmt="s", color=C_TEAL, ecolor=C_TEAL, elinewidth=2.0, capsize=3.5, markersize=5.0, zorder=4)
    ax2.annotate("", xy=(0.50, y_top - 0.38), xytext=(0.88, y_top - 0.38),
                 arrowprops=dict(arrowstyle="<->", color=C_BLUE, lw=1.2))
    ax2.text(0.69, y_top - 0.67, "$R_\\ell^{\\mathrm{unit}} > 0$", ha="center", color=C_BLUE, fontsize=8.5, fontweight="bold")
    ax2.text(0.88, y_top + 0.25, "$a_\\ell \\pm \\sigma_\\ell$", ha="center", color=C_BLUE, fontsize=8.3)
    ax2.text(0.12, y_top + 0.25, "$b_\\ell \\pm \\sigma_\\ell$", ha="center", color=C_TEAL, fontsize=8.3)

    # Row 2 (bottom): Under-delivering illustrative layer (a=0.19, b=0.02, sigma=0.04)
    y_bot = 0.92
    ax2.errorbar([0.19], [y_bot], xerr=[0.04], fmt="o", color=C_BLUE, ecolor=C_BLUE, elinewidth=2.0, capsize=3.5, markersize=5.4, zorder=4)
    ax2.errorbar([0.02], [y_bot], xerr=[0.04], fmt="s", color=C_TEAL, ecolor=C_TEAL, elinewidth=2.0, capsize=3.5, markersize=5.0, zorder=4)
    ax2.text(0.87, y_bot + 0.22, "$R_\\ell^{\\mathrm{mid}} > 0$ (spurious)", ha="center", color=C_GRAY, fontsize=8.1)
    ax2.text(0.87, y_bot - 0.26, "$R_\\ell^{\\mathrm{unit}} < 0$ (penalized)", ha="center", color=C_RED, fontsize=8.2, fontweight="bold")
    ax2.annotate("", xy=(0.50, y_bot - 0.03), xytext=(0.24, y_bot - 0.03),
                 arrowprops=dict(arrowstyle="<-", color=C_RED, lw=1.2))

    ax2.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    fig.savefig(FIG_DIR / "fig1_ros_concept.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "preview_fig1_ros.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig1_ros_concept.pdf")


def _load_mean_depths():
    """Compute exact 3-model mean selected layer depths directly from frozen artifacts."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from locweak.phase16_eval import analyze_formal as af

    static_picks = json.loads((ROOT / "results/phase16_formal/cal/static_picks.json").read_text())
    ds_order = ["cf_sealed", "wiki_recent", "wiki_cf", "zsre"]
    models = ["gpt-j-6b", "llama3.1", "qwen3-8B"]
    sf_rome, sf_ae, ros_rome, ros_ae = [], [], [], []
    for ds in ds_order:
        sf_rome.append(float(np.mean([static_picks["models"][m][ds]["editors"]["rome"]["strong_fixed_layer"] for m in models])))
        sf_ae.append(float(np.mean([static_picks["models"][m][ds]["editors"]["alphaedit"]["strong_fixed_layer"] for m in models])))
        r_m, a_m = [], []
        for m in models:
            plans_r, _ = af.load_all_locator_plans(ds, m, "rome")
            plans_a, _ = af.load_all_locator_plans(ds, m, "alphaedit")
            r_m.append(float(np.mean([p["ROS-Unit-AllL"] for p in plans_r.values()])))
            a_m.append(float(np.mean([p["ROS-Unit-AllL"] for p in plans_a.values()])))
        ros_rome.append(float(np.mean(r_m)))
        ros_ae.append(float(np.mean(a_m)))
    return sf_rome, sf_ae, ros_rome, ros_ae


def make_fig3_bifurcation():
    """Figure 3: Primary KnowEdit vs Secondary CF-Sealed Performance & Depth Shift."""
    rep = json.loads((ROOT / "results/phase16_formal/formal_report.json").read_text())
    sf_rome, sf_ae, ros_rome, ros_ae = _load_mean_depths()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.68), gridspec_kw={"width_ratios": [1.38, 1.0]})
    fig.subplots_adjust(wspace=0.28, left=0.07, right=0.99, top=0.86, bottom=0.20)

    # --- Panel A: H across Primary KnowEdit vs Secondary CF-Sealed ---
    methods = ["Strong-Fixed", "ROS-Unit-AllL", "OpRank-AllL", "DSV-Smoothed", "Native", "WilKE", "CT", "FiDAL-down@1", "LGA"]
    labels = ["SF", "ROS", "OpRank", "DSV", "Native", "WilKE", "CT", "FiDAL", "LGA"]
    ke_vals = [rep["primary_fidal_2ed"][m]["H"] for m in methods]
    cf_vals = [rep["cf_sealed_2ed"][m]["H"] for m in methods]

    x = np.arange(len(methods))
    w = 0.36
    b1 = ax1.bar(x - w / 2, ke_vals, width=w, color=C_BLUE, edgecolor="white", linewidth=0.5, label="KnowEdit primary (100% subj. overlap)")
    b2 = ax1.bar(x + w / 2, cf_vals, width=w, color=C_TEAL, edgecolor="white", linewidth=0.5, label="CF-Sealed secondary (0.3% overlap)")

    b1[1].set_edgecolor("#0D2B4A"); b1[1].set_linewidth(1.3)
    b2[1].set_edgecolor("#0B4F3A"); b2[1].set_linewidth(1.3)

    for i in (0, 1):
        ax1.text(x[i] - w / 2 - 0.05, ke_vals[i] + 0.014, f".{int(round(ke_vals[i]*1000)):03d}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=C_BLUE)
        ax1.text(x[i] + w / 2 + 0.03, cf_vals[i] + 0.014, f".{int(round(cf_vals[i]*1000)):03d}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0E5E45")

    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylim(0, 0.90)
    ax1.set_ylabel("Harmonic Score $H \\uparrow$")
    ax1.set_title("(a) Formal Evaluation Across Two Regimes", fontweight="bold", pad=8, fontsize=10.2)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    ax1.legend(frameon=False, loc="upper right", fontsize=8.0)

    # --- Panel B: Mean Selected Layer Depth (dynamically loaded from artifacts) ---
    datasets = ["CF-Sealed\n(0.3%)", "WikiRecent\n(100%)", "WikiCF\n(100%)", "ZsRE\n(100%)"]
    xd = np.arange(len(datasets))
    ax2.plot(xd, sf_rome, "-o", color=C_ORANGE, lw=1.8, markersize=5.2, label="SF (ROME)")
    ax2.plot(xd, sf_ae, "--s", color=C_ORANGE, lw=1.6, markersize=4.8, alpha=0.85, label="SF (AE)")
    ax2.plot(xd, ros_rome, "-o", color=C_BLUE, lw=1.8, markersize=5.2, label="ROS (ROME)")
    ax2.plot(xd, ros_ae, "--s", color=C_BLUE, lw=1.6, markersize=4.8, alpha=0.85, label="ROS (AE)")

    ax2.axvspan(0.45, 3.35, color="#FFF3E0", alpha=0.38, zorder=0)
    ax2.text(2.10, 9.6, "KnowEdit: SF shifts mid-deep;\nROS stays in early layers", ha="center", va="center", fontsize=7.7, color="#8A4B08", style="italic")

    ax2.set_xticks(xd)
    ax2.set_xticklabels(datasets, fontsize=8.2)
    ax2.set_ylim(0, 28.0)
    ax2.set_ylabel("Mean Selected Layer Depth")
    ax2.set_title("(b) Depth Profile by Benchmark", fontweight="bold", pad=8, fontsize=10.2)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)
    ax2.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.8, columnspacing=0.8, handlelength=1.8)

    fig.savefig(FIG_DIR / "fig3_regime_bifurcation.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "preview_fig3_bifurcation.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved fig3_regime_bifurcation.pdf (depths: sf_r={[round(v,1) for v in sf_rome]}, sf_a={[round(v,1) for v in sf_ae]}, ros_r={[round(v,1) for v in ros_rome]}, ros_a={[round(v,1) for v in ros_ae]})")


def make_fig4_mechanism_and_efficiency():
    """Figure 4: Mechanism Ablation Forest Plot (Left) + Matched Latency vs CF Quality (Right)."""
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from locweak.phase16_eval import analyze_formal as af
    from locweak.phase16_eval.stats import aggregate_subject_means, stratified_paired_inference

    rep = json.loads((ROOT / "results/phase16_formal/formal_report.json").read_text())

    # Compute exact CF-Sealed paired CIs directly from stored plans/endpoints for all displayed controls
    plans_cache, ep_cache = {}, {}
    for tag in af.MODELS:
        for ed in af.PRIMARY_EDITORS:
            plans, _ = af.load_all_locator_plans("cf_sealed", tag, ed)
            plans_cache[("cf_sealed", tag, ed)] = plans
            ep_cache[("cf_sealed", tag, ed)] = af._load_endpoints("cf_sealed", tag, ed)

    def _cf_map(method: str):
        rows, _ = af._eval_method_rows(("cf_sealed",), af.MODELS, af.PRIMARY_EDITORS, method, plans_cache, ep_cache)
        return aggregate_subject_means(rows)

    ros_m = _cf_map("ROS-Unit-AllL")
    keys = sorted(ros_m.keys())
    arr_ros = np.array([ros_m[k] for k in keys])

    abls = [
        ("ROS-Mid", "No 0.5 bound (Mid)"),
        ("SwappedEditor-Raw", "Swap ed. (unscaled)"),
        ("SwappedEditor-Unit", "Swap ed. (matched)"),
        ("PlainKey", "PlainKey (matched)"),
        ("ShuffledDual-Unit", "Shuffled dual (s0)"),
        ("ROS-IsoRaw", "No ctx. scale (IsoRaw)"),
        ("ROS-IsoTrace", "IsoTrace"),
        ("ROS-Diag", "Diagonal cov. (Diag)"),
        ("ROS-NoDenom", "No denom. (NoDenom)"),
        ("ROS-Unit-NoNeg", "No neg. (NoNeg)"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 2.85), gridspec_kw={"width_ratios": [1.14, 1.0]})
    fig.subplots_adjust(wspace=0.36, left=0.19, right=0.99, top=0.87, bottom=0.17)

    y = np.arange(len(abls))[::-1]
    off = 0.18

    for idx, (key, _) in enumerate(abls):
        yi = y[idx]
        ctrl_m = _cf_map(key)
        res_cf = stratified_paired_inference(keys, arr_ros, np.array([ctrl_m[k] for k in keys]))
        d_cf, (lo_cf, hi_cf) = res_cf["delta"], res_cf["ci95"]
        ax1.errorbar([d_cf], [yi + off], xerr=[[d_cf - lo_cf], [hi_cf - d_cf]],
                     fmt="o", color=C_TEAL, ecolor=C_TEAL, elinewidth=1.45, capsize=2.5, markersize=4.6,
                     label="CF-Sealed ($n{=}150$)" if idx == 0 else None)

        d_ke = rep["mechanism_family"][key]["delta"]
        lo_ke, hi_ke = rep["mechanism_family"][key]["ci95"]
        ax1.errorbar([d_ke], [yi - off], xerr=[[d_ke - lo_ke], [hi_ke - d_ke]],
                     fmt="s", color=C_BLUE, ecolor=C_BLUE, elinewidth=1.45, capsize=2.5, markersize=4.3,
                     label="KnowEdit ($n{=}300$)" if idx == 0 else None)

    ax1.axvline(0.0, color=C_RED, linestyle="--", linewidth=1.0, zorder=1)
    ax1.set_yticks(y)
    ax1.set_yticklabels([lbl for _, lbl in abls], fontsize=8.1)
    ax1.set_xlabel("$\\Delta H$ (ROS $-$ Control, 95% CI)")
    ax1.set_title("(a) Mechanism Ablations & Controls", fontweight="bold", pad=8, fontsize=10.2)
    ax1.grid(axis="x", linestyle=":", alpha=0.45)
    ax1.legend(frameon=False, loc="lower right", fontsize=8.0)

    # --- Panel B: Matched-Request WikiCF Latency vs Secondary CF-Sealed H ---
    eff_dir = ROOT / "results/phase16_formal/efficiency"
    effs = [json.loads((eff_dir / f"matched_efficiency_{m}.json").read_text()) for m in ("gpt-j-6b", "llama3.1", "qwen3-8B")]
    t_ros_res = float(np.mean([0.5 * (e["ros_resident"]["rome"]["median_s"] + e["ros_resident"]["alphaedit"]["median_s"]) for e in effs]))
    t_ros_str = float(np.mean([0.5 * (e["ros_streaming"]["rome"]["median_s"] + e["ros_streaming"]["alphaedit"]["median_s"]) for e in effs]))
    t_dsv = float(np.mean([0.5 * (e["baselines"]["DSV_rome"]["median_s"] + e["baselines"]["DSV_alphaedit"]["median_s"]) for e in effs]))
    t_ct = float(np.mean([e["baselines"]["CT"]["median_s"] for e in effs]))
    t_fid = float(np.mean([e["baselines"]["FiDAL"]["median_s"] for e in effs]))
    t_wil = float(np.mean([e["baselines"]["WilKE"]["median_s"] for e in effs]))

    pts = [
        ("ROS (Resident)", t_ros_res, rep["cf_sealed_2ed"]["ROS-Unit-AllL"]["H"], C_BLUE, "D", (6, -24), "left"),
        ("ROS (Streaming)", t_ros_str, rep["cf_sealed_2ed"]["ROS-Unit-AllL"]["H"], C_TEAL, "o", (-6, 10), "right"),
        ("DSV", t_dsv, rep["cf_sealed_2ed"]["DSV-Smoothed"]["H"], C_PURPLE, "s", (-10, -20), "right"),
        ("CT", t_ct, rep["cf_sealed_2ed"]["CT"]["H"], C_GRAY, "^", (-6, -13), "right"),
        ("FiDAL", t_fid, rep["cf_sealed_2ed"]["FiDAL-down@1"]["H"], C_RED, "v", (7, -6), "left"),
        ("WilKE", t_wil, rep["cf_sealed_2ed"]["WilKE"]["H"], C_ORANGE, "P", (-7, -16), "right"),
    ]
    for name, t, h, col, mk, offset, ha in pts:
        ax2.scatter([t], [h], color=col, marker=mk, s=52, zorder=4, edgecolors="white", linewidth=0.6)
        ax2.annotate(f"{name}\n({t:.2f}s)", xy=(t, h), xytext=offset, textcoords="offset points",
                     ha=ha, fontsize=7.9, color=col, fontweight="bold" if "ROS" in name else "normal")
    ax2.set_xscale("log")
    ax2.set_xlim(0.16, 46.0)
    ax2.set_xlabel("WikiCF Median Latency / Request (s, log)")
    ax2.set_ylabel("CF-Sealed Harmonic Score $H \\uparrow$")
    ax2.set_title("(b) Latency (WikiCF) vs. CF Quality", fontweight="bold", pad=8, fontsize=10.2)
    ax2.set_ylim(0.42, 0.74)
    ax2.grid(True, linestyle=":", alpha=0.45)

    fig.savefig(FIG_DIR / "fig4_mechanism_efficiency.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / "preview_fig4_mech_eff.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig4_mechanism_efficiency.pdf")


if __name__ == "__main__":
    make_fig1_method_concept()
    make_fig3_bifurcation()
    make_fig4_mechanism_and_efficiency()
