"""Build and verify Phase 50 Round 2 Figures 2 and 3:
- Figure 2 (`fig2_swap_and_heldout.pdf`):
  (a) Frequency-preserving shuffle schematic (r1/r2/r3 + 3-number scan decomposition)
  (b) Request matching M across Scan-100, CF-Conf (18/18), and ZsRE-Conf (18/18)
- Figure 3 (`fig3_mechanism_interventions.pdf`):
  (a) Controlled L1 real-edit intervention (RR, AR, RP, AP, P=I, lambda=1; 30 requests)
  (b) Native Single-Layer AlphaEdit LORO transfer recovery (Trans. Base, P=I, lambda=1
      vs. AE Own reference across DeepSeek, Llama-3.1, Qwen3, and 3-Model Macro; 300 edits)
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

from make_phase40_figures import (
    AE,
    DYNAMIC,
    INK,
    OUTPUT,
    REF,
    ROME,
    SLATE,
    STATIC,
    Page,
    read,
    verify,
)

ROOT = Path(__file__).resolve().parents[1]
R1_SUMMARY = ROOT / "results/phase50_gpu/r1/analysis/phase50_r1_summary.json"
R2_SUMMARY = ROOT / "results/phase50_gpu/r2/analysis/phase50_r2_native_loro.json"
PREVIEWS = Path("/tmp/p50_r2_figs")

SCAN_M = {
    "all": (0.0028, -0.0079, 0.0131),
    "rome": (-0.0129, -0.0238, -0.0020),
    "alphaedit": (0.0184, 0.0044, 0.0324),
}


def pill(p: Page, cx: float, cy: float, w: float, h: float, label: str, fill: str):
    p.canvas.add_patch(
        FancyBboxPatch(
            (cx - w / 2, cy - h / 2),
            w,
            h,
            fc=fill,
            ec="white",
            lw=0.6,
            boxstyle="round,pad=0,rounding_size=3.5",
            zorder=4,
        )
    )
    p.text(cx, cy, label, 7.6, "white", bold=True)


def fig2_swap_and_heldout(r1: dict):
    height = 154
    p = Page(height)

    # --- Panel (a): Frequency-Preserving Shuffle Schematic ---
    p.title(108, 11, "(a) Frequency-Preserving Shuffle", INK, narrow=True)
    p.text(32, 29, "Request", 7.6, SLATE, bold=True)
    p.text(84, 29, "Original", 7.6, SLATE, bold=True)
    p.text(168, 29, "Shuffled", 7.6, SLATE, bold=True)
    p.line(12, 36, 198, 36, "#D8E0E7", 0.6)

    ys = [52, 74, 96]
    orig = [("L2", ROME), ("L5", DYNAMIC), ("L2", ROME)]
    shuf = [("L5", DYNAMIC), ("L2", ROME), ("L2", ROME)]
    for i, y in enumerate(ys):
        p.text(32, y, f"r{i+1}", 7.8, INK)
        pill(p, 84, y, 32, 13, orig[i][0], orig[i][1])
        pill(p, 168, y, 32, 13, shuf[i][0], shuf[i][1])

    # Clean crossing arrows showing permutation preserving counts (two L2, one L5)
    for (y0, y1, col) in [(52, 74, ROME), (74, 52, DYNAMIC), (96, 96, ROME)]:
        p.canvas.add_patch(
            FancyArrowPatch(
                (103, y0),
                (149, y1),
                arrowstyle="-|>",
                mutation_scale=7.5,
                lw=0.9,
                color=col,
                alpha=0.85,
                zorder=3,
            )
        )

    p.box(12, 112, 186, 33, "#F4F7FA", "#D0DBE5", 3.5)
    p.text(105, 121.5, "Scan-100: Obs. .475 | Shuf. .472 | Unif. .437", 7.5, INK, bold=True, narrow=True)
    p.text(105, 135, "Matching = +.003   •   Layer pref. = +.035", 7.5, SLATE, narrow=True)

    # --- Panel (b): Complete Request Matching across Scan / CF-Conf / ZsRE-Conf ---
    ax_b = p.axes(248, 34, 198, 88)
    p.title(248 + 99, 11, "(b) Request Matching (18 Panels / Split)", INK, narrow=True)

    p.dot(271, 23, "D", INK, size=4.0)
    p.text(277, 23, "Overall", 7.5, INK, ha="left")
    p.dot(324, 23, "o", ROME, size=4.2)
    p.text(330, 23, "ROME", 7.5, ROME, ha="left")
    p.dot(372, 23, "s", AE, size=4.0)
    p.text(378, 23, "AlphaEdit", 7.5, AE, ha="left")

    cf_g = r1["exp1"]["originals"]["cf_confirm"]["groups"]
    zs_g = r1["exp1"]["originals"]["zsre_confirm"]["groups"]
    splits = [
        ("Scan-100", SCAN_M),
        ("CF-Conf", {k: (cf_g[k]["M"]["estimate"], cf_g[k]["M"]["ci95"][0], cf_g[k]["M"]["ci95"][1]) for k in ("all", "rome", "alphaedit")}),
        ("ZsRE-Conf", {k: (zs_g[k]["M"]["estimate"], zs_g[k]["M"]["ci95"][0], zs_g[k]["M"]["ci95"][1]) for k in ("all", "rome", "alphaedit")}),
    ]

    ax_b.axhspan(-0.01, 0.01, color="#EEF3F7", alpha=0.85, zorder=0)
    ax_b.axhline(0.0, color=SLATE, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax_b.grid(axis="y", zorder=0)

    offsets = {"all": -0.22, "rome": 0.0, "alphaedit": 0.22}
    styles = {"all": (INK, "D", 4.1), "rome": (ROME, "o", 4.5), "alphaedit": (AE, "s", 4.1)}

    for i, (_lbl, vals) in enumerate(splits):
        for key in ("all", "rome", "alphaedit"):
            est, lo, hi = vals[key]
            col, mk, ms = styles[key]
            ax_b.errorbar(
                i + offsets[key],
                est,
                yerr=[[est - lo], [hi - est]],
                fmt=mk,
                color=col,
                ecolor=col,
                elinewidth=1.1,
                capsize=2.2,
                capthick=0.9,
                ms=ms,
                mfc=col,
                mec="white",
                mew=0.6,
                zorder=4,
            )

    ax_b.set_xlim(-0.52, 2.74)
    ax_b.set_ylim(-0.036, 0.042)
    ax_b.set_xticks([0, 1, 2], ["Scan-100", "CF-Conf", "ZsRE-Conf"], fontsize=7.6)
    ax_b.set_yticks([-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04])
    ax_b.set_yticklabels(["−.03", "−.02", "−.01", "0", "+.01", "+.02", "+.03", "+.04"], fontsize=7.5)
    ax_b.set_ylabel("Matching M (Obs. − Shuf.)", labelpad=2, fontsize=8.0)
    ax_b.text(2.70, 0.0055, "±.01", ha="right", va="center", fontsize=7.5, color=SLATE)
    p.text(248 + 99, 146, "Evaluation Split (95% Percentile CI)", 7.8, SLATE)

    return p, height


def fig3_mechanism_interventions(r1: dict, r2: dict):
    height = 156
    p = Page(height)

    # --- Panel (a): Controlled L1 Intervention (30 requests) ---
    ax_a = p.axes(34, 34, 186, 88)
    p.title(34 + 93, 11, "(a) Controlled L1 Intervention (30 Req.)", INK, narrow=True)

    p.rect(62, 19.5, 9, 6.5, ROME)
    p.text(75, 23, "Llama-3.1", 7.5, ROME, ha="left")
    p.rect(132, 19.5, 9, 6.5, STATIC)
    p.text(145, 23, "DeepSeek", 7.5, STATIC, ha="left")

    e2 = r1["exp2"]
    conds = ["RR", "AR", "RP", "AP", "AP_no_proj", "AP_lam1"]
    xlabels = ["RR", "AR", "RP", "AP", "P=I", "λ=1"]
    xs = np.array([0.0, 1.0, 2.15, 3.15, 4.45, 5.45])
    w = 0.36

    ll_h = e2["llama3.1"]["L1"]["effects"]["h_score"]
    ds_h = e2["deepseek-llm-7b-base"]["L1"]["effects"]["h_score"]

    ax_a.grid(axis="y", zorder=0)
    ax_a.axvline(1.575, color=REF, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax_a.axvline(3.80, color=REF, lw=0.7, ls=(0, (2, 2)), zorder=1)

    for i, c in enumerate(conds):
        for shift, src, col in [(-w / 2, ll_h[c], ROME), (w / 2, ds_h[c], STATIC)]:
            est = src["estimate"]
            lo, hi = src["ci95"]
            ax_a.bar(xs[i] + shift, est, width=w * 0.92, color=col, edgecolor="white", lw=0.5, zorder=3)
            ax_a.errorbar(
                xs[i] + shift,
                est,
                yerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
                fmt="none",
                ecolor=INK,
                elinewidth=0.8,
                capsize=1.6,
                capthick=0.7,
                zorder=5,
            )

    ax_a.set_xlim(-0.55, 6.0)
    ax_a.set_ylim(0.0, 0.90)
    ax_a.set_xticks(xs, xlabels, fontsize=7.5)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8], ["0.0", "0.2", "0.4", "0.6", "0.8"], fontsize=7.5)
    ax_a.set_ylabel("Harmonic Score H", labelpad=2, fontsize=8.0)
    ax_a.text(0.5, 0.845, "ROME op", ha="center", va="center", fontsize=7.5, color=ROME, weight="bold")
    ax_a.text(2.65, 0.845, "AlphaEdit op", ha="center", va="center", fontsize=7.5, color=AE, weight="bold")
    ax_a.text(4.95, 0.845, "AP ablations", ha="center", va="center", fontsize=7.5, color=SLATE, weight="bold")
    p.text(34 + 93, 147, "Fit × Operator Condition at Layer 1", 7.8, SLATE)

    # --- Panel (b): Native AlphaEdit LORO Transfer Recovery (300 Real Edits) ---
    ax_b = p.axes(256, 34, 192, 88)
    p.title(256 + 96, 11, "(b) Native AlphaEdit LORO Recovery", INK, narrow=True)

    p.rect(254, 19.5, 8, 6.5, "#C75B27")
    p.text(265, 23, "Trans.", 7.5, AE, ha="left")
    p.rect(301, 19.5, 8, 6.5, "#9AA8B6")
    p.text(312, 23, "P=I", 7.5, SLATE, ha="left")
    p.rect(338, 19.5, 8, 6.5, STATIC)
    p.text(349, 23, "λ=1", 7.5, STATIC, ha="left")
    p.line(376, 23, 390, 23, INK, 1.3, ls=(0, (2.5, 1.5)))
    p.text(394, 23, "AE own", 7.5, INK, ha="left")

    groups = [
        ("DeepSeek", r2["models"]["deepseek-llm-7b-base"]),
        ("Llama-3.1", r2["models"]["llama3.1"]),
        ("Qwen3", r2["models"]["qwen3-8B"]),
        ("Macro", r2["macro"]),
    ]
    gx = np.array([0.0, 1.05, 2.10, 3.25])
    bw = 0.25
    ax_b.grid(axis="y", zorder=0)
    ax_b.axvline(2.675, color=REF, lw=0.7, ls=(0, (2, 2)), zorder=1)

    for i, (_lbl, blk) in enumerate(groups):
        bars = [
            (-bw, blk["T"], AE),
            (0.0, blk["T_identity"], "#9AA8B6"),
            (bw, blk["T_lam1"], STATIC),
        ]
        for shift, src, col in bars:
            est = src["estimate"]
            lo, hi = src["ci95"]
            ax_b.bar(gx[i] + shift, est, width=bw * 0.90, color=col, edgecolor="white", lw=0.5, zorder=3)
            ax_b.errorbar(
                gx[i] + shift,
                est,
                yerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
                fmt="none",
                ecolor=INK,
                elinewidth=0.8,
                capsize=1.6,
                capthick=0.7,
                zorder=5,
            )
        own = blk["A"]["estimate"]
        ax_b.plot([gx[i] - 0.40, gx[i] + 0.40], [own, own], color=INK, lw=1.25, ls=(0, (2.5, 1.5)), zorder=6)

    ax_b.set_xlim(-0.52, 3.78)
    ax_b.set_ylim(0.0, 0.85)
    ax_b.set_xticks(gx, ["DeepSeek", "Llama-3.1", "Qwen3", "Macro"], fontsize=7.5)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8], ["0.0", "0.2", "0.4", "0.6", "0.8"], fontsize=7.5)
    ax_b.set_ylabel("Harmonic Score H", labelpad=2, fontsize=8.0)

    # Clean recovery callouts in open top whitespace
    ax_b.text(1.05, 0.77, "84% rec.", ha="center", va="center", fontsize=7.5, color=STATIC, weight="bold")
    ax_b.text(3.25, 0.77, "96% rec.", ha="center", va="center", fontsize=7.5, color=STATIC, weight="bold")
    p.text(256 + 96, 147, "Actual ROME-Selected LORO Layers (95% CI)", 7.8, SLATE)

    return p, height


def main():
    r1 = read(R1_SUMMARY)
    r2 = read(R2_SUMMARY)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("fig2_swap_and_heldout", lambda: fig2_swap_and_heldout(r1)),
        ("fig3_mechanism_interventions", lambda: fig3_mechanism_interventions(r1, r2)),
    ]
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        for stem, fn in jobs:
            p, height = fn()
            pdf = Path(tmp) / f"{stem}.pdf"
            p.fig.savefig(pdf, metadata={"CreationDate": None})
            plt.close(p.fig)
            checks = verify(pdf, height)
            dest = OUTPUT / pdf.name
            pdf.replace(dest)
            png = PREVIEWS / f"{stem}.png"
            subprocess.run(
                ["pdftoppm", "-r", "300", "-singlefile", "-png", str(dest), str(png.with_suffix(""))],
                check=True,
            )
            with Image.open(png) as img:
                checks["preview_pixels"] = img.size
            print(f"{stem}: OK {checks}")


if __name__ == "__main__":
    main()
