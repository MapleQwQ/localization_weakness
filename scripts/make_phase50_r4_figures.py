"""Build and verify Phase 50 Round 4 Figure 3 (`fig3_mechanism_interventions.pdf`):
- Panel (a): Controlled L1 real-edit intervention (30 scan requests) with clear
  two-line Fit / Operator x-axis labels.
- Panel (b): Native single-layer AlphaEdit interventions across:
    * Frozen Scan LORO folds (DS, LL, QW, Macro; 30 folds / 300 request evaluations),
      showing T(10), P=I, T(1) bars plus Own(10) dashed line and Own(1) diamond (Delta=+.115).
    * Independent held-out CF-Conf 64 common subjects (384 total lam=1 edits: 192 T1 + 192 A1),
      showing T(10) and T(1) bars plus BOTH Own(10) dashed line and Own(1) diamond (Delta=+.120).
"""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from make_phase40_figures import (
    AE,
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
R3_SUMMARY = ROOT / "results/phase50_gpu/r3/analysis/phase50_r3_closure.json"
R4_SUMMARY = ROOT / "results/phase50_gpu/r4/analysis/phase50_r4_closure.json"
PREVIEWS = Path("/tmp/p50_r4_figs")


def fig3_mechanism_interventions(r1: dict, r2: dict, r3: dict, r4: dict):
    height = 160
    p = Page(height)

    # --- Panel (a): Controlled L1 Intervention (30 requests) ---
    ax_a = p.axes(33, 33, 174, 86)
    p.title(33 + 87, 10.5, "(a) Controlled L1 (30 Req.)", INK, narrow=True)

    p.rect(54, 19.0, 8.5, 6.2, ROME)
    p.text(66, 22.3, "Llama-3.1", 7.5, ROME, ha="left")
    p.rect(120, 19.0, 8.5, 6.2, STATIC)
    p.text(132, 22.3, "DeepSeek", 7.5, STATIC, ha="left")

    e2 = r1["exp2"]
    conds = ["RR", "AR", "RP", "AP", "AP_no_proj", "AP_lam1"]
    xlabels = ["R\nR-op", "A\nR-op", "R\nP-op", "A\nP-op", "AP\nP=I", "AP\nλ=1"]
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
                elinewidth=0.78,
                capsize=1.5,
                capthick=0.68,
                zorder=5,
            )

    ax_a.set_xlim(-0.55, 6.0)
    ax_a.set_ylim(0.0, 0.90)
    ax_a.set_xticks(xs, xlabels, fontsize=7.5)
    ax_a.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8], ["0.0", "0.2", "0.4", "0.6", "0.8"], fontsize=7.5)
    ax_a.set_ylabel("Harmonic Score H", labelpad=2, fontsize=8.0)
    ax_a.text(0.5, 0.845, "ROME op", ha="center", va="center", fontsize=7.5, color=ROME, weight="bold")
    ax_a.text(2.65, 0.845, "AE op", ha="center", va="center", fontsize=7.5, color=AE, weight="bold")
    ax_a.text(4.95, 0.845, "AP abl.", ha="center", va="center", fontsize=7.5, color=SLATE, weight="bold")
    p.text(33 + 87, 150.5, "Fit (top) / Operator (bottom) at Layer 1", 7.6, SLATE, narrow=True)

    # --- Panel (b): Native AlphaEdit LORO + Held-Out CF-64 ---
    ax_b = p.axes(240, 33, 210, 86)
    p.title(240 + 105, 10.5, "(b) Native AlphaEdit Interventions", INK, narrow=True)

    p.rect(225, 19.0, 7.2, 6.0, AE)
    p.text(234.5, 22.3, "T(10)", 7.5, AE, ha="left", narrow=True)
    p.rect(261, 19.0, 7.2, 6.0, "#9AA8B6")
    p.text(270.5, 22.3, "P=I", 7.5, SLATE, ha="left", narrow=True)
    p.rect(291, 19.0, 7.2, 6.0, STATIC)
    p.text(300.5, 22.3, "T(1)", 7.5, STATIC, ha="left", narrow=True)
    p.line(323, 22.3, 336, 22.3, INK, 1.25, ls=(0, (2.5, 1.5)))
    p.text(339, 22.3, "Own(10)", 7.5, INK, ha="left", narrow=True)
    p.dot(387, 22.3, "D", "#1E3A5F", size=3.6)
    p.text(393, 22.3, "Own(1)", 7.5, "#1E3A5F", ha="left", narrow=True)

    loro_groups = [
        ("DS", r2["models"]["deepseek-llm-7b-base"], r3["part_a1_fixed_fold"]["models"]["deepseek-llm-7b-base"]),
        ("LL", r2["models"]["llama3.1"], r3["part_a1_fixed_fold"]["models"]["llama3.1"]),
        ("QW", r2["models"]["qwen3-8B"], r3["part_a1_fixed_fold"]["models"]["qwen3-8B"]),
        ("Macro", r2["macro"], r3["part_a1_fixed_fold"]["macro"]),
    ]
    gx = np.array([0.0, 1.0, 2.0, 3.12, 4.30])
    bw = 0.24
    ax_b.grid(axis="y", zorder=0)
    ax_b.axvline(2.56, color=REF, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax_b.axvline(3.71, color=SLATE, lw=0.85, ls=(0, (3, 2)), zorder=1)

    for i, (_lbl, blk2, blk3) in enumerate(loro_groups):
        bars = [
            (-bw, blk2["T"], AE),
            (0.0, blk2["T_identity"], "#9AA8B6"),
            (bw, blk2["T_lam1"], STATIC),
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
                elinewidth=0.78,
                capsize=1.5,
                capthick=0.68,
                zorder=5,
            )
        own10 = blk3["A10"]["estimate"]
        own1 = blk3["A1"]["estimate"]
        ax_b.plot([gx[i] - 0.38, gx[i] + 0.38], [own10, own10], color=INK, lw=1.2, ls=(0, (2.5, 1.5)), zorder=6)
        ax_b.plot(gx[i], own1, marker="D", ms=3.8, color="#1E3A5F", mec="white", mew=0.55, zorder=7)

    # 5th group: Held-out CF-Conf 64 common subjects (T10, T1 + Own10 dashed + Own1 diamond!)
    cf64 = r4["cf64_same_lambda"]["macro"]
    for shift, key, col in [(-0.15, "T10", AE), (0.15, "T1", STATIC)]:
        est = cf64[key]["estimate"]
        lo, hi = cf64[key]["ci95"]
        ax_b.bar(gx[4] + shift, est, width=0.26, color=col, edgecolor="white", lw=0.5, zorder=3)
        ax_b.errorbar(
            gx[4] + shift,
            est,
            yerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
            fmt="none",
            ecolor=INK,
            elinewidth=0.78,
            capsize=1.5,
            capthick=0.68,
            zorder=5,
        )
    ax_b.plot([gx[4] - 0.34, gx[4] + 0.34], [cf64["A10"]["estimate"], cf64["A10"]["estimate"]], color=INK, lw=1.2, ls=(0, (2.5, 1.5)), zorder=6)
    ax_b.plot(gx[4], cf64["A1"]["estimate"], marker="D", ms=3.8, color="#1E3A5F", mec="white", mew=0.55, zorder=7)

    ax_b.set_xlim(-0.52, 4.82)
    ax_b.set_ylim(0.0, 0.90)
    ax_b.set_xticks(gx, ["DS\nLORO", "LL\nLORO", "QW\nLORO", "Macro\nLORO", "CF-64\nHeld-out"], fontsize=7.5)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8], ["0.0", "0.2", "0.4", "0.6", "0.8"], fontsize=7.5)
    ax_b.set_ylabel("Harmonic Score H", labelpad=2, fontsize=8.0)

    ax_b.text(1.00, 0.845, "Scan LORO (per model)", ha="center", va="center", fontsize=7.5, color=SLATE, weight="bold")
    ax_b.text(3.12, 0.845, "Δ=+.115", ha="center", va="center", fontsize=7.5, color="#1E3A5F", weight="bold")
    ax_b.text(4.30, 0.845, "Δ=+.120", ha="center", va="center", fontsize=7.5, color="#1E3A5F", weight="bold")
    p.text(240 + 105, 150.5, "Frozen ROME Transfer Layers vs. AE Own (95% CI)", 7.6, SLATE, narrow=True)

    return p, height


def main():
    r1 = read(R1_SUMMARY)
    r2 = read(R2_SUMMARY)
    r3 = read(R3_SUMMARY)
    r4 = read(R4_SUMMARY)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    p, height = fig3_mechanism_interventions(r1, r2, r3, r4)
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        pdf = Path(tmp) / "fig3_mechanism_interventions.pdf"
        p.fig.savefig(pdf, metadata={"CreationDate": None})
        plt.close(p.fig)
        checks = verify(pdf, height)
        dest = OUTPUT / pdf.name
        pdf.replace(dest)
        png = PREVIEWS / "fig3_mechanism_interventions.png"
        subprocess.run(
            ["pdftoppm", "-r", "300", "-singlefile", "-png", str(dest), str(png.with_suffix(""))],
            check=True,
        )
        with Image.open(png) as img:
            checks["preview_pixels"] = img.size
        print(f"fig3_mechanism_interventions: OK {checks}")


if __name__ == "__main__":
    main()
