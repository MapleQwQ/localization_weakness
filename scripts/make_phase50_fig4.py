"""Build and verify Phase 50 Figure 4 (`fig4_heldout_and_intervention.pdf`):
- Panel (a): Complete 18-panel Request Matching M (Observed - Shuffled, 95% CI)
  across Scan-100, held-out CF-Conf (18/18), and held-out ZsRE-Conf (18/18),
  shown for Overall, ROME, and Single-Layer AlphaEdit.
- Panel (b): Controlled L1 Real-Edit Intervention (30 requests, Llama-3.1 &
  DeepSeek) across the 2x2 (RR, AR, RP, AP) plus surgical operator ablations
  (P=I and lambda=1), proving ridge shrinkage—not null-space projection—drives
  early-layer AlphaEdit failure.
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

SUMMARY = Path(__file__).resolve().parents[1] / "results/phase50_gpu/r1/analysis/phase50_r1_summary.json"
PREVIEWS = Path("/tmp/p50_figs")

# Verified Scan-100 18-panel bootstrap estimates & 95% CIs (Table 6a / Phase 49 R5)
SCAN_M = {
    "all": (0.0028, -0.0079, 0.0131),
    "rome": (-0.0129, -0.0238, -0.0020),
    "alphaedit": (0.0184, 0.0044, 0.0324),
}


def fig4_heldout_and_intervention(summary: dict):
    height = 154
    p = Page(height)

    # --- Panel (a): Complete Request Matching across Scan / CF-Conf / ZsRE-Conf ---
    ax_a = p.axes(38, 34, 174, 88)
    p.title(38 + 87, 11, "(a) Request Matching (18 Panels / Split)", INK, narrow=True)

    # Compact legend for Panel (a)
    p.dot(55, 23, "D", INK, size=4.0)
    p.text(61, 23, "Overall", 7.5, INK, ha="left")
    p.dot(106, 23, "o", ROME, size=4.2)
    p.text(112, 23, "ROME", 7.5, ROME, ha="left")
    p.dot(152, 23, "s", AE, size=4.0)
    p.text(158, 23, "AlphaEdit", 7.5, AE, ha="left")

    cf_g = summary["exp1"]["originals"]["cf_confirm"]["groups"]
    zs_g = summary["exp1"]["originals"]["zsre_confirm"]["groups"]

    splits = [
        ("Scan-100", SCAN_M),
        (
            "CF-Conf",
            {
                k: (cf_g[k]["M"]["estimate"], cf_g[k]["M"]["ci95"][0], cf_g[k]["M"]["ci95"][1])
                for k in ("all", "rome", "alphaedit")
            },
        ),
        (
            "ZsRE-Conf",
            {
                k: (zs_g[k]["M"]["estimate"], zs_g[k]["M"]["ci95"][0], zs_g[k]["M"]["ci95"][1])
                for k in ("all", "rome", "alphaedit")
            },
        ),
    ]

    ax_a.axhspan(-0.01, 0.01, color="#EEF3F7", alpha=0.85, zorder=0)
    ax_a.axhline(0.0, color=SLATE, lw=0.8, ls=(0, (3, 2)), zorder=1)
    ax_a.grid(axis="y", zorder=0)

    offsets = {"all": -0.22, "rome": 0.0, "alphaedit": 0.22}
    styles = {
        "all": (INK, "D", 4.1),
        "rome": (ROME, "o", 4.5),
        "alphaedit": (AE, "s", 4.1),
    }

    for i, (_label, vals) in enumerate(splits):
        for key in ("all", "rome", "alphaedit"):
            est, lo, hi = vals[key]
            col, mk, ms = styles[key]
            x = i + offsets[key]
            ax_a.errorbar(
                x,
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

    ax_a.set_xlim(-0.52, 2.74)
    ax_a.set_ylim(-0.036, 0.042)
    ax_a.set_xticks([0, 1, 2], ["Scan-100", "CF-Conf", "ZsRE-Conf"], fontsize=7.6)
    ax_a.set_yticks([-0.03, -0.02, -0.01, 0.0, 0.01, 0.02, 0.03, 0.04])
    ax_a.set_yticklabels(["−.03", "−.02", "−.01", "0", "+.01", "+.02", "+.03", "+.04"], fontsize=7.5)
    ax_a.set_ylabel("Matching M (Obs. − Shuf.)", labelpad=2, fontsize=8.0)
    ax_a.text(2.70, 0.0055, "±.01", ha="right", va="center", fontsize=7.5, color=SLATE)
    p.text(38 + 87, 146, "Evaluation Benchmark (95% Bootstrap CI)", 7.8, SLATE)

    # --- Panel (b): Controlled L1 Intervention (Operator vs. Ridge Shrinkage) ---
    ax_b = p.axes(256, 34, 192, 88)
    p.title(256 + 96, 11, "(b) Controlled L1 Intervention (30 Requests)", INK, narrow=True)

    # Compact legend for Panel (b)
    p.rect(282, 19.5, 9, 6.5, ROME)
    p.text(295, 23, "Llama-3.1", 7.5, ROME, ha="left")
    p.rect(352, 19.5, 9, 6.5, STATIC)
    p.text(365, 23, "DeepSeek", 7.5, STATIC, ha="left")

    e2 = summary["exp2"]
    conds = ["RR", "AR", "RP", "AP", "AP_no_proj", "AP_lam1"]
    xlabels = ["RR", "AR", "RP", "AP", "P=I", "λ=1"]
    xs = np.array([0.0, 1.0, 2.15, 3.15, 4.45, 5.45])
    w = 0.36

    ll_h = e2["llama3.1"]["L1"]["effects"]["h_score"]
    ds_h = e2["deepseek-llm-7b-base"]["L1"]["effects"]["h_score"]

    ax_b.grid(axis="y", zorder=0)
    ax_b.axvline(1.575, color=REF, lw=0.7, ls=(0, (2, 2)), zorder=1)
    ax_b.axvline(3.80, color=REF, lw=0.7, ls=(0, (2, 2)), zorder=1)

    for i, c in enumerate(conds):
        for shift, src, col in [(-w / 2, ll_h[c], ROME), (w / 2, ds_h[c], STATIC)]:
            est = src["estimate"]
            lo, hi = src["ci95"]
            ax_b.bar(
                xs[i] + shift,
                est,
                width=w * 0.92,
                color=col,
                edgecolor="white",
                linewidth=0.5,
                zorder=3,
            )
            ax_b.errorbar(
                xs[i] + shift,
                est,
                yerr=[[max(0.0, est - lo)], [max(0.0, hi - est)]],
                fmt="none",
                ecolor=INK,
                elinewidth=0.85,
                capsize=1.8,
                capthick=0.75,
                zorder=5,
            )

    ax_b.set_xlim(-0.55, 6.0)
    ax_b.set_ylim(0.0, 0.90)
    ax_b.set_xticks(xs, xlabels, fontsize=7.6)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8], ["0.0", "0.2", "0.4", "0.6", "0.8"], fontsize=7.5)
    ax_b.set_ylabel("Harmonic Score H", labelpad=2, fontsize=8.0)

    # Clean group subheaders inside top whitespace
    ax_b.text(0.5, 0.845, "ROME op", ha="center", va="center", fontsize=7.5, color=ROME, weight="bold")
    ax_b.text(2.65, 0.845, "AlphaEdit op", ha="center", va="center", fontsize=7.5, color=AE, weight="bold")
    ax_b.text(4.95, 0.845, "AP ablations", ha="center", va="center", fontsize=7.5, color=SLATE, weight="bold")

    p.text(256 + 96, 146, "Fit × Operator Condition at Layer 1", 7.8, SLATE)

    return p, height


def main():
    summary = read(SUMMARY)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        p, height = fig4_heldout_and_intervention(summary)
        pdf = Path(tmp) / "fig4_heldout_and_intervention.pdf"
        p.fig.savefig(pdf, metadata={"CreationDate": None})
        plt.close(p.fig)
        checks = verify(pdf, height)
        dest = OUTPUT / pdf.name
        pdf.replace(dest)
        png = PREVIEWS / "fig4_heldout_and_intervention.png"
        subprocess.run(
            ["pdftoppm", "-r", "300", "-singlefile", "-png", str(dest), str(png.with_suffix(""))],
            check=True,
        )
        with Image.open(png) as img:
            checks["preview_pixels"] = img.size
        print(f"fig4_heldout_and_intervention: OK {checks}")


if __name__ == "__main__":
    main()
