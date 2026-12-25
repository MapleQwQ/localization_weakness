"""Build and verify Phase 46 updated Figures 1 and 3:
- Figure 1 (`fig1_empirical_curves.pdf`): full descriptive callouts
  ("AlphaEdit favors middle layers", "ROME favors early layers", "Similar layer rankings")
  placed cleanly in open whitespace with zero curve occlusion.
- Figure 3 (`fig3_oprank_framework.pdf`): replaces "0 s/req online" with
  "Reuse L1 without online selection" to avoid suggesting zero total edit time.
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
    DYNAMIC,
    GREEN,
    INK,
    MID,
    MODELS,
    OUTPUT,
    P36_REPORT,
    P37_REPORT,
    REF,
    ROME,
    RULE,
    SLATE,
    STATIC,
    VIOLET,
    Page,
    framework_data,
    read,
    verify,
)

PREVIEWS = Path("/tmp/p46_figs")


def fig1_empirical_curves(p37):
    e = p37["cohorts"]["combined_100"]
    p = Page(132)
    styles = {"rome": (ROME, "-", "o"), "alphaedit": (AE, (0, (3, 1.5)), "s")}
    p.line(22, 7, 39, 7, ROME, 1.35)
    p.text(43, 7, "ROME (solid)", ha="left")
    p.line(110, 7, 127, 7, AE, 1.35, ls=styles["alphaedit"][1])
    p.text(131, 7, "Single-Layer AlphaEdit (dashed)", ha="left")
    p.dot(279, 7, "o", ROME)
    p.dot(288, 7, "s", AE)
    p.text(295, 7, "Fixed preset", ha="left")
    p.rect(374, 3.5, 10, 7, ROME, alpha=0.17)
    p.rect(384, 3.5, 10, 7, AE, alpha=0.17)
    p.text(399, 7, "±1 SE", ha="left")

    for i, (model, title) in enumerate(MODELS.items()):
        q = e["finding3"]["quarters"][model]
        bands = q["layers"]
        depth = max(bands["Late"]) + 1
        xs = np.arange(depth)
        left, w = 36 + i * 140, 131
        ax = p.axes(left, 30, w, 77)
        p.title(left + w / 2, 21, title)
        ax.set(xlim=(-0.5, depth - 0.5), ylim=(0, 1))
        ax.grid(axis="y")
        ax.set_xticks([*range(0, depth, round(depth / 4)), depth - 1])
        ax.set_yticks(np.linspace(0, 1, 5), ["0.0", "0.25", "0.50", "0.75", "1.00"])
        ax.tick_params(axis="y", labelleft=i == 0, labelsize=7.5)
        if i == 0:
            ax.set_ylabel("Harmonic Score H", labelpad=2, fontsize=8.5)
        cuts = [indices[0] - 0.5 for indices in bands.values() if indices[0]]
        for cut in cuts:
            ax.axvline(cut, color=REF, lw=0.8, alpha=0.55, ls=(0, (1.3, 2.3)))
        for name, indices in bands.items():
            ax.text(
                np.mean(indices),
                0.915,
                name,
                ha="center",
                va="center",
                fontsize=7.5,
                color=SLATE,
            )
        for editor, (color, ls, symbol) in styles.items():
            key = f"{model}/{editor}"
            curve = e["finding3"]["curves"][key]
            mean, se = (np.asarray(curve[k])[:, 4] for k in ("mean", "se"))
            fixed = e["finding1"]["panels"][key]["fixed_layer"]
            ax.fill_between(xs, mean - se, mean + se, color=color, lw=0, alpha=0.17)
            ax.plot(xs, mean, color=color, lw=1.35, ls=ls, zorder=4)
            ax.plot(
                fixed,
                mean[fixed],
                symbol,
                ms=4.6,
                mfc=color,
                mec="white",
                mew=0.8,
                zorder=6,
            )

        # Place full non-abbreviated phrases strictly in open whitespace below the curves
        if model == "deepseek-llm-7b-base":
            p.text(left + 53, 82.4, "AlphaEdit favors", 7.5, AE, narrow=True)
            p.text(left + 53, 91.8, "middle layers", 7.5, AE, narrow=True)
            p.text(left + 53, 101.2, "ROME favors early layers", 7.5, ROME, narrow=True)
        elif model == "llama3.1":
            p.text(left + 68, 91.8, "AlphaEdit favors middle layers", 7.5, AE, narrow=True)
            p.text(left + 68, 101.2, "ROME favors early layers", 7.5, ROME, narrow=True)
        elif model == "qwen3-8B":
            p.text(left + 54, 96.5, "Similar layer rankings", 7.5, SLATE, narrow=True)

    p.text(MID, 126.5, "Transformer Layer Index ℓ", 8.5)
    return p, 132


def fig3_oprank_framework():
    d = framework_data()
    n, winner, pick = d["bank_size"], d["static"], d["dynamic"]
    height = 228
    p = Page(height)
    blue, mint, purple, amber = "#2368A2", "#087F73", DYNAMIC, "#B3521E"

    def step(x, y, number, label, color):
        p.dot(x, y, "o", color, size=10.5, stroke=0)
        p.text(x, y, str(number), 8.2, "white")
        p.text(x + 8.5, y, label, 8.2, color, ha="left", bold=True, narrow=True)

    for x, w, bg, edge, heading, ink in [
        (1, 152, "#F7FAFD", "#A3BED9", "(a) Update-Rule Layer Scoring", blue),
        (161, 152, "white", "#CBD5E1", "(b) Layer Selection", INK),
        (321, 131.54, "#FEFAF6", "#E2B17D", "(c) Knowledge Editing", amber),
    ]:
        p.box(x, 2, w, 204, bg, edge, 4)
        p.title(x + w / 2, 10.5, heading, ink, narrow=True)
        p.line(x, 18.5, x + w, 18.5, edge, 0.6)

    step(13, 30, 1, "Editor update rule", blue)
    p.box(8, 39, 92, 16, "white", "#A3BED9", 3)
    p.text(54, 47, "Frozen LLM keys", 7.8, INK, narrow=True)
    p.box(8, 58, 92, 28, "white", "#A3BED9", 3)
    p.text(54, 66, "ROME: inv.-cov. scaled", 7.5, ROME, narrow=True)
    p.text(54, 78, "AlphaEdit: null-space proj.", 7.5, AE, narrow=True)
    p.arrow(102, 47, 110, 47, blue)
    p.equation(131, 47, r"$\mathbf{k}_\ell(q)$", 40, 15, blue, size=10.8)
    p.arrow(102, 72, 110, 72, blue)
    p.equation(131, 72, r"$\mathbf{d}_\ell(x)$", 40, 15, blue, size=10.8)

    p.box(8, 90, 138, 19, "#EDF4FB", "#A3BED9", 3)
    p.equation(
        77,
        99.5,
        r"$g_\ell(q\mid x)=\mathbf{d}_\ell(x)^{\top}\mathbf{k}_\ell(q)$",
        136,
        16,
        INK,
        size=10.8,
    )

    step(13, 120, 2, "Transfer & Spillover", blue)
    for x, symbol, label, color in [
        (42, r"$T_\ell\,\uparrow$", "Same subject", mint),
        (112, r"$B_\ell\,\downarrow$", "Other subjects", "#AD4B42"),
    ]:
        p.box(x - 34, 129, 68, 28, "white", "#C8D8E8", 3)
        p.equation(x, 138, symbol, 34, 13, color, size=10.8)
        p.text(x, 150, label, 7.8, INK, narrow=True)

    step(13, 169, 3, "Layer ranking", blue)
    p.box(8, 179, 138, 20, "#EAF2FA", "#A3BED9", 3)
    p.equation(
        77, 189, r"$S_\ell=\tilde R_\ell(T)+\tilde R_\ell(-B)$", 134, 16, blue, size=10.8
    )

    p.arrow(153, 66, 165, 66, mint, lw=1.05)
    p.arrow(153, 157, 165, 157, purple, lw=0.75, linestyle="--")

    # Panel (b): OpRank-Static
    p.box(166, 24, 142, 92, GREEN, STATIC, 3, lw=1.0)
    step(176, 35, 4, "OpRank-Static", mint)
    p.text(303, 35, "Offline", 7.6, mint, ha="right", bold=True)
    p.text(237, 48, f"{n} unlabeled prompts (offline)", 7.8, INK, narrow=True)
    p.text(237, 58.5, f"Each vs. other {n - 1} prompts", 7.6, SLATE, narrow=True)
    votes = d["votes"]
    p.text(182, 78, "Votes", 7.8, mint, narrow=True)
    p.line(198, 84, 299, 84, REF)
    for j, (layer, count) in enumerate(votes.items()):
        x = 208 + 20 * j
        h = 16 * count / votes[winner]
        best = layer == winner
        col = mint if best else SLATE
        p.rect(x - 7.5, 84 - h, 15, h, mint if best else "#8DA4B3")
        if best:
            p.text(x, 84 - h / 2, str(count), 8.2, "white", bold=True)
        else:
            p.text(x, 79 - h, str(count), 7.8, col)
        p.text(x, 90.5, f"L{layer}", 7.5, col)
    p.box(168, 97, 138, 16, "#DCEFE9", "#DCEFE9", 2)
    p.text(237, 105, f"Reuse L{winner} without online selection", 7.6, mint, bold=True, narrow=True)

    # Panel (b): Dynamic OpRank
    p.box(166, 123, 142, 77, VIOLET, "#C5B8D2", 3, lw=0.7)
    p.text(172, 132, "Dynamic OpRank", 8.0, purple, ha="left", bold=True, narrow=True)
    p.text(303, 132, "Per request", 7.5, purple, ha="right")
    p.text(237, 142.5, f"Per request vs. all {n} prompts", 7.6, SLATE, narrow=True)
    origin, span = 190, 82
    p.line(origin, 179, origin + span, 179, REF)
    for tick in (0, 2):
        x = origin + span * tick / 2
        p.line(x, 149, x, 179, "#C5B8D2", zorder=1)
        p.text(x, 185, str(tick), 7.5, SLATE)
    p.text(origin + span / 2, 185, "Score S", 7.8, SLATE)
    for j, (layer, score) in enumerate(d["top_scores"].items()):
        y = 153 + j * 10
        best = layer == pick
        col = purple if best else SLATE
        p.text(179, y, f"L{layer}", 7.5, col)
        p.rect(origin, y - 2.8, span * score / 2, 5.6, purple if best else "#AA9ABA")
        p.text(303, y, f"{score:.2f}", 8.0 if best else 7.6, col, ha="right", bold=best)
    p.text(237, 194, f"Select layer L{pick} for this request", 7.6, purple, narrow=True)

    p.arrow(308, 70, 326, 98, mint, lw=1.05)
    p.arrow(308, 158, 326, 114, purple, lw=0.75, linestyle="--")

    # Panel (c): Final Knowledge Editing
    step(334, 34, 5, "Rank-one update", amber)
    p.box(327, 45, 119.5, 32, "white", "#E2B17D", 3)
    p.text(386.75, 54, f"“{d['prompt']}”", 7.6, INK, narrow=True)
    p.text(386.75, 68, f"Target y* = “{d['target']}”", 7.8, amber, bold=True, narrow=True)
    p.arrow(386.75, 77, 386.75, 89, amber)

    p.box(327, 90, 119.5, 29, "#FBF2E9", "#E2B17D", 3)
    p.text(386.75, 99, "Chosen layer", 7.8, amber, bold=True)
    p.text(386.75, 110.5, "Optimize value vector", 7.6, INK, narrow=True)
    p.arrow(386.75, 119, 386.75, 130, amber)

    p.box(327, 131, 119.5, 42, "white", "#E2B17D", 3)
    gx, gy = 342, 136
    for r in range(4):
        for c in range(4):
            p.rect(gx + c * 4.5, gy + r * 4.5, 3.8, 3.8, "#93A8BD" if (r + c) % 2 else "#B3C2D1")
    p.text(367, 145, "+", 9, INK, bold=True)
    for r in range(4):
        p.rect(376, gy + r * 4.5, 4.0, 3.8, "#E07A48" if r % 2 else "#F0A57D")
    p.text(388, 145, "×", 8.5, INK, bold=True)
    for c in range(4):
        p.rect(397 + c * 4.5, gy + 7, 3.8, 4.0, "#4B83B8" if c % 2 else "#83AED6")
    p.equation(
        386.75, 164, r"$W'_\ell=W_\ell+\mathbf{v}_\ell\mathbf{d}_\ell^{\top}$", 116, 15, INK, size=10.8
    )

    p.arrow(386.75, 173, 386.75, 183, amber)
    p.box(345, 184, 83.5, 16, "#F6E4D1", "#E2B17D", 6)
    p.text(386.75, 192, "Edited LLM", 8.0, amber, bold=True)

    ly = 217
    items = [
        (36, r"$\mathbf{k}_\ell(q)$", "Query key", blue),
        (140, r"$\mathbf{d}_\ell(x)$", "Editor vector", blue),
        (254, r"$g_\ell(q\mid x)$", "Editor response", INK),
        (368, r"$\mathbf{v}_\ell$", "Fitted update vector", amber),
    ]
    for cx, sym, desc, col in items:
        p.equation(cx - 22, ly, sym, 48, 15, col, size=10.8)
        p.text(cx + 4, ly, desc, 7.8, SLATE, ha="left", narrow=True)

    return p, height


def main():
    p37 = read(P37_REPORT)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("fig1_empirical_curves", lambda: fig1_empirical_curves(p37)),
        ("fig3_oprank_framework", fig3_oprank_framework),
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
