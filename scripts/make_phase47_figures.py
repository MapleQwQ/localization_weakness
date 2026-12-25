"""Build and verify Round 2 (Phase 47) Figure 1:
- Highlights the L0-L3 region with a subtle warm tint on DeepSeek and Llama-3.1
  and replaces the overly broad 'AlphaEdit favors middle layers' callout with
  the exact empirical observation 'Low AlphaEdit scores at L0-3', while keeping
  'Similar layer rankings' on Qwen3.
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
    MID,
    MODELS,
    OUTPUT,
    P37_REPORT,
    REF,
    ROME,
    SLATE,
    Page,
    read,
    verify,
)

PREVIEWS = Path("/tmp/p47_figs")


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

        # Subtle highlight of L0-L3 on DeepSeek and Llama-3.1 where AlphaEdit drops sharply
        if model in ("deepseek-llm-7b-base", "llama3.1"):
            ax.axvspan(-0.5, 3.5, color="#FDEEE7", alpha=0.75, zorder=0)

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

        if model == "deepseek-llm-7b-base":
            p.text(left + 51, 92.0, "Low AlphaEdit scores at L0–3", 7.5, AE, narrow=True)
            p.text(left + 51, 101.2, "ROME peaks at L2", 7.5, ROME, narrow=True)
        elif model == "llama3.1":
            p.text(left + 68, 92.0, "Low AlphaEdit scores at L0–3", 7.5, AE, narrow=True)
            p.text(left + 68, 101.2, "ROME favors early layers", 7.5, ROME, narrow=True)
        elif model == "qwen3-8B":
            p.text(left + 54, 96.5, "Similar layer rankings", 7.5, SLATE, narrow=True)

    p.text(MID, 126.5, "Transformer Layer Index ℓ", 8.5)
    return p, 132


def main():
    p37 = read(P37_REPORT)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        p, height = fig1_empirical_curves(p37)
        pdf = Path(tmp) / "fig1_empirical_curves.pdf"
        p.fig.savefig(pdf, metadata={"CreationDate": None})
        plt.close(p.fig)
        checks = verify(pdf, height)
        dest = OUTPUT / pdf.name
        pdf.replace(dest)
        png = PREVIEWS / "fig1_empirical_curves.png"
        subprocess.run(
            ["pdftoppm", "-r", "300", "-singlefile", "-png", str(dest), str(png.with_suffix(""))],
            check=True,
        )
        with Image.open(png) as img:
            checks["preview_pixels"] = img.size
        print(f"fig1_empirical_curves: OK {checks}")


if __name__ == "__main__":
    main()
