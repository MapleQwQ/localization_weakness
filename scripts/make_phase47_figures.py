"""Build and verify Phase 49 Figure 1:
- Clean, uncluttered three-panel layer curves (no competing Early/Mid/Late dividers)
- Clear warm highlight + dashed boundary at L3/L4 on DeepSeek and Llama-3.1 where
  ROME and single-layer AlphaEdit diverge sharply
- Symmetric quantitative cross-editor Spearman rank correlation (rho) in all three panels.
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
    MID,
    MODELS,
    OUTPUT,
    P37_REPORT,
    ROME,
    SLATE,
    Page,
    read,
    verify,
)

PREVIEWS = Path("/tmp/p49_figs")
RHO_LABELS = {
    "deepseek-llm-7b-base": "ρ = +.518",
    "llama3.1": "ρ = −.051",
    "qwen3-8B": "ρ = +.862",
}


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
        left, w = 36 + i * 141, 126
        ax = p.axes(left, 30, w, 77)
        p.title(left + w / 2, 21, title)
        ax.set(xlim=(-0.5, depth - 0.5), ylim=(0, 1))
        ax.grid(axis="y")
        xticks_map = {30: [0, 7, 15, 22, 29], 32: [0, 8, 16, 24, 31], 36: [0, 9, 18, 27, 35]}
        ax.set_xticks(xticks_map[depth])
        ax.set_yticks(np.linspace(0, 1, 5), ["0.0", "0.25", "0.50", "0.75", "1.00"])
        ax.tick_params(axis="y", labelleft=i == 0, labelsize=7.5)
        if i == 0:
            ax.set_ylabel("Harmonic Score H", labelpad=2, fontsize=8.5)

        # Clean highlight of layers 0-3 with clear vertical boundary at L3/L4
        if model in ("deepseek-llm-7b-base", "llama3.1"):
            ax.axvspan(-0.5, 3.5, color="#FBE3D7", alpha=0.68, zorder=0)
            ax.axvline(3.5, color=AE, lw=0.75, alpha=0.65, ls=(0, (2.2, 2.0)), zorder=1)
            ax.text(4.3, 0.915, "L0–3", ha="left", va="center", fontsize=7.5, color=AE, weight="bold")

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

        # Symmetric quantitative rank-correlation badge in clean upper-right space
        ax.text(
            depth - 1.2,
            0.915,
            RHO_LABELS[model],
            ha="right",
            va="center",
            fontsize=7.6,
            color=INK if model == "llama3.1" else SLATE,
            weight="bold" if model == "llama3.1" else "normal",
        )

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
