"""Build and audit Phase 37 Combined-100 empirical figures (Figures 1, 2, and App. Fig. 6).

Preserves Figure 3 unchanged (verifies SHA-256) and leaves evaluation figures (4, 5, 7) untouched.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.textpath import TextToPath
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
P36_REPORT = ROOT / "results/phase36_deepseek_paper/phase36_master_report.json"
P37_REPORT = ROOT / "results/phase37_empirical_expansion/phase37_emp100_report.json"
OUTPUT = ROOT / "paper_ACL/figures"
PREVIEWS = Path("/tmp/p38_figs")
WIDTH_PT = 453.54
WIDTH_IN = WIDTH_PT / 72.0
MID = WIDTH_PT / 2
MODELS = {
    "deepseek-llm-7b-base": "DeepSeek-LLM-7B-Base",
    "llama3.1": "Llama-3.1-8B-Instruct",
    "qwen3-8B": "Qwen3-8B",
}
INK, SLATE, RULE, PALE = "#233142", "#536476", "#D8E0E7", "#F3F6F8"
ROME, AE, REF = "#2368A2", "#C75B27", "#697786"
STATIC, GREEN, DYNAMIC, VIOLET = "#087F73", "#EDF7F4", "#765393", "#FAF8FB"
DASH = (0, (3, 2))
FIG3_SHA = "9a265cb9af51b81f48e979cf503d108e2f84b6e73ff46b695129b94260c52cd7"

for path in font_manager.findSystemFonts():
    if Path(path).name in {"DejaVuSansCondensed.ttf", "DejaVuSansCondensed-Bold.ttf"}:
        font_manager.fontManager.addfont(path)

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "pdf.use14corefonts": False,
        "savefig.bbox": None,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "axes.edgecolor": SLATE,
        "axes.labelcolor": INK,
        "axes.axisbelow": True,
        "text.color": INK,
        "xtick.color": SLATE,
        "ytick.color": INK,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 8,
        "grid.color": RULE,
        "grid.linewidth": 0.5,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.pad": 2,
        "ytick.major.pad": 3,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "path.simplify": False,
    }
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def decimal(x, places=3, signed=False):
    s = format(x, ("+" if signed else "") + f".{places}f")
    return re.sub(r"^([+-]?)0\.", r"\1.", s).replace("-", "−")


class Page:
    """Use physical layout for annotations and ordinary data axes for plots."""

    def __init__(self, height):
        self.height = height
        self.fig = plt.figure(figsize=(WIDTH_IN, height / 72))
        self.canvas = self.axes(0, 0, WIDTH_PT, height)
        self.canvas.set(xlim=(0, WIDTH_PT), ylim=(height, 0))
        self.canvas.set_axis_off()

    def axes(self, x, y, w, h):
        return self.fig.add_axes(
            [x / WIDTH_PT, 1 - (y + h) / self.height, w / WIDTH_PT, h / self.height]
        )

    def text(
        self, x, y, s, size=8, color=INK, *, bold=False, ha="center", narrow=False, **kw
    ):
        assert size >= 7.5
        return self.fig.text(
            x / WIDTH_PT,
            1 - y / self.height,
            s,
            ha=ha,
            va="center",
            fontsize=size,
            color=color,
            weight="bold" if bold else "normal",
            stretch="condensed" if narrow else "normal",
            **kw,
        )

    def inline(self, x, y, parts, size=8.25, color=INK, bold=False, narrow=False):
        runs = []
        for part in parts:
            mark = part[0] if part[0] in "_^~@*¯" else None
            text = part[1:] if mark else part
            pt = 7.5 if mark in ("_", "^") else size
            heavy = bold or mark == "*"
            prop = font_manager.FontProperties(
                size=pt,
                weight="bold" if heavy else "normal",
                stretch="condensed" if narrow else "normal",
            )
            w = TextToPath().get_text_width_height_descent(text, prop, False)[0]
            runs.append((text, mark, pt, heavy, w + 0.32))
        x -= sum(run[-1] for run in runs) / 2
        for text, mark, pt, heavy, w in runs:
            dy = {"_": 2.25, "^": -3}.get(mark, 0)
            self.text(x, y + dy, text, pt, color, bold=heavy, ha="left", narrow=narrow)
            if mark == "¯":
                self.line(
                    x + 0.4, y - pt * 0.51, x + w - 0.6, y - pt * 0.51, color, 0.6
                )
            if mark in ("@", "~"):
                u = np.linspace(0, 1, 17)
                accent = (
                    abs(u - 0.5) * 2 - 1
                    if mark == "@"
                    else -0.55 * np.sin(u * 2 * np.pi)
                )
                self.canvas.plot(
                    x + w * u,
                    y - pt * 0.49 - (0.9 if mark == "~" else 0.25) + accent,
                    lw=0.6,
                    color=color,
                )
            x += w

    def title(self, x, y, s, color=INK, **kw):
        self.text(x, y, s, 9, color, bold=True, **kw)

    def line(self, x, y, x2, y2, color=RULE, lw=0.5, **kw):
        self.canvas.plot(
            [x, x2], [y, y2], color=color, lw=lw, solid_capstyle="butt", **kw
        )

    def dot(self, x, y, shape, color, size=4.5, hollow=False, stroke=0.95):
        self.canvas.plot(
            x,
            y,
            marker=shape,
            color=color,
            ms=size,
            mew=stroke,
            mfc="white" if hollow else color,
            zorder=4,
        )

    def rect(self, x, y, w, h, color, **kw):
        self.canvas.add_patch(Rectangle((x, y), w, h, fc=color, lw=0, **kw))

    def box(self, x, y, w, h, color="white", edge=RULE, radius=2, **kw):
        self.canvas.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                fc=color,
                ec=edge,
                lw=0.65,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                **kw,
            )
        )

    def arrow(self, x, y, x2, y2, color=SLATE, **kw):
        self.canvas.add_patch(
            FancyArrowPatch(
                (x, y),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=7,
                lw=0.75,
                color=color,
                shrinkA=0,
                shrinkB=0,
                zorder=3,
                **kw,
            )
        )


def comparison_axis(p, left, top, width, height, rows, ticks):
    ax = p.axes(left, top, width, height)
    ax.set(xlim=(ticks[0], ticks[-1]), ylim=(len(rows) - 0.5, -0.5))
    ax.spines.left.set_visible(False)
    ax.tick_params(axis="y", length=0, pad=5)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(ticks, [decimal(t, 2, True) if t else "0" for t in ticks])
    ax.grid(axis="x")
    ax.axvline(0, color=SLATE, ls=DASH, lw=0.85)
    return ax


def empirical_curves(p37, p36):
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
    values = {}
    for i, (model, title) in enumerate(MODELS.items()):
        q = e["finding3"]["quarters"][model]
        bands = q["layers"]
        depth = max(bands["Late"]) + 1
        assert depth == p36["provenance"]["depths"][model]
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
                0.912,
                name,
                ha="center",
                va="center",
                fontsize=7.5,
                color=SLATE,
            )
        results = values[title] = {"depth": depth, "boundaries": cuts}
        for editor, (color, ls, symbol) in styles.items():
            key = f"{model}/{editor}"
            curve = e["finding3"]["curves"][key]
            assert e["finding3"]["metrics"][4] == "H"
            mean, se = (np.asarray(curve[k])[:, 4] for k in ("mean", "se"))
            panel = e["finding1"]["panels"][key]
            fixed = panel["fixed_layer"]
            assert fixed == p36["provenance"]["fixed"][editor]
            np.testing.assert_allclose(mean[fixed], panel["means"]["Fixed"]["H"])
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
            means = q["means"][editor]
            for name, indices in bands.items():
                np.testing.assert_allclose(mean[indices].mean(), means[name])
            diff = means["Early"] - means["Middle"]
            results[editor] = {
                "mean": mean.tolist(),
                "se": se.tolist(),
                "n": q["interactions"]["Early-Middle"]["n"],
                "fixed": fixed,
                "fixed_H": float(mean[fixed]),
                "early_minus_middle": float(diff),
            }
        if model == "deepseek-llm-7b-base":
            # Subtle callout in the lower whitespace for the L2 vs L7 crossover.
            p.text(
                left + 64,
                92.5,
                "L2/L7 reversal",
                7.8,
                SLATE,
                narrow=True,
                bbox={"fc": "white", "ec": "none", "pad": 0.6},
            )
            p.text(
                left + 64,
                101.8,
                "(ROME L2, AE L7)",
                7.5,
                SLATE,
                narrow=True,
                bbox={"fc": "white", "ec": "none", "pad": 0.4},
            )
        if model == "llama3.1":
            assert results["rome"]["early_minus_middle"] > 0
            assert results["alphaedit"]["early_minus_middle"] < 0
            for dx, y, label, color, pad in [
                (87.5, 83.2, "AlphaEdit favors", AE, -0.85),
                (87.5, 92.65, "middle layers", AE, 1.5),
                (66, 102.1, "ROME favors early layers", ROME, 0.3),
            ]:
                p.text(
                    left + dx,
                    y,
                    label,
                    8,
                    color,
                    narrow=True,
                    bbox={"fc": "white", "ec": "none", "pad": pad},
                )
    p.text(MID, 126.5, "Transformer Layer Index ℓ", 8.5)
    return p, values


LOCATORS = {
    "CT": ("ct", "o", ROME),
    "WilKE": ("wilke", "s", AE),
    "FiDAL-down@1": ("fidal", "^", DYNAMIC),
}


def swap_values(e):
    panels = {}
    for model in MODELS:
        for editor in ("rome", "alphaedit"):
            key = f"{model}/{editor}"
            methods = e["finding2"]["panels"][key]
            panels[key] = {m: methods[m]["global"]["H"]["ordinary"] for m in LOCATORS}
    return panels


def swap_decomposition(p37, p36):
    """Panel (a) preserved swap schematic; Panel (b) signed grouped bars by editor + Overall."""
    e = p37["cohorts"]["combined_100"]
    bd = e["finding2"]["breakdowns"]
    overall = bd["overall"]
    by_ed = bd["by_editor"]
    parts = e["finding2"]["summary"]["global/H"]["ordinary"]
    np.testing.assert_allclose(
        [overall["preference"], overall["matching"], overall["total"]],
        [parts["preference"], parts["matching"], parts["total"]],
        atol=1e-12,
        rtol=0,
    )

    p = Page(136)
    p.line(MID, 3, MID, 133)

    # ---- Left panel (a): Conditional Layer Swap schematic (preserved, centered vertically) ----
    y_off = 10
    p.title(113, 8, "(a) Conditional Layer Swap")
    for x, heading in [(29, "Request"), (80, "Original"), (181, "Permuted")]:
        p.text(x, 23 + y_off, heading, 8.5, SLATE)
    p.line(5, 31 + y_off, 221, 31 + y_off)
    layers = (2, 5, 2)
    permutation = (1, 0, 2)
    for i, src in enumerate(permutation):
        y = 42 + y_off + i * 19
        p.inline(29, y, ["r", f"_{i + 1}"], 8.5)
        p.inline(58, y, ["@ℓ", f"_{i + 1}"], 8.5)
        p.inline(199, y, ["@ℓ", f"_π({i + 1})"], 8.5)
        for x, layer in [(80, layers[i]), (166, layers[src])]:
            col = ROME if layer == 2 else DYNAMIC
            p.box(x - 12, y - 6, 24, 12, col, col, radius=6)
            p.text(x, y, f"L{layer}", 8, "white")
        start_y = 42 + y_off + 19 * src
        if src < i:
            p.line(95, start_y, 151, y, "white", 2.2, zorder=3)
        p.arrow(95, start_y, 151, y, ROME if layers[src] == 2 else DYNAMIC)
    p.line(5, 92 + y_off, 221, 92 + y_off)
    p.inline(113, 108 + y_off, ["Layer frequencies p", "_ℓ", " preserved"], 8)

    # ---- Right panel (b): Signed grouped horizontal bar chart ----
    right_mid = 342
    p.title(
        right_mid,
        8,
        "(b) Sources of Gain over Random",
        narrow=True,
    )
    # Compact legend
    p.rect(244, 18.5, 9, 6.5, ROME)
    p.text(256, 21.8, "Layer preference", 7.8, INK, ha="left")
    p.rect(342, 18.5, 9, 6.5, DYNAMIC)
    p.text(354, 21.8, "Request matching", 7.8, INK, ha="left")

    groups = [
        ("ROME", by_ed["rome"]),
        ("AlphaEdit", by_ed["alphaedit"]),
        ("Average", overall),
    ]
    ticks = [-0.03, 0.0, 0.03, 0.06, 0.09]
    left, width, top, height = 290, 154, 31, 73
    ax = p.axes(left, top, width, height)
    ax.set(xlim=(-0.038, 0.098), ylim=(2.55, -0.55))
    ax.spines.left.set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4, labelsize=7.8)
    ax.set_yticks([0, 1, 2], [g[0] for g in groups])
    ax.set_xticks(ticks, [decimal(t, 2, True) if t else "0" for t in ticks])
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x")
    ax.axvline(0, color=SLATE, ls=DASH, lw=0.85, zorder=2)
    ax.axhline(1.5, color=RULE, lw=0.65)

    bar_h = 0.30
    bar_off = 0.21
    for i, (_, rec) in enumerate(groups):
        pref = rec["preference"]
        match = rec["matching"]
        ax.barh(i - bar_off, pref, height=bar_h, color=ROME, zorder=3)
        ax.barh(i + bar_off, match, height=bar_h, color=DYNAMIC, zorder=3)
        for dy, val, col in [
            (-bar_off, pref, ROME),
            (bar_off, match, DYNAMIC),
        ]:
            txt = decimal(val, 3, True)
            if val >= 0:
                ax.text(
                    val + 0.0025,
                    i + dy,
                    txt,
                    ha="left",
                    va="center",
                    fontsize=7.5,
                    color=col,
                    weight="bold",
                )
            else:
                ax.text(
                    val - 0.0025,
                    i + dy,
                    txt,
                    ha="right",
                    va="center",
                    fontsize=7.5,
                    color=col,
                    weight="bold",
                )

    p.box(236, 119, 212, 13, GREEN, edge=GREEN)
    p.text(
        342,
        125.5,
        f"Shuffled layers keep {overall['retained_pct']:.1f}% of the average gain",
        7.8,
        STATIC,
        bold=False,
    )

    return p, {
        "n_requests": overall["n_requests"],
        "overall": overall,
        "rome": by_ed["rome"],
        "alphaedit": by_ed["alphaedit"],
    }


def swap_panels(p37, p36):
    e = p37["cohorts"]["combined_100"]
    panels = swap_values(e)
    deltas = np.array(
        [[panel[m]["matching"] for m in LOCATORS] for panel in panels.values()]
    )
    assert deltas.shape == (6, 3) and abs(deltas).max() < 0.055
    macro = float(deltas.mean())
    absolute = float(abs(deltas).mean())
    negative = int((deltas < 0).sum())
    np.testing.assert_allclose(
        macro,
        e["finding2"]["summary"]["global/H"]["ordinary"]["matching"],
        atol=1e-12,
        rtol=0,
    )
    p = Page(154)
    names = {
        "deepseek-llm-7b-base": "DeepSeek",
        "llama3.1": "Llama-3.1",
        "qwen3-8B": "Qwen3",
    }
    editors = {"rome": "ROME", "alphaedit": "AlphaEdit"}
    labels = [
        f"{names[m]} / {editors[e]}" for m, e in (key.split("/") for key in panels)
    ]
    ticks = np.arange(-3, 4) / 50  # -0.06 to +0.06
    left, width = 96, 345
    ax = comparison_axis(p, left, 20, width, 108, labels, ticks)
    for i in range(5):
        ax.axhline(i + 0.5, color=RULE, lw=0.6)
    ax.axvline(macro, color=STATIC, lw=1.25)
    for j, (method, (_, marker, col)) in enumerate(LOCATORS.items()):
        x = (10, 51, 105)[j]
        p.dot(x, 8, marker, col, 4.6)
        p.text(x + 7, 8, method.replace("-down@1", " (down@1)"), ha="left", bold=True)
        ax.plot(
            deltas[:, j],
            np.arange(len(labels)) + (j - 1) * 0.29,
            ls="none",
            marker=marker,
            ms=5.4,
            color=col,
            mec="white",
            mew=0.65,
            zorder=4,
        )
    mean_x = left + width * (macro - ticks[0]) / (ticks[-1] - ticks[0])
    p.box(210, 1.5, 240, 13, GREEN, edge=GREEN)
    p.text(
        330,
        8,
        f"Macro mean {decimal(macro, 4, True)} · |Δ| mean {decimal(absolute, 4)} · {negative}/{deltas.size} < 0",
        8.4,
        STATIC,
        bold=True,
    )
    p.line(mean_x, 14.5, mean_x, 20, STATIC, 1.25)
    p.text(
        left + width / 2,
        147.5,
        "Request matching ΔH = Observed − Permuted (100 requests, incl. self-assignment)",
        8.2,
    )
    return p, {
        "panels": panels,
        "macro_mean": macro,
        "mean_absolute": absolute,
        "negative": negative,
        "n": deltas.size,
    }


FIG3_RELABEL = {
    "(a) Pre-Target Scoring": "(a) Layer Scoring",
    "Editor-specific response": "Editor response",
}


def framework_phase38():
    """Redraw Figure 3 from the original generator with plainer labels.

    The recorded votes and scores are read by the original code; only the
    displayed wording changes.
    """
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location(
        "acl_oprank_figs", ROOT / "scripts/make_acl_oprank_figures.py"
    )
    m = importlib.util.module_from_spec(spec)
    sys.modules["acl_oprank_figs"] = m
    spec.loader.exec_module(m)
    original_text = m.Page.text

    def text(self, x, y, s, *args, **kw):
        if isinstance(s, str):
            if s.startswith("Reuse only layer index L"):
                s = f"Reuse layer {s.rsplit('L', 1)[1]} for future edits"
            s = FIG3_RELABEL.get(s, s)
        return original_text(self, x, y, s, *args, **kw)

    m.Page.text = text
    p, d = m.framework(None)
    return p, d


FIGURES = {
    1: ("fig1_empirical_curves", 132, empirical_curves),
    2: ("fig2_swap_decomposition", 136, swap_decomposition),
    3: ("fig3_oprank_framework", 222, "framework"),
    6: ("fig_app_swap_panels", 154, swap_panels),
}


def output(*args):
    return subprocess.check_output(args, text=True, encoding="utf-8")


def preflight(page):
    fig = page.fig
    fig.set_dpi(300)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    labels = list(fig.texts)
    for ax in fig.axes:
        if ax.axison:
            labels.extend(
                [
                    ax.xaxis.label,
                    ax.yaxis.label,
                    *ax.get_xticklabels(),
                    *ax.get_yticklabels(),
                    *ax.texts,
                ]
            )
    sizes = []
    for label in labels:
        if label.get_visible() and label.get_text():
            box = label.get_window_extent(renderer)
            assert fig.bbox.contains(*box.min) and fig.bbox.contains(*box.max), label
            sizes.append(label.get_fontsize())
    assert min(sizes) >= 7.5
    return min(sizes)


def verify(pdf, height):
    info = output("pdfinfo", "-box", pdf)
    media = [
        float(n) for n in re.search(r"^MediaBox:(.*)$", info, re.MULTILINE)[1].split()
    ]
    assert media == [0, 0, WIDTH_PT, height], media
    assert len(output("pdfimages", "-list", pdf).strip().splitlines()) == 2, pdf
    fonts = output("pdffonts", pdf).strip().splitlines()[2:]
    assert fonts and all("TrueType" in line for line in fonts), fonts
    text = output("pdftotext", pdf, "-")
    assert not re.search(
        r"gpt-?j|fc_out|9,600|9,800|94\.7|78\.7|24\.0|L5/L5|6(?:--|–)8B|Phase [0-9]|Best Fixed",
        text,
        re.IGNORECASE,
    ), text

    (page,) = ET.fromstring(output("pdftotext", "-bbox", pdf, "-")).findall(
        ".//{*}page"
    )
    words, errors = [], []
    for word in page.findall(".//{*}word"):
        x, y, r, b = (
            float(word.get(attr)) for attr in ("xMin", "yMin", "xMax", "yMax")
        )
        if not (0 <= x < r <= WIDTH_PT and 0 <= y < b <= height):
            errors.append(f"Clipped {word.text} at {x, y, r, b}")
        for x0, y0, r0, b0, other in words:
            if min(r, r0) > max(x, x0) and min(b, b0) > max(y, y0):
                errors.append(
                    f"Overlap {word.text} {x, y, r, b} and {other} {x0, y0, r0, b0}"
                )
        words.append((x, y, r, b, word.text))
    assert words and not errors, "\n".join(errors)
    return {
        "media_box_pt": media,
        "words": len(words),
        "images": 0,
        "overlaps": 0,
        "clipped": 0,
        "forbidden": 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--figs", type=int, nargs="+", choices=FIGURES, default=[1, 2, 3, 6]
    )
    args = parser.parse_args()
    p36 = read(P36_REPORT)
    p37 = read(P37_REPORT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    audit = {}
    with (
        tempfile.TemporaryDirectory(dir=OUTPUT) as tmp,
        tempfile.TemporaryDirectory(dir=PREVIEWS) as previews,
    ):
        files = []
        for number in dict.fromkeys(args.figs):
            stem, height, draw = FIGURES[number]
            if draw == "framework":
                p, values = framework_phase38()
                pdf = Path(tmp) / (stem + ".pdf")
                minimum = preflight(p)
                p.fig.savefig(pdf, metadata={"CreationDate": None})
                plt.close(p.fig)
                files.append((pdf, OUTPUT / pdf.name))
            elif draw is None:
                pdf = OUTPUT / (stem + ".pdf")
                digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
                assert digest == FIG3_SHA, digest
                values = {"sha256": digest}
                minimum = 7.5
            else:
                p, values = draw(p37, p36)
                pdf = Path(tmp) / (stem + ".pdf")
                minimum = preflight(p)
                p.fig.savefig(pdf, metadata={"CreationDate": None})
                plt.close(p.fig)
                files.append((pdf, OUTPUT / pdf.name))
            checks = verify(pdf, height)
            copy = Path(previews) / pdf.name
            shutil.copyfile(pdf, copy)
            files.append((copy, PREVIEWS / pdf.name))
            png = Path(previews) / (
                f"fig{number}_app.png" if number >= 6 else f"fig{number}.png"
            )
            subprocess.run(
                [
                    "pdftoppm",
                    "-r",
                    "300",
                    "-H",
                    str(int(np.ceil(height * 300 / 72))),
                    "-singlefile",
                    "-png",
                    pdf,
                    png.with_suffix(""),
                ],
                check=True,
            )
            with Image.open(png) as image:
                np.testing.assert_allclose(image.info["dpi"], 300, rtol=0, atol=0.01)
                checks.update(
                    min_font_pt=minimum, preview_dpi=300, preview_pixels=image.size
                )
            files.append((png, PREVIEWS / png.name))
            audit[stem] = {"verification": checks, "values": values}
            print(stem, checks)
        for src, dest in files:
            src.replace(dest)
    (PREVIEWS / "verified_values.json").write_text(
        json.dumps(audit, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
