"""Build and audit Phase 39 redesigned Figure 2 (absolute-gain swap decomposition with 95% CIs)."""

from __future__ import annotations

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
P37_REPORT = ROOT / "results/phase37_empirical_expansion/phase37_emp100_report.json"
OUTPUT = ROOT / "paper_ACL/figures"
PREVIEWS = Path("/tmp/p39_figs")
WIDTH_PT = 453.54
WIDTH_IN = WIDTH_PT / 72.0
MID = WIDTH_PT / 2

INK, SLATE, RULE = "#233142", "#536476", "#D8E0E7"
ROME, DYNAMIC = "#2368A2", "#765393"
CI_COL = "#2D3B4A"
DASH = (0, (3, 2))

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


def decimal(x, places=3, signed=False):
    s = format(x, ("+" if signed else "") + f".{places}f")
    return re.sub(r"^([+-]?)0\.", r"\1.", s).replace("-", "−")


class Page:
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


def swap_decomposition(p37):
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

    height = 136
    p = Page(height)
    p.line(MID, 3, MID, height - 3)

    # ---- Left panel (a): Conditional Layer Swap schematic ----
    y_off = 10
    p.title(113, 9, "(a) Conditional Layer Swap")
    for x, heading in [(29, "Request"), (80, "Original"), (181, "Shuffled")]:
        p.text(x, 24 + y_off, heading, 8.2, SLATE)
    p.line(6, 32 + y_off, 220, 32 + y_off)
    layers = (2, 5, 2)
    permutation = (1, 0, 2)
    for i, src in enumerate(permutation):
        y = 43 + y_off + i * 19
        p.inline(29, y, ["r", f"_{i + 1}"], 8.5)
        p.inline(58, y, ["@ℓ", f"_{i + 1}"], 8.5)
        p.inline(199, y, ["@ℓ", f"_π({i + 1})"], 8.5)
        for x, layer in [(80, layers[i]), (166, layers[src])]:
            col = ROME if layer == 2 else DYNAMIC
            p.box(x - 12, y - 6, 24, 12, col, col, radius=6)
            p.text(x, y, f"L{layer}", 8, "white")
        start_y = 43 + y_off + 19 * src
        if src < i:
            p.line(95, start_y, 151, y, "white", 2.2, zorder=3)
        p.arrow(95, start_y, 151, y, ROME if layers[src] == 2 else DYNAMIC)
    p.line(6, 93 + y_off, 220, 93 + y_off)
    p.inline(113, 110 + y_off, ["Layer frequencies p", "_ℓ", " preserved"], 8)

    # ---- Right panel (b): Absolute score changes with 95% bootstrap CIs ----
    right_mid = 342
    p.title(right_mid, 9, "(b) Layer Preference vs. Request Matching", narrow=True)

    # Legend (preference, matching, 95% CI)
    ly = 23.0
    p.rect(236, ly - 3.0, 8.5, 6.0, ROME)
    p.text(247, ly, "Layer preference", 7.6, INK, ha="left", narrow=True)
    p.rect(318, ly - 3.0, 8.5, 6.0, DYNAMIC)
    p.text(329, ly, "Request matching", 7.6, INK, ha="left", narrow=True)
    # 95% CI whisker glyph
    p.line(402, ly, 412, ly, CI_COL, 1.0)
    p.line(402, ly - 2.3, 402, ly + 2.3, CI_COL, 0.9)
    p.line(412, ly - 2.3, 412, ly + 2.3, CI_COL, 0.9)
    p.text(415, ly, "95% CI", 7.6, SLATE, ha="left", narrow=True)

    groups = [
        ("ROME", by_ed["rome"], False),
        ("AlphaEdit", by_ed["alphaedit"], False),
        ("Average", overall, True),
    ]
    ticks = [-0.03, 0.0, 0.03, 0.06, 0.09]
    left, width, top, plot_h = 284, 164, 34, 72
    ax = p.axes(left, top, width, plot_h)
    ax.set(xlim=(-0.056, 0.125), ylim=(2.58, -0.58))
    ax.spines.left.set_visible(False)
    ax.tick_params(axis="y", length=0, pad=4, labelsize=7.8)
    ax.set_yticks([0, 1, 2], [g[0] for g in groups])
    for tick_label, (_, _, is_bold) in zip(ax.get_yticklabels(), groups):
        if is_bold:
            tick_label.set_fontweight("bold")
    ax.set_xticks(ticks, [decimal(t, 2, True) if t else "0" for t in ticks])
    ax.tick_params(axis="x", labelsize=7.5)
    ax.grid(axis="x", zorder=0)
    ax.axvline(0, color=INK, ls=DASH, lw=0.95, zorder=2)
    ax.axhline(1.5, color=RULE, lw=0.75, zorder=1)

    bar_h = 0.30
    bar_off = 0.21
    for i, (_, rec, _) in enumerate(groups):
        for dy, key, col in [
            (-bar_off, "preference", ROME),
            (bar_off, "matching", DYNAMIC),
        ]:
            val = rec[key]
            lo, hi = rec["ci95"][key]
            y_pos = i + dy
            ax.barh(y_pos, val, height=bar_h, color=col, alpha=0.92, zorder=3)
            ax.errorbar(
                val,
                y_pos,
                xerr=[[val - lo], [hi - val]],
                fmt="none",
                ecolor=CI_COL,
                elinewidth=0.95,
                capsize=2.0,
                capthick=0.85,
                zorder=4,
            )
            txt = decimal(val, 3, True)
            if val >= 0:
                x_txt = max(val, hi) + 0.0032
                ax.text(
                    x_txt,
                    y_pos,
                    txt,
                    ha="left",
                    va="center",
                    fontsize=7.5,
                    color=col,
                    weight="bold",
                )
            else:
                x_txt = min(val, lo) - 0.0032
                ax.text(
                    x_txt,
                    y_pos,
                    txt,
                    ha="right",
                    va="center",
                    fontsize=7.5,
                    color=col,
                    weight="bold",
                )

    p.text(left + width / 2, 128.5, "Change in Harmonic Score (ΔH)", 8.0, INK)

    return p, {
        "n_requests": overall["n_requests"],
        "overall": {
            "preference": overall["preference"],
            "preference_ci95": overall["ci95"]["preference"],
            "matching": overall["matching"],
            "matching_ci95": overall["ci95"]["matching"],
        },
        "rome": {
            "preference": by_ed["rome"]["preference"],
            "preference_ci95": by_ed["rome"]["ci95"]["preference"],
            "matching": by_ed["rome"]["matching"],
            "matching_ci95": by_ed["rome"]["ci95"]["matching"],
        },
        "alphaedit": {
            "preference": by_ed["alphaedit"]["preference"],
            "preference_ci95": by_ed["alphaedit"]["ci95"]["preference"],
            "matching": by_ed["alphaedit"]["matching"],
            "matching_ci95": by_ed["alphaedit"]["ci95"]["matching"],
        },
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
    assert not re.search(r"92\.7|122\.9|7\.3%|Permuted", text, re.IGNORECASE), text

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
    }


def main():
    p37 = json.loads(P37_REPORT.read_text(encoding="utf-8"))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    height = 136
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        p, values = swap_decomposition(p37)
        pdf = Path(tmp) / "fig2_swap_decomposition.pdf"
        min_pt = preflight(p)
        p.fig.savefig(pdf, metadata={"CreationDate": None})
        plt.close(p.fig)
        checks = verify(pdf, height)
        checks["min_font_pt"] = min_pt
        dest = OUTPUT / pdf.name
        pdf.replace(dest)
        shutil.copyfile(dest, PREVIEWS / dest.name)
        png = PREVIEWS / "fig2.png"
        subprocess.run(
            [
                "pdftoppm",
                "-r",
                "300",
                "-singlefile",
                "-png",
                str(dest),
                str(png.with_suffix("")),
            ],
            check=True,
        )
        with Image.open(png) as img:
            checks["preview_pixels"] = img.size
        print("fig2_swap_decomposition:", checks)
        (PREVIEWS / "verified_fig2.json").write_text(
            json.dumps({"checks": checks, "values": values}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
