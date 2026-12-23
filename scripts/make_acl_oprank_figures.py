"""Build and audit the seven native-size ACL figures (Matplotlib, NumPy and Poppler).

Run without arguments for the full suite, or use --figs 1 3 to update a subset.
Print coordinates are in PDF points from the upper left. Input archives are read-only.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from collections import Counter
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
SCANS = ROOT / "results/phase7_empirical/scans"
P21 = ROOT / "results/phase21_oprank"
P28 = ROOT / "results/phase28_fixed"
OUTPUT = ROOT / "paper_ACL/figures"
PREVIEWS = Path(tempfile.gettempdir()) / "p31_figs"
WIDTH_PT = 453.54
WIDTH_IN = WIDTH_PT / 72.0
MID = WIDTH_PT / 2
MODELS = {
    "gpt-j-6b": "GPT-J-6B",
    "llama3.1": "Llama-3.1-8B-Instruct",
    "qwen3-8B": "Qwen3-8B",
}
INK, SLATE, RULE, PALE = "#233142", "#536476", "#D8E0E7", "#F3F6F8"
ROME, AE, REF = "#2368A2", "#C75B27", "#697786"
STATIC, GREEN, DYNAMIC, VIOLET = "#087F73", "#EDF7F4", "#765393", "#F5F1F8"
DASH = (0, (3, 2))
CONFIRM = ("CF-Conf", "ZsRE-Conf")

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


def delta(x):
    return decimal(x, signed=True)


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
        """Set full-size, separately searchable text runs, including 7.5 pt scripts.

        Prefix individual runs with _ or ^ for scripts, ~, @ or ¯ for a vector
        tilde, hat or overbar, and * for emphasis. Measure in unhinted print points.
        """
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
                lw=0.9,
                color=color,
                shrinkA=0,
                shrinkB=0,
                zorder=3,
                **kw,
            )
        )


def scan(model, editor, depth, empirical):
    """Compute request SEs from complete, unique case-by-layer observations."""
    cases = {}
    for path in sorted(SCANS.glob(f"{model}_{editor}_empirical_shard*.jsonl")):
        with path.open() as stream:
            for row in map(json.loads, stream):
                scores = cases.setdefault(row["case_id"], np.full(depth, np.nan))
                layer = row["layer"]
                assert 0 <= layer < depth and np.isnan(scores[layer]), (
                    path,
                    row["case_id"],
                    layer,
                )
                scores[layer] = row["h_score"]
    matrix = np.stack(list(cases.values()))
    assert len(matrix) == empirical["audit"]["n"] and np.isfinite(matrix).all()
    panel = empirical["finding1"]["panels"][f"{model}/{editor}"]
    fixed = panel["fixed_layer"]
    mean = matrix.mean(axis=0)
    np.testing.assert_allclose(mean[fixed], panel["means"]["Fixed"]["H"])
    return mean, matrix.std(axis=0, ddof=1) / np.sqrt(len(matrix)), fixed, cases


def empirical_curves(report):
    e = report["empirical"]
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
        xs = np.arange(depth)
        left, w = 36 + i * 140, 131
        ax = p.axes(left, 30, w, 77)
        p.title(left + w / 2, 21, title)
        ax.set(xlim=(-0.5, depth - 0.5), ylim=(0, 1))
        ax.grid(axis="y")
        ax.set_xticks([*range(0, depth, depth // 4), depth - 1])
        ax.set_yticks(np.linspace(0, 1, 5), ["0.0", "0.25", "0.50", "0.75", "1.00"])
        ax.tick_params(axis="y", labelleft=i == 0, labelsize=7.5)
        if i == 0:
            ax.set_ylabel("Harmonic Score H", labelpad=2, fontsize=8.25)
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
            mean, se, fixed, _ = scan(model, editor, depth, e)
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
                "n": e["audit"]["n"],
                "fixed": fixed,
                "fixed_H": mean[fixed],
                "early_minus_middle": diff,
            }
        if model == "llama3.1":
            # Keep the heading to the right of AlphaEdit's middle-layer dip.
            for y, label, size, pad in [
                (82.6, "Early − Mid", 8.1, 0.2),
                (92.1, "(band means)", 7.7, 1.5),
            ]:
                p.text(
                    left + 91,
                    y,
                    label,
                    size,
                    SLATE,
                    bold=True,
                    narrow=True,
                    bbox={"fc": "white", "ec": "none", "pad": pad},
                )
            rome = results["rome"]["early_minus_middle"]
            ae = results["alphaedit"]["early_minus_middle"]
            for dx, label, color in [
                (28, delta(rome), ROME),
                (45, "−", SLATE),
                (65, f"({delta(ae)})", AE),
                (86, "=", SLATE),
                (103, delta(rome - ae), INK),
            ]:
                p.text(
                    left + dx,
                    101.5,
                    label,
                    8,
                    color,
                    bold=True,
                    narrow=True,
                    bbox={"fc": "white", "ec": "none", "pad": 0.6},
                )
    p.text(MID, 126.5, "Transformer Layer Index ℓ", 8.25)
    return p, values


LOCATORS = {
    "CT": ("ct", "o", ROME),
    "WilKE": ("wilke", "s", AE),
    "FiDAL-down@1": ("fidal", "^", DYNAMIC),
}


def swap_values(e):
    """Compute ordinary permutation expectations over all n² donor pairs."""
    panels = {}
    for model in MODELS:
        depth = sum(map(len, e["finding3"]["quarters"][model]["layers"].values()))
        choices = {}
        for method, (tag, _, _) in LOCATORS.items():
            picks = choices[method] = {}
            pattern = f"{model}_empirical_{tag}_shard*.jsonl"
            for path in sorted((SCANS.parent / "locators").glob(pattern)):
                with path.open() as stream:
                    for row in map(json.loads, stream):
                        assert row["case_id"] not in picks and 0 <= row["layer"] < depth
                        picks[row["case_id"]] = row["layer"]
        for editor in ("rome", "alphaedit"):
            key = f"{model}/{editor}"
            panel = panels[key] = {}
            mean, _, _, cases = scan(model, editor, depth, e)
            matrix = np.stack(list(cases.values()))
            random = matrix.mean()
            means = e["finding1"]["panels"][key]["means"]
            np.testing.assert_allclose(random, means["Random"]["H"], atol=1e-12, rtol=0)
            for method, picks in choices.items():
                assert cases.keys() == picks.keys()
                # Each column is one donor, including the recipient itself.
                donor = matrix[:, [picks[i] for i in cases]]
                observed, permuted = donor.diagonal().mean(), donor.mean()
                assert permuted <= mean.max() + 1e-12
                ref = e["finding2"]["panels"][key][method]["ordinary_including_self"]
                np.testing.assert_allclose(
                    [
                        observed,
                        observed - permuted,
                        permuted - random,
                        observed - random,
                    ],
                    [
                        means[method]["H"],
                        ref["matching"],
                        ref["preference"],
                        ref["total"],
                    ],
                    atol=1e-12,
                    rtol=0,
                )
                panel[method] = {
                    "random_H": random,
                    "observed_H": observed,
                    "permuted_H": permuted,
                    "matching": observed - permuted,
                }
    return panels


def swap_decomposition(report):
    e = report["empirical"]
    settings = [r for panel in swap_values(e).values() for r in panel.values()]
    n = len(settings)
    base, permuted, end = (
        np.mean([r[k] for r in settings])
        for k in ("random_H", "permuted_H", "observed_H")
    )
    pref, match, total = permuted - base, end - permuted, end - base
    deltas = np.array([r["matching"] for r in settings])
    negative = int((deltas < 0).sum())
    parts = e["finding2"]["macro_ordinary_including_self"]
    np.testing.assert_allclose(
        [pref, match, total],
        [parts[k] for k in ("preference", "matching", "total")],
        atol=1e-12,
        rtol=0,
    )

    p = Page(114)
    p.line(MID, 3, MID, 111)
    p.title(113, 7, "(a) Conditional Layer Swap")
    for x, heading in [(29, "Request"), (80, "Original"), (181, "Permuted")]:
        p.text(x, 23, heading, 7.8, SLATE, bold=True)
    p.line(5, 31, 221, 31)
    layers = (2, 5, 2)
    permutation = (1, 0, 2)
    for i, src in enumerate(permutation):
        y = 42 + i * 19
        p.inline(29, y, ["r", f"_{i + 1}"], 8.5)
        p.inline(58, y, ["@ℓ", f"_{i + 1}"], 8.5)
        p.inline(199, y, ["@ℓ", f"_π({i + 1})"], 8.5)
        for x, layer in [(80, layers[i]), (166, layers[src])]:
            col = ROME if layer == 2 else DYNAMIC
            p.box(x - 12, y - 6, 24, 12, col, col, radius=6)
            p.text(x, y, f"L{layer}", 8, "white", bold=True)
        p.arrow(95, 42 + 19 * src, 151, y, ROME if layers[src] == 2 else DYNAMIC)
    p.line(5, 92, 221, 92)
    p.inline(113, 103, ["Layer frequencies p", "_ℓ", " preserved"], 8.5, bold=True)

    start, finish = 236, 447
    split = start + (finish - start) * pref / total
    p.title(
        (start + finish) / 2,
        7,
        f"(b) Exact Gain Decomposition ({n} settings)",
        narrow=True,
    )
    p.text(start, 22, f"Random = {decimal(base, 4)}", 8, ha="left")
    p.text(finish, 22, f"Observed = {decimal(end, 4)}", 8, ha="right")
    for x in (start, finish):
        p.line(x, 28, x, 33, REF, 0.8)
    p.rect(start, 33, split - start, 21, ROME)
    p.rect(split, 33, finish - split, 21, DYNAMIC)
    p.text(
        (start + split) / 2,
        43.5,
        f"Layer preference  {decimal(pref, 4, True)}  ({pref / total:.1%})",
        8.5,
        "white",
        bold=True,
    )
    p.text(start, 65, f"Total ΔH = {decimal(total, 4, True)}", 8, ha="left", bold=True)
    p.text(
        split - 8,
        65,
        f"Permuted = {decimal(permuted, 4)}",
        8,
        ROME,
        ha="right",
        bold=True,
    )
    p.line(split, 54, split, 65, ROME, 0.8)
    p.line(split, 65, split - 5, 65, ROME, 0.8)
    x = (split + finish) / 2
    p.text(
        x - 8,
        81,
        f"Request matching  {decimal(match, 4, True)}  ({match / total:.1%})",
        8,
        DYNAMIC,
        ha="right",
        bold=True,
    )
    p.line(x - 5, 81, x, 81, DYNAMIC, 0.9)
    p.arrow(x, 81, x, 55, DYNAMIC)
    p.box(start, 95, finish - start, 15, GREEN, edge=GREEN)
    p.text(
        (start + finish) / 2,
        102.5,
        f"Per-setting spread: {negative}/{n} negative · mean |Δ| = {decimal(abs(deltas).mean())}",
        7.7,
        STATIC,
        bold=True,
        narrow=True,
    )
    return p, dict(
        panels=n,
        random_H=base,
        permuted_H=permuted,
        observed_H=end,
        preference_share=pref / total,
        matching_share=match / total,
        **parts,
    )


def framework_data():
    key = "cf_sealed_4628"
    # The locator archive stores case IDs and scores. Join the prompt text by ID.
    records = read(ROOT / "data/phase16_formal/prepared/cf_sealed.json")["test"]
    (case,) = (r for r in records if r["case_id"] == key)
    loc = P21 / "locators"
    bank = read(loc / "oprank_static_llama3.1.json")["cf_sealed"]["rome"]
    votes = Counter(bank["bank_picks"])
    assert votes == {int(k): v for k, v in bank["bank_pick_counts"].items()}
    with (loc / "oprank_cf_sealed_llama3.1.jsonl").open() as stream:
        (editor,) = (
            r["editors"]["rome"] for r in map(json.loads, stream) if r["case_id"] == key
        )
    static = bank["oprank_static_layer"]
    dynamic = editor["picks"]["OpRank-AllL"]
    scores = editor["oprank_scores"]
    top = sorted(range(len(scores)), key=lambda i: -scores[i])[:3]
    assert static == editor["picks"]["OpRank-Static"] == max(votes, key=votes.get)
    assert dynamic == top[0]
    protocol = read(P21 / "FREEZE_MANIFEST.json")["primary_method"]
    n = len(bank["bank_picks"])
    assert n == int(protocol["negative_bank"].split()[0])
    return {
        "case_id": key,
        "prompt": case["prompt"],
        "subject": case["subject"],
        "target": case["target"],
        "prefixes": protocol["positive_contexts"],
        "bank_size": n,
        "static": static,
        "dynamic": dynamic,
        "votes": dict(sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))),
        "top_scores": {i: scores[i] for i in top},
    }


def framework(report):
    from matplotlib.mathtext import MathTextParser
    from matplotlib.textpath import TextPath
    from matplotlib.transforms import Affine2D

    d = framework_data()
    n, winner, pick = d["bank_size"], d["static"], d["dynamic"]
    p = Page(222)
    blue, mint, purple, amber = "#2765A0", "#007958", "#724199", "#A44916"
    ice, coral = "#2B82C4", "#F7774D"
    hidden = ("#FAD0DE", "#CF618C")
    attention = ("#B8D9FF", "#528BD2")
    mlp = ("#FFE399", "#D69A27")
    keys = ["#599DD1", "#98D9D0", "#3B8EC4", "#A6BFEE", "#6AC0BC"]
    dual = ["#427BB9", "#A2C8F7", "#668FDB", "#C0DEF9", "#5987C9"]
    value = ["#F37B56", "#FFBA8C", "#EF6543", "#FF9F75"]

    def draw_snowflake(x, y, r=4.5):
        for angle in np.arange(6) * np.pi / 3:
            u, v = r * np.sin(angle), r * np.cos(angle)
            p.line(x, y, x + u, y + v, ice, 0.85)
            for side in (-0.23, 0.23):
                p.line(
                    x + 0.51 * u,
                    y + 0.51 * v,
                    x + 0.78 * u + side * v,
                    y + 0.78 * v - side * u,
                    ice,
                    0.7,
                )

    def draw_flame(x, y, r=5):
        # Two closed Bezier contours, in units of the icon radius.
        path = mpl.path.Path
        transform = Affine2D().scale(r).translate(x, y) + p.canvas.transData
        for points, color in [
            (
                [
                    (0, 1),
                    (-1, 0.97),
                    (-0.85, 0),
                    (-0.55, -0.37),
                    (-0.55, -0.1),
                    (-0.43, 0.04),
                    (-0.36, 0.04),
                    (-0.08, -0.28),
                    (-0.04, -0.61),
                    (-0.22, -1),
                    (0.18, -0.85),
                    (0.56, -0.46),
                    (0.51, -0.03),
                    (0.61, -0.09),
                    (0.69, -0.18),
                    (0.69, -0.31),
                    (0.98, 0.38),
                    (0.57, 1),
                    (0, 1),
                ],
                "#F36224",
            ),
            (
                [
                    (0, 0.98),
                    (-0.55, 0.9),
                    (-0.36, 0.44),
                    (0.06, 0.04),
                    (0.02, 0.39),
                    (0.73, 0.66),
                    (0, 0.98),
                ],
                "#FFCD52",
            ),
        ]:
            curve = path(points, [path.MOVETO] + [path.CURVE4] * (len(points) - 1))
            p.canvas.add_patch(
                mpl.patches.PathPatch(curve, fc=color, lw=0, transform=transform)
            )

    def draw_deck(x, y, color, scale=1):
        for i in (2, 1, 0):
            offset = (i - 1) * 1.5 * scale
            p.box(
                x - 4.5 * scale + offset,
                y - 5.5 * scale - offset,
                9 * scale,
                11 * scale,
                edge=color,
                radius=scale,
            )
        for i in range(3):
            u, v = x - 4 * scale, y + (2.5 * i - 1) * scale
            p.line(u, v, u + (3 if i == 2 else 5) * scale, v, color, 0.8 * scale)

    def draw_module(x, y, palette, size):
        face, edge = palette
        if palette == hidden:
            shape = mpl.patches.Circle((x, y), size / 2, fc=face, ec=edge, lw=0.65)
        else:
            shape = Rectangle(
                (x - size / 2, y - size / 2), size, size, fc=face, ec=edge, lw=0.65
            )
        shape.set_zorder(3)
        p.canvas.add_patch(shape)

    def draw_star(x, y):
        p.box(x - 4.5, y - 4.5, 9, 9, coral, "#D85C32", 1.5)
        p.canvas.plot(x, y, marker="*", ms=7.5, mew=0, color="white")

    def draw_strip(x, y, colors, size=6, vertical=False):
        for i, color in enumerate(colors):
            offset = (i - (len(colors) - 1) / 2) * size
            u, v = (0, offset) if vertical else (offset, 0)
            p.canvas.add_patch(
                Rectangle(
                    (x + u - size / 2, y + v - size / 2),
                    size,
                    size,
                    fc=color,
                    ec="white",
                    lw=0.45,
                )
            )

    def equation(x, y, tex, width, height, color=INK):
        # MathText stacks scripts at a common x. Check the actual glyph sizes
        # and ink bounds of each outlined expression against its reserved cell.
        prop = font_manager.FontProperties(size=10.8)
        parsed = MathTextParser("path").parse(tex, prop=prop)
        assert min(pt for _, pt, *_ in parsed.glyphs) >= 7.5
        path = TextPath((0, 0), tex, prop=prop)
        bounds = path.get_extents()
        assert bounds.width <= width and bounds.height <= height, (tex, bounds)
        assert (
            width / 2 <= x <= WIDTH_PT - width / 2
            and height / 2 <= y <= p.height - height / 2
        )
        transform = Affine2D().translate(*(-np.mean(bounds.get_points(), axis=0)))
        transform.scale(1, -1).translate(x, y)
        p.canvas.add_patch(
            mpl.patches.PathPatch(
                path, transform=transform + p.canvas.transData, fc=color, lw=0
            )
        )

    # Common card geometry. Leave the gutters open for the branch connectors.
    for x, w, bg, edge, heading, ink in [
        (1, 145, "#F4F8FD", "#7DA8D8", "(a) Pre-Target Scoring", blue),
        (155, 153, "white", "#CBD5E1", "(b) Layer Selection", INK),
        (317, 135.54, "#FEF8F1", "#D9934E", "(c) Rank-One Editing", amber),
    ]:
        p.box(x, 2, w, 198, bg, edge, 4)
        p.text(x + w / 2, 10.5, heading, 9.5, ink, bold=True)
        p.line(x, 18.5, x + w, 18.5, edge, 0.6)

    # (a) Only generic inputs enter the shared scoring operator.
    p.box(34, 22, 79, 15, edge="#A3BED9", radius=3)
    p.text(55, 29.5, "Query", 8.5, bold=True)
    equation(89, 29.5, r"$(q,s_q)$", 36, 13)
    p.line(73.5, 37, 73.5, 40, blue, 0.8)
    p.line(39, 40, 108, 40, blue, 0.8)
    for x, col, label, description in [
        (39, mint, "Q⁺", f"{len(d['prefixes'])} shifted"),
        (108, SLATE, "Q⁻", "unrelated"),
    ]:
        p.arrow(x, 40, x, 44, col)
        p.box(x - 32, 44, 64, 17, edge=col, radius=3)
        draw_deck(x - 24.5, 52.5, col, 0.8)
        p.text(x - 10.75, 52.5, label, 8, col, bold=True)
        p.text(x + 13, 52.5, description, 7.5, narrow=True)
        p.line(x, 61, x, 64, blue, 0.8)
    p.line(39, 64, 108, 64, blue, 0.8)
    p.arrow(48, 64, 48, 69, blue)

    p.box(8, 69, 80, 31, edge="#A3BED9", radius=3)
    for i in range(3):
        y = 75.5 + 9 * i
        p.line(16, y, 61, y, "#7F94AE", 0.75)
        for j, palette in enumerate([hidden, attention, mlp, hidden]):
            draw_module(16 + 15 * j, y, palette, 5.2)
    p.line(68, 72, 68, 97)
    draw_snowflake(78, 84.5, 6.5)
    p.arrow(89, 91, 99, 91, blue)
    p.inline(119, 78.5, ["*k", "_ℓ", "(q)"], 9)
    draw_strip(119, 91, keys, 7)
    p.box(8, 105, 80, 16, edge="#A3BED9", radius=8)
    p.text(42, 113, "ROME/AE", 8.5, bold=True)
    draw_snowflake(78, 113)
    p.arrow(89, 113, 99, 113, blue)
    draw_strip(119, 113, dual, 7)
    p.inline(119, 102, ["*d", "_ℓ"], 9)

    equation(
        73.5, 132, r"$g_\ell(q)=\mathbf{d}_\ell^{\top}\,\mathbf{k}_\ell(q)$", 125, 15
    )
    for x, col, fill, symbol, label, heights in [
        (39, mint, "#34AC83", r"$T_\ell$", "Transfer", [12, 17, 14, 19]),
        (108, "#AD4B42", "#DE8A7E", r"$B_\ell$", "Spillover", [5, 7, 3, 6]),
    ]:
        p.box(x - 32, 144, 64, 28, edge="#C8D8E8", radius=3)
        for j, h in enumerate(heights):
            p.rect(x - 28 + 5 * j, 168 - h, 3.7, h, fill)
        p.line(x - 29, 168, x - 7, 168, SLATE)
        equation(x + 7, 153, symbol, 17, 12, col)
        up = label == "Transfer"
        p.arrow(x + 19, 157 if up else 149, x + 19, 149 if up else 157, col)
        p.text(x + 11, 165, label, 7.5, col, bold=True, narrow=True)
    p.arrow(73.5, 172, 73.5, 177, blue)
    p.box(8, 177, 131, 18, "#E1EDFC", "#94B8E2", 9)
    equation(73.5, 186, r"$S_\ell=\tilde R_\ell(T)+\tilde R_\ell(-B)$", 119, 16, blue)

    # (b) Leave-one-out votes and request scores are alternative selectors.
    for top, bottom, badge, bg, edge, tint in [
        (22, 105, 80, "#EFF9F6", "#009E73", "#D5F2E7"),
        (118, 196, 179, "#F6F2FA", "#8E63B5", "#EBDDFA"),
    ]:
        p.box(159, top, 145, bottom - top, bg, edge, 3)
        p.box(160, badge, 143, bottom - badge - 1, tint, tint, 2)
        p.line(163, top + 16, 300, top + 16, edge)
        p.line(221, top + 19, 221, badge - 3, edge, 0.4)
    p.text(231.5, 111.5, "OR", 7.5, SLATE, bold=True)
    p.text(231.5, 30, "Offline: OpRank-Static", 9.25, mint, bold=True)
    draw_deck(190, 48, mint)
    p.text(190, 61, f"U: {n} unlabeled", 7.5, narrow=True)
    p.text(179, 72.5, f"1 vs. {n - 1}", 7.5, mint)
    p.arrow(195, 72.5, 204, 72.5, mint)
    p.text(212, 72.5, "(a)", 7.5, mint)

    votes = d["votes"]
    assert sum(votes.values()) == n
    p.text(271, 47, "Votes", 8, mint, bold=True)
    p.line(225, 67, 301, 67, REF)
    for j, (layer, count) in enumerate(votes.items()):
        x = 233 + 15 * j
        h = 17 * count / votes[winner]
        best = layer == winner
        col = mint if best else SLATE
        p.rect(x - 4.5, 67 - h, 9, h, mint if best else "#8DA4B3")
        p.text(x, 62 - h, str(count), 7.5, col, bold=best)
        p.text(x, 73.5, f"L{layer}", 7.5, col, bold=best, narrow=True)
    p.inline(202, 86.5, ["@ℓ", "_static", f" = L{winner}"], 9.6, mint, bold=True)
    p.line(239, 82.5, 239, 91.5, "#73BFA8")
    p.text(270, 87, "0 s online", 8, mint, bold=True)
    p.inline(
        231.5,
        98.5,
        ["Only layer index ", "@ℓ", " reused"],
        8,
        mint,
        bold=True,
    )

    p.text(231.5, 126, "Online: Dynamic OpRank", 9.25, purple, bold=True)
    p.box(163, 137, 54, 22, edge="#A688C0", radius=3)
    first, rest = d["subject"].split(" ", 1)
    p.text(190, 143, f"“{first}", 7.5, bold=True)
    p.text(190, 153, f"{rest}…”", 7.5, bold=True)
    p.line(165, 168, 171, 168, purple, 1)
    p.line(168, 165, 168, 171, purple, 1)
    draw_deck(180, 168, mint, 0.85)
    p.text(190, 168, "U", 8, mint, bold=True)
    p.arrow(196, 168, 205, 168, purple)
    p.text(212, 168, "(a)", 7.5, purple)

    origin, span = 237, 40
    p.line(origin, 166, origin + span, 166, REF)
    for tick in (0, 2):
        x = origin + span * tick / 2
        p.line(x, 137, x, 166, "#C5B8D2", zorder=1)
        p.line(x, 166, x, 168, REF)
        p.text(x, 173, str(tick), 7.5, SLATE)
    for j, (layer, score) in enumerate(d["top_scores"].items()):
        assert 0 <= score <= 2
        y = 140.5 + j * 10
        best = layer == pick
        col = purple if best else SLATE
        p.text(229, y, f"L{layer}", 7.5, col, bold=best)
        p.rect(origin, y - 2.8, span * score / 2, 5.6, purple if best else "#AA9ABA")
        p.text(300, y, f"{score:.2f}", 7.5, col, ha="right", bold=best)
    p.inline(231.5, 186.5, ["@ℓ", "_dynamic", f" = L{pick}"], 9.6, purple, bold=True)

    # (c) The edit is the first and only operation that sees the target.
    p.box(323, 23, 123.5, 32, edge="#D9934E", radius=3, ls=DASH)
    p.text(384.75, 31, f"“{d['prompt']}”", 8, narrow=True)
    p.arrow(328, 45, 337, 45, amber)
    p.text(369, 45, f"y* = “{d['target']}”", 8.5, amber, bold=True, narrow=True)
    draw_flame(405, 45)
    p.text(427, 45, "edit only", 7.5, amber, narrow=True)
    p.line(438, 55, 438, 93, amber, 0.9)
    p.arrow(438, 93, 429.5, 93, amber)

    # Merge the two branches at the selected row of the model stack.
    for y, col in [(62, mint), (155, purple)]:
        p.arrow(146, y, 155, y, col)
        p.arrow(304, y, 312.5, y, col)
        p.line(312.5, y, 312.5, 93, col, 1)
    p.dot(312.5, 93, "o", amber, 2.4)
    p.inline(324, 86, ["@ℓ"], 9, amber, bold=True)
    p.arrow(312.5, 93, 340, 93, amber)
    for y in [62, 111]:
        p.box(346, y, 77.5, 13, edge="#A9BFD5", radius=3)
        draw_snowflake(414, y + 6.5)
    p.text(384.75, 68.5, "L0", 8.5)
    p.inline(384.75, 117, ["L", "_L−1"], 8.5)
    for y in [80, 106]:
        for x in [381, 384.75, 388.5]:
            p.dot(x, y, "o", SLATE, 0.7)
    p.box(340, 85, 89.5, 16, "#FFE1CF", coral, 3)
    draw_star(350, 93)
    p.inline(384.75, 93.5, ["@ℓ"], 10, amber, bold=True)
    draw_flame(419, 93, 5.5)
    for x, end in [(340, 324), (429.5, 445.5)]:
        p.line(x, 98, end, 132, "#D9934E", 0.8, ls=DASH)

    p.box(323, 130, 123.5, 47, edge="#D9934E", radius=3)
    for i in range(len(dual)):
        for j in range(len(value)):
            p.rect(
                328 + i * 5.5,
                135 + j * 5.5,
                4.9,
                4.9,
                "#AABCCE" if j != i else "#738DA9",
            )
    p.line(359, 145.5, 367, 145.5, INK, 1.2)
    p.line(363, 141.5, 363, 149.5, INK, 1.2)
    draw_flame(375, 140)
    p.inline(375, 151, ["*v", "_ℓ"], 8.5, amber)
    draw_strip(385, 145.5, value, 5.5, vertical=True)
    p.line(393, 143, 398, 148, INK, 1.15)
    p.line(393, 148, 398, 143, INK, 1.15)
    draw_strip(421, 151.5, dual, 6.5)
    p.inline(415, 139.5, ["*d", "_ℓ", "^T"], 8.5, blue)
    draw_snowflake(431, 139.5)
    equation(
        384.75,
        166.5,
        r"$W'_\ell=W_\ell+\mathbf{v}_\ell\,\mathbf{d}_\ell^{\top}$",
        115,
        16,
    )
    p.arrow(384.75, 177, 384.75, 183, amber)
    p.box(342, 183, 85.5, 13, "#FFDEBE", "#D9934E", 6.5)
    p.title(384.75, 189.5, "Edited LLM", amber)

    p.box(1, 204, WIDTH_PT - 2, 16, "#FAFBFC", "#CBD5E1", 3)
    for x, palette, label in [
        (16, hidden, "Hidden state"),
        (87, attention, "Attention"),
        (143, mlp, "MLP"),
    ]:
        draw_module(x, 212, palette, 7.5)
        p.text(x + 8, 212, label, 7.5, ha="left")
    draw_star(181, 212)
    p.inline(219, 212, ["Selected layer ", "@ℓ"], 7.5)
    draw_snowflake(266, 212, 5)
    p.text(274, 212, "Frozen / pre-target", 7.5, ha="left")
    draw_flame(363, 212, 5)
    p.text(372, 212, "Target-optimized", 7.5, ha="left")
    return p, d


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


def interval(ax, result, y, shape, color, size=4):
    x = result["delta"]
    lo, hi = result["ci95"]
    xmin, xmax = ax.get_xlim()
    assert xmin <= lo <= x <= hi <= xmax
    ax.errorbar(
        x,
        y,
        xerr=[[x - lo], [hi - x]],
        fmt=shape,
        ms=size,
        mew=0.95,
        color=color,
        mfc="white" if shape == "s" else color,
        elinewidth=1,
        capsize=1.75,
        zorder=5,
    )
    return {"delta": x, "ci95": [lo, hi]}


def swarm(xs, scale, pitch=2.35):
    """Find an unoccupied vertical position in points, retaining every x exactly."""
    placed = []
    offsets = np.zeros(len(xs))
    for i in np.argsort(xs):
        neighbors = [
            (abs(xs[i] - xs[j]) * scale, offsets[j])
            for j in placed
            if abs(xs[i] - xs[j]) * scale < pitch
        ]
        options = [0.0]
        for dx, y in neighbors:
            dy = np.sqrt(pitch**2 - dx**2)
            options.extend((y + dy, y - dy))
        offsets[i] = min(
            (
                h
                for h in options
                if all(np.hypot(dx, h - y) >= pitch - 1e-8 for dx, y in neighbors)
            ),
            key=abs,
        )
        placed.append(i)
    return offsets - (offsets.max() + offsets.min()) / 2


def contrast(group, key):
    if key == "S>Fixed":
        return group["paired"]["OpRank-Static"]["Fixed"]
    return group["dynamic_minus_static"]


def stability(report):
    data = report["evaluation"]
    matched = data["matched_10"]
    deep = read(P21 / "deep_analysis_report.json")["multibank_stability"]["by_dataset"]
    splits = ["cf_sealed", "cf_confirm", "zsre", "zsre_confirm"]
    rows = ["CF-150", "CF-Conf", "ZsRE", "ZsRE-Conf"]
    p = Page(150)
    dot_size, triangle_size, stroke = 3.2, 5, 1.15
    original_marker = mpl.markers.MarkerStyle("^", joinstyle="round")
    p.dot(18, 7, "o", STATIC, dot_size, stroke=0)
    p.dot(24, 7, "o", DYNAMIC, dot_size, stroke=0)
    p.text(30, 7, "Positive bank", ha="left")
    p.dot(98, 7, "o", "#8A96A3", dot_size, stroke=0)
    p.text(104, 7, "Non-positive bank", ha="left")
    p.line(186, 7, 202, 7, "black", 1)
    p.dot(194, 7, "D", "black", 3.7)
    p.text(
        207,
        7,
        "Mean and conditional 95% request CIs",
        8,
        ha="left",
    )
    p.dot(382, 7, original_marker, INK, triangle_size, True, stroke)
    p.text(388, 7, "Original bank", ha="left")
    p.line(MID, 16, MID, 136)
    values = {}
    ticks = [-0.04, 0, 0.03, 0.06, 0.10]
    # Dense ZsRE swarms need more vertical space. Use points for y throughout.
    top, width = 34, 142
    heights = np.array([23, 23, 28, 29])
    edges = np.cumsum(heights)
    centers = edges - heights / 2
    h = edges[-1]
    for j, (key, title, pos) in enumerate(
        [
            ("S>Fixed", "(a) OpRank-Static − Fixed", STATIC),
            ("D>S", "(b) Dynamic OpRank − OpRank-Static", DYNAMIC),
        ]
    ):
        x = j * 227
        left = x + 49
        ax = comparison_axis(p, left, top, width, h, rows, ticks)
        ax.set_ylim(h, 0)
        ax.set_yticks(centers, rows)
        n = len(matched[rows[0]]["bank_tests"][key]["tests"])
        p.title(x + 112, 20, title, pos)
        p.text(
            x + 112,
            30,
            f"({n} {'matched ' if j else ''}banks, same subjects)",
            7.5,
            SLATE,
        )
        p.text(x + 207.5, 30, "ΔH > 0", 7.5, SLATE, bold=True, narrow=True)
        values[key] = {}
        for i, name in enumerate(rows):
            tests = matched[name]["bank_tests"][key]
            banks = [tests["tests"][str(b)] for b in range(1, n + 1)]
            xs = np.array([v["delta"] for v in banks])
            ref = deep[splits[i]]
            static_field = "mean_b" if j else "mean_a"
            np.testing.assert_allclose(
                [v[static_field] for v in banks], ref["bank1_10_H"], rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                contrast(data["original"][name], key)[static_field],
                ref["bank0_orig_H"],
                rtol=0,
                atol=1e-12,
            )
            wins = int((xs > 0).sum())
            assert wins == tests["positive"] and len(xs) == n
            result = contrast(matched[name], key)
            orig = contrast(data["original"][name], key)["delta"]
            np.testing.assert_allclose(xs.mean(), result["delta"])
            assert ticks[0] <= min(orig, min(xs)) and max(orig, max(xs)) <= ticks[-1]
            if i:
                ax.axhline(edges[i - 1], color=RULE, lw=0.5)
            scale = width / (ticks[-1] - ticks[0])
            offsets = swarm(xs, scale, pitch=dot_size + 0.2)
            # A triangle clear of the entire interval can share its row,
            # leaving extra space for dense clusters of nearly identical banks.
            lo, hi = result["ci95"]
            separate = max(lo - orig, orig - hi) * scale > 6
            half = heights[i] / 2
            triangle = half - 3.85
            ci = triangle if separate else triangle - 6.5
            center = (ci - 3 - half) / 2
            y = centers[i]
            assert center + min(offsets) - dot_size / 2 > -half
            assert ci - (center + max(offsets)) > 4.8
            assert triangle + (triangle_size + 2 * stroke) / 2 < half
            ax.scatter(
                xs,
                y + offsets + center,
                s=dot_size**2,
                c=np.where(xs > 0, pos, "#8A96A3"),
                lw=0,
                zorder=4,
            )
            shown = interval(ax, result, y + ci, "D", "black", 3.3)
            ax.plot(
                orig,
                y + triangle,
                marker=original_marker,
                ms=triangle_size,
                color=INK,
                mew=stroke,
                mfc="white",
                zorder=5,
            )
            p.text(
                x + 207.5,
                top + y,
                f"{wins}/{n}",
                8,
                bold=True,
                narrow=True,
            )
            values[key][name] = dict(
                sets=xs.tolist(), wins=wins, original=orig, **shown
            )
    p.text(MID, 145, "ΔH", 8, SLATE)
    return p, values


def locator_setting(locator, parameter):
    """The benchmark constructor records configuration labels absent from the timing JSON."""
    source = ROOT / "src/locweak/phase21_oprank/run_fixed_efficiency.py"
    for call in ast.walk(ast.parse(source.read_text())):
        if (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == locator
        ):
            return next(
                ast.literal_eval(arg.value)
                for arg in call.keywords
                if arg.arg == parameter
            )
    raise ValueError(f"Missing configuration for {locator}")


def timing_values(eff, method, field):
    return np.array(
        [
            row[field]
            for group in eff.values()
            for key, row in group["methods"].items()
            if key == method or key.startswith(method + "/")
        ]
    )


def efficiency(report):
    eff = report["evaluation"]["efficiency"]
    with_preload = []
    for model in eff:
        timings = read(P21 / f"efficiency/fixed_efficiency_{model}.json")
        for editor in ("rome", "alphaedit"):
            resident = timings["oprank_static_setup_resident"][editor]["time_s"]
            preload = timings["oprank_resident"][editor]["factor_preload_s"]
            static = eff[model]["methods"][f"OpRank-Static/resident/{editor}"]
            assert (
                resident == static["offline_setup_s"]
                and preload == static["factor_preload_s"]
            )
            with_preload.append(resident + preload)
        raw = read(P28 / f"efficiency/lga_wikicf_{model}.json")
        for key in ("offline_setup_s", "n_requests"):
            assert raw[key] == eff[model]["methods"]["LGA"][key]
    setup, online = "offline_setup_s", "online_median_s"
    (offline_zero,) = np.unique(timing_values(eff, "Fixed", setup))
    (online_zero,) = np.unique(
        np.concatenate(
            [timing_values(eff, m, online) for m in ("Fixed", "OpRank-Static", "LGA")]
        )
    )
    assert offline_zero == online_zero == 0
    (labeled,) = np.unique(timing_values(eff, "LGA", "n_requests"))
    samples = locator_setting("ROMECTLocator", "samples")
    steps = locator_setting("FiDALLocator", "steps")
    resident_peak, streaming_peak = [
        timing_values(eff, "OpRank/" + mode, "loc_peak_vram_gib")
        for mode in ("resident", "streaming")
    ]
    memory = f"{resident_peak.min():.0f}–{resident_peak.max():.0f} GiB"
    ceiling = int(np.floor(streaming_peak.max())) + 1
    offline_rows = [
        ("OpRank-Static (resident)", "OpRank-Static/resident", STATIC, 2),
        ("OpRank-Static (streaming)", "OpRank-Static/streaming", STATIC, 2),
        ("OpRank-Static (resident + preload)", "OpRank-Static/res.+preload", STATIC, 2),
        (f"LGA ({labeled} labeled, editor-agnostic)", "LGA", REF, 0),
    ]
    online_rows = [
        (f"Dynamic OpRank\n(resident, {memory})", "OpRank/resident", DYNAMIC, 2),
        (f"CT ({samples} samples)", "CT", REF, 2),
        (f"FiDAL ({steps} steps)", "FiDAL", REF, 2),
        (
            f"Dynamic OpRank\n(streaming, <{ceiling} GiB)",
            "OpRank/streaming",
            DYNAMIC,
            1,
        ),
        ("WilKE (cached)", "WilKE", REF, 1),
    ]
    p = Page(126)
    p.line(MID, 3, MID, 123)
    values = {"offline_zero": float(offline_zero), "online_zero": float(online_zero)}
    values["peak_memory_gib"] = {
        "resident": resident_peak.tolist(),
        "streaming": streaming_peak.tolist(),
    }
    for j, (title, rows, field, ticks, pill) in enumerate(
        [
            (
                "(a) Offline Setup Time (s, log scale)",
                offline_rows,
                setup,
                [1, 5, 20, 100, 500],
                f"Fixed: {offline_zero:g} s offline",
            ),
            (
                "(b) Online Localization Time (s/req, log scale)",
                online_rows,
                online,
                [0.08, 0.3, 1, 5, 40],
                f"Fixed / OpRank-Static / LGA: {online_zero:g} s/req online",
            ),
        ]
    ):
        x = 232 * j
        center = x + 111
        p.title(center, 7, title, narrow=True)
        p.line(center - 44, 20, center - 28, 20, REF, 1)
        for t in (-44, -28):
            p.line(center + t, 18, center + t, 22, REF, 1)
        p.dot(center - 36, 20, "o", REF, 3.7)
        p.text(center - 23, 20, "Mean (min–max)", 7.5, SLATE, ha="left")
        p.text(x + 219, 20, "Mean", 7.5, SLATE, bold=True, ha="right")
        top, height = 26, 68
        left = x + (126 if not j else 93)
        # Two-line online labels need more vertical room than the baselines.
        centers = [34.5, 51.5, 68.5, 85.5] if not j else [34, 49, 60, 74.5, 89.5]
        ax = p.axes(left, top, x + 189 - left, height)
        ax.set_xscale("log")
        ax.set(xlim=(ticks[0], ticks[-1]), ylim=(top + height, top))
        ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_yticks(
            centers,
            [row[0] for row in rows],
            fontsize=7.5,
            stretch="condensed",
        )
        for tick, (_, _, color, _) in zip(ax.get_yticklabels(), rows):
            if color != REF:
                tick.set_color(color)
        ax.spines.left.set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.grid(axis="x")
        values[field] = {}
        for i, (label, method, color, digits) in enumerate(rows):
            times = (
                np.array(with_preload)
                if method == "OpRank-Static/res.+preload"
                else timing_values(eff, method, field)
            )
            assert len(times) == (6 if method.startswith("OpRank") else 3)
            mean, lo, hi = times.mean(), times.min(), times.max()
            assert ticks[0] <= lo <= mean <= hi <= ticks[-1]
            ax.errorbar(
                mean,
                centers[i],
                xerr=[[mean - lo], [hi - mean]],
                fmt="o",
                color=color,
                ms=3.65,
                mec="white",
                mew=0.45,
                elinewidth=1.05,
                capsize=2.4,
                capthick=1,
            )
            p.text(
                x + 219,
                centers[i],
                f"{mean:.{digits}f}",
                8,
                color,
                ha="right",
                bold=True,
            )
            values[field][label] = {
                "configs": times.tolist(),
                "mean": mean,
                "min": lo,
                "max": hi,
            }
        p.text(
            center,
            116,
            pill,
            7.8,
            SLATE,
            bold=True,
            bbox={
                "boxstyle": "round,pad=.32,rounding_size=.85",
                "fc": PALE,
                "ec": RULE,
                "lw": 0.65,
            },
        )
    return p, values


def interactions(report):
    data = report["evaluation"]["editor_interactions"]
    methods = ["CT", "WilKE", "FiDAL-down@1", "LGA", "Fixed"]
    ticks = [-0.10, -0.05, 0, 0.05, 0.10, 0.14, 0.18]
    p = Page(168)
    p.line(MID, 30, MID, 165)
    for j, split in enumerate(CONFIRM):
        x = 100 + 78 * j
        p.line(x - 8, 22, x + 8, 22, INK, 1)
        p.dot(x, 22, "os"[j], INK, 4.3, bool(j))
        p.text(x + 12, 22, split, ha="left")
    p.text(302, 22, "95% confidence interval", 8, SLATE)
    values = {}
    for j, (key, title, col) in enumerate(
        [
            ("OpRank-Static", "(a) OpRank-Static", STATIC),
            ("OpRank", "(b) Dynamic OpRank", DYNAMIC),
        ]
    ):
        x = 230 * j
        p.title(x + 112, 36, title, col)
        ax = comparison_axis(
            p, x + 34, 44, 177, 96, [m.split("-")[0] for m in methods], ticks
        )
        zero = ax.transData.transform((0, 0))[0] * 72 / p.fig.dpi
        p.text(zero - 5, 160, "← larger gain: ROME", 7.5, SLATE, bold=True, ha="right")
        p.line(zero, 156, zero, 164, SLATE, 0.8)
        p.text(zero + 5, 160, "larger gain: AlphaEdit →", 7.5, SLATE, bold=True, ha="left")
        ax.axhline(3.5, color=REF, ls=DASH, lw=0.7)
        values[key] = {}
        for i, method in enumerate(methods):
            values[key][method] = {}
            for k, split in enumerate(CONFIRM):
                result = data[key][split][method]
                y = i + (-0.18, 0.18)[k]
                values[key][method][split] = interval(
                    ax, result, y, "os"[k], col if not k else SLATE
                )
                if method == "Fixed" and not k:
                    ax.text(
                        result["ci95"][1] + 0.011,
                        y,
                        delta(result["delta"]),
                        color=col,
                        fontsize=8,
                        weight="bold",
                        ha="left",
                        va="center",
                        bbox={"fc": "white", "ec": "none", "pad": 0.7},
                    )
    p.inline(
        MID,
        8,
        [
            "Paired editor interaction    I = (H",
            "_focal",
            " − H",
            "_base",
            ")",
            "^AE",
            " − (H",
            "_focal",
            " − H",
            "_base",
            ")",
            "^ROME",
        ],
        8.5,
    )
    return p, values


def swap_panels(report):
    panels = swap_values(report["empirical"])
    deltas = np.array(
        [[panel[m]["matching"] for m in LOCATORS] for panel in panels.values()]
    )
    assert deltas.shape == (6, 3) and abs(deltas).max() < 0.08
    macro = deltas.mean()
    absolute = abs(deltas).mean()
    negative = int((deltas < 0).sum())
    np.testing.assert_allclose(
        macro,
        report["empirical"]["finding2"]["macro_ordinary_including_self"]["matching"],
        atol=1e-12,
        rtol=0,
    )
    p = Page(154)
    names = {"gpt-j-6b": "GPT-J", "llama3.1": "Llama-3.1", "qwen3-8B": "Qwen3"}
    editors = {"rome": "ROME", "alphaedit": "AlphaEdit"}
    labels = [
        f"{names[m]} / {editors[e]}" for m, e in (key.split("/") for key in panels)
    ]
    ticks = np.arange(-4, 5) / 50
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
        f"Macro mean {decimal(macro, 4, True)} · |Δ| mean {decimal(absolute)} · {negative}/{deltas.size} < 0",
        8.4,
        STATIC,
        bold=True,
    )
    p.line(mean_x, 14.5, mean_x, 20, STATIC, 1.25)
    p.text(
        left + width / 2,
        147.5,
        "Request matching ΔH = Observed − Permuted (including self-assignment)",
        8.2,
    )
    return p, {
        "panels": panels,
        "macro_mean": macro,
        "mean_absolute": absolute,
        "negative": negative,
        "n": deltas.size,
    }


FIGURES = {
    1: ("fig1_empirical_curves", 132, empirical_curves),
    2: ("fig2_swap_decomposition", 114, swap_decomposition),
    3: ("fig3_oprank_framework", 222, framework),
    4: ("fig4_static_vs_dynamic", 150, stability),
    5: ("fig5_efficiency", 126, efficiency),
    6: ("fig_app_swap_panels", 154, swap_panels),
    7: ("fig_app_editor_interaction", 168, interactions),
}


def output(*args):
    return subprocess.check_output(args, text=True, encoding="utf-8")


def preflight(page):
    """Also catch labels wholly outside the page, which Poppler could omit."""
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
    assert not re.search(r"SF|560|720|(?i:Strong-Fixed|calibrat)", text), text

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
        "--figs", type=int, nargs="+", choices=FIGURES, default=list(FIGURES)
    )
    args = parser.parse_args()
    args.figs = list(dict.fromkeys(args.figs))
    report = read(P28 / "fixed_revision_report.json")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    audit = {}
    # Publish only after every requested page passes the same PDF checks.
    # Stage each file on its destination filesystem for atomic replacement.
    with (
        tempfile.TemporaryDirectory(dir=OUTPUT) as tmp,
        tempfile.TemporaryDirectory(dir=PREVIEWS) as previews,
    ):
        files = []
        for number in args.figs:
            stem, height, draw = FIGURES[number]
            p, values = draw(report)
            pdf = Path(tmp) / (stem + ".pdf")
            minimum = preflight(p)
            p.fig.savefig(pdf, metadata={"CreationDate": None})
            plt.close(p.fig)
            checks = verify(pdf, height)
            png = Path(previews) / (
                f"fig{number}_app.png" if number >= 6 else f"fig{number}.png"
            )
            subprocess.run(
                [
                    "pdftoppm",
                    "-r",
                    "300",
                    # Cap Poppler's rounding of integer heights (e.g., 925.0000000000001).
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
                assert image.size == (
                    int(np.ceil(WIDTH_IN * 300)),
                    int(np.ceil(height * 300 / 72)),
                )
                checks.update(
                    min_font_pt=minimum, preview_dpi=300, preview_pixels=image.size
                )
            files.extend([(pdf, OUTPUT / pdf.name), (png, PREVIEWS / png.name)])
            audit[stem] = {"verification": checks, "values": values}
            print(stem, checks)
        for src, dest in files:
            src.replace(dest)
    if set(args.figs) == set(FIGURES):
        (PREVIEWS / "verified_values.json").write_text(
            json.dumps(audit, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
