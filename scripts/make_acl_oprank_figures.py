"""Build and audit the six native-size ACL figures (Matplotlib, NumPy and Poppler).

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
PREVIEWS = ROOT / "results/phase29_figs"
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

        Prefix individual runs with _ or ^ for scripts, ~ or @ for a vector
        tilde or hat, and * for emphasis. Measure in unhinted print points.
        """
        runs = []
        for part in parts:
            mark = part[0] if part[0] in "_^~@*" else None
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

    def dot(self, x, y, shape, color, size=4.5, hollow=False):
        self.canvas.plot(
            x,
            y,
            marker=shape,
            color=color,
            ms=size,
            mew=0.95,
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
    p = Page(130)
    styles = {"rome": (ROME, "-", "o"), "alphaedit": (AE, (0, (3, 1.5)), "s")}
    p.line(30, 7, 47, 7, ROME, 1.35)
    p.text(51, 7, "ROME (solid)", ha="left")
    p.line(122, 7, 139, 7, AE, 1.35, ls=styles["alphaedit"][1])
    p.text(143, 7, "Single-layer AlphaEdit (dashed)", ha="left")
    p.dot(290, 7, "o", ROME)
    p.dot(299, 7, "s", AE)
    p.text(306, 7, "Fixed preset (circle / square)", ha="left")
    values = {}
    for i, (model, title) in enumerate(MODELS.items()):
        q = e["finding3"]["quarters"][model]
        bands = q["layers"]
        depth = max(bands["Late"]) + 1
        xs = np.arange(depth)
        left, w = 36 + i * 140, 131
        ax = p.axes(left, 31, w, 74)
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
            ax.axvline(cut, color=REF, lw=0.65, alpha=0.7, ls=(0, (1.3, 2.3)))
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
            # Keep the annotation below the AlphaEdit band.
            x = left + w / 2 + 2
            p.text(
                x + 7,
                89.4,
                "Early − Mid",
                7.5,
                SLATE,
                bold=True,
                narrow=True,
                bbox={"fc": "white", "ec": "none", "pad": 0.7},
            )
            for dx, editor, name in [(-25, "rome", "ROME"), (26, "alphaedit", "AE")]:
                p.text(
                    x + dx,
                    99.4,
                    f"{delta(results[editor]['early_minus_middle'])} ({name})",
                    7.5,
                    styles[editor][0],
                    bold=True,
                    narrow=True,
                    bbox={"fc": "white", "ec": "none", "pad": 0.6},
                )
    p.text(MID, 124, "Transformer Layer Index ℓ", 8.25)
    return p, values


def swap_decomposition(report):
    e = report["empirical"]
    f = e["finding2"]
    pair = f["illustrative_post_hoc"]["WilKE"]
    depth = sum(map(len, e["finding3"]["quarters"]["gpt-j-6b"]["layers"].values()))
    cases = scan("gpt-j-6b", "rome", depth, e)[3]
    for i, row in enumerate(pair):
        assert row["swapped_layer"] == pair[1 - i]["layer"]
        for prefix in ("", "swapped_"):
            np.testing.assert_allclose(
                cases[row["case_id"]][row[prefix + "layer"]], row[prefix + "H"]
            )
    parts = f["macro_ordinary_including_self"]
    pref, match, total = (parts[k] for k in ("preference", "matching", "total"))
    randoms, observed = [], []
    for key, locators in f["panels"].items():
        means = e["finding1"]["panels"][key]["means"]
        for method in locators:
            randoms.append(means["Random"]["H"])
            observed.append(means[method]["H"])
    base, end = np.mean(randoms), np.mean(observed)
    np.testing.assert_allclose([pref + match, end - base], total)
    permuted = base + pref
    n = len(observed)
    p = Page(112)
    p.line(208.5, 3, 208.5, 109)
    p.title(101, 7, "(a) Conditional Layer Swap")
    p.text(101, 20, "Same layer counts, swapped requests (illustrative)", 7.7, SLATE)
    for x, heading in [(41, "Request"), (103, "Observed"), (179, "Swapped")]:
        p.text(x, 36, heading, 7.5, SLATE, bold=True)
    p.line(3, 43, 199, 43)
    for i, row in enumerate(pair):
        y = 55 + 23 * i
        name = (
            row["prompt"]
            .removeprefix("The ")
            .removesuffix(" is")
            .removesuffix(" city,")
        )
        p.text(41, y, name[0].upper() + name[1:], 8)
        for x, prefix, col in [(103, "", ROME), (179, "swapped_", INK)]:
            p.text(
                x,
                y,
                f"L{row[prefix + 'layer']}  [{decimal(row[prefix + 'H'])}]",
                8,
                col,
                bold=True,
            )
        p.arrow(
            128, y, 154, 133 - y, ROME if not i else SLATE, ls="-" if not i else DASH
        )
    p.line(3, 90, 199, 90)
    p.text(101, 101, "GPT-J / ROME  ·  WilKE  ·  post-hoc H scores", 7.7, SLATE)
    p.title(334, 7, f"(b) Gain Decomposition over Random ({n} panels)", narrow=True)
    start, finish = 222, 446
    split = start + (finish - start) * pref / total
    p.text(start, 23, f"Random H = {decimal(base)}", 8, ha="left")
    p.text(finish, 23, f"Observed H = {decimal(end)}", 8, ha="right")
    p.line(start, 30, start, 36, REF, 0.8)
    p.line(finish, 30, finish, 36, REF, 0.8)
    p.rect(start, 36, split - start, 21, ROME)
    p.rect(split, 36, finish - split, 21, DYNAMIC)
    p.line(split, 36, split, 57, "white", 0.65)
    p.text(
        (start + split) / 2,
        46.5,
        f"Layer preference   {delta(pref)}   ({pref / total:.1%})",
        8.3,
        "white",
        bold=True,
    )
    p.text(
        424,
        70,
        f"Request matching   {delta(match)}   ({match / total:.1%})",
        8,
        DYNAMIC,
        ha="right",
        bold=True,
    )
    p.arrow(428, 70, (split + finish) / 2, 58, DYNAMIC)
    p.line(start, 84, finish, 84)
    p.text(
        start, 99, f"Permuted H = {decimal(permuted)}", 8, ROME, ha="left", bold=True
    )
    p.text(finish, 99, f"Total ΔH = {delta(total)}", 8.5, ha="right", bold=True)
    return p, dict(
        pair=pair,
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
    d = framework_data()
    n, winner, pick = d["bank_size"], d["static"], d["dynamic"]
    p = Page(218)
    p.box(1, 1, WIDTH_PT - 2, 68)
    p.title(6, 9, "(a) Shared Operator-Aware Scoring", ha="left", narrow=True)
    p.text(
        447,
        9,
        "Shared scoring rule (applies to each unlabeled prompt or incoming request)",
        7.5,
        SLATE,
        narrow=True,
        ha="right",
    )
    p.line(1, 16, WIDTH_PT - 1, 16)
    before, subject, after = d["prompt"].partition(d["subject"])
    assert subject
    p.inline(
        81, 22.5, [f"(x, s)   “{before}", "*" + subject, after + "”"], 8, narrow=True
    )
    p.text(81, 32.5, f"Q⁺   {len(d['prefixes'])} shifted contexts", 8, SLATE, bold=True)
    for i, prefix in enumerate(d["prefixes"]):
        p.text(81, 42.5 + 10 * i, f"“{prefix}…”", 7.5)
    p.text(81, 62.5, "Q⁻   Unrelated bare prompts", 8, SLATE, bold=True)
    for x in (161, 306):
        p.arrow(x - 5, 42, x + 5, 42)
    p.inline(233, 23, ["Subject-last keys  ", "*k", "_ℓ", "(q)"])
    p.inline(233, 35, ["Pre-target editor dual  ", "*d", "_ℓ"])
    p.text(233, 46.5, "ROME / AlphaEdit", 7.5, SLATE)
    p.inline(233, 60, ["g", "_ℓ", "(q) = ", "*d", "_ℓ", "^T", " ", "*k", "_ℓ", "(q)"], 9)
    p.inline(380, 23, ["Signed transfer  T", "_ℓ", " ↑"])
    p.inline(380, 35, ["Absolute spillover  B", "_ℓ", " ↓"])
    p.text(380, 46.5, "Equal-weight ordinal ranks", 7.5, SLATE)
    p.inline(380, 60, ["S", "_ℓ", " = ", "~R", "_ℓ", "(T) + ", "~R", "_ℓ", "(−B)"], 9)

    # Matched branches use identical widths, workflow rhythm and output baselines.
    branches = [
        (
            1,
            STATIC,
            GREEN,
            "(b) OpRank-Static (Offline)",
            [
                f"{n} unlabeled prompts",
                f"Leave-one-out (1 vs. {n - 1})",
                f"{n} winning layers",
                "Modal vote",
            ],
        ),
        (
            230.5,
            DYNAMIC,
            VIOLET,
            "(c) Dynamic OpRank (Per Request)",
            [
                "Incoming (x, s)",
                f"+ {n} unrelated prompts",
                "Shared scoring  S",
                "Argmax over valid layers",
            ],
        ),
    ]
    width = WIDTH_PT - 231.5
    for x, col, tint, title, lines in branches:
        center = x + width / 2
        p.arrow(center, 69.5, center, 76, col)
        p.box(x, 77, width, 96.5)
        p.rect(x + 0.5, 77.5, width - 1, 14, tint)
        p.title(center, 84.5, title, col)
        p.line(x + 108, 97, x + 108, 154)
        for j, s in enumerate(lines):
            p.inline(
                x + 54,
                101 + j * 16,
                [s, "_ℓ"] if col == DYNAMIC and j == 2 else [s],
                8,
                narrow=True,
            )
            if j < 3 and (col == STATIC or j > 0):
                p.arrow(x + 54, 106.5 + j * 16, x + 54, 111.5 + j * 16, col)
        p.line(x + 6, 157, x + width - 6, 157)
        out = 169 if col == STATIC else 275
        p.arrow(out, 174, out, 182.5, col)

    p.text(166, 99, "CounterFact · Llama-3.1 / ROME", 7.5, SLATE, narrow=True)
    votes = d["votes"]
    for j, (layer, count) in enumerate(votes.items()):
        x = 124 + j * 21
        h = 26 * count / votes[winner]
        col = STATIC if layer == winner else REF
        p.rect(x - 5, 141 - h, 10, h, col)
        p.text(x, 135.5 - h, str(count), 7.5, col, bold=layer == winner)
        p.text(x, 149, f"L{layer}", 7.5, col, bold=layer == winner)
    p.line(115, 141, 217, 141, REF)
    p.inline(
        112,
        166,
        [
            "Reusable layer  ",
            "@ℓ",
            "_static",
            f"  = L{winner}   ({votes[winner]}/{n} votes)",
        ],
        8.5,
        STATIC,
        bold=True,
    )

    p.text(395, 101, "CounterFact · Llama-3.1 / ROME", 7.5, SLATE, narrow=True)
    for j, (layer, score) in enumerate(d["top_scores"].items()):
        y = 117 + 14 * j
        col = DYNAMIC if layer == pick else REF
        p.text(351, y, f"L{layer}", 7.5, col, bold=layer == pick)
        p.rect(361, y - 2.5, 30 * score, 5, col)
        p.text(446, y, f"{score:.3f}", 7.5, col, ha="right", bold=layer == pick)
    p.inline(
        341.5,
        166,
        ["Request layer  ", "@ℓ", "_dynamic", f"(r)  = L{pick}   (selected)"],
        8.5,
        DYNAMIC,
        bold=True,
    )

    p.text(222, 178.25, "OR", 7.5, SLATE, bold=True)
    p.box(1, 183, WIDTH_PT - 2, 34)
    p.box(9, 187, 121, 14, edge=SLATE, radius=7, ls=DASH)
    p.text(69.5, 194, f"Target y* = “{d['target']}”", 8, bold=True)
    p.text(69.5, 209, "Counterfactual target (edit only)", 7.5, SLATE, narrow=True)
    p.arrow(132, 200, 146, 200, ls=DASH)
    p.title(222, 193, "(d) Knowledge Editing")
    p.inline(222, 207, ["Rank-One Editor at selected layer ", "@ℓ"], 8, narrow=True)
    p.arrow(296, 200, 308, 200)
    p.inline(380, 193, ["Value optimization  ", "*v", "_ℓ"])
    p.inline(380, 207, ["W′", "_ℓ", " = W", "_ℓ", " + ", "*v", "_ℓ", " ", "*d", "_ℓ", "^T"], 9)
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
    rows = ["CF-150", "CF-Conf", "ZsRE", "ZsRE-Conf"]
    p = Page(150)
    p.dot(18, 7, "o", STATIC, 3)
    p.dot(24, 7, "o", DYNAMIC, 3)
    p.text(30, 7, "Positive set", ha="left")
    p.dot(98, 7, "o", "#8A96A3", 3)
    p.text(104, 7, "Non-positive set", ha="left")
    p.line(190, 7, 206, 7, "black", 1)
    p.dot(198, 7, "D", "black", 3.7)
    p.text(
        211,
        7,
        "Conditional mean ± 95% request-bootstrap CI",
        7.8,
        narrow=True,
        ha="left",
    )
    p.dot(382, 7, "^", INK, 4.2, True)
    p.text(388, 7, "Original set", ha="left")
    p.line(MID, 16, MID, 136)
    values = {}
    ticks = [-0.04, 0, 0.03, 0.06, 0.10]
    top, h, width = 35, 98, 146
    step = h / len(rows)
    for j, (key, title, pos) in enumerate(
        [
            ("S>Fixed", "(a) OpRank-Static − Fixed", STATIC),
            ("D>S", "(b) Dynamic OpRank − OpRank-Static", DYNAMIC),
        ]
    ):
        x = j * 230
        left = x + 49
        ax = comparison_axis(p, left, top, width, h, rows, ticks)
        n = len(matched[rows[0]]["bank_tests"][key]["tests"])
        p.title(x + 112, 20, title, pos)
        p.text(x + 112, 30, f"({n} {'matched' if j else 'disjoint'} sets)", 7.5, SLATE)
        p.text(x + 211, 30, "Wins", 7.5, SLATE, bold=True)
        values[key] = {}
        for i, name in enumerate(rows):
            tests = matched[name]["bank_tests"][key]
            xs = np.array([v["delta"] for v in tests["tests"].values()])
            wins = int((xs > 0).sum())
            assert wins == tests["positive"] and len(xs) == n
            result = contrast(matched[name], key)
            orig = contrast(data["original"][name], key)["delta"]
            np.testing.assert_allclose(xs.mean(), result["delta"])
            assert ticks[0] <= min(orig, min(xs)) and max(orig, max(xs)) <= ticks[-1]
            if i:
                ax.axhline(i - 0.5, color=RULE, lw=0.5)
            offsets = swarm(xs, width / (ticks[-1] - ticks[0]), pitch=2.65)
            assert np.max(abs(offsets)) < 7.2, offsets
            ax.scatter(
                xs,
                i + (offsets - 5.6) / step,
                s=2.55**2,
                c=np.where(xs > 0, pos, "#8A96A3"),
                lw=0,
                zorder=4,
            )
            shown = interval(ax, result, i + 3.4 / step, "D", "black", 3.3)
            ax.plot(
                orig,
                i + 9 / step,
                "^",
                ms=4.3,
                color=INK,
                mew=0.95,
                mfc="white",
                zorder=5,
            )
            p.text(
                x + 211,
                top + step * (i + 0.5),
                f"{wins}/{n}",
                8,
                bold=True,
                narrow=True,
            )
            values[key][name] = dict(
                sets=xs.tolist(), wins=wins, original=orig, **shown
            )
    p.text(MID, 142, "ΔH", 8, SLATE)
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
    for model in eff:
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
    offline_rows = [
        ("OpRank-Static (res.)", "OpRank-Static/resident", STATIC, 2),
        ("OpRank-Static (str.)", "OpRank-Static/streaming", STATIC, 2),
        (f"LGA ({labeled} labeled)", "LGA", REF, 0),
    ]
    online_rows = [
        ("OpRank (res.)", "OpRank/resident", DYNAMIC, 2),
        (f"CT ({samples} samp.)", "CT", REF, 2),
        (f"FiDAL ({steps} st.)", "FiDAL", REF, 2),
        ("OpRank (str.)", "OpRank/streaming", DYNAMIC, 1),
        ("WilKE (cached)", "WilKE", REF, 1),
    ]
    p = Page(118)
    p.line(MID, 3, MID, 115)
    values = {"offline_zero": float(offline_zero), "online_zero": float(online_zero)}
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
        top, height = 27, 60
        left = x + (90 if j == 0 else 68)
        ax = p.axes(left, top, x + 185 - left, height)
        ax.set_xscale("log")
        ax.set(xlim=(ticks[0], ticks[-1]), ylim=(len(rows) - 0.5, -0.5))
        ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
        ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_yticks(range(len(rows)), [row[0] for row in rows])
        ax.spines.left.set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.grid(axis="x")
        values[field] = {}
        for i, (label, method, color, digits) in enumerate(rows):
            times = timing_values(eff, method, field)
            mean, lo, hi = times.mean(), times.min(), times.max()
            assert ticks[0] <= lo <= mean <= hi <= ticks[-1]
            ax.errorbar(
                mean,
                i,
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
                top + height * (i + 0.5) / len(rows),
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
            109,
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
    p = Page(162)
    p.line(MID, 16, MID, 142)
    for j, split in enumerate(CONFIRM):
        x = 100 + 78 * j
        p.line(x - 8, 7, x + 8, 7, INK, 1)
        p.dot(x, 7, "os"[j], INK, 4.3, bool(j))
        p.text(x + 12, 7, split, ha="left")
    p.text(302, 7, "95% confidence interval", 8, SLATE)
    values = {}
    for j, (key, title, col) in enumerate(
        [
            ("OpRank-Static", "(a) OpRank-Static", STATIC),
            ("OpRank", "(b) Dynamic OpRank", DYNAMIC),
        ]
    ):
        x = 230 * j
        p.title(x + 112, 21, title, col)
        ax = comparison_axis(
            p, x + 34, 30, 177, 102, [m.split("-")[0] for m in methods], ticks
        )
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
        154,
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


FIGURES = {
    1: ("fig1_empirical_curves", 130, empirical_curves),
    2: ("fig2_swap_decomposition", 112, swap_decomposition),
    3: ("fig3_oprank_framework", 218, framework),
    4: ("fig4_static_vs_dynamic", 150, stability),
    5: ("fig5_efficiency", 118, efficiency),
    6: ("fig_app_editor_interaction", 162, interactions),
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
    np.testing.assert_allclose(media, [0, 0, WIDTH_PT, height], atol=0.01, rtol=0)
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
    with tempfile.TemporaryDirectory(dir=PREVIEWS) as tmp:
        files = []
        for number in args.figs:
            stem, height, draw = FIGURES[number]
            p, values = draw(report)
            pdf = Path(tmp) / (stem + ".pdf")
            minimum = preflight(p)
            p.fig.savefig(pdf, metadata={"CreationDate": None})
            plt.close(p.fig)
            checks = verify(pdf, height)
            png = Path(tmp) / ("fig6_app.png" if number == 6 else f"fig{number}.png")
            subprocess.run(
                [
                    "pdftoppm",
                    "-r",
                    "300",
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
