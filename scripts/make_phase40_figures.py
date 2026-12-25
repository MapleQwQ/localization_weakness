"""Build and verify Phase 40 updated Figures 1, 3, and 4 (efficiency).

- Figure 1 (`fig1_empirical_curves.pdf`): updates DeepSeek callout to avoid
  implying L2/L7 are global optima ("ROME prefers L2 to L7 / AlphaEdit prefers L7 to L2").
- Figure 3 (`fig3_oprank_framework.pdf`): highlights Editor Update Rule (ROME
  cov.-inv. vs. AlphaEdit null-space) -> Editor Response g_l(q|x) = d_l(x)^T k_l(q)
  -> Transfer & Spillover -> Layer Ranking -> Layer Selection, with OpRank-Static
  as primary path and Dynamic OpRank as secondary per-request control.
- Figure 4 (`fig4_efficiency.pdf`): cleanly separates Offline Setup, Online
  Localization, and Actual Rank-One Editing time (0.67-2.15 s/req reference band).
"""

from __future__ import annotations

import json
import re
import shutil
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
from matplotlib.mathtext import MathTextParser
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib.textpath import TextPath, TextToPath
from matplotlib.transforms import Affine2D
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
P21 = ROOT / "results/phase21_oprank"
P36_REPORT = ROOT / "results/phase36_deepseek_paper/phase36_master_report.json"
P37_REPORT = ROOT / "results/phase37_empirical_expansion/phase37_emp100_report.json"
OUTPUT = ROOT / "paper_ACL/figures"
PREVIEWS = Path("/tmp/p40_figs")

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

    def box(self, x, y, w, h, color="white", edge=RULE, radius=2, lw=0.65, **kw):
        self.canvas.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                fc=color,
                ec=edge,
                lw=lw,
                boxstyle=f"round,pad=0,rounding_size={radius}",
                **kw,
            )
        )

    def arrow(self, x, y, x2, y2, color=SLATE, lw=0.8, **kw):
        self.canvas.add_patch(
            FancyArrowPatch(
                (x, y),
                (x2, y2),
                arrowstyle="-|>",
                mutation_scale=7,
                lw=lw,
                color=color,
                shrinkA=0,
                shrinkB=0,
                zorder=3,
                **kw,
            )
        )

    def equation(self, x, y, tex, width, height, color=INK, size=10.8):
        prop = font_manager.FontProperties(size=size)
        parsed = MathTextParser("path").parse(tex, prop=prop)
        assert min(pt for _, pt, *_ in parsed.glyphs) >= 7.5, (tex, parsed.glyphs)
        path = TextPath((0, 0), tex, prop=prop)
        bounds = path.get_extents()
        assert bounds.width <= width and bounds.height <= height, (tex, bounds)
        transform = Affine2D().translate(*(-np.mean(bounds.get_points(), axis=0)))
        transform.scale(1, -1).translate(x, y)
        self.canvas.add_patch(
            mpl.patches.PathPatch(
                path, transform=transform + self.canvas.transData, fc=color, lw=0
            )
        )


def fig1_empirical_curves(p37, p36):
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
                0.912,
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
            for dx, y, label, color, pad in [
                (88, 83.2, "AlphaEdit favors", AE, -0.85),
                (88, 92.65, "middle layers", AE, 1.5),
                (68, 102.1, "ROME favors early layers", ROME, 0.3),
            ]:
                p.text(
                    left + dx,
                    y,
                    label,
                    7.5,
                    color,
                    narrow=True,
                    bbox={"fc": "white", "ec": "none", "pad": pad},
                )
        if model == "llama3.1":
            for dx, y, label, color, pad in [
                (87.5, 83.2, "AlphaEdit favors", AE, -0.85),
                (87.5, 92.65, "middle layers", AE, 1.5),
                (66, 102.1, "ROME favors early layers", ROME, 0.3),
            ]:
                p.text(
                    left + dx,
                    y,
                    label,
                    7.5,
                    color,
                    narrow=True,
                    bbox={"fc": "white", "ec": "none", "pad": pad},
                )
        if model == "qwen3-8B":
            p.text(
                left + 84,
                97.5,
                "Similar layer rankings",
                7.5,
                SLATE,
                narrow=True,
                bbox={"fc": "white", "ec": "none", "pad": 0.4},
            )
    p.text(MID, 126.5, "Transformer Layer Index ℓ", 8.5)
    return p, 132


def framework_data():
    key = "cf_sealed_4628"
    records = read(ROOT / "data/phase16_formal/prepared/cf_sealed.json")["test"]
    (case,) = (r for r in records if r["case_id"] == key)
    loc = P21 / "locators"
    bank = read(loc / "oprank_static_llama3.1.json")["cf_sealed"]["rome"]
    votes = Counter(bank["bank_picks"])
    with (loc / "oprank_cf_sealed_llama3.1.jsonl").open() as stream:
        (editor,) = (
            r["editors"]["rome"] for r in map(json.loads, stream) if r["case_id"] == key
        )
    static = bank["oprank_static_layer"]
    dynamic = editor["picks"]["OpRank-AllL"]
    scores = editor["oprank_scores"]
    top = sorted(range(len(scores)), key=lambda i: -scores[i])[:3]
    return {
        "prompt": case["prompt"],
        "target": case["target"],
        "bank_size": len(bank["bank_picks"]),
        "static": static,
        "dynamic": dynamic,
        "votes": dict(sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))),
        "top_scores": {i: scores[i] for i in top},
    }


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

    # Three panels
    for x, w, bg, edge, heading, ink in [
        (1, 152, "#F7FAFD", "#A3BED9", "(a) Update-Rule Layer Scoring", blue),
        (161, 152, "white", "#CBD5E1", "(b) Layer Selection", INK),
        (321, 131.54, "#FEFAF6", "#E2B17D", "(c) Knowledge Editing", amber),
    ]:
        p.box(x, 2, w, 204, bg, edge, 4)
        p.title(x + w / 2, 10.5, heading, ink, narrow=True)
        p.line(x, 18.5, x + w, 18.5, edge, 0.6)

    # ---- Panel (a): Editor Update Rule -> Editor Response -> Transfer/Spillover -> Ranking ----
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

    # Arrows from (a) to (b)
    p.arrow(153, 66, 165, 66, mint, lw=1.05)
    p.arrow(153, 157, 165, 157, purple, lw=0.75, linestyle="--")

    # ---- Panel (b): OpRank-Static (primary) & Dynamic OpRank (control) ----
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
    p.text(237, 105, f"Reuse layer L{winner} (0 s/req online)", 7.8, mint, bold=True, narrow=True)

    # Secondary comparison: Dynamic OpRank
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

    # Arrows from (b) to (c)
    p.arrow(308, 70, 326, 98, mint, lw=1.05)
    p.arrow(308, 158, 326, 114, purple, lw=0.75, linestyle="--")

    # ---- Panel (c): Final Knowledge Editing ----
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
    # Mini rank-one visual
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

    # Bottom symbol legend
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


def fig4_efficiency(p36):
    eff = p36["efficiency"]
    models = list(eff["models"].values())
    setup, online = "offline_setup_s", "online_median_s"
    resident_peak, streaming_peak = [
        np.array(
            [
                m["oprank_" + mode][editor]["loc_peak_vram_gib"]
                for m in models
                for editor in ("rome", "alphaedit")
            ]
        )
        for mode in ("resident", "streaming")
    ]
    edit_times = np.array(
        [m["edit_native"][editor]["median_s"] for m in models for editor in ("rome", "alphaedit")]
    )
    edit_lo, edit_hi = float(edit_times.min()), float(edit_times.max())

    memory = f"{resident_peak.min():.0f}–{resident_peak.max():.0f} GiB"
    ceiling = int(np.floor(streaming_peak.max())) + 1
    offline_rows = [
        ("OpRank-Static (resident)", "Static/resident", STATIC),
        ("OpRank-Static (+ preload)", "Static/resident_with_preload", STATIC),
        ("OpRank-Static (streaming)", "Static/streaming", STATIC),
        ("LGA (20 labeled, shared)", "LGA/setup", REF),
    ]
    online_rows = [
        (f"Dynamic OpRank\n(resident, {memory})", "Dynamic/resident", DYNAMIC),
        ("CT (10 samples)", "CT/select", REF),
        ("FiDAL (60 steps)", "FiDAL/select", REF),
        (f"Dynamic OpRank\n(streaming, <{ceiling} GiB)", "Dynamic/streaming", DYNAMIC),
        ("WilKE (cached)", "WilKE/select", REF),
    ]

    height = 132
    p = Page(height)
    p.line(MID, 3, MID, height - 3)

    summary = eff["fig5"]
    for j, (title, rows, field, ticks, pill) in enumerate(
        [
            (
                "(a) Offline Setup Time (s, log scale)",
                offline_rows,
                setup,
                [1, 5, 20, 100, 500],
                "Fixed: 0 s offline",
            ),
            (
                "(b) Online Localization Time (s/req, log scale)",
                online_rows,
                online,
                [0.08, 0.3, 1, 5, 40],
                "OpRank-Static / Fixed / LGA: no online selection",
            ),
        ]
    ):
        x = 232 * j
        center = x + 111
        p.title(center, 8, title, narrow=True)
        # Legend row
        if j == 0:
            p.line(center - 44, 21, center - 28, 21, REF, 1)
            for t in (-44, -28):
                p.line(center + t, 19, center + t, 23, REF, 1)
            p.dot(center - 36, 21, "o", REF, 3.7)
            p.text(center - 22, 21, "Mean (min–max)", 7.6, SLATE, ha="left")
        else:
            p.line(x + 22, 21, x + 36, 21, REF, 1)
            for t in (22, 36):
                p.line(x + t, 19, x + t, 23, REF, 1)
            p.dot(x + 29, 21, "o", REF, 3.7)
            p.text(x + 41, 21, "Mean (min–max)", 7.5, SLATE, ha="left", narrow=True)
            p.rect(x + 115, 17.5, 10, 7, "#F5DFC9")
            p.text(
                x + 128,
                21,
                f"Edit step ({edit_lo:.2f}–{edit_hi:.2f} s)",
                7.5,
                "#9C4A1A",
                ha="left",
                narrow=True,
            )

        left = x + (118 if j == 0 else 86)
        width = 68 if j == 0 else 102
        top, plot_h = 30, 76
        ax = p.axes(left, top, width, plot_h)
        ax.set_xscale("log")
        ax.set(xlim=(ticks[0], ticks[-1]), ylim=(len(rows) - 0.5, -0.5))
        ax.spines.left.set_visible(False)
        ax.tick_params(axis="y", length=0, pad=4, labelsize=7.5)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        for lbl, (_, _, col) in zip(ax.get_yticklabels(), rows):
            if col != REF:
                lbl.set_color(col)
        ax.set_xticks(ticks, [str(t) for t in ticks])
        ax.minorticks_off()
        ax.grid(axis="x")
        if j == 1:
            ax.axvspan(edit_lo, edit_hi, color="#F5DFC9", alpha=0.55, zorder=1)

        for i, (_, key, col) in enumerate(rows):
            rec = summary[key]
            mean_v, lo_v, hi_v = rec["mean"], rec["min"], rec["max"]
            ax.errorbar(
                mean_v,
                i,
                xerr=[[mean_v - lo_v], [hi_v - mean_v]],
                fmt="o",
                ms=3.7,
                color=col,
                ecolor=col,
                elinewidth=0.95,
                capsize=2.0,
                capthick=0.85,
                zorder=4,
            )
            p.text(
                left + width + (31 if j == 0 else 25),
                top + (i + 0.5) * plot_h / len(rows),
                f"{mean_v:.2f}",
                7.8,
                col if col != REF else INK,
                ha="right",
                bold=(i == 0),
            )

        pw = 128 if j == 0 else 188
        p.box(center - pw / 2, 117, pw, 12.5, PALE, RULE, 5)
        p.text(center, 123.3, pill, 7.6, SLATE, narrow=True)

    return p, height


def output(*args):
    return subprocess.check_output(args, text=True, encoding="utf-8")


def verify(pdf, height):
    info = output("pdfinfo", "-box", pdf)
    media = [
        float(n) for n in re.search(r"^MediaBox:(.*)$", info, re.MULTILINE)[1].split()
    ]
    assert media == [0, 0, WIDTH_PT, height], media
    fonts = output("pdffonts", pdf).strip().splitlines()[2:]
    assert fonts and all("TrueType" in line for line in fonts), fonts
    (page,) = ET.fromstring(output("pdftotext", "-bbox", pdf, "-")).findall(".//{*}page")
    words, errors = [], []
    for word in page.findall(".//{*}word"):
        x, y, r, b = (float(word.get(attr)) for attr in ("xMin", "yMin", "xMax", "yMax"))
        if not (0 <= x < r <= WIDTH_PT and 0 <= y < b <= height):
            errors.append(f"Clipped {word.text} at {x, y, r, b}")
        for x0, y0, r0, b0, other in words:
            if min(r, r0) > max(x, x0) and min(b, b0) > max(y, y0):
                errors.append(
                    f"Overlap {word.text} {x, y, r, b} and {other} {x0, y0, r0, b0}"
                )
        words.append((x, y, r, b, word.text))
    assert words and not errors, "\n".join(errors)
    return {"media_box_pt": media, "words": len(words), "overlaps": 0, "clipped": 0}


def main():
    p36 = read(P36_REPORT)
    p37 = read(P37_REPORT)
    PREVIEWS.mkdir(parents=True, exist_ok=True)
    jobs = [
        ("fig1_empirical_curves", lambda: fig1_empirical_curves(p37, p36)),
        ("fig3_oprank_framework", fig3_oprank_framework),
        ("fig4_efficiency", lambda: fig4_efficiency(p36)),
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
