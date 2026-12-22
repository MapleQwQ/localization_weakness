"""Rebuild the double-column ACL figures from the Fixed revision and request scans."""

from __future__ import annotations

import argparse
import ast
import json
import math
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
SCANS = ROOT / "results/phase7_empirical/scans"
P21 = ROOT / "results/phase21_oprank"
P28 = ROOT / "results/phase28_fixed"
OUTPUT = ROOT / "paper_ACL/figures"
WIDTH = 6.30
PT = WIDTH * 72
MODELS = {"gpt-j-6b": "GPT-J-6B", "llama3.1": "Llama-3.1-8B", "qwen3-8B": "Qwen3-8B"}
EDITORS = ("rome", "alphaedit")
CONFIRM = ("CF-Conf", "ZsRE-Conf")
ROME, AE = "#2166AC", "#D95F02"
STATIC, PALE_GREEN = "#1B7837", "#EEF8F4"
DYNAMIC, PALE_PURPLE = "#762A83", "#F5F1FA"
INK, SLATE, RULE = "#202B38", "#526172", "#E5E9F0"
CORAL, PAPER = "#DA604F", "#F5F7FA"

mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "mathtext.fontset": "dejavusans",
    "axes.linewidth": .7, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": SLATE, "axes.labelcolor": INK, "axes.axisbelow": True,
    "text.color": INK, "xtick.color": INK, "ytick.color": INK,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.major.width": .7,
    "ytick.major.width": .7, "xtick.major.pad": 2, "ytick.major.pad": 3,
    "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "savefig.bbox": None,
})


def save(fig, stem):
    """Preserve the physical page, including margins, in both formats."""
    preview = P28 / "fig_previews" / (stem.split("_")[0] + ".png")
    legacy = P21 / "fig_previews" / (stem + ".png")
    for folder in (OUTPUT, preview.parent, legacy.parent):
        folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / (stem + ".pdf"), metadata={"CreationDate": None})
    fig.savefig(preview, dpi=300)
    shutil.copyfile(preview, legacy)
    plt.close(fig)
    print(f"Saved {stem} and {preview.name}")


# Matplotlib bundles the regular family but may omit the system condensed faces.
for path in mpl.font_manager.findSystemFonts():
    if Path(path).name in {"DejaVuSansCondensed.ttf", "DejaVuSansCondensed-Bold.ttf"}:
        mpl.font_manager.fontManager.addfont(path)


def font(size, bold=False, narrow=False):
    return FontProperties(size=size, weight="bold" if bold else "normal",
                          stretch="condensed" if narrow else "normal")


def label(fig, x, y, text, size=8, color=INK, *, bold=False, ha="center", narrow=False, **kw):
    """Typeset in physical points from the top left, independent of data limits."""
    return fig.text(x/PT, 1-y/(72*fig.get_figheight()), text, ha=ha, va="center",
                    fontproperties=font(size, bold, narrow), color=color, **kw)


def axes(fig, x, y, w, h, **kwargs):
    height = fig.get_figheight()*72
    return fig.add_axes([x/PT, 1-(y+h)/height, w/PT, h/height], **kwargs)


def legend(fig, x, y, handles, spacing=1, size=7.8):
    fig.legend(handles=handles, loc="center", ncol=len(handles), borderaxespad=0,
               bbox_to_anchor=(x/PT, 1-y/(72*fig.get_figheight())), borderpad=0,
               columnspacing=spacing, handletextpad=.35, handlelength=1.25, fontsize=size)


def marker(name, shape, color, hollow=False, line=False):
    return Line2D([], [], label=name, marker=shape, markersize=4.2, color=color,
                  markerfacecolor="white" if hollow else color, lw=1 if line else 0)


def confirm_legend(fig, x, y):
    legend(fig, x, y, [marker(CONFIRM[0], "o", INK, line=True),
                       marker(CONFIRM[1], "s", SLATE, hollow=True, line=True)])


def scan(model, editor, depth, empirical):
    """Require complete paired requests before computing the per-layer SE."""
    by_case = {}
    for path in sorted(SCANS.glob(f"{model}_{editor}_empirical_shard*.jsonl")):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                scores = by_case.setdefault(row["case_id"], np.full(depth, np.nan))
                layer = row["layer"]
                if not np.isnan(scores[layer]):
                    raise ValueError(f"Duplicate request/layer in {path}")
                scores[layer] = row["h_score"]
    matrix = np.stack(list(by_case.values()))
    if len(matrix) != empirical["audit"]["n"] or not np.isfinite(matrix).all():
        raise ValueError(f"Incomplete scan for {model}/{editor}")
    panel = empirical["finding1"]["panels"][f"{model}/{editor}"]
    fixed = panel["fixed_layer"]
    mean = matrix.mean(axis=0)
    np.testing.assert_allclose(mean[fixed], panel["means"]["Fixed"]["H"])
    return mean, matrix.std(axis=0, ddof=1)/np.sqrt(len(matrix)), fixed


def empirical_curves(report):
    empirical = report["empirical"]
    fig = plt.figure(figsize=(WIDTH, 2.08))
    presets = {key: [] for key in EDITORS}
    styles = {"rome": (ROME, "-", "o"), "alphaedit": (AE, (0, (3, 1.5)), "s")}
    shared = None
    for i, (model, title) in enumerate(MODELS.items()):
        ax = axes(fig, 37+i*140, 32, 131, 90, sharey=shared)
        if i == 0:
            shared = ax
        bands = empirical["finding3"]["quarters"][model]["layers"]
        depth = max(bands["Late"])+1
        xs = np.arange(depth)
        ax.set(xlim=(-.5, depth-.5), ylim=(0, 1))
        ax.grid(axis="y", color=RULE, linewidth=.55)
        for name, indices in bands.items():
            if indices[0]:
                ax.axvline(indices[0]-.5, color="#95A1AF", lw=.7, ls=(0, (1.3, 2)))
            ax.text(np.mean(indices), .935, name, ha="center", va="center",
                    fontsize=7.5, color=SLATE, bbox={"fc": PAPER, "ec": "none", "pad": .65})
        curves = {}
        for editor, (color, ls, symbol) in styles.items():
            mean, se, layer = scan(model, editor, depth, empirical)
            curves[editor] = mean
            presets[editor].append(layer)
            ax.fill_between(xs, mean-se, mean+se, color=color, lw=0, alpha=.16)
            ax.plot(xs, mean, color=color, lw=1.35, ls=ls, zorder=4)
            ax.scatter(layer, mean[layer], marker=symbol, s=19, color=color,
                       edgecolor="white", linewidth=1, zorder=6)
        rho = empirical["finding3"]["spearman"][model]["all"]
        np.testing.assert_allclose(spearmanr(*curves.values()).statistic, rho)
        rho_text = f"{rho:+.2f}".replace("-", "−")
        label(fig, 102.5+i*140, 23, f"{title} (ρ = {rho_text})", 8.35, bold=True)
        ax.set_xticks([*range(0, depth, depth//4), depth-1])
        ax.set_yticks(np.linspace(0, 1, 5))
        if i == 0:
            ax.set_ylabel("Mean H (↑)", labelpad=2.5)
        else:
            ax.tick_params(axis="y", labelleft=False)
    label(fig, PT/2, 144, "Transformer Layer Index ℓ", 8.4)
    # Separate handles keep the layer symbols in their own editor colors.
    def layers(editor):
        return "/".join(f"L{n}" for n in sorted(set(presets[editor])))

    legend(fig, PT/2, 7, [
        Line2D([], [], color=ROME, lw=1.5, label="ROME"),
        Line2D([], [], color=AE, lw=1.5, ls=styles["alphaedit"][1], label="Single-layer AlphaEdit"),
        Line2D([], [], lw=0, label="Fixed preset ("),
        marker(f"ROME {layers('rome')},", "o", ROME),
        marker(f"AE {layers('alphaedit')})", "s", AE),
    ], spacing=.45, size=8.2)
    save(fig, "fig1_empirical_curves")


def method_values(eff, method, field):
    """One value per model for baselines, one per model/editor for OpRank."""
    return np.array([row[field] for entry in eff.values()
                     for key, row in entry["methods"].items()
                     if key == method or key.startswith(method+"/")])


def box(ax, x, y, w, h, bg="white", edge=RULE, radius=3, **kw):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                facecolor=bg, edgecolor=edge, lw=.75, **kw))


def arrow(ax, start, end, **kw):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=7.5,
                                 lw=.95, color=SLATE, shrinkA=0, shrinkB=0, **kw))


def overview(report):
    protocol = json.loads((P21 / "FREEZE_MANIFEST.json").read_text())["primary_method"]
    prefixes = protocol["positive_contexts"]
    bank = int(protocol["negative_bank"].split()[0])
    eff = report["evaluation"]["efficiency"]
    seconds = method_values(eff, "OpRank/resident", "online_median_s")
    static, = np.unique(method_values(eff, "OpRank-Static", "online_median_s"))
    fig = plt.figure(figsize=(WIDTH, 2.75))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, PT), ylim=(198, 0))
    ax.set_axis_off()

    def text(x, y, s, size=7.8, color=INK, **kw):
        label(fig, x, y, s, size, color, narrow=True, **kw)

    def formula(x, y, s, color=INK):
        # The first script level of 10.8 pt math is 7.56 pt.
        label(fig, x, y, f"${s}$", 10.8, color)

    stages = [(1, 135, "1  Inputs (no target y*)"), (145, 97, "2  Keys & Editor Dual"),
              (251, 107, "3  Transfer & Spillover"), (367, 85.6, "4  Rank & Edit")]
    for i, (x, w, title) in enumerate(stages):
        box(ax, x, 1, w, 130, edge="#C7D0DA")
        box(ax, x+.5, 1.5, w-1, 15, PAPER, "none")
        text(x+w/2, 9, title, 8.25, bold=True)
        if i:
            arrow(ax, (x-8.4, 68), (x-.6, 68))

    # Input request and the two probe families. Only the subject is underlined.
    box(ax, 4, 20, 129, 21, PAPER, "none")
    text(68.5, 27, "“The Eiffel Tower is located in ___”", 7.8)
    ax.plot([26.5, 64.5], [31.5, 31.5], lw=.95, color=INK)
    text(45.5, 37, "subject s", 7.5, SLATE)
    box(ax, 4, 45, 129, 39, PALE_GREEN, "none")
    formula(17, 53, r"\mathcal{Q}^+", STATIC)
    text(31, 53, f"{len(prefixes)} shifted contexts", 8, STATIC, ha="left", bold=True)
    for i, prefix in enumerate(prefixes):
        text(68.5, 65+i*11, f"“{prefix}…”", 7.5)
    box(ax, 4, 88, 129, 39, "#FFF5EC", "none")
    formula(17, 96, r"\mathcal{Q}^-", AE)
    text(31, 96, f"{bank} unrelated prompts", 8, INK, ha="left", bold=True)
    text(10, 108, "“The capital of Iraq is”", ha="left")
    text(10, 119, "“Marie Curie worked in”", ha="left")
    text(128, 119, f"… (×{bank})", 7.5, SLATE, ha="right")

    # Stacked transformer layers and the editor-specific duals.
    for i in range(3):
        box(ax, 149+i*2, 27-i*3, 11, 5, PAPER, SLATE, radius=1)
    text(189, 26, "Subject-last", 7.7, bold=True)
    formula(226, 26, r"k_\ell(q)")
    formula(193.5, 40, r"\ell\in\{0,\ldots,L{-}1\}")
    box(ax, 148, 50, 91, 26, "#EFF5FB", "none")
    text(193.5, 56, "ROME", 8, ROME, bold=True)
    formula(193.5, 68, r"d_\ell=u_\ell/(k_0^\top u_\ell)", ROME)
    box(ax, 148, 79, 91, 27, "#FFF5EC", "none")
    text(193.5, 85, "AlphaEdit · λ (Eq. 4)", 7.4, AE, bold=True)
    formula(193.5, 98, r"d_\ell\propto P_\ell\bar{k}_\ell^{\mathrm{A}}", AE)
    box(ax, 148, 109, 91, 18, PAPER, "none")
    formula(193.5, 118, r"g_\ell(q)=d_\ell^\top k_\ell(q)")

    # Diagram lengths are schematic, not observations. Keep signs out of nested scripts.
    for y, name, symbol, sign, response, color in [
        (25, "Transfer ↑ higher", "T", "+", r"g_\ell(q)", STATIC),
        (52, "Spillover ↓ lower", "B", "−", r"|g_\ell(q)|", AE),
    ]:
        text(304.5, y, name, 8, color, bold=True)
        formula(304.5, y+12, rf"{symbol}_\ell=\mathrm{{mean}}_{{\mathcal{{Q}}\;\;}}\,{response}")
        text(321 if symbol == "T" else 318, y+11, sign, 7.5)
    text(304.5, 78, "illustrative", 7.5, SLATE, style="italic")
    box(ax, 254, 98, 101, 15, PALE_GREEN, "none")
    for y, name, transfer, spill in [(90, "Early", 19, 41), (105.5, "Mid-deep ★", 49, 6),
                                     (121, "Late", 10, 17)]:
        text(257, y, name, 7.5, STATIC if "★" in name else INK, bold="★" in name, ha="left")
        for dy, length, col in [(-4, transfer, STATIC), (1, spill, AE)]:
            ax.add_patch(Rectangle((303, y+dy), length, 3.3, lw=0, fc=col))

    text(409.8, 26, "Equal-weight", 8, bold=True)
    text(409.8, 36, "ordinal ranks", 8)
    formula(409.8, 50, r"S_\ell=\widetilde{R}_\ell(T)")
    formula(417, 65, r"+\,\widetilde{R}_\ell(-B)")
    box(ax, 370, 76, 79.6, 23, PALE_GREEN, STATIC)
    formula(384, 88, r"\ell^*\!{=}", STATIC)
    text(413.5, 87, "arg max", 8.8, STATIC)
    text(431.8, 91, "ℓ", 7.6, STATIC)
    formula(441, 88, r"S_\ell", STATIC)
    arrow(ax, (409.8, 99.5), (409.8, 109))
    box(ax, 370, 110, 79.6, 17, INK, "none")
    text(409.8, 118.5, "Rank-One Editor", 8.3, "white", bold=True)

    # The only path from the counterfactual target terminates at the editor.
    box(ax, 1, 136, 135, 16, PAPER, SLATE, radius=8, linestyle=(0, (3, 2)))
    text(68.5, 144, "Target y* = “Rome”", 8.5, SLATE, bold=True)
    ax.plot([136, 409.8], [144, 144], lw=.95, ls=(0, (3, 2)), color=SLATE)
    arrow(ax, (409.8, 144), (409.8, 127.4))
    text(273, 144, "Bypasses OpRank", 8, SLATE, bbox={"fc": "white", "ec": "none", "pad": 3})

    for x, bg, color, title, cost, line1, line2 in [
        (1, PALE_GREEN, STATIC, "OpRank-Static (Offline)", f"{static:g} s online",
         f"{bank} unlabeled prompts (LOO vs. {bank-1})", "Modal layer → reusable depth"),
        (230, PALE_PURPLE, DYNAMIC, "Dynamic OpRank (Online)",
         f"{seconds.min():.2f}–{seconds.max():.2f} s res.",
         f"Incoming (x, s) vs. {bank} prompts", "Per-request layer → ℓ*(r)"),
    ]:
        box(ax, x, 157, 222.6, 40, bg, color)
        text(x+7, 166, title, 8.4, color, bold=True, ha="left")
        text(x+216, 166, cost, 8.1, color, bold=True, ha="right")
        text(x+7, 179, line1, 8.2, ha="left")
        text(x+7, 190, line2, 8.2, ha="left")
    save(fig, "fig2_oprank_overview")


def forest(ax, rows, limits, ticks):
    ax.set(xlim=limits, ylim=(len(rows)-.5, -.5))
    ax.set_yticks(range(len(rows)), rows)
    ax.set_xticks(ticks, ["0" if not t else f"{t:.2f}".replace("0.", ".").replace("-", "−")
                          for t in ticks])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=RULE, lw=.6)
    ax.axvline(0, color=SLATE, ls=(0, (3, 2)), lw=.8)


def interval(ax, result, y, symbol, color, size=3.8):
    lo, hi = result["ci95"]
    x = result["delta"]
    ax.errorbar(x, y, xerr=[[x-lo], [hi-x]], fmt=symbol, color=color,
                mfc="white" if symbol == "s" else color, markersize=size, mew=.9,
                elinewidth=1, capsize=1.6, zorder=4)


def swarm(values, points_per_unit, pitch=2.34):
    """Pack nearby banks vertically in print points without moving their estimates."""
    offsets = np.zeros(len(values))
    placed = []
    for i in np.argsort(values):
        occupied = {offsets[j] for j in placed if (values[i]-values[j])*points_per_unit < pitch}
        offsets[i] = next(y for level in range(len(values)) for y in (level, -level)
                          if y not in occupied)
        placed.append(i)
    return (offsets - (offsets.max()+offsets.min())/2)*pitch


def contrast(group, key):
    if key == "S>Fixed":
        return group["paired"]["OpRank-Static"]["Fixed"]
    return group["dynamic_minus_static"]


def evaluation(report):
    data = report["evaluation"]
    matched = data["matched_10"]
    datasets = ["CF-150", "CF-Conf", "ZsRE", "ZsRE-Conf"]
    methods = ["CT", "WilKE", "FiDAL-down@1", "LGA", "Fixed"]
    fig = plt.figure(figsize=(WIDTH, 2.58))
    grid = fig.add_gridspec(1, 3, width_ratios=[1.12, 1, 1], left=0, right=1, wspace=0)
    panels = [cell.get_position(fig) for cell in grid]
    top, height = 32, 128
    row_height = height/len(datasets)
    x1, x2 = [p.x0*PT for p in panels[1:]]
    a = axes(fig, 29, top, x1-39, height)
    label(fig, x1/2, 6, "(a) Conf. Interaction (AE − ROME)", 8.5, bold=True, narrow=True)
    confirm_legend(fig, x1/2, 20)
    forest(a, [m.split("-")[0] for m in methods], (-.055, .185), [-.04, 0, .06, .12, .18])
    a.axhspan(3.5, 4.5, color=PAPER, zorder=-1)
    a.axhline(3.5, color="#A7B1BE", lw=.7, ls=(0, (3, 2)))
    for i, method in enumerate(methods):
        for j, split in enumerate(CONFIRM):
            result = data["editor_interactions"]["OpRank"][split][method]
            interval(a, result, i+(-.16, .16)[j], "os"[j], (INK, SLATE)[j])
    label(fig, x1/2, 180, "Interaction in H (95% CI)")

    legend(fig, (x1+PT)/2, 18.8, [marker("Mean ± 95% CI", "D", "black", line=True),
                               marker("Original set", "^", INK, hollow=True)], size=7.8)
    for column, (key, title, limits, ticks, pos, neg) in enumerate([
        ("S>Fixed", "(b) Static − Fixed", (-.031, .097), [-.03, 0, .03, .06, .09], STATIC, CORAL),
        ("D>S", "(c) Dynamic − Static", (-.04, .057), [-.04, -.02, 0, .02, .04], DYNAMIC, STATIC),
    ]):
        left, right = (x1+42, x2-21) if column == 0 else (x2+13, PT-28)
        center = (x1+x2)/2+3 if not column else (x2+PT)/2+3
        ax = axes(fig, left, top, right-left, height)
        forest(ax, datasets, limits, ticks)
        ax.tick_params(labelleft=column == 0, labelsize=7.5)
        count_x = right+26
        label(fig, count_x, 28.5, "Wins", 7.5, SLATE, ha="right", bold=True)
        for i, dataset in enumerate(datasets):
            tests = matched[dataset]["bank_tests"][key]
            values = np.array([test["delta"] for test in tests["tests"].values()])
            wins, n = np.count_nonzero(values > 0), len(values)
            if wins != tests["positive"]:
                raise ValueError(f"Win count mismatch: {key} {dataset}")

            estimate = contrast(matched[dataset], key)
            np.testing.assert_allclose(values.mean(), estimate["delta"])
            original = contrast(data["original"][dataset], key)
            if i:
                ax.axhline(i-.5, color=RULE, lw=.65, zorder=0)
            offsets = swarm(values, (right-left)/(limits[1]-limits[0]))
            for mask, color, symbol in [(values > 0, pos, "o"), (values <= 0, neg, "s")]:
                ax.scatter(values[mask], i+(offsets[mask]-6)/row_height, s=4.35, marker=symbol,
                           color=color, linewidths=0, zorder=5)
            interval(ax, estimate, i+.21, "D", "black", 3.2)
            ax.plot(original["delta"], i+.39, "^", color=INK, ms=4, mew=.9, mfc="white")
            label(fig, count_x, top+row_height*(i+.5), f"{wins}/{n}", 7.8, pos if wins*2 > n else neg,
                  ha="right", bold=True, narrow=True)
        label(fig, center, 6,
              f"{title} ({n} sets)", 8.5, bold=True, narrow=True)
        keys = ("Static > Fixed", "Fixed ≥ Static") if not column else ("Dyn > Stat", "Stat ≥ Dyn")
        legend(fig, center, 180,
               [marker(keys[0], "o", pos), marker(keys[1], "s", neg)], spacing=.6, size=7.5)
    save(fig, "fig3_editor_and_stability")


def locator_setting(locator, parameter):
    """Read the benchmark's configuration labels, which aren't in the timing JSON."""
    source = ROOT / "src/locweak/phase21_oprank/run_fixed_efficiency.py"
    tree = ast.parse(source.read_text())
    for call in ast.walk(tree):
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == locator:
            return next(ast.literal_eval(arg.value) for arg in call.keywords if arg.arg == parameter)
    raise ValueError(f"Missing configuration for {locator}")


def seconds(x):
    return f"{x:.2f}" if x < 10 else f"{x:.1f}" if x < 100 else f"{x:.0f}"


def log_axis(ax, limits, ticks, names):
    ax.set_xscale("log")
    ax.set(xlim=limits, ylim=(len(names)-.5, -.5))
    ax.set_xticks(ticks, [f"{tick:g}" for tick in ticks])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_yticks(range(len(names)), names, fontproperties=font(7.6, narrow=True))
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=RULE, lw=.7)


def timing(fig, eff):
    gpu, = {entry["gpu"] for entry in eff.values()}
    gpu = gpu.removeprefix("NVIDIA ").replace("-SXM4", "")
    label(fig, 342, 6, f"(b) Setup & Online Cost ({gpu})", 9, bold=True)
    height = fig.get_figheight()*72
    # Both log scales start at the same point. The longer setup ranges
    # need more space than the online numeric columns.
    grid = fig.add_gridspec(3, 2, left=313/PT, right=398/PT, top=1-32/height,
                            bottom=1-166/height, height_ratios=[42, 31, 61],
                            width_ratios=[65, 20], hspace=0, wspace=0)
    setup = fig.add_subplot(grid[0, 0])
    online = fig.add_subplot(grid[2, :])
    label(fig, 235, 20, "Offline Setup (s, log scale)", 8.2, bold=True, ha="left")
    fixed, = np.unique(method_values(eff, "Fixed", "offline_setup_s"))
    label(fig, 278, 81, f"Fixed: {fixed:g} s", 7.8, SLATE, bold=True,
          bbox={"boxstyle": "round,pad=.22", "fc": PAPER, "ec": RULE, "lw": .65})
    labeled, = np.unique(method_values(eff, "LGA", "n_requests"))
    setup_rows = [
        ("OpRank-Static (res.)", "OpRank-Static/resident", STATIC, "o"),
        ("OpRank-Static (str.)", "OpRank-Static/streaming", "#50A890", "s"),
        (f"LGA ({labeled} labeled)", "LGA", SLATE, "D"),
    ]
    log_axis(setup, (1.5, 600), [2, 10, 50, 300], [r[0] for r in setup_rows])
    for i, (_, method, color, symbol) in enumerate(setup_rows):
        times = method_values(eff, method, "offline_setup_s")
        mean, lo, hi = times.mean(), times.min(), times.max()
        setup.errorbar(mean, i, xerr=[[mean-lo], [hi-mean]], color=color,
                       fmt=symbol, ms=4, lw=1.25, capsize=2, mew=.95)
        label(fig, 402, 39+i*14, seconds(mean), 7.6, ha="right", bold=True, narrow=True)
        label(fig, 451, 39+i*14, f"{seconds(lo)}–{seconds(hi)}", 7.6, SLATE, ha="right", narrow=True)
    for col, heading in [(402, "Mean"), (451, "Min–max")]:
        label(fig, col, 20, heading, 7.5, SLATE, ha="right", narrow=True, bold=True)

    label(fig, 235, 97, "Online Localization (s/req, log scale)", 8, bold=True,
          narrow=True, ha="left")
    samples = locator_setting("ROMECTLocator", "samples")
    steps = locator_setting("FiDALLocator", "steps")
    rows = [
        ("OpRank (res.)", "OpRank/resident"), (f"CT ({samples} samp.)", "CT"),
        (f"FiDAL ({steps} st.)", "FiDAL"), ("OpRank (str.)", "OpRank/streaming"),
        ("WilKE (cached)", "WilKE"),
    ]
    log_axis(online, (.14, 34), [.2, 1, 5, 25], [r[0] for r in rows])
    for col, name, hollow in [(425, "Loc", False), (451, "E2E", True)]:
        label(fig, col, 97, name, 7.5, SLATE, ha="right", bold=True, narrow=True)
        fig.add_artist(Line2D([(col-18)/PT], [1-97/height], marker="o", color=SLATE,
                              mfc="white" if hollow else SLATE, ms=3.5, transform=fig.transFigure))
    for i, (_, method) in enumerate(rows):
        loc = method_values(eff, method, "online_median_s").mean()
        color = DYNAMIC if method.startswith("OpRank") else SLATE
        e2e = None
        if method == "OpRank/resident":
            e2e = method_values(eff, method, "e2e_median_s").mean()
        elif method != "OpRank/streaming":
            e2e = np.mean([method_values(eff, method, f"e2e_{ed}_median_s") for ed in EDITORS])
        dy = .225 if e2e and math.log10(e2e/loc) < .14 else 0
        if e2e is not None:
            online.plot([loc, e2e], [i-dy, i+dy], color=color, lw=.9)
            online.plot(e2e, i+dy, "o", color=color, mfc="white", mew=1, ms=4)
        online.plot(loc, i-dy, "o", color=color, ms=4)
        y = 105 + (i+.5)*61/len(rows)
        label(fig, 425, y, seconds(loc), 7.7, color, ha="right", bold=True, narrow=True)
        label(fig, 451, y, "—" if e2e is None else seconds(e2e), 7.7, color, ha="right", narrow=True)

    zero, = np.unique(np.concatenate([method_values(eff, method, "online_median_s")
                                       for method in ("Fixed", "OpRank-Static", "LGA")]))
    resident, streaming = [
        np.concatenate([method_values(eff, f"{policy}/{mode}", "peak_allocated_gib")
                        for policy in ("OpRank", "OpRank-Static")])
        for mode in ("resident", "streaming")
    ]
    fig.add_artist(Rectangle((232/PT, 1/height), 220/PT, 21/height,
                             transform=fig.transFigure, facecolor=PALE_GREEN, ec="none"))
    label(fig, 342, 186.5, f"Fixed / OpRank-Static / LGA: {zero:g} s online", 7.9, STATIC, bold=True)
    label(fig, 342, 196.5, f"Res. {resident.min():.0f}–{resident.max():.0f} GiB  ·  "
          f"Str. <{math.ceil(streaming.max())} GiB", 7.7, SLATE)


def mechanism(report):
    data = report["evaluation"]
    rows = {"SpilloverOnly": "Spillover only", "SwappedRaw": "Swapped raw",
            "TransferOnly": "Transfer only", "PlainKeyUnit": "Matched key",
            "SwappedUnit": "Matched swap"}
    fig = plt.figure(figsize=(WIDTH, 2.82))
    label(fig, 113, 6, "(a) Mechanism Ablations (Dynamic)", 9, bold=True)
    confirm_legend(fig, 113, 20)
    for j, (editor, name, color) in enumerate([("alphaedit", "AlphaEdit", AE),
                                                ("rome", "ROME", ROME)]):
        ax = axes(fig, 68, 29+j*78, 151, 70)
        forest(ax, list(rows.values()), (-.07, .275), [-.05, 0, .05, .10, .15, .20, .25])
        for i, key in enumerate(rows):
            for k, split in enumerate(CONFIRM):
                result = data["mechanism"][split]["OpRank"][editor][key]
                interval(ax, result, i+(-.195, .195)[k], "os"[k], color, size=3.45)
        ax.text(.96, .16 if not j else .84, name, ha="right", va="center", color=color,
                weight="bold", fontsize=8.2, transform=ax.transAxes,
                bbox={"boxstyle": "round,pad=.28", "edgecolor": color, "fc": "white", "lw": .75})
        if not j:
            ax.tick_params(bottom=False, labelbottom=False)
            ax.spines["bottom"].set_color(RULE)
    label(fig, 113, 197, "ΔH = H(OpRank) − H(Abl)  (95% CI)", 8.2)
    fig.add_artist(Line2D([227/PT]*2, [.015, .985], color=RULE, lw=.8, transform=fig.transFigure))
    timing(fig, data["efficiency"])
    save(fig, "fig4_mechanism_efficiency")


def main():
    figures = {1: empirical_curves, 2: overview, 3: evaluation, 4: mechanism}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figs", nargs="+", type=int, choices=figures, default=list(figures))
    args = parser.parse_args()
    report = json.loads((P28 / "fixed_revision_report.json").read_text())
    for number in args.figs:
        figures[number](report)


if __name__ == "__main__":
    main()
