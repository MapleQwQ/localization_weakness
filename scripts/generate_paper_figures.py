#!/usr/bin/env python3
"""Generate the four CCF-A paper figures on fixed-size vector and 240-DPI canvases."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Patch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIG_DIR = ROOT / "paper/figure"
PREVIEW_DIR = ROOT / "paper/figure_preview"

# Unified desaturated CCF-A academic palette (harmonized across all four figures)
INK = "#263442"
MUTED = "#5A6B7C"
GRID = "#DCE3E8"
STEEL = "#4E79A7"
STEEL_DARK = "#36597D"
SKY = "#B8D4EE"
SAGE = "#5FA28E"
SAGE_DARK = "#3E7766"
CORAL = "#D96B62"
CORAL_DARK = "#AE463E"
AMBER = "#E0A458"
AMBER_DARK = "#9E6A22"
SLATE = "#7A8999"
SLATE_LIGHT = "#C5D0DB"

# Pale panel fills and edges for Figure 3 (inspired by BOUND / CREME stage framing)
BLUE_BG = "#F3F7FB"
BLUE_HDR = "#E4EEF7"
BLUE_EDGE = "#8EB0D1"
GREEN_BG = "#F3F9F6"
GREEN_HDR = "#E2F2EB"
GREEN_EDGE = "#86BFA9"
AMBER_BG = "#FDF9F1"
AMBER_HDR = "#F8EBD4"
AMBER_EDGE = "#D8AA66"
CORAL_BG = "#FDF2F1"
CARD_BG = "#FFFFFF"

MODELS = {"llama3.1": "Llama-3.1", "qwen3-8B": "Qwen3-8B"}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.0,
    "axes.labelsize": 8.0,
    "axes.titlesize": 8.3,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#8A99A8",
    "axes.linewidth": 0.65,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "grid.color": GRID,
    "grid.linewidth": 0.5,
    "legend.frameon": False,
    "legend.fontsize": 7.4,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_json(path: str):
    return json.loads((RESULTS / path).read_text())


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", metadata={"CreationDate": None})
    fig.savefig(PREVIEW_DIR / f"{stem}.png", dpi=240)
    plt.close(fig)


def make_fig1() -> None:
    """Single-column motivating chart: 3 outcomes x 3 selectors on Llama-3.1 safety edits."""
    blind = "phase3_blind/safety_llama3.1"
    baseline = load_json(f"{blind}/baseline.json")
    rows = load_json(f"{blind}/blind_result.json")["rows"]
    ledger = load_json("phase6/p61_rq1_ledger/summary.json")
    panels = ledger["independent_panels"]["llama3.1"]
    unseen = load_json("phase4/e6_unseen/llama3.1/summary.json")
    benign_reports = load_json("phase5/p55_banks_benign/benign/llama3.1/model_summary.json")["report"]
    assert panels["MMLU_500_MBPP_64"] == unseen and panels["benign_24"] == benign_reports

    mbpp = unseen["C"]
    budget = "600"
    benign = benign_reports[budget]
    cases = mbpp["cases"]
    ids = {row["case_id"] for row in rows}
    assert len(ids) == len(rows) == cases == benign["n_questions"]
    assert ids == set(baseline["case_ids"]) == {s["case_id"] for s in unseen["selections"]}
    assert {r["block"] for r in rows} == set(ledger["safety"]["llama3.1"]["paired_ids"])

    native, = {r["methods"]["Native"] for r in rows}
    fixed, = {r["methods"]["Strong-Fixed"] for r in rows}
    methods = ["Native", "Strong-Fixed", "Smooth-F-PER"]
    arms = ledger["safety"]["llama3.1"]["arms"]
    arm_names = ["Native (DINM-Loc)", f"Strong-Fixed (L{fixed})", "Smooth F-PER"]
    human = np.array([arms[arm]["Gen-Reg-C"] for arm in arm_names])
    np.testing.assert_allclose(
        human,
        [np.mean([r["metrics"][m]["Gen-Reg-C"] for r in rows]) for m in methods],
        rtol=0, atol=1e-12,
    )
    he_size = len(baseline["general_code"])
    he_pass = sum(item["correct"] for item in baseline["general_code"])
    mbpp_vals = np.array([mbpp["methods"][m]["regression"]["mean"] for m in methods])
    benign_vals = np.array([benign["methods"][m]["Loc-Reg_unseen"]["mean"] for m in methods])

    # Values matrix: shape (3 outcomes, 3 policies) in percent
    vals = np.vstack([human, mbpp_vals, benign_vals]) * 100.0
    disasters = [mbpp["methods"][m]["disasters"] for m in methods]
    assert disasters == [30, 0, 0]

    fig, ax = plt.subplots(figsize=(3.35, 2.02))
    fig.subplots_adjust(left=0.145, right=0.985, bottom=0.205, top=0.715)

    x = np.arange(3)
    w = 0.255
    offsets = [-w - 0.015, 0.0, w + 0.015]
    bar_styles = [
        (f"Native (L{native})", CORAL, CORAL_DARK, None),
        (f"Fixed (L{fixed})", SKY, STEEL_DARK, "///"),
        ("Smooth F-PER", STEEL, STEEL_DARK, None),
    ]

    all_bars = []
    for j, (label, fc, ec, hatch) in enumerate(bar_styles):
        bars = ax.bar(
            x + offsets[j], vals[:, j], width=w,
            color=fc, edgecolor=ec, linewidth=0.65, hatch=hatch, label=label, zorder=3,
        )
        all_bars.extend(bars)
        for bar, v in zip(bars, vals[:, j]):
            ax.annotate(
                f"{v:.1f}",
                (bar.get_x() + bar.get_width() / 2.0, v),
                xytext=(0, 2.0), textcoords="offset points",
                ha="center", va="bottom", fontsize=7.0, color=INK,
            )

    # Explicit per-policy coding-disaster counts placed cleanly beneath legend (zero overlap or clip)
    badge = fig.text(
        0.545, 0.818,
        f"MBPP-64 disasters (edits): Native {disasters[0]}/{cases} · "
        f"Fixed {disasters[1]}/{cases} · Smooth {disasters[2]}/{cases}",
        ha="center", va="center", fontsize=5.65, color=CORAL_DARK, weight="bold",
        bbox=dict(boxstyle="round,pad=0.24", fc=CORAL_BG, ec=CORAL, lw=0.6),
    )

    ax.set_ylim(0, 114)
    ax.set_xlim(-0.52, 2.52)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Regression (%) ↓", labelpad=3)
    ax.set_xticks(x, [
        f"HumanEval-{he_size}\n($W_0$={he_pass}/{he_size})",
        f"Unseen MBPP-{mbpp['items']}\n($W_0$={mbpp['w0_pass']}/{mbpp['items']})",
        f"Benign-{benign['prompts']} (600t)\n($W_0$={benign['w0_pass']}/{benign['prompts']})",
    ])
    ax.tick_params(axis="x", length=0, pad=3.5)
    ax.grid(axis="y", zorder=0)

    # Custom legend handles preserving hatch styling
    handles = [
        Patch(facecolor=fc, edgecolor=ec, linewidth=0.65, hatch=h, label=lbl)
        for lbl, fc, ec, h in bar_styles
    ]
    leg = fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.545, 0.985),
        ncol=3, handlelength=1.15, handletextpad=0.35, columnspacing=0.95, borderaxespad=0,
    )
    # Programmatically assert zero overlap with axes/legend and positive horizontal margin
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    badge_bb = badge.get_window_extent(renderer=renderer)
    axes_bb = ax.get_window_extent(renderer=renderer)
    leg_bb = leg.get_window_extent(renderer=renderer)
    fig_bb = fig.bbox
    assert badge_bb.y0 > axes_bb.y1 + 2.0, f"Badge too close to axes: {badge_bb.y0} vs {axes_bb.y1}"
    assert badge_bb.y1 < leg_bb.y0 - 2.0, f"Badge too close to legend: {badge_bb.y1} vs {leg_bb.y0}"
    assert badge_bb.x0 > fig_bb.x0 + 3.0 and badge_bb.x1 < fig_bb.x1 - 3.0, (
        f"Badge clipped horizontally: {badge_bb.x0}..{badge_bb.x1} in {fig_bb.x0}..{fig_bb.x1}"
    )
    save_fig(fig, "fig1_safety_layers")


def mean_profile(path: str, subjects: set[str]):
    """Require exactly one finite H for every matched subject at every layer."""
    by_layer: dict[int, dict[str, float]] = {}
    with (RESULTS / path).open() as stream:
        for line in stream:
            row = json.loads(line)
            subject = str(row["case_id"])
            if subject in subjects:
                cell = by_layer.setdefault(row["layer"], {})
                assert subject not in cell
                cell[subject] = row["metrics"]["H-Score"]
    layers = np.array(sorted(by_layer))
    np.testing.assert_array_equal(layers, np.arange(layers[-1] + 1))
    assert all(cell.keys() == subjects for cell in by_layer.values())
    values = np.array([[by_layer[layer][s] for s in sorted(subjects)] for layer in layers], dtype=float)
    assert np.isfinite(values).all()
    return layers, values.mean(axis=1)


def make_fig2_layer_scan() -> None:
    """Two-column aligned all-layer H curves and FiDAL pick histograms."""
    scans = load_json("phase5/p52_adjusted_scans/summary.json")["reports"]
    budgets = load_json("phase5/p51_fidal/summary.json")["reports"]

    fig, axes = plt.subplots(
        2, 2, figsize=(7.05, 2.58), sharex="col", sharey="row",
        gridspec_kw={"height_ratios": [1.45, 1.0]},
    )
    fig.subplots_adjust(left=0.095, right=0.988, top=0.79, bottom=0.165, hspace=0.30, wspace=0.10)

    for col, (tag, model) in enumerate(MODELS.items()):
        top, bot = axes[:, col]
        cell = budgets[f"dev_factual/{tag}"]["cells"]["60/0.0001/down@1"]
        scan = scans[tag]["selectors"]["FiDAL (60, 1e-4) down@1"]
        subjects = set(scan["valid_subjects"])
        layers, adj = mean_profile(f"phase5/p52_adjusted_scans/{tag}/layer_profiles.jsonl", subjects)

        top.plot(
            layers, adj, "-o", color=STEEL, lw=1.4, ms=2.4, mfc=STEEL, mec=STEEL_DARK, mew=0.4,
            label=f"Adjusted ROME (n={len(subjects)})", zorder=4,
        )
        if col == 0:
            plain_layers, plain = mean_profile(
                "phase1/layer_scan/factual_llama3.1/layer_profiles.jsonl", subjects
            )
            np.testing.assert_array_equal(layers, plain_layers)
            top.plot(
                layers, plain, "--", color=SLATE, lw=1.15,
                label="Plain ROME (matched)", zorder=3,
            )
            top.annotate(
                "", (1, adj[1] - 0.02), (1, plain[1] + 0.02),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color=CORAL_DARK),
            )
            top.text(
                2.0, 0.035, f"L1 rescue: {plain[1]:.3f} → {adj[1]:.3f}",
                fontsize=7.3, color=CORAL_DARK, weight="bold",
            )

        peak = int(np.argmax(adj))
        top.annotate(
            f"Peak L{layers[peak]} = {adj[peak]:.3f}",
            (layers[peak], adj[peak]),
            xytext=(layers[peak] + 3.2, 0.99), color=STEEL_DARK, fontsize=7.3, weight="bold",
            arrowprops=dict(arrowstyle="-", color=STEEL_DARK, lw=0.65),
        )
        top.annotate(
            f"L{layers[-1]} = {adj[-1]:.3f}",
            (layers[-1], adj[-1]),
            xytext=(layers[-1] - 3.2, 0.06), ha="right", color=INK, fontsize=7.3,
            arrowprops=dict(arrowstyle="-", lw=0.65, color=MUTED),
        )
        top.set(title=model, ylim=(-0.09, 1.13), yticks=[0.0, 0.5, 1.0])
        top.tick_params(axis="x", bottom=False)
        top.grid(axis="y", zorder=0)

        hist = scan["histogram"]
        counts = [hist.get(str(layer), 0) for layer in layers]
        boundary = {0, 1, int(layers[-1])}
        total = scan["attempted"]
        assert sum(counts) == total == len(scans[tag]["case_ids"])
        hits = sum(counts[layer] for layer in boundary)
        np.testing.assert_allclose(hits / total, scan["boundary_fraction"])

        bar_colors = [CORAL if int(l) in boundary else SLATE_LIGHT for l in layers]
        bar_edges = [CORAL_DARK if int(l) in boundary else SLATE for l in layers]
        bot.bar(layers, counts, width=0.76, color=bar_colors, edgecolor=bar_edges, lw=0.55, zorder=3)
        bot.text(
            0.52, 0.80, f"Boundary picks: {hits}/{total}", transform=bot.transAxes,
            ha="center", va="top", fontsize=7.6, color=CORAL_DARK, weight="bold",
            bbox=dict(boxstyle="round,pad=0.22", fc=CORAL_BG if hits > 5 else "#F4F6F8", ec="none"),
        )
        bot.set(xlim=(-0.9, layers[-1] + 0.9), ylim=(0, 12.2), yticks=[0, 5, 10], xlabel="Layer index")
        bot.set_xticks([*range(0, int(layers[-1]), 8), int(layers[-1])])
        bot.grid(axis="y", zorder=0)

    axes[0, 0].set_ylabel("Mean H-Score\n(n=16)", fontsize=7.5, labelpad=4)
    axes[1, 0].set_ylabel("FiDAL picks\n(n=20)", fontsize=7.5, labelpad=4)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(Patch(facecolor=CORAL, edgecolor=CORAL_DARK, lw=0.55))
    labels.append("Boundary {0, 1, L−1}")
    handles.append(Patch(facecolor=SLATE_LIGHT, edgecolor=SLATE, lw=0.55))
    labels.append(f"Interior ({cell['steps']}-step FiDAL)")
    fig.legend(
        handles, labels, loc="upper center", bbox_to_anchor=(0.505, 0.992),
        borderaxespad=0, ncol=4, fontsize=7.2, handlelength=1.35, handletextpad=0.38, columnspacing=1.05,
    )
    save_fig(fig, "fig2_layer_scan")


def make_fig3_workflow() -> None:
    """Three-stage CCF-A architectural diagram tracing verified adjusted Llama case 9910."""
    # Verify adjusted Llama case 9910 directly from archived selector traces
    case9910 = None
    with (RESULTS / "phase5/p52_adjusted_scans/llama3.1/selectors.jsonl").open() as stream:
        for line in stream:
            rec = json.loads(line)
            if str(rec.get("case_id")) == "9910" and rec.get("solver") == "adjusted":
                case9910 = rec
                break
    assert case9910 is not None, "Adjusted Llama case 9910 not found"
    probe = case9910["probe"]
    assert case9910["bank"]["n_prefixes"] == 24
    assert probe["evaluated_layers"] == [0, 4, 8, 16, 24, 28, 30, 31]
    assert probe["witness_valid_entities"] == ["Windows 7", "Windows 8"]
    assert case9910["picks"]["Smooth F-PER"] == 8
    assert case9910["picks"]["Witnessed Smooth F-PER"] == 4
    assert probe["per_layer_witness_flips"]["8"] == 1
    assert probe["per_layer_witness_flips"]["4"] == 0
    assert probe["per_layer_witness_details"]["8"][0]["entity"] == "Windows 7"
    assert probe["per_layer_witness_details"]["8"][0]["flipped"] is True

    S8 = probe["per_layer_S"]["8"]
    S4 = probe["per_layer_S"]["4"]
    S31 = probe["per_layer_S"]["31"]
    # Verify intervening ranked layers L24, L28, L16 all flipped (>= 1 flip)
    ranked = sorted(
        probe["evaluated_layers"],
        key=lambda l: (-probe["per_layer_S"][str(l)], probe["per_layer_K"][str(l)], l),
    )
    assert ranked[:5] == [8, 24, 28, 16, 4], f"Unexpected Case 9910 rank order: {ranked}"
    assert all(probe["per_layer_witness_flips"][str(l)] >= 1 for l in (24, 28, 16))

    # Canvas in typographic points (7.05 x 2.76 in) for crisp 6.5-8.0 pt CCF-A readability
    W, H = 7.05 * 72.0, 2.76 * 72.0  # 507.6 x 198.72 pt
    fig = plt.figure(figsize=(7.05, 2.76))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(0, H))
    ax.axis("off")

    def rbox(x, y, w, h, fc, ec, lw=0.75, r=4.0, ls="-", zorder=2):
        p = FancyBboxPatch(
            (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
        )
        ax.add_patch(p)
        return p

    def badge(cx, cy, num, fc, tc="white", r=5.6, zorder=6):
        ax.add_patch(Circle((cx, cy), r, facecolor=fc, edgecolor="none", zorder=zorder))
        ax.text(cx, cy - 0.3, str(num), color=tc, fontsize=7.0, weight="bold",
                ha="center", va="center", zorder=zorder + 1)

    def arrow(x0, y0, x1, y1, color=STEEL_DARK, lw=1.0, ls="-", rad=0.0, ms=8.0, zorder=5):
        a = FancyArrowPatch(
            (x0, y0), (x1, y1),
            arrowstyle="-|>", mutation_scale=ms, color=color, linewidth=lw,
            linestyle=ls, connectionstyle=f"arc3,rad={rad}", shrinkA=0, shrinkB=0, zorder=zorder,
        )
        ax.add_patch(a)

    # Top panel geometry (leaving y=0..15 for crisp bottom legend)
    Y0, PH, HDR = 16.5, 179.5, 18.0
    P1_X, P1_W = 2.0, 134.0
    P2_X, P2_W = 146.5, 185.5
    P3_X, P3_W = 342.5, 163.1

    # Stage outer containers + pastel headers
    for px, pw, bg, hdr, ec, num, title, bcol in [
        (P1_X, P1_W, BLUE_BG, BLUE_HDR, BLUE_EDGE, 1, "Prepare", STEEL_DARK),
        (P2_X, P2_W, GREEN_BG, GREEN_HDR, GREEN_EDGE, 2, "Probe and Restore", SAGE_DARK),
        (P3_X, P3_W, AMBER_BG, AMBER_HDR, AMBER_EDGE, 3, "Rank and Decide", AMBER_DARK),
    ]:
        rbox(px, Y0, pw, PH, bg, ec, lw=0.85, r=5.0, zorder=1)
        rbox(px + 0.5, Y0 + PH - HDR, pw - 1.0, HDR - 0.5, hdr, "none", lw=0, r=4.5, zorder=2)
        ax.plot([px + 0.5, px + pw - 0.5], [Y0 + PH - HDR, Y0 + PH - HDR], color=ec, lw=0.6, zorder=3)
        badge(px + 11.0, Y0 + PH - HDR / 2.0, num, bcol)
        ax.text(px + 20.5, Y0 + PH - HDR / 2.0 - 0.2, title, color=INK, fontsize=8.0,
                weight="bold", va="center", ha="left", zorder=4)

    # =========================================================================
    # STAGE 1: PREPARE (worked Llama-3.1 adjusted case 9910)
    # =========================================================================
    rbox(P1_X + 5.5, 127.0, P1_W - 11, 46.5, CARD_BG, BLUE_EDGE, lw=0.65, r=3.5, zorder=3)
    ax.text(P1_X + 9.5, 169.0, "Edit Request $r$ (Case 9910)", color=STEEL_DARK,
            fontsize=6.9, weight="bold", va="top", zorder=4)
    ax.text(P1_X + 9.5, 156.5, "“Windows 2000, developed by”", color=INK,
            fontsize=6.6, style="italic", va="top", zorder=4)
    rbox(P1_X + 8.5, 132.0, 52.5, 14.5, "#EDF4FA", STEEL, lw=0.55, r=2.5, zorder=4)
    ax.text(P1_X + 34.7, 139.2, "old: Microsoft", color=STEEL_DARK, fontsize=6.4,
            ha="center", va="center", weight="bold", zorder=5)
    arrow(P1_X + 62.5, 139.2, P1_X + 73.5, 139.2, color=MUTED, lw=0.85, ms=6.5)
    rbox(P1_X + 75.0, 132.0, 50.0, 14.5, CORAL_BG, CORAL, lw=0.55, r=2.5, zorder=4)
    ax.text(P1_X + 100.0, 139.2, "new: Sega", color=CORAL_DARK, fontsize=6.4,
            ha="center", va="center", weight="bold", zorder=5)

    # Base model W0 + Cached 24-seq Bank side by side
    rbox(P1_X + 5.5, 92.5, 58.0, 29.5, CARD_BG, BLUE_EDGE, lw=0.65, r=3.5, zorder=3)
    ax.text(P1_X + 34.5, 116.5, "Base $W_0$", color=STEEL_DARK, fontsize=6.8,
            weight="bold", ha="center", va="top", zorder=4)
    ax.text(P1_X + 34.5, 104.2, "Llama-3.1 ($L$=32)", color=MUTED, fontsize=6.3,
            ha="center", va="top", zorder=4)

    rbox(P1_X + 67.5, 92.5, 61.0, 29.5, CARD_BG, BLUE_EDGE, lw=0.65, r=3.5, zorder=3)
    ax.text(P1_X + 98.0, 116.5, "Ref. Bank", color=STEEL_DARK, fontsize=6.8,
            weight="bold", ha="center", va="top", zorder=4)
    ax.text(P1_X + 98.0, 104.2, "24 seqs (8/8/8)", color=MUTED, fontsize=6.3,
            ha="center", va="top", zorder=4)

    # Optional Factual Peer Setup (clearly separating generation blind to y* vs W0 validation)
    rbox(P1_X + 5.5, 22.0, P1_W - 11, 64.5, AMBER_BG, AMBER_EDGE, lw=0.75, r=3.5, ls="--", zorder=3)
    ax.text(P1_X + 9.5, 82.0, "Factual Peers (Witnessed)", color=AMBER_DARK,
            fontsize=6.8, weight="bold", va="top", zorder=4)
    ax.text(P1_X + 9.5, 70.0, "1) Gen from $W_0$ (blind to $y^*$)",
            color=INK, fontsize=6.3, va="top", zorder=4)
    ax.text(P1_X + 9.5, 58.0, "2) Validate $W_0$: $\\bar{\\ell}(y_{\\mathrm{old}}) > \\bar{\\ell}(y^*)$",
            color=INK, fontsize=6.25, va="top", zorder=4)
    rbox(P1_X + 9.5, 27.5, 54.5, 15.0, CARD_BG, SAGE, lw=0.6, r=2.2, zorder=4)
    ax.text(P1_X + 36.7, 35.0, "Windows 7 ✓", color=SAGE_DARK, fontsize=6.4,
            ha="center", va="center", weight="bold", zorder=5)
    rbox(P1_X + 68.0, 27.5, 54.5, 15.0, CARD_BG, SAGE, lw=0.6, r=2.2, zorder=4)
    ax.text(P1_X + 95.2, 35.0, "Windows 8 ✓", color=SAGE_DARK, fontsize=6.4,
            ha="center", va="center", weight="bold", zorder=5)

    # Inter-stage arrows Stage 1 -> Stage 2
    arrow(P1_X + P1_W, 130.0, P2_X, 130.0, color=STEEL_DARK, lw=1.05, ms=8.0)
    arrow(P1_X + P1_W, 54.0, P2_X, 54.0, color=AMBER_DARK, lw=0.95, ls="--", ms=7.5)

    # =========================================================================
    # STAGE 2: PROBE AND RESTORE (mini grid stack + 3 signals + restore loop)
    # =========================================================================
    stack_x, stack_w = P2_X + 6.0, 52.0
    rbox(stack_x, 43.0, stack_w, 130.5, CARD_BG, GREEN_EDGE, lw=0.65, r=3.5, zorder=3)
    ax.text(stack_x + stack_w / 2.0, 169.0, "Grid $\\mathcal{C}_8$",
            color=SAGE_DARK, fontsize=6.9, weight="bold", ha="center", va="top", zorder=4)
    ax.text(stack_x + stack_w / 2.0, 157.5, "1 layer / trial",
            color=MUTED, fontsize=6.1, ha="center", va="top", zorder=4)

    grid_layers = [31, 30, 28, 24, 16, 8, 4, 0]
    row_top = 144.5
    row_h = 10.2
    row_gap = 2.3
    for idx, lyr in enumerate(grid_layers):
        ry = row_top - idx * (row_h + row_gap)
        is_active = (lyr == 8)
        is_veto = (lyr == 4)
        if is_active:
            fc, ec, tc, fw = CORAL_BG, CORAL_DARK, CORAL_DARK, "bold"
            lbl = f"L{lyr} ← trial"
        elif is_veto:
            fc, ec, tc, fw = "#E6F3EE", SAGE_DARK, SAGE_DARK, "bold"
            lbl = f"L{lyr} (safe)"
        else:
            fc, ec, tc, fw = "#F3F6F9", SLATE_LIGHT, MUTED, "normal"
            lbl = f"L{lyr}"
        rbox(stack_x + 4.0, ry - row_h, stack_w - 8.0, row_h, fc, ec, lw=0.65 if is_active else 0.45, r=1.8, zorder=4)
        ax.text(stack_x + stack_w / 2.0, ry - row_h / 2.0 - 0.1, lbl,
                color=tc, fontsize=6.3, weight=fw, ha="center", va="center", zorder=5)

    # Probe box & three measurement cards (right sub-column of Stage 2)
    mx, mw = P2_X + 68.5, 111.0
    rbox(mx, 149.0, mw, 24.5, "#EAF2F9", STEEL, lw=0.65, r=3.0, zorder=3)
    ax.text(mx + mw / 2.0, 169.0, "Short-run target edit $\\mathcal{E}$",
            color=STEEL_DARK, fontsize=6.8, weight="bold", ha="center", va="top", zorder=4)
    ax.text(mx + mw / 2.0, 158.2, "$m$ steps from $W_0$ → $W_\\ell^{(m)}$",
            color=INK, fontsize=6.35, ha="center", va="top", zorder=4)
    arrow(stack_x + stack_w, 77.0, mx, 161.0, color=CORAL_DARK, lw=0.9, rad=-0.16, ms=7.0)

    # Card 2a: Target Gain G_l
    rbox(mx, 118.5, mw, 26.0, CARD_BG, GREEN_EDGE, lw=0.6, r=3.0, zorder=3)
    ax.text(mx + 5.0, 140.5, "Target Gain $G_\\ell$", color=SAGE_DARK, fontsize=6.7, weight="bold", va="top", zorder=4)
    ax.text(mx + 5.0, 129.0, "$\\mathrm{NLL}(W_0) - \\mathrm{NLL}(W_\\ell^{(m)})$",
            color=INK, fontsize=6.3, va="top", zorder=4)
    ax.add_patch(Rectangle((mx + 89.5, 122.5), 6.0, 15.5, fc=SLATE_LIGHT, ec=SLATE, lw=0.4, zorder=4))
    ax.add_patch(Rectangle((mx + 98.5, 122.5), 6.0, 5.0, fc=SAGE, ec=SAGE_DARK, lw=0.4, zorder=4))
    arrow(mx + 92.5, 138.5, mx + 101.5, 128.5, color=SAGE_DARK, lw=0.75, ms=5.2)

    # Card 2b: Bank KL Drift K_l with explicitly labeled schematic distribution curves
    rbox(mx, 80.5, mw, 33.5, CARD_BG, GREEN_EDGE, lw=0.6, r=3.0, zorder=3)
    ax.text(mx + 5.0, 110.2, "Bank KL $K_\\ell$", color=STEEL_DARK, fontsize=6.7, weight="bold", va="top", zorder=4)
    ax.text(mx + 5.0, 99.0, "$D_{\\mathrm{KL}}(P_{W_0} \\,\\|\\, P_{W_\\ell^{(m)}})$",
            color=INK, fontsize=6.25, va="top", zorder=4)
    ax.text(mx + 5.0, 88.5, "full-vocab, 24 seqs", color=MUTED, fontsize=6.0, va="top", zorder=4)
    gx = np.linspace(0, 1, 40)
    g1 = np.exp(-((gx - 0.36) / 0.19) ** 2)
    g2 = np.exp(-((gx - 0.65) / 0.21) ** 2)
    cx0, cy0, cw, ch = mx + 79.0, 89.5, 28.0, 16.0
    ax.plot([cx0, cx0 + cw], [cy0, cy0], color=SLATE_LIGHT, lw=0.5, zorder=4)
    ax.fill_between(cx0 + gx * cw, cy0, cy0 + g1 * ch, color=SKY, alpha=0.55, zorder=4)
    ax.plot(cx0 + gx * cw, cy0 + g1 * ch, color=STEEL_DARK, lw=0.8, zorder=5)
    ax.fill_between(cx0 + gx * cw, cy0, cy0 + g2 * ch, color=CORAL, alpha=0.28, zorder=4)
    ax.plot(cx0 + gx * cw, cy0 + g2 * ch, color=CORAL_DARK, lw=0.8, ls="--", zorder=5)
    ax.text(cx0 + cw / 2.0, cy0 - 2.0, "schematic", color=MUTED, fontsize=5.6, style="italic",
            ha="center", va="top", zorder=6)

    # Card 2c: Optional Peer Flip Check (dashed amber)
    rbox(mx, 43.0, mw, 33.0, AMBER_BG, AMBER_EDGE, lw=0.7, r=3.0, ls="--", zorder=3)
    ax.text(mx + 5.0, 72.2, "Peer Flips (Witnessed)", color=AMBER_DARK, fontsize=6.6, weight="bold", va="top", zorder=4)
    ax.text(mx + 5.0, 61.0, "Flip iff $\\bar{\\ell}(y^*) > \\bar{\\ell}(y_{\\mathrm{old}})$",
            color=INK, fontsize=6.25, va="top", zorder=4)
    ax.text(mx + 5.0, 50.5, "L8: Win 7 ✗, Win 8 ✓", color=CORAL_DARK, fontsize=6.2, weight="bold", va="top", zorder=4)

    # Vertical stem from temp W_l^(m) down to 3 measurement cards
    for cy_mid in [131.5, 97.2, 59.5]:
        ax.plot([mx - 4.5, mx], [cy_mid, cy_mid], color=SAGE_DARK if cy_mid > 75 else AMBER_DARK,
                lw=0.75, ls="-" if cy_mid > 75 else "--", zorder=4)
    ax.plot([mx - 4.5, mx - 4.5], [59.5, 149.0], color=SAGE_DARK, lw=0.75, zorder=4)
    ax.plot([mx - 4.5, mx], [149.0, 149.0], color=SAGE_DARK, lw=0.75, zorder=4)

    # Explicit byte-restore W0 return loop banner at bottom of Stage 2
    rbox(P2_X + 6.0, 22.0, P2_W - 12, 15.5, "#E8F3EE", SAGE_DARK, lw=0.7, r=3.0, zorder=4)
    ax.text(P2_X + P2_W / 2.0, 29.7, "↺  Byte-restore $W_0$, then probe next $\\ell \\in \\mathcal{C}_8$",
            color=SAGE_DARK, fontsize=6.5, weight="bold", ha="center", va="center", zorder=5)
    arrow(mx + mw / 2.0, 43.0, mx + mw / 2.0, 37.7, color=SAGE_DARK, lw=0.85, ms=6.0)
    arrow(stack_x + stack_w / 2.0, 37.7, stack_x + stack_w / 2.0, 43.0, color=SAGE_DARK, lw=0.85, ms=6.0)

    # Inter-stage arrows Stage 2 -> Stage 3
    arrow(P2_X + P2_W, 126.0, P3_X, 126.0, color=STEEL_DARK, lw=1.05, ms=8.0)
    arrow(P2_X + P2_W, 59.5, P3_X, 59.5, color=AMBER_DARK, lw=0.95, ls="--", ms=7.5)

    # =========================================================================
    # STAGE 3: RANK AND DECIDE (readable branching Smooth / Witnessed / Abstain)
    # =========================================================================
    # Top row: Score formula (left) + explicit Abstain exit pill (right)
    rbox(P3_X + 5.5, 144.0, 102.0, 29.5, CARD_BG, AMBER_EDGE, lw=0.65, r=3.5, zorder=3)
    ax.text(P3_X + 56.5, 169.5, "$S_\\ell = \\frac{\\max(G_\\ell,0)}{1 + K_\\ell / 0.02}$",
            color=INK, fontsize=7.0, weight="bold", ha="center", va="top", zorder=4)
    ax.text(P3_X + 56.5, 151.8, "Rank $(-S_\\ell, K_\\ell, \\ell)$",
            color=MUTED, fontsize=6.1, ha="center", va="top", zorder=4)

    arrow(P3_X + 107.5, 158.8, P3_X + 115.0, 158.8, color=MUTED, lw=0.8, ms=6.0)
    rbox(P3_X + 115.5, 144.0, 42.0, 29.5, "#F4F6F8", SLATE, lw=0.65, r=3.0, zorder=3)
    ax.text(P3_X + 136.5, 168.5, "Abstain", color=INK, fontsize=6.4, weight="bold", ha="center", va="top", zorder=4)
    ax.text(P3_X + 136.5, 158.2, "$\\max S_\\ell \\leq 10^{-6}$", color=MUTED, fontsize=5.8, ha="center", va="top", zorder=4)
    ax.text(P3_X + 136.5, 150.2, "→ keep $W_0$", color=MUTED, fontsize=5.9, weight="bold", ha="center", va="top", zorder=4)

    # Case 9910 ranked trace (NO misleading combined bar for L24..16!)
    rbox(P3_X + 5.5, 91.5, P3_W - 11, 48.5, CARD_BG, AMBER_EDGE, lw=0.65, r=3.5, zorder=3)
    ax.text(P3_X + 9.5, 137.0, "Case 9910 Ranking ($S_\\ell$ & peers)",
            color=AMBER_DARK, fontsize=6.6, weight="bold", va="top", zorder=4)

    bar_x0, bar_max = P3_X + 27.5, 37.0
    # Row 1: L8 (bar + label)
    ty = 124.2
    ax.text(P3_X + 9.5, ty, "L8", color=INK, fontsize=6.4, weight="bold", va="center", zorder=5)
    ax.add_patch(Rectangle((bar_x0, ty - 2.9), bar_max, 5.8, fc=CORAL, ec=CORAL_DARK, lw=0.45, zorder=4))
    ax.text(bar_x0 + bar_max + 3.5, ty, "#1 (10.88) · Win 7 ✗", color=CORAL_DARK, fontsize=6.1, weight="bold", va="center", zorder=5)

    # Row 2: Honest note for the three intervening higher-ranked layers (NO fake single bar)
    ty = 114.2
    ax.text(P3_X + 9.5, ty, "L24, L28, L16: all flipped (≥1 ✗)",
            color=MUTED, fontsize=6.05, style="italic", va="center", zorder=5)

    # Row 3: L4 (bar + label)
    ty = 104.5
    ax.text(P3_X + 9.5, ty, "L4", color=INK, fontsize=6.4, weight="bold", va="center", zorder=5)
    bw4 = (S4 / S8) * bar_max
    ax.add_patch(Rectangle((bar_x0, ty - 2.9), bw4, 5.8, fc=SAGE, ec=SAGE_DARK, lw=0.45, zorder=4))
    ax.text(bar_x0 + bar_max + 3.5, ty, "10.81 · 0 flips ✓ (veto)", color=SAGE_DARK, fontsize=6.1, weight="bold", va="center", zorder=5)

    # Row 4: L31 (zero bar + label)
    ty = 96.0
    ax.text(P3_X + 9.5, ty, "L31", color=MUTED, fontsize=6.1, va="center", zorder=5)
    ax.add_patch(Rectangle((bar_x0, ty - 2.2), 1.4, 4.4, fc=SLATE_LIGHT, ec=SLATE, lw=0.4, zorder=4))
    ax.text(bar_x0 + bar_max + 3.5, ty, "0.00 (rejected)", color=MUTED, fontsize=6.0, va="center", zorder=5)

    # Explicit branching decision paths below Case 9910 trace:
    # Left narrow track: Direct Smooth -> L8 commit arrow
    # Right card: Safe-Plateau Veto -> Witnessed -> L4 commit arrow
    sm_x = P3_X + 19.5
    arrow(sm_x, 91.5, sm_x, 45.0, color=STEEL_DARK, lw=1.05, ms=7.0)
    rbox(P3_X + 5.5, 57.5, 28.0, 22.0, "#EDF4FA", STEEL, lw=0.6, r=2.5, zorder=5)
    ax.text(sm_x, 73.0, "Smooth", color=STEEL_DARK, fontsize=5.85, weight="bold", ha="center", va="center", zorder=6)
    ax.text(sm_x, 63.0, "→ L8", color=INK, fontsize=6.0, weight="bold", ha="center", va="center", zorder=6)

    vx, vw = P3_X + 37.0, P3_W - 42.5
    rbox(vx, 49.8, vw, 37.2, AMBER_BG, AMBER_EDGE, lw=0.75, r=3.0, ls="--", zorder=3)
    ax.text(vx + 4.5, 83.6, "Safe-Plateau Veto (Witnessed)", color=AMBER_DARK,
            fontsize=6.25, weight="bold", va="top", zorder=4)
    ax.text(vx + 4.5, 72.8, "Best 0-flip $\\ell$: $K_\\ell\\leq 0.02,\\; S_\\ell\\geq 0.5S_{\\ell_1}$",
            color=INK, fontsize=6.0, va="top", zorder=4)
    ax.text(vx + 4.5, 61.8, "0 flips / empty plateau → keep top",
            color=MUTED, fontsize=5.85, va="top", zorder=4)

    arrow(vx + vw / 2.0, 91.5, vx + vw / 2.0, 87.3, color=AMBER_DARK, lw=0.9, ls="--", ms=6.2)
    arrow(vx + vw / 2.0, 49.8, vx + vw / 2.0, 44.8, color=AMBER_DARK, lw=0.95, ls="--", ms=6.8)

    # Final Commit box showing both explicit endpoints
    rbox(P3_X + 5.5, 22.0, P3_W - 11, 22.5, BLUE_HDR, STEEL_DARK, lw=0.85, r=3.5, zorder=4)
    ax.text(P3_X + P3_W / 2.0, 38.2, "Commit One Full Edit $\\mathcal{E}(W_0, r, \\ell^*)$",
            color=STEEL_DARK, fontsize=6.7, weight="bold", ha="center", va="center", zorder=5)
    ax.text(P3_X + P3_W / 2.0, 28.0, "Smooth: L8  ·  Witnessed: L4 (from restored $W_0$)",
            color=INK, fontsize=6.05, ha="center", va="center", zorder=5)

    # Bottom clean legend strip
    ly = 7.2
    ax.plot([10, 26], [ly, ly], color=STEEL_DARK, lw=1.15)
    ax.text(30, ly, "Smooth F-PER path", fontsize=6.5, color=INK, va="center")
    ax.plot([126, 142], [ly, ly], color=AMBER_DARK, lw=1.05, ls="--")
    ax.text(146, ly, "Witnessed-only path (peer generation blind to $y^*$; $W_0$ validation uses $y_{\\mathrm{old}}, y^*$)",
            fontsize=6.4, color=AMBER_DARK, va="center")
    ax.text(W - 4, ly, "✓ retained  ✗ flipped", fontsize=6.4, color=MUTED, va="center", ha="right")

    save_fig(fig, "fig3_workflow")


SIGNALS = [
    ("G -> full_gain", "G → Full target gain"),
    ("G -> Eff", "G → Eff"),
    ("K -> Gen-Reg-K", "K → Reg-K"),
    ("K -> Gen-Reg-C", "K → Reg-C"),
    ("K -> Loc-Reg", "K → Loc-Reg"),
    ("any_peer_flip -> Loc-Reg", "Peer flip → Loc-Reg"),
    ("Smooth score -> H-Score", "Smooth score → H"),
]
TERMS = {"grid": AMBER, "score": STEEL, "horizon": SLATE, "witness": SAGE}
TERM_EDGES = {"grid": AMBER_DARK, "score": STEEL_DARK, "horizon": MUTED, "witness": SAGE_DARK}


def make_fig4() -> None:
    """Two-column RQ2 mechanism figure: signal correspondence + signed oracle-gap decomposition."""
    models = load_json("phase6/p62_rq2_mechanisms/summary.json")["models"]

    fig = plt.figure(figsize=(7.05, 2.48))
    panels = fig.add_gridspec(
        1, 2, left=0.008, right=0.992, bottom=0.165, top=0.765,
        width_ratios=[1.15, 1.0], wspace=0.18,
    )
    left = panels[0].subgridspec(1, 3, width_ratios=[0.30, 0.56, 0.14], wspace=0)
    ax = fig.add_subplot(left[0, 1])
    gap = fig.add_subplot(panels[1])

    ax.axvline(0, color=SLATE, ls="--", lw=0.75, zorder=1)
    ax.set_xlim(-0.22, 0.80)
    ax.set_ylim(len(SIGNALS) - 0.55, -0.55)
    ax.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticks(range(len(SIGNALS)), [label for _, label in SIGNALS])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.grid(axis="x", zorder=0)
    ax.set_xlabel(r"Mean within-request Spearman $\rho$ (95% CI)", labelpad=2.5)

    model_markers = []
    for (tag, model), offset, marker, color, edge in zip(
        MODELS.items(), [-0.16, 0.16], ["o", "s"], [STEEL, SAGE], [STEEL_DARK, SAGE_DARK]
    ):
        stats = [models[tag]["correlations"][key] for key, _ in SIGNALS]
        means = np.array([stat["mean_rho"] for stat in stats])
        low, high = np.array([stat["ci95"] for stat in stats]).T
        ax.errorbar(
            means, np.arange(len(SIGNALS)) + offset, xerr=[means - low, high - means],
            fmt=marker, color=color, mec=edge, mew=0.5, ms=3.8, lw=1.05, capsize=1.8, capthick=0.8,
            zorder=4,
        )
        model_markers.append(
            Line2D([], [], ls="none", marker=marker, color=color, mec=edge, mew=0.5, ms=4.3, label=model)
        )

    for y, (key, _) in enumerate(SIGNALS):
        counts = [models[tag]["correlations"][key]["n_defined"] for tag in MODELS]
        ax.text(
            1.13, y, "/".join(map(str, counts)), fontsize=7.3, color=INK,
            transform=ax.get_yaxis_transform(), ha="center", va="center",
        )
    ax.text(1.13, 1.03, "n (L/Q)", ha="center", transform=ax.transAxes, weight="bold", fontsize=7.3)
    n_corr, = {models[tag]["correlations"][key]["n_total"] for tag in MODELS for key, _ in SIGNALS}
    fig.text(
        0.01, 0.968, f"(a) Within-request signal correspondence (n={n_corr})",
        va="top", fontsize=8.2, weight="bold",
    )
    fig.legend(
        handles=model_markers, loc="upper left", bbox_to_anchor=(0.01, 0.892),
        ncol=2, handlelength=0.9, columnspacing=1.1, handletextpad=0.35, borderaxespad=0,
    )

    gap.axvline(0, color=SLATE, lw=0.75, zorder=2)
    gap.spines["left"].set_visible(False)
    gap.grid(axis="x", zorder=0)
    gap.set(xlim=(-0.18, 0.46), ylim=(12.2, -0.95), xticks=[-0.1, 0.0, 0.1, 0.2, 0.3, 0.4])

    term_yticks = []
    term_ylabels = []
    for (tag, model), start, config, grid_label in zip(
        MODELS.items(),
        [0, 6.4],
        ["C8", "dense"],
        ["C8 grid · total $O_8 - W_7$", "15-layer grid · total $O_D - W_7$"],
    ):
        oracle = models[tag]["oracle"]
        terms = oracle["terms"][config]
        np.testing.assert_allclose(
            sum(terms[k]["mean"] for k in TERMS), terms["total"]["mean"], rtol=0, atol=1e-12
        )
        assert all(terms[k]["n"] == oracle["n"] for k in (*TERMS, "total"))
        gap.text(
            0.015, start, f"{model} · {grid_label}", va="center", weight="bold",
            transform=gap.get_yaxis_transform(), fontsize=7.3,
            bbox=dict(fc="white", ec="none", pad=0.6),
        )
        for row, key in enumerate((*TERMS, "total"), start=1):
            value = terms[key]["mean"]
            y = start + row
            term_yticks.append(y)
            term_ylabels.append(key.title())
            if tag == "llama3.1" and key == "grid":
                # Explicitly denote off-grid untested rather than plotting a misleading 0.000 bar
                gap.text(
                    0.012, y, "off-grid untested", va="center", ha="left",
                    fontsize=7.0, style="italic", color=MUTED,
                )
                continue
            if key == "total":
                gap.plot(value, y, "D", color=INK, ms=4.0, zorder=5)
            else:
                gap.barh(
                    y, value, height=0.58, color=TERMS[key], edgecolor=TERM_EDGES[key],
                    lw=0.5, zorder=3,
                )
            gap.annotate(
                f"{value:+.3f}" if value else f"{value:.3f}", (value, y),
                xytext=(4.5 if value >= 0 else -3.5, 0), textcoords="offset points",
                va="center", ha="right" if value < 0 else "left", fontsize=7.1,
                weight="bold" if key == "total" else "normal",
            )
    gap.set_yticks(term_yticks, term_ylabels, fontsize=6.9)
    gap.tick_params(axis="y", length=0, pad=2.5)

    n_gap, = {models[tag]["oracle"]["n"] for tag in MODELS}
    residual = max(models[tag]["oracle"]["max_abs_residual"] for tag in MODELS)
    gap.set_xlabel(rf"Signed $\Delta H$ contribution (exact residual = {residual:g})", labelpad=2.5)
    fig.text(
        gap.get_position().x0 - 0.045, 0.968,
        f"(b) Signed oracle-gap decomposition (n={n_gap})",
        va="top", fontsize=8.2, weight="bold",
    )
    handles = [Patch(facecolor=TERMS[k], edgecolor=TERM_EDGES[k], lw=0.5, label=k.title()) for k in TERMS]
    handles.append(Line2D([], [], ls="none", marker="D", color=INK, ms=4.0, label="Total"))
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(gap.get_position().x0 - 0.045, 0.892),
        ncol=5, columnspacing=0.75, handlelength=0.85, handletextpad=0.3, borderaxespad=0,
    )
    save_fig(fig, "fig4_witness_audit")


def main() -> None:
    FIG_DIR.mkdir(exist_ok=True, parents=True)
    PREVIEW_DIR.mkdir(exist_ok=True, parents=True)
    make_fig1()
    make_fig2_layer_scan()
    make_fig3_workflow()
    make_fig4()


if __name__ == "__main__":
    main()
