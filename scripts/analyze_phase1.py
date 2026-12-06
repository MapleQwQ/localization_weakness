#!/usr/bin/env python3
"""Aggregate available Phase 1 runs into tables, figures, and a Chinese report."""

import argparse
from collections import Counter, defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import mean
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from locweak.phase1 import METRICS, read_rows, write_json


DIAGNOSTICS = ("score_effect_rho", "score_gen_rho", "score_locality_rho", "top_20_hit")
BIAS = ("norm_rho", "normalized_depth", "tie_count", "tie_fraction", "used_l2_tiebreak",
        "max_restoration", "last_two_layers", "half_selected_layer", "agrees_with_half")
DAMAGE = ("avoidable_loc_damage", "avoidable_gen_damage")
COST = ("loc_time_s", "edit_time_s", "evaluation_time_s", "cost_ratio",
        "loc_forward_passes", "loc_backward_passes", "loc_peak_vram_bytes",
        "edit_forward_passes", "edit_backward_passes", "edit_peak_vram_bytes")
GROUP = ("task", "model", "dataset", "perturbation")
SCHEMAS = {
    "rq1_controlled": ("locator", "n", "n_edits", *METRICS, "delta_swap", "mean_layer"),
    "rq1_layer_scan": ("kind", "locator", "layer", "n", *METRICS, *DIAGNOSTICS),
    "rq1_bias_audit": ("locator", "n", "mean_layer", "mode_layer", "layer_entropy_bits", *BIAS),
    "rq2_avoidable_damage": ("locator", "n", "tolerance", *DAMAGE, "eff_loc_min_layer_gap", "eff_gen_min_layer_gap"),
    "rq2_sequential": ("locator", "checkpoint", "n", *METRICS),
    "rq3_stability_cost": ("kind", "locator", "n", "agreement", "uses_prompt", *COST),
    "rq3_compatibility": ("locator", "status", "evaluation_status", "reason", "n", "n_edits",
                          "selected_layers", *METRICS, *COST),
}
LABELS = {
    "task": "任务", "model": "模型", "dataset": "数据集", "perturbation": "扰动",
    "locator": "定位器", "kind": "类别", "n": "样本数", "n_edits": "完成编辑数",
    "delta_swap": "互换增益", "layer": "层", "mean_layer": "平均选层", "mode_layer": "众数选层",
    "layer_entropy_bits": "选层熵（比特）", "score_effect_rho": "得分与 H-Score 的 ρ",
    "score_gen_rho": "得分与 Gen 的 ρ", "score_locality_rho": "得分与局部保持率的 ρ",
    "top_20_hit": "前 20% 命中率", "norm_rho": "L2 距离与隐藏状态范数的 ρ",
    "normalized_depth": "归一化深度", "tie_count": "平局层数", "tie_fraction": "平局层比例",
    "used_l2_tiebreak": "L2 决胜比例", "max_restoration": "最高恢复率",
    "last_two_layers": "末两层比例", "half_selected_layer": "限制深度后的平均选层",
    "agrees_with_half": "与限制深度选层的一致率", "tolerance": "成功率容差",
    "avoidable_loc_damage": "可避免局部退化", "avoidable_gen_damage": "可避免通用退化",
    "eff_loc_min_layer_gap": "最高成功率层与最小局部退化层的距离",
    "eff_gen_min_layer_gap": "最高成功率层与最小通用退化层的距离",
    "checkpoint": "累计编辑数", "agreement": "一致率", "uses_prompt": "是否读取编辑提示",
    "loc_time_s": "定位耗时（秒）", "edit_time_s": "编辑耗时（秒）",
    "evaluation_time_s": "评估耗时（秒）", "cost_ratio": "定位耗时占比",
    "loc_forward_passes": "定位前向次数", "loc_backward_passes": "定位反向次数",
    "loc_peak_vram_bytes": "定位峰值显存（字节）", "edit_forward_passes": "编辑前向次数",
    "edit_backward_passes": "编辑反向次数", "edit_peak_vram_bytes": "编辑峰值显存（字节）",
    "status": "兼容性", "evaluation_status": "验证状态", "reason": "结构原因",
    "selected_layers": "逐样本选层",
}
VALUES = {"factual": "事实", "safety": "安全", "code": "代码",
          "native": "原生", "compatible": "兼容", "incompatible": "结构不兼容",
          "pending": "待验证", "structural": "按结构判定", "evaluated": "已评估",
          "seed": "种子", "paraphrase": "提示变体", "cost": "耗时与资源",
          "profile": "逐层编辑", "diagnostic": "定位诊断"}


def _mean(values):
    present = [value for value in values if value is not None]
    return mean(present) if present else None


def _means(rows, fields):
    return {field: _mean(row.get(field) for row in rows) for field in fields}


def _group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups.items()


def _metrics(rows):
    values = [row.get("metrics", {}) for row in rows]
    return {**_means(values, METRICS),
            **{f"{field}_n": sum(row.get(field) is not None for row in values) for field in METRICS}}


def _cost(row):
    loc = row.get("location", {}).get("cost", {})
    edit = row.get("edit_cost", row.get("cost", {}))
    return {"loc_time_s": loc.get("time_s"), "edit_time_s": edit.get("time_s"),
            "evaluation_time_s": row.get("evaluation_cost", {}).get("time_s"),
            "cost_ratio": row.get("cost_ratio"),
            **{f"{name}_{field}": part.get(field) for name, part in (("loc", loc), ("edit", edit))
               for field in ("forward_passes", "backward_passes", "peak_vram_bytes")}}


def _selection(rows):
    layers = [row["selected_layers"][0] for row in rows if row.get("selected_layers")]
    counts = Counter(layers)
    return {"mean_layer": _mean(layers),
            "mode_layer": min(counts, key=lambda layer: (-counts[layer], layer)) if counts else None,
            "layer_entropy_bits": -sum((n / len(layers)) * math.log2(n / len(layers))
                                       for n in counts.values()) if counts else None}


def _layer_gap(rows, regression):
    scores = {row["layer"]: row["metrics"]["Eff"] for row in rows if row["metrics"]["Eff"] is not None}
    damage = {row["layer"]: row["metrics"][regression] for row in rows
              if row["metrics"][regression] is not None}
    if not scores or not damage:
        return None
    best, safest = max(scores.values()), min(damage.values())
    return min(abs(layer - other) for layer, score in scores.items() if score == best
               for other, rate in damage.items() if rate == safest)


def _metadata(settings):
    return {key: (settings.get(key) if key not in ("dataset", "perturbation") or settings["task"] == "code"
                  else None) for key in GROUP}


def collect(root):
    tables = {name: [] for name in SCHEMAS}
    plots = {"profiles": {}, "dinm": {}, "sequential": {}}
    for path in sorted(root.glob("*/*/baseline.json")):
        base = json.loads(path.read_text(encoding="utf-8"))
        meta = _metadata(base["settings"])
        key = tuple(meta.values())
        directory = path.parent
        stage = base["settings"]["stage"]

        def read(name):
            return list(read_rows(directory / f"{name}.jsonl"))

        def add(table, **fields):
            tables[table].append({**meta, **fields})

        if stage == "controlled":
            for locator, data in _group(read("controlled_results") + read("kn_results"), lambda r: r["locator"]):
                selection = _selection([row["location"] for row in data])
                add("rq1_controlled", locator=locator, n=len(data),
                    n_edits=sum("metrics" in row for row in data), **_metrics(data),
                    **_means(data, ("delta_swap",)), mean_layer=selection["mean_layer"])
                add("rq3_stability_cost", locator=locator, kind="cost", n=len(data),
                    **_means([_cost(row) for row in data], COST))
        elif stage == "layer_scan":
            profiles = read("layer_profiles")
            locations = read("locators")
            diagnostics = read("diagnostics")
            curves = []
            for layer, data in _group(profiles, lambda r: r["layer"]):
                record = {"kind": "profile", "layer": layer, "n": len(data), **_metrics(data)}
                curves.append(record)
                add("rq1_layer_scan", **record)
            markers = {}
            for method, data in _group(locations, lambda r: r["method"]):
                selection = _selection(data)
                markers[method] = selection
                finished = {row["case_id"]: row["bias"] for row in diagnostics
                            if row["method"] == method and row["tolerance"] == 0.05}
                bias = [found for row in data if (found := finished.get(row["case_id"], row.get("bias")))]
                add("rq1_bias_audit", locator=method, n=len(data), bias_n=len(bias), **selection,
                    **_means(bias, BIAS))
                if method == "DINM-Loc":
                    plots["dinm"][key] = [row["metadata"] for row in data]
            if curves:
                plots["profiles"][key] = (curves, markers)
            for (method, tol), data in _group(diagnostics, lambda r: (r["method"], r["tolerance"])):
                if tol == 0.05:
                    add("rq1_layer_scan", kind="diagnostic", locator=method, n=len(data),
                        **_means(data, DIAGNOSTICS))
                add("rq2_avoidable_damage", locator=method, tolerance=tol, n=len(data),
                    **_means(data, DAMAGE))
            complete = [rows for _, rows in _group(profiles, lambda r: r["case_id"])
                        if len(rows) == base.get("depth")]
            if complete:
                add("rq2_avoidable_damage", n=len(complete),
                    eff_loc_min_layer_gap=_mean(_layer_gap(rows, "Loc-Reg") for rows in complete),
                    eff_gen_min_layer_gap=_mean(_layer_gap(rows, "Gen-Reg") for rows in complete))
        elif stage == "sequential":
            sequential = read("sequential_results")
            if sequential:
                plots["sequential"][key] = sequential
            for row in sequential:
                add("rq2_sequential", locator=row["method"], checkpoint=row["checkpoint"],
                    n=len(row["case_ids"]), **_metrics([row]))
        elif stage == "stability_cross":
            for (method, kind), data in _group(read("stability"), lambda r: (r["method"], r["kind"])):
                add("rq3_stability_cost", locator=method, kind=kind, n=len(data),
                    agreement=_mean(row["agreement"] for row in data),
                    agreement_n=sum(row["agreement"] is not None for row in data),
                    uses_prompt=all(row["uses_prompt"] for row in data),
                    loc_time_s=_mean(run["loc_time_s"] for row in data for run in row["runs"]))
            partial = read("compatibility")
            matrix_path = directory / "compatibility_matrix.json"
            if matrix_path.exists():
                matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
                cells = {method: tasks[meta["task"]] for method, tasks in matrix.items()}
            else:
                cells = {method: {"evaluation_status": "pending"}
                         for method, _ in _group(partial, lambda r: r["locator"])}
            for locator, cell in cells.items():
                records = cell.get("records", [row for row in partial if row["locator"] == locator])
                add("rq3_compatibility", locator=locator, status=cell.get("status"),
                    evaluation_status=cell["evaluation_status"], reason=cell.get("reason"),
                    n=len(records), n_edits=sum("metrics" in row for row in records),
                    selected_layers=[row["location"].get("selected_layers", []) for row in records],
                    **_metrics(records), **_means([_cost(row) for row in records], COST))
    return tables, plots


def _display(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, list):
        return json.dumps(value, ensure_ascii=False)
    return str(VALUES.get(value, value)).replace("|", r"\|").replace("\n", " ")


def _markdown(rows, columns):
    cols = [col for col in columns if any(row.get(col) is not None for row in rows)]
    if not cols:
        return "当前没有可汇总的记录。\n"
    header = "| " + " | ".join(LABELS.get(col, col) for col in cols) + " |"
    separator = "| " + " | ".join("---" for _ in cols) + " |"
    return "\n".join([header, separator,
                      *("| " + " | ".join(_display(row.get(col)) for col in cols) + " |" for row in rows)]) + "\n"


def write_report(root, tables):
    def table(name, fields, *, filt=lambda row: True):
        return _markdown([row for row in tables[name] if filt(row)], (*GROUP, *fields))

    sections = [
        "# 第一阶段实证研究汇总",
        "结果来自当前已写入的开发集实验记录。表中比例按 0 至 1 表示，横线表示指标无法计算或记录尚未产生。"
        "各指标使用可计算样本取均值，分母可在汇总数据中查看。",
        "## RQ1　定位器的编辑效果",
        "### 控制变量下的单次编辑比较",
        "互换增益取同一样本在自身选层和跨样本互换选层上的 H-Score 之差。",
        table("rq1_controlled", ("locator", "n", "Eff", "Gen", "H-Score", "delta_swap")),
        "### 全层扫描的定位诊断",
        table("rq1_layer_scan", ("locator", "n", *DIAGNOSTICS), filt=lambda row: row["kind"] == "diagnostic"),
        "### 选层偏差",
        table("rq1_bias_audit", ("locator", "n", "mean_layer", "layer_entropy_bits", *BIAS)),
        "## RQ2　能力退化与可避免损伤",
        "### 单次编辑后的退化率",
        table("rq1_controlled", ("locator", "n", "Loc-Reg", "Gen-Reg-K", "Gen-Reg-C", "Gen-Reg")),
        "### 全层扫描中的可避免损伤",
        table("rq2_avoidable_damage", ("locator", "n", "tolerance", *DAMAGE,
                                     "eff_loc_min_layer_gap", "eff_gen_min_layer_gap")),
        "### 连续编辑检查点",
        table("rq2_sequential", ("locator", "checkpoint", *METRICS)),
        "## RQ3　跨任务兼容性、定位稳定性与资源开销",
        "### 跨任务验证",
        "代码任务中的 FiDAL 和 KN 使用基础模型在清洁提示上生成且通过测试的代码作为参考。"
        "KN 使用神经元级编辑器，其余定位器使用任务对应的单层编辑器。",
        table("rq3_compatibility", ("locator", "status", "evaluation_status", "reason", "n", "n_edits",
                                    "Eff", "Gen", "H-Score", "loc_time_s")),
        "### 种子与提示变体",
        table("rq3_stability_cost", ("locator", "kind", "n", "agreement", "uses_prompt"),
              filt=lambda row: row["kind"] != "cost"),
        "### 单次编辑开销",
        table("rq3_stability_cost", ("locator", "n", *COST), filt=lambda row: row["kind"] == "cost"),
    ]
    (root / "phase1_report_zh.md").write_text("\n\n".join(section.rstrip() for section in sections) + "\n",
                                              encoding="utf-8")


def _plot_name(prefix, key, keys):
    task, model, dataset, perturbation = key
    short = model if prefix == "dinm_norm_bias" else f"{task}_{model}"
    if task == "code" and (dataset, perturbation) != ("humaneval", "C3"):
        if sum(other[:2] == key[:2] for other in keys) > 1:
            short += f"_{dataset}_{perturbation}"
    return f"{prefix}_{short}.png"


def make_figures(root, plots):
    if not any(plots.values()):
        return False
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.ticker import MaxNLocator
    except ImportError:
        return False

    destination = root / "figures"
    destination.mkdir(exist_ok=True)
    colors = ("#11668B", "#B34E0B", "#216D51", "#763A86", "#86610D", "#343A40")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 10, "legend.frameon": False})

    def save(fig, name):
        fig.savefig(destination / name, dpi=300, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    def series(ax, x, rows, fields):
        for field, color in zip(fields, colors):
            values = [row.get(field) for row in rows]
            if any(value is not None for value in values):
                ax.plot(x, [float("nan") if value is None else value for value in values],
                        color=color, lw=1.8, marker="o", markersize=3, label=field)
        ax.grid(axis="y", alpha=0.25)
        ax.set_ylim(-0.02, 1.02)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="best")

    for key, (rows, markers) in plots["profiles"].items():
        rows = sorted(rows, key=lambda row: row["layer"])
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8.2, 6), layout="constrained")
        for ax, fields in zip(axes, (("Eff", "Gen", "H-Score"), ("Loc-Reg", "Gen-Reg-K", "Gen-Reg-C"))):
            series(ax, [row["layer"] for row in rows], rows, fields)
            for idx, (label, values) in enumerate(markers.items()):
                if values["mean_layer"] is not None:
                    ax.axvline(values["mean_layer"], color=colors[idx % len(colors)], ls="--", lw=1,
                               alpha=0.6, label=f'{label} mean' if ax is axes[0] else None)
        axes[0].legend(loc="upper left", bbox_to_anchor=(1, 1))
        axes[0].set_ylabel("Edit performance")
        axes[1].set(ylabel="Regression rate", xlabel="Layer (zero-based)")
        save(fig, _plot_name("layer_tradeoff", key, plots["profiles"]))
    for key, rows in plots["dinm"].items():
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(6.8, 5.5), layout="constrained")
        for ax, field, label, color in zip(axes, ("per_layer_l2_dist", "per_layer_base_hidden_norm"),
                                          ("Safe/unsafe L2 distance", "Unsafe hidden-state norm"), colors):
            layers = sorted({int(layer) for row in rows for layer in row[field]})
            ax.plot(layers, [_mean(row[field].get(str(layer)) for row in rows) for layer in layers],
                    color=color, lw=1.8, marker="o", markersize=3)
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=0.25)
        axes[-1].set_xlabel("Layer (zero-based)")
        axes[-1].xaxis.set_major_locator(MaxNLocator(integer=True))
        save(fig, _plot_name("dinm_norm_bias", key, plots["dinm"]))
    for key, rows in plots["sequential"].items():
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(9, 3.8), layout="constrained")
        checkpoints = sorted({row["checkpoint"] for row in rows})
        for ax, metric in zip(axes, ("Gen-Reg-K", "Gen-Reg-C")):
            for i, (method, data) in enumerate(_group(rows, lambda r: r["method"])):
                by_step = {row["checkpoint"]: row["metrics"].get(metric) for row in data}
                if any(value is not None for value in by_step.values()):
                    ax.plot(checkpoints, [by_step[k] if by_step.get(k) is not None else float("nan")
                                          for k in checkpoints], color=colors[i % len(colors)],
                            marker="o", lw=1.8, label=method)
            ax.set(title=metric, xlabel="Cumulative edits", xticks=checkpoints, ylim=(-0.02, 1.02))
            ax.grid(axis="y", alpha=0.25)
        axes[0].set_ylabel("Regression rate")
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            axes[0].legend(handles, labels)
        save(fig, _plot_name("sequential_degradation", key, plots["sequential"]))
    return True


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/phase1",
                        help="Phase 1 run directory and summary destination")
    args = parser.parse_args(argv)
    tables, plots = collect(args.output_dir)
    summary = args.output_dir / "summary"
    summary.mkdir(parents=True, exist_ok=True)
    write_json(summary / "tables.json", tables)
    for name, rows in tables.items():
        fields = list(dict.fromkeys((*GROUP, *SCHEMAS[name], *(field for row in rows for field in row))))
        with (summary / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows({field: json.dumps(value, ensure_ascii=False) if isinstance(value, list) else value
                              for field, value in row.items()} for row in rows)
    write_report(args.output_dir, tables)
    make_figures(args.output_dir, plots)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
