"""在 CPU 上从六个冻结结果生成论文数表与逐案审计。"""

from pathlib import Path

import numpy as np

from . import assets
from .phase1 import METRICS, write_json
from .phase2_r2 import normalized
from .phase2_r4 import CONTROL, FIXED, NATIVE, PER, SMOOTH, WITNESSED
from .phase2_r4_report import _audit, _table, clopper_pearson, paired_subject_bootstrap
from .phase3_eval import COMMON, FACTUAL, G_ONLY, P3_DISASTER_GEN_REG_C, P3_GROUPS


def _mean(values):
    return float(np.mean(values)) if values else None


def _percentile(values, p):
    return float(np.percentile(values, p)) if values else None


def _differences(groups, base, comparators):
    """每个块在各组恰好出现一次，块内先对模型等权。"""
    comparisons = {}
    for other in comparators:
        metrics = {}
        for metric in METRICS:
            blocks = {}
            for rows in groups:
                for row in rows:
                    scores = row["metrics"]
                    diff = scores[base][metric] - scores[other][metric]
                    blocks.setdefault(row["block"], []).append(diff)
            if any(len(v) != len(groups) for v in blocks.values()):
                raise ValueError("配对块不完整")
            metrics[metric] = paired_subject_bootstrap(blocks) if blocks else None
        comparisons[other] = metrics
    return comparisons


def _group_summary(rows, methods):
    endpoints, stability, timing = {}, {}, {}
    for method in methods:
        scores = [r["metrics"][method] for r in rows]
        endpoints[method] = dict(n=len(rows), returned=sum(r["methods"][method] is not None for r in rows),
                                 disaster=sum(s["Gen-Reg-C"] >= P3_DISASTER_GEN_REG_C for s in scores),
                                 gen_reg_ge_030=sum(s["Gen-Reg"] >= .30 for s in scores),
                                 **{k: _mean([s[k] for s in scores]) for k in METRICS})
        if method + "-Rebuilt" in methods:
            audit = method + "-Rebuilt"
            drift = {k: [r["metrics"][audit][k] - r["metrics"][method][k] for r in rows] for k in METRICS}
            h = drift["H-Score"]
            repeats = [r["repeat"][method] for r in rows if r["repeat"][method] is not None]
            stability[method] = dict(agreement=_mean([r["methods"][method] == r["methods"][audit] for r in rows]),
                                     mean_h_drift=_mean(h), max_abs_h_drift=max(map(abs, h), default=None),
                                     mean_drift={k: _mean(values) for k, values in drift.items()},
                                     same_bank_repeat=_mean(repeats), repeat_n=len(repeats))
        hot, total = [], []
        for row in rows:
            t, edit = row["hot_s"][method], row["edit_time_s"][method]
            if method == G_ONLY and t is None:
                continue
            if t is None or method == G_ONLY or min(t, edit) < 0 or not np.isfinite(t + edit):
                raise ValueError("统一热定位计时无效")
            hot.append(t)
            total.append(t + edit)
        timing[method] = dict(hot_p50=_percentile(hot, 50), hot_p95=_percentile(hot, 95),
                              e2e_p95=_percentile(total, 95))
    return endpoints, stability, timing


def _safety(rows):
    table = {}
    for method in (SMOOTH, NATIVE, FIXED, PER):
        diagnostics = [r["safety_locality_diag"][method] for r in rows]
        summary = {}
        for limit in (600, 160):
            low = sum(d[f"fluent_false_{limit}"] for d in diagnostics)
            n = sum(len(d[f"locality_{limit}"]) for d in diagnostics)
            reg = [d[f"loc_reg_{limit}"] for d in diagnostics if d[f"loc_reg_{limit}"] is not None]
            summary.update({f"fluent_false_{limit}": low/n if n else None, f"outputs_{limit}": n,
                            f"loc_reg_{limit}": _mean(reg), f"loc_n_{limit}": len(reg)})
        paired = [d["loc_reg_600"] - d["loc_reg_160"] for d in diagnostics
                  if d["loc_reg_600"] is not None and d["loc_reg_160"] is not None]
        table[method] = dict(summary, paired_n=len(paired), loc_reg_difference=_mean(paired))
    return table


def _factual(by_model, manifest):
    cases = manifest["cases"]
    expected = {r["case_id"]: r for r in cases}
    subjects = {normalized(c["subject"]) for c in cases}
    if len(expected) != len(cases) or len(cases) != manifest["n_subjects"] or len(subjects) != len(cases):
        raise ValueError("配对主体数不符")
    counts, prefix = manifest["test_240"], manifest["test_240_both_ids"]
    if sum(counts.values()) != 240 or counts["both"] != len(set(prefix)) or len(prefix) != counts["both"]:
        raise ValueError("前缀四格表与共同合格清单不符")
    events, overlaps = [], set()
    valid = flipped = 0
    for model, rows in by_model.items():
        if {r["case_id"] for r in rows} != expected.keys():
            raise ValueError("事实组配对请求不齐")
        for r in rows:
            case = expected[r["case_id"]]
            if (any(case[k] != r[k] for k in ("subject", "relation_id", "blind_source"))
                    or r["block"] != normalized(case["subject"])
                    or (r["case_id"] in prefix) != (r["blind_source"] == "test_240")):
                raise ValueError("事实组与配对清单不一致")
            valid += bool(r["witness"]["witness_valid_entities"])
            flipped += r["top_flipped"]
            if r["natural_overlap"]:
                overlaps.add(r["case_id"])
            for event in _audit([r], model):
                loc, h = event["loc_reg"], event["h_score"]
                events.append(dict(event, delta_loc_reg=loc[1]-loc[0], delta_h=h[1]-h[0],
                                   natural_overlap=r["natural_overlap"]))
    subsets = {}
    for label, ids in (("全部", set(expected)), ("剔除自然重合", expected.keys()-overlaps),
                       ("原封存前缀", expected.keys() & set(prefix))):
        groups = {m: [r for r in rows if r["case_id"] in ids] for m, rows in by_model.items()}
        comps = (SMOOTH, CONTROL, NATIVE, FIXED, PER)
        diffs = {m: _differences([rows], WITNESSED, comps) for m, rows in groups.items()}
        macro = _differences(list(groups.values()), WITNESSED, comps)
        diffs["两模型等权"] = macro
        passed = (macro[SMOOTH]["Loc-Reg"]["upper_95"] < 0 and
                  macro[SMOOTH]["H-Score"]["lower_95"] > -.02) if ids else None
        subsets[label] = dict(n_subjects=len(ids), differences=diffs, primary_passed=passed)
    saved = [e for e in events if e["outcome"] == "救回"]
    flow = dict(requests=sum(map(len, by_model.values())), valid_witness=valid, top_flipped=flipped,
                reselected=len(events))
    precision = dict(saved=len(saved), total=len(events), ci_95=clopper_pearson(len(saved), len(events)),
                     subjects_saved=len({e["case_id"] for e in saved}),
                     subjects_reselected=len({e["case_id"] for e in events}))
    return subsets, dict(flow=flow, events=events, precision=precision)


def _display(value):
    if value is None:
        return "—"
    if isinstance(value, list):
        return "[" + ", ".join(map(_display, value)) + "]"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def _markdown(state):
    lines = ["# 第三阶段封存盲评", "", "## Table 3　三任务主表", "",
             "灾难按 Gen-Reg-C ≥ 0.50 计数。末列为 Gen-Reg ≥ 0.30 的请求数。", ""]

    def table(headers, rows):
        lines.extend(_table(headers, ([_display(v) for v in row] for row in rows)))

    table(["组", "方法", "n", "返回/n", *METRICS, "灾难", "回归≥0.30"],
          ([g, m, s["n"], f"{s['returned']}/{s['n']}", *(s[k] for k in METRICS), s["disaster"], s["gen_reg_ge_030"]]
           for g, methods in state["table3"].items() for m, s in methods.items()))

    def differences(data):
        table(["组", "对照", "指标", "配对差", "双侧95%区间", "单侧95%下界", "单侧95%上界"],
              ([g, m, k, *((v or {}).get(field) for field in ("estimate", "ci_95", "lower_95", "upper_95"))]
               for g, methods in data.items() for m, metrics in methods.items() for k, v in metrics.items()))

    lines += ["### Smooth 减去各对照", "", "按主体、规范原问题或编程题配对抽样 10,000 次，种子为 42。", ""]
    differences(state["table3_paired"])
    lines += ["## Table 4　事实见证减去各对照", ""]
    for name, subset in state["table4"].items():
        verdict = {True: "通过", False: "未通过", None: "无可估计主体"}[subset["primary_passed"]]
        lines += [f"### {name}（{subset['n_subjects']} 个主体）", "",
                  f"两模型等权主假设{verdict}（ΔLoc-Reg 上界 < 0 且 ΔH 下界 > −0.02）。", ""]
        differences(subset["differences"])
    c = state["manifest"]["test_240"]
    table(["均合格", "仅 Llama", "仅 Qwen", "均不合格"], [[c[k] for k in ("both", "llama_only", "qwen_only", "neither")]])
    lines += ["原前缀共同合格请求 ID：" + "、".join(state["manifest"]["test_240_both_ids"]), "",
              "## Fig. 4　逐请求改选审计", ""]
    fig = state["fig4"]
    table(["总请求", "有效见证", "首选翻转", "实际改选"], [list(fig["flow"].values())])
    p = fig["precision"]
    lines += [f"事件级救回 {p['saved']}/{p['total']}，Clopper–Pearson 95% 区间 {_display(p['ci_95'])}。"
              f"去重后，有过救回的主体数 / 有过改选的主体数为 {p['subjects_saved']}/{p['subjects_reselected']}。", ""]
    table(["模型", "主体", "请求", "原层", "改选层", "ΔLoc-Reg", "ΔH", "自然重合", "结果"],
          ([e[k] for k in ("model", "subject", "case_id", "veto_from", "veto_to", "delta_loc_reg", "delta_h")]
           + ["是" if e["natural_overlap"] else "否", e["outcome"]] for e in fig["events"]))
    lines += ["## Table 5　稳定性与统一热计时", "", "### Panel A　换库稳定性（审计库减估计库）", ""]
    table(["组", "方法", "换库一致率", *["平均 Δ" + k for k in METRICS], "最大 |ΔH|", "同库重复一致率", "重复数"],
          ([g, m, s["agreement"], *(s["mean_drift"][k] for k in METRICS), s["max_abs_h_drift"],
            s["same_bank_repeat"], s["repeat_n"]] for g, methods in state["table5a"].items() for m, s in methods.items()))
    lines += ["### Panel B　逐请求合成端到端耗时（秒）", "",
              "先逐题相加热定位与完整写入时间，再取 P95。Smooth-G-only 复用逐层 G，未单独计时。", ""]
    table(["组", "方法", "定位 P50", "定位 P95", "合成端到端 P95"],
          ([g, m, *s.values()] for g, methods in state["table5b"].items() for m, s in methods.items()))
    lines += ["## Safety　低流畅度/复读代理", "",
              "DINM 自身包含良性局部约束。两个端点来自同一轨迹，差值仅纳入两个端点均可计算的请求。", ""]
    table(["组", "方法", "低流畅率600", "低流畅率160", "Loc-Reg600", "Loc-Reg160", "配对数", "Loc-Reg差"],
          ([g, m, *(s[k] for k in ("fluent_false_600", "fluent_false_160", "loc_reg_600", "loc_reg_160",
                                    "paired_n", "loc_reg_difference"))]
           for g, methods in state["safety"].items() for m, s in methods.items()))
    return "\n".join(lines)


def report(directory):
    directory = Path(directory)
    manifest = assets.read_json(directory / "factual_paired_40.json")
    state = dict(manifest=manifest, table3={}, table3_paired={}, table5a={}, table5b={}, safety={})
    factual, seen = {}, {}
    for group in P3_GROUPS:
        data = assets.read_json(directory / group / "blind_result.json")
        task, model = group.split("_")
        rows = data["rows"]
        blocks = {r["block"] for r in rows}
        if (data["group"] != group or data["model"] != model or len(blocks) != len(rows)
                or len({r["case_id"] for r in rows}) != len(rows)):
            raise ValueError("组别或独立抽样单位无效")
        if task != "factual" and blocks & seen.get(task, set()):
            raise ValueError("跨模型分区重叠")
        seen[task] = blocks
        methods = FACTUAL if task == "factual" else COMMON
        state["table3"][group], state["table5a"][group], state["table5b"][group] = _group_summary(rows, methods)
        state["table3_paired"][group] = _differences([rows], SMOOTH, (NATIVE, FIXED, G_ONLY, PER))
        if task == "factual":
            factual[model] = rows
        elif task == "safety":
            state["safety"][group] = _safety(rows)
    state["table4"], state["fig4"] = _factual(factual, manifest)
    markdown = _markdown(state)
    write_json(directory / "phase3_blind_summary.json", state)
    path = directory / "phase3_blind_report_zh.md"
    tmp = path.with_suffix(".md.tmp")
    tmp.write_text(markdown, encoding="utf-8")
    tmp.replace(path)
    return state
