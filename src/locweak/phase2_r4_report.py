"""按配对主体重采样的第四轮独立确认报告。"""

from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import beta

from . import assets
from .phase1 import write_json
from .phase2_r2 import normalized
from .phase2_r4 import (CONTROL, FIXED, NATIVE, PER, R4_METHODS, R4_MODELS, S_REBUILT,
                        SMOOTH, W_REBUILT, WITNESSED)


METRICS = ("Eff", "Gen", "Loc-Reg", "Gen-Reg", "H-Score")
COMPARATORS = (SMOOTH, CONTROL, FIXED, NATIVE, PER)
MACRO = "两模型合计"


def paired_subject_bootstrap(diffs_by_subject, *, n_resamples=10000, seed=42):
    """整块抽主体，块内模型等权。单模型时每个主体只含该模型的差值。"""
    blocks = np.asarray(list(diffs_by_subject.values()), dtype=float)
    if blocks.ndim == 2 and blocks.shape[1] > 0:
        blocks = blocks.mean(axis=1)
    if blocks.ndim != 1 or not blocks.size or not np.isfinite(blocks).all() or n_resamples < 1:
        raise ValueError("配对主体块须完整、非空且为有限数")
    draws = np.random.default_rng(seed).choice(blocks, size=(n_resamples, len(blocks)))
    sampled = draws.mean(axis=1, dtype=np.longdouble).astype(float)
    low, lower, upper, high = np.quantile(sampled, [.025, .05, .95, .975]).tolist()
    return dict(estimate=float(blocks.mean(dtype=np.longdouble)), lower_95=lower, upper_95=upper, ci_95=[low, high])


def clopper_pearson(successes, total):
    if not 0 <= successes <= total:
        raise ValueError("精准度分子或分母无效")
    if not total:
        return None
    low = float(beta.ppf(.025, successes, total-successes+1)) if successes else 0.
    high = float(beta.ppf(.975, successes+1, total-successes)) if successes < total else 1.
    return [low, high]


def _tables(rows):
    table = {}
    for method in R4_METHODS:
        metrics = np.asarray([[r["metrics"][method][k] for k in METRICS] for r in rows], dtype=float)
        hot = np.asarray([r["hot_s"][method] for r in rows], dtype=float)
        edits = np.asarray([r["edit_time_s"][method] for r in rows], dtype=float)
        if (not np.isfinite(metrics).all() or not np.isfinite(hot+edits).all()
                or np.any(hot < 0) or np.any(edits < 0)):
            raise ValueError("端点或耗时缺失、非有限或耗时为负")
        base = {WITNESSED: WITNESSED, W_REBUILT: WITNESSED, SMOOTH: SMOOTH, S_REBUILT: SMOOTH}.get(method)
        agreement = None if base is None else sum(r["methods"][base] == r["methods"][base+"-Rebuilt"] for r in rows)
        table[method] = dict(zip(METRICS, metrics.mean(axis=0).tolist()), bank_agree=agreement, n=len(rows),
                             hot_p50=float(np.median(hot)), hot_p95=float(np.percentile(hot, 95)),
                             end_to_end_p95=float(np.percentile(hot+edits, 95)))
    return table


def _paired_differences(groups):
    differences = {}
    for comparison in COMPARATORS:
        by_metric = {}
        for metric in METRICS:
            blocks = {}
            for rows in groups:
                for r in rows:
                    diff = r["metrics"][WITNESSED][metric] - r["metrics"][comparison][metric]
                    blocks.setdefault(r["subject"], []).append(diff)
            by_metric[metric] = paired_subject_bootstrap(blocks)
        differences[comparison] = by_metric
    return differences


def _audit(rows, model):
    entries = []
    for r in rows:
        w = r["witness"]
        before, after = r["methods"][SMOOTH], r["methods"][WITNESSED]
        if not w["veto_triggered"]:
            if before != after:
                raise ValueError("未触发否决时选层偏离平滑对照")
            continue
        if (before, after) != (w["veto_from"], w["veto_to"]) or before == after:
            raise ValueError("改选记录与实际选层不符")
        loc, h = ([r["metrics"][m][k] for m in (SMOOTH, WITNESSED)] for k in ("Loc-Reg", "H-Score"))
        outcome = "救回" if loc[1] < loc[0] else "误伤" if loc[1] > loc[0] else "持平"
        entries.append(dict(case_id=r["case_id"], model=model, subject=r["subject"], valid_witnesses=w["witness_valid_entities"],
                            veto_from=before, veto_to=after, loc_reg=loc, h_score=h, outcome=outcome))
    return entries


def assess(manifest, by_model):
    cases = manifest["cases"]
    n = len(cases)
    if (n != 30 or manifest["n_subjects"] != n or len({r["case_id"] for r in cases}) != n
            or len({normalized(r["subject"]) for r in cases}) != n
            or Counter(r["relation_id"] for r in cases) != manifest["relation_counts"]):
        raise ValueError("独立门控需要冻结的三十个互异配对主体及准确的关系分布")
    groups, audits = {}, []
    for model in R4_MODELS:
        data = by_model[model]
        rows = {r["case_id"]: r for r in data["rows"]}
        if data["model"] != model or len(data["rows"]) != n or set(rows) != {r["case_id"] for r in cases}:
            raise ValueError("模型或配对请求不齐")
        ordered = [rows[c["case_id"]] for c in cases]
        for c, r in zip(cases, ordered, strict=True):
            if (c["subject"], c["relation_id"]) != (r["subject"], r["relation_id"]):
                raise ValueError("配对主体或关系不一致")
        groups[model] = ordered
        audits.extend(_audit(ordered, model))
    tables = {m: _tables(rows) for m, rows in groups.items()}
    tables[MACRO] = _tables([r for rows in groups.values() for r in rows])
    differences = {m: _paired_differences([rows]) for m, rows in groups.items()}
    differences[MACRO] = _paired_differences(groups.values())
    macro = differences[MACRO]
    saved = sum(r["outcome"] == "救回" for r in audits)
    harmed = sum(r["outcome"] == "误伤" for r in audits)
    gates = {
        "G1": macro[SMOOTH]["Loc-Reg"]["upper_95"] < 0 and macro[SMOOTH]["H-Score"]["lower_95"] > -.02,
        "G2": all(differences[m][SMOOTH]["Loc-Reg"]["estimate"] <= 0 and
                  differences[m][SMOOTH]["H-Score"]["estimate"] >= -.02 for m in groups),
        "G3": saved > harmed and macro[CONTROL]["Loc-Reg"]["estimate"] < 0,
        "G4": all(tables[m][WITNESSED]["bank_agree"] >= max(29, tables[m][SMOOTH]["bank_agree"]) for m in groups),
        "G5": all(tables[m][WITNESSED]["hot_p95"] <= 5. for m in groups),
    }
    return dict(gates=gates, passed=all(gates.values()), tables=tables, differences=differences, audit=audits,
                precision=dict(saved=saved, harmed=harmed, ties=len(audits)-saved-harmed, total=len(audits),
                               ci_95=clopper_pearson(saved, len(audits))), relation_counts=manifest["relation_counts"])


def _fmt(value):
    return f"{value:.4f}"


def _interval(pair):
    return "无定义" if pair is None else "[" + "，".join(map(_fmt, pair)) + "]"


def _table(headers, rows):
    def line(cells):
        return "| " + " | ".join(str(c).replace("|", "\\|").replace("\n", " ") for c in cells) + " |"
    return [line(headers), line(["---"] * len(headers)), *(line(r) for r in rows), ""]


def _markdown(state):
    p, differences = state["precision"], state["differences"]
    main = differences[MACRO][SMOOTH]
    limits = [
        ("整体局部退化差上界 < 0 且综合分差下界 > −0.02",
         f'{_fmt(main["Loc-Reg"]["upper_95"])}，{_fmt(main["H-Score"]["lower_95"])}'),
        ("两模型各自局部退化差 ≤ 0 且综合分差 ≥ −0.02", "；".join(
            f'{m}（{_fmt(differences[m][SMOOTH]["Loc-Reg"]["estimate"])}，'
            f'{_fmt(differences[m][SMOOTH]["H-Score"]["estimate"])}）' for m in R4_MODELS)),
        ("救回多于误伤，且比虚构见证对照的局部退化更低",
         f'{p["saved"]} 次救回，{p["harmed"]} 次误伤，配对差 {_fmt(differences[MACRO][CONTROL]["Loc-Reg"]["estimate"])}'),
        ("每模型换库一致至少 29/30 且不低于平滑对照", "；".join(
            f'{m} 主方法 {state["tables"][m][WITNESSED]["bank_agree"]}/30，对照 {state["tables"][m][SMOOTH]["bank_agree"]}/30'
            for m in R4_MODELS)),
        ("每模型热定位 P95 ≤ 5 秒", "；".join(
            f'{m} {_fmt(state["tables"][m][WITNESSED]["hot_p95"])} 秒' for m in R4_MODELS)),
    ]
    lines = ["# 第四轮事实编辑独立确认", "", "两个模型共享冻结顺序中的前 30 个共同合格主体，共 60 个模型与请求配对。",
             "", "## 预注册门控", "", "总体判定为" + ("通过。" if state["passed"] else "未通过。"), ""]
    lines += _table(["门控", "通过条件", "实测值", "判定"],
                    [(g, *limit, "通过" if ok else "未通过") for (g, ok), limit in zip(state["gates"].items(), limits)])
    lines += ["## 各方法端点与耗时", "", "耗时单位为秒。端到端 P95 先逐请求加上完整编辑写入耗时，再取分位数。", ""]
    rows = []
    for group, table in state["tables"].items():
        for m, v in table.items():
            agree = "—" if v["bank_agree"] is None else f'{v["bank_agree"]}/{v["n"]}'
            rows.append([group, m, *(_fmt(v[k]) for k in METRICS), agree,
                         *(_fmt(v[k]) for k in ("hot_p50", "hot_p95", "end_to_end_p95"))])
    lines += _table(["模型", "方法", *METRICS, "换库一致率", "定位 P50", "定位 P95", "端到端 P95"], rows)
    lines += ["## 主方法减去各对照的配对差", "",
              "每次有放回抽取 30 个主体，保留同一主体的模型配对，模型等权。重复 10,000 次，随机种子为 42。", ""]
    rows = []
    for group, comparisons in differences.items():
        for method, metrics in comparisons.items():
            for k, v in metrics.items():
                rows.append([group, method, k, _fmt(v["estimate"]), _interval(v["ci_95"]),
                             _fmt(v["lower_95"]), _fmt(v["upper_95"])])
    lines += _table(["模型", "对照", "指标", "配对差", "双侧 95% 区间", "单侧 95% 下界", "单侧 95% 上界"], rows)
    for m in R4_MODELS:
        low, high = differences[m][SMOOTH]["Loc-Reg"]["ci_95"]
        if low <= 0 <= high:
            lines.append(f"{m} 相对平滑对照的局部退化差区间包含零，方向待定。")
    lines += ["", "## 主方法改选逐案审计", "",
              f'救回 {p["saved"]}，误伤 {p["harmed"]}，持平 {p["ties"]}。精准度按救回数除以全部改选数计算，'
              f'为 {p["saved"]}/{p["total"]}，精确二项双侧 95% 区间为 {_interval(p["ci_95"])}。', ""]
    lines += _table(["请求编号", "模型", "主体", "有效见证", "改选层", "局部退化前→后", "综合分前→后", "判定"],
                    [[r["case_id"], r["model"], r["subject"], "、".join(r["valid_witnesses"]),
                      f'{r["veto_from"]}→{r["veto_to"]}', *("→".join(map(_fmt, r[k])) for k in ("loc_reg", "h_score")),
                      r["outcome"]] for r in state["audit"]])
    lines += ["## 主体关系分布", ""] + _table(["关系编号", "主体数"], sorted(state["relation_counts"].items()))
    lines += ["## 旧样本回归校验", ""]
    for m in R4_MODELS:
        c = state["regression"].get(m)
        if c is None:
            lines.append(f"{m} 尚无回归结果。")
            continue
        lines += [f'{m} 共 {c["n"]} 题，平滑选层复现 {c["smooth_reproduced"]}/{c["n"]}，'
                  f'触发改选 {c["vetoes"]} 题，救回 {c["saved"]} 题，误伤 {c["harmed"]} 题，改选记录一致 {c["veto_consistent"]}/{c["n"]}，'
                  f'主方法换库一致 {c["bank_agreement"]}/{c["n"]}。', ""]
        lines += _table(["方法", "热定位 P50（秒）", "热定位 P95（秒）"],
                        [(k, *map(_fmt, pair)) for k, pair in c["hot_percentiles"].items()])
    return "\n".join(lines) + "\n"


def report(directory):
    directory = Path(directory)
    manifest = assets.read_json(directory / "paired_30.json")
    by_model = {m: assets.read_json(directory / f"factual_{m}" / "confirm.json") for m in R4_MODELS}
    state = assess(manifest, by_model)
    state["regression"] = {}
    for model in R4_MODELS:
        path = directory / "regress_r3" / f"factual_{model}" / "regress.json"
        if path.exists():
            state["regression"][model] = assets.read_json(path)["checks"]
    markdown = _markdown(state)
    write_json(directory / "confirm_r4_summary.json", state)
    path = directory / "confirm_r4_report_zh.md"
    temp = path.with_suffix(".md.tmp")
    temp.write_text(markdown, encoding="utf-8")
    temp.replace(path)
    return state
