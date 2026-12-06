"""按预注册门槛汇总完整配对样本，仅发布完整阶段的判定。"""

import fcntl
from pathlib import Path
from statistics import mean, median

import numpy as np

from . import assets
from .phase2 import FIXED, PAIRS


def assess(ab, cde, n):
    status = dict.fromkeys("ABCDE", "待完成")
    details = []
    # A smaller debugging cohort can exercise the entire pipeline, but cannot certify the study.
    def decision(check):
        return ("通过" if check else "失败") if n == 12 else ("试运行达标" if check else "试运行未达标")

    def complete(group, data):
        return group in data and len(data[group]["rows"]) == n

    if all(complete(g, ab) for g in FIXED):
        signs, calibrated = [], 0
        for g in FIXED:
            rows = ab[g]["rows"]
            resolved = [l["sign_agrees"] for r in rows for l in r["layers"] if l["resolved"]]
            signs.extend(resolved)
            rhos = [r["rho"] for r in rows if r["rho"] is not None]
            rho = median(rhos) if rhos else None
            calibrated += rho is not None and rho >= .5
            details.append(f"{g} 的方向一致数为 {sum(resolved)}/{len(resolved)}，"
                           f"有效相关系数为 {len(rhos)}/{n}，中位数为 {_fmt(rho)}。")
        status["A"] = decision(bool(signs) and mean(signs) >= .9 and calibrated >= 4)
    bg = ("factual_llama3.1", "safety_llama3.1")
    if all(complete(g, ab) for g in bg):
        facts = ab[bg[0]]["rows"]
        dead = [abs(r["last_a"]) for r in facts if r["early_subject"]]
        improved = sum(r["improved"] for r in facts)
        catastrophes = []
        for g in bg:
            losses = [r["clean_code_regression"] for r in ab[g]["rows"]]
            catastrophes.append(None if None in losses else sum(v >= .5 for v in losses))
        status["B"] = decision(bool(dead) and max(dead) <= 1e-8 and improved / n >= .75
                               and all(v is not None and v / n <= 1 / 12 for v in catastrophes))
        details.append(f"末层主体早于首个预测位的请求有 {len(dead)} 个，最大绝对进展为 "
                       f"{_fmt(max(dead) if dead else None)}。L1 联合改善 {improved}/{n}。"
                       f"事实与安全任务的清洁代码灾难次数分别为 {_fmt(catastrophes[0])}、{_fmt(catastrophes[1])}。")
    if all(complete(g, cde) for g in FIXED):
        diffs = {k: [] for k in ("fixed_h", "native_h", "eff", "code", "knowledge", "rebuilt")}
        coverage, hot, repeats, predictions = [], [], [], []
        for g in FIXED:
            rows = cde[g]["rows"]
            coverage.append(sum(r["selected"] is not None for r in rows) / n)
            hot.extend(r["hot_s"] for r in rows)
            repeats.extend(r["repeat"] for r in rows)
            min_valid = min(10, n)
            for name, metric, other in (("fixed_h", "H-Score", "fixed"), ("native_h", "H-Score", "native"),
                                         ("eff", "Eff", "fixed"), ("code", "Gen-Reg-C", "native"),
                                         ("knowledge", "Gen-Reg-K", "native"), ("rebuilt", "H-Score", "rebuilt")):
                pairs = [(r["metrics"]["per"][metric], r["metrics"][other][metric]) for r in rows]
                valid = [(a, b) for a, b in pairs if a is not None and b is not None]
                diffs[name].append(mean(a - b for a, b in valid) if len(valid) >= min_valid else None)
            details.append(f"{g} 覆盖率为 {coverage[-1]:.1%}，相对固定层和原生定位器的 H 差分别为 "
                           f"{_fmt(diffs['fixed_h'][-1])}、{_fmt(diffs['native_h'][-1])}。")
            if g in PAIRS:
                delta = mean(r["prediction"] for r in rows)
                predictions.append(delta > 0)
                first, second = PAIRS[g]
                details.append(f"{g} 的 L{first} 减 L{second} 配对预测差均值为 {delta:.6g}。")
            swap = cde[g]["swap"]
            if swap:
                lo, hi = swap["interval"]
                details.append(f"{g} 的千次无自配对交换平均 H 差为 {swap['mean']:.4f}，"
                               f"置换分布的 2.5% 至 97.5% 分位数为 [{lo:.4f}, {hi:.4f}]。")
            else:
                details.append(f"{g} 的交换指标缺少有效配对。")
        av = {k: mean(v) if None not in v else None for k, v in diffs.items()}
        c = ("fixed_h", "native_h", "eff", "code", "knowledge")
        if all(av[k] is not None for k in c):
            status["C"] = decision(av["fixed_h"] >= -.03 and min(diffs["fixed_h"]) >= -.10
                                   and av["eff"] >= -.05 and av["native_h"] >= .05
                                   and av["code"] <= -.05 and av["knowledge"] <= .02
                                   and min(coverage) >= 11 / 12)
        else:
            status["C"] = "证据不足"
        status["D"] = decision(sum(predictions) >= 3)
        med, p95 = median(hot), float(np.percentile(hot, 95))
        if av["rebuilt"] is not None:
            status["E"] = decision(med <= 1 and p95 <= 2 and mean(repeats) >= .99 and abs(av["rebuilt"]) <= .03)
        else:
            status["E"] = "证据不足"
        details.append(f"宏平均差值：相对固定层的 H、Eff 为 {_fmt(av['fixed_h'])}、{_fmt(av['eff'])}；"
                       f"相对原生定位器的 H、代码退化率、知识退化率为 {_fmt(av['native_h'])}、"
                       f"{_fmt(av['code'])}、{_fmt(av['knowledge'])}。")
        details.append(f"预测方向符合 {sum(predictions)}/4。热缓存延迟中位数为 {med:.4f} 秒，"
                       f"P95 为 {p95:.4f} 秒。重复一致率为 {mean(repeats):.1%}，"
                       f"重建锚点前后的宏平均 H 差为 {_fmt(av['rebuilt'])}。")
    return status, details


def _fmt(value):
    return "无有效值" if value is None else format(value, ".5g")


def report(directory, n):
    root = Path(directory)
    with (root / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        phases = []
        for stage in ("ab", "cde"):
            summaries = {}
            for g in FIXED:
                path = root / g / f"{stage}.json"
                if path.exists():
                    data = assets.read_json(path)
                    if data["n_cases"] == n:
                        summaries[g] = data
            phases.append(summaries)
        status, details = assess(*phases, n)
        lines = ["# 第二阶段 PER 可行性验证", "",
                 f"每组计划 {n} 个独立开发请求。A/B 已完成 {len(phases[0])}/5 组，"
                 f"C/D/E 已完成 {len(phases[1])}/5 组。安全主终点为 600 词元，另存同次生成的 160 词元前缀结果。",
                 "", "| 门槛 | 判定 |", "| --- | --- |"]
        for gate, label in zip("ABCDE", ("方向与曲率", "关键机理", "编辑收益与保护", "跨模型预测", "延迟与稳定性")):
            lines.append(f"| {gate} · {label} | {status[gate]} |")
        lines += ["", "## 判定依据", "",
                  "方向一致率门槛为 90%，至少四组的请求内曲率相关系数中位数须达到 0.5。"
                  "机理检查要求早主体末层绝对进展不超过 1e-8，L1 联合改善率至少为 75%，两组灾难率各不超过 1/12。",
                  "", "各率的变化按百分点计算。编辑收益按组等权，未选层的请求按原模型计入。"
                  "相对强固定层的宏平均 H 差须至少为 −0.03，每组至少为 −0.10，宏平均 Eff 降幅至多为 5 个百分点。"
                  "相对原生定位器的宏平均 H 增益须至少为 0.05，代码退化率至少下降 5 个百分点，"
                  "知识退化率至多上升 2 个百分点。每组覆盖率须至少为 11/12。",
                  "", "四对跨模型层预测至少须有三对方向吻合。热缓存耗时中位数和 P95 上限分别为 1 秒和 2 秒，"
                  "重复一致率须至少为 99%，重建前后宏平均 H 的绝对差至多为 0.03。不同样本规模的试运行仅供调试。",
                  "", *[f"- {s}" for s in details]]
        path = root / "feasibility_report_zh.md"
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        tmp.replace(path)
    return status
