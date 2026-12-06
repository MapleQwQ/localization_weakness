"""根据配对端点与全层审计签发预注册门控报告。"""

from decimal import Decimal
import fcntl
from fractions import Fraction
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

from . import assets
from .phase2_r2 import R2_EXTRA, R2_GROUPS, VARIANT_SCORES


def _complete(rows, n):
    return len(rows) == len({r["case_id"] for r in rows}) == n


def _finite(x):
    return x is not None and math.isfinite(x)


def _decimal_mean(values):
    return float(mean(Decimal(str(x)) for x in values))


def _audit_group(data, n):
    rows = data["rows"]
    rho = [r["rho"] for r in rows if _finite(r["rho"])]
    kl = [r["selected_kl"] for r in rows if r["selected_kl"] is not None]
    # 平局分摊是“剩余名额 / 平局层数”的有理数，避免六次 2/3 相加误判门槛。
    top = sum(Fraction(r["top_hit"]).limit_denominator() for r in rows)
    detail = dict(n=len(rows), defined=len(rho), rho=median(rho) if rho else None,
                  top=float(top), positive=sum(r["full_best"] > 1e-6 for r in rows),
                  faithful=sum(_finite(r["R"]) and r["R"] >= .90 for r in rows),
                  kl=[dict(mean=mean(x), over=sum(v > .02 for v in x), n=len(x)) for x in zip(*kl)],
                  kl_cases=[(r["case_id"], r.get("selected"), r["R"], r["selected_kl"]) for r in rows])
    detail["A"] = (_complete(rows, n) and len(rho) * 6 >= 5*n and median(rho) >= .60
                   and top*6 >= 4*n)
    detail["D"] = _complete(rows, n) and detail["positive"]*6 >= 5*n and detail["faithful"]*6 >= 4*n
    return detail


def _mechanism(data, n):
    rows = data["mechanism"]
    def valid_pair(row):
        for mode in ("plain", "proxy"):
            if len(row[mode]) != 2:
                return False
            for endpoint in row[mode]:
                values = (endpoint["G"], endpoint["kl"]["estimation"], endpoint["kl"]["audit"])
                if not all(map(_finite, values)) or (endpoint["m_steps"], endpoint["T_steps"]) != (7, 25):
                    return False
        return True

    paired = sum(valid_pair(r) for r in rows)
    zero_write = sum(len(r["last"]) == 2 and all(x["delta_norm"] == 0 and abs(x["G"]) <= 1e-6
                                                 for x in r["last"]) for r in rows)
    rejected = sum(len(r["last"]) == 2 and all(x["J"] == 0 and x["G"] <= 1e-6
                                               for x in r["last"]) for r in rows)
    return dict(zero=rejected, zero_write=zero_write, paired=paired, n=len(rows),
                passed=_complete(rows, n) and rejected == paired == n)


def _endpoints(rows, n, primary="F-PER"):
    rebuilt = primary + "-Rebuilt"
    def delta(method, metric):
        values = [(r["metrics"][primary][metric], r["metrics"][method][metric]) for r in rows]
        if not all(_finite(x) for pair in values for x in pair):
            return None
        return float(mean(Decimal(str(a)) - Decimal(str(b)) for a, b in values))
    effects = {f"{method}/{metric}": delta(method, metric) for method, metrics in
               (("Strong-Fixed", ("H-Score", "Eff")), ("Native", ("H-Score", "Gen-Reg-C", "Gen-Reg-K")),
                ("PER-R1", ("H-Score", "Eff")), (rebuilt, ("H-Score",))) for metric in metrics}
    agree = sum(r["methods"][primary] is not None
                and r["methods"][primary] == r["methods"][rebuilt] for r in rows)
    covered = sum(r["methods"][primary] is not None for r in rows)
    delays = [r["hot_s"] for r in rows]
    d = effects[f"{rebuilt}/H-Score"]
    detail = dict(n=len(rows), coverage=covered, agree=agree, repeat=sum(r["repeat"] for r in rows),
                  median=median(delays), p95=float(np.percentile(delays, 95)), effects=effects,
                  max_layers=max(r["n_evaluated"] for r in rows), d=d,
                  abs_case=mean(abs(r["metrics"][primary]["H-Score"]-r["metrics"][rebuilt]["H-Score"])
                                for r in rows) if d is not None else None)
    detail["C"] = (_complete(rows, n) and covered*12 >= 11*n and
                   all(_finite(v) for k, v in effects.items() if not k.startswith(rebuilt + "/"))
                   and effects["Strong-Fixed/H-Score"] >= -.10
                   and effects["Strong-Fixed/Eff"] >= -.10)
    detail["E"] = (_complete(rows, n) and agree*12 >= 9*n and detail["repeat"] == n
                   and all(_finite(v) and v >= 0 for v in delays) and detail["median"] <= 5
                   and detail["p95"] <= 10 and detail["max_layers"] <= 12
                   and _finite(d) and abs(d) <= .05)
    if primary == "Smooth-F-PER":
        detail["E"] &= all(r["n_evaluated"] == 8 for r in rows)
        detail["peak_vram_bytes"] = max(r["peak_vram_bytes"] for r in rows)
        return detail
    variants = {}
    for k in (*VARIANT_SCORES, "J"):
        choices = [(r["variants"][k] if k != "J" else
                    dict(layer=r["methods"][primary], metrics=r["metrics"][primary])) for r in rows]
        available = [c["metrics"] for c in choices if c["metrics"] is not None]
        variants[k] = dict(agree=sum(c["layer"] == r["methods"][primary] for c, r in zip(choices, rows)),
                           n=len(available), metrics={metric: mean(x[metric] for x in available)
                           if available and all(_finite(x[metric]) for x in available) else None
                           for metric in ("Eff", "H-Score", "Gen-Reg-C", "Gen-Reg-K")})
    detail["variants"] = variants
    return detail


def assess_r2(abd, ce, n_cases=12, n_audit=6, *, main_groups=R2_GROUPS,
              extra_groups=R2_EXTRA, primary="F-PER"):
    """缺组保持待完成；已完成组违反硬门槛可提前证伪。小样本永不签发正式 Go。"""
    details, checks = {}, {k: [] for k in "ABCDE"}
    totals = {}
    for group in (*main_groups, *extra_groups):
        g = details[group] = {}
        first_check = {k: len(v) for k, v in checks.items()}
        formal = group in main_groups
        if group in abd:
            data = abd[group]
            a = g["audit"] = _audit_group(data, n_audit)
            if formal:
                for k in "AD":
                    checks[k].append(a[k])
            if group in ("factual_llama3.1", "safety_llama3.1"):
                disasters = data["disasters"]
                values = [r["regression"] for r in disasters]
                count = sum(_finite(v) and v >= .50 for v in values)
                g["disasters"] = (count, len(values))
                checks["B"].append(_complete(disasters, n_cases) and all(map(_finite, values))
                                   and count*12 <= n_cases)
                if group == "factual_llama3.1":
                    mech = g["mechanism"] = _mechanism(data, n_audit)
                    if primary == "Smooth-F-PER":
                        mech["passed"] &= all("selected" in r and r["selected"] != 31 for r in data["mechanism"])
                    checks["B"].append(mech["passed"])
        if group in ce and ce[group]["rows"]:
            expected = n_cases if formal else (len(ce[group]["rows"]) if primary == "Smooth-F-PER" else min(7, n_cases))
            e = g["endpoints"] = _endpoints(ce[group]["rows"], expected, primary)
            if formal:
                for k in "CE":
                    checks[k].append(e[k])
                if group in abd:
                    ids = [r["case_id"] for r in ce[group]["rows"]]
                    audit_ids = [r["case_id"] for r in abd[group]["rows"]]
                    if audit_ids != ids[:n_audit]:
                        checks["A"][-1] = checks["D"][-1] = False
                    if "disasters" in g and ids != [r["case_id"] for r in abd[group]["disasters"]]:
                        checks["B"][-1] = False
        if primary == "Smooth-F-PER" and formal:
            if group in ce and not ce[group]["rows"]:
                checks["C"].append(False)
                checks["E"].append(False)
            local = {k: all(v[first_check[k]:]) for k, v in checks.items() if len(v) > first_check[k]}
            if local:
                g["local_gates"] = local
    if all("audit" in details[g] for g in main_groups):
        for k, key in (("A", "top"), ("D", "faithful")):
            if key == "top":
                total = sum(Fraction(r["top_hit"]).limit_denominator() for g in main_groups for r in abd[g]["rows"])
            else:
                total = sum(details[g]["audit"][key] for g in main_groups)
            totals[key] = float(total)
            checks[k].append(5*total >= 4*len(main_groups)*n_audit)
    if all("endpoints" in details[g] for g in main_groups):
        groups = [details[g]["endpoints"] for g in main_groups]
        thresholds = (("Strong-Fixed/H-Score", -.03), ("Strong-Fixed/Eff", -.05),
                      ("Native/H-Score", .05), ("Native/Gen-Reg-C", -.05), ("Native/Gen-Reg-K", .02),
                      ("PER-R1/Eff", 0.), ("PER-R1/H-Score", 0.))
        for k, threshold in thresholds:
            vals = [g["effects"][k] for g in groups]
            v = totals[k] = _decimal_mean(vals) if all(map(_finite, vals)) else None
            if v is None:
                passed = False
            elif k.startswith("Native/Gen-Reg"):
                passed = v <= threshold
            elif k == "PER-R1/Eff":
                passed = v > 0
            else:
                passed = v >= threshold
            checks["C"].append(passed)
        agree = totals["agree"] = sum(g["agree"] for g in groups)
        ds = [abs(g["d"]) for g in groups if _finite(g["d"])]
        totals["mean_abs_d"] = _decimal_mean(ds) if len(ds) == len(groups) else None
        totals["max_abs_d"] = max(ds) if len(ds) == len(groups) else None
        checks["E"].append(agree >= .8*len(groups)*n_cases and len(ds) == len(groups)
                           and totals["mean_abs_d"] <= .03 and max(ds) <= .05)
    required = dict(A=len(main_groups)+1, B=3, C=len(main_groups)+7, D=len(main_groups)+1, E=len(main_groups)+1)
    gates = {k: ("失败" if not all(v) else "通过" if len(v) == required[k] else "待完成")
             for k, v in checks.items()}
    decision = ("No-Go" if "失败" in gates.values() else "待完成" if "待完成" in gates.values() else "Go")
    return dict(gates=gates, decision=decision if (n_cases, n_audit) == (12, 6) else f"试运行（{decision}）",
                details=details, totals=totals)


def _num(value):
    return f"{value:.4f}" if _finite(value) else "未定义"


def _group_lines(detail, abd):
    lines = []
    if "audit" in detail:
        a = detail["audit"]
        lines += [f"- A′：Spearman 有定义 {a['defined']}/{a['n']}，中位数 {_num(a['rho'])}；"
                  f"前四分之一分摊命中 {a['top']:g}/{a['n']}。",
                  f"- D′：全层正分 {a['positive']}/{a['n']}，搜索保真比达标 {a['faithful']}/{a['n']}。"]
        for name, value in zip(("短程估计", "短程审计", "全程审计"), a["kl"]):
            lines.append(f"- 所选层{name} KL 均值 {_num(value['mean'])}，超预算 {value['over']}/{value['n']}。")
        for i, layer, ratio, k in a["kl_cases"]:
            values = "、".join(map(_num, k)) if k else "弃权"
            lines.append(f"- 请求 {i} 选层 {layer if layer is not None else '空'}，搜索保真比 {_num(ratio)}，"
                         f"短程估计、短程审计、全程审计 KL 为 {values}。")
    if "disasters" in detail:
        lines.append("- B′：清洁代码灾难 %d/%d。" % detail["disasters"])
    if "mechanism" in detail:
        b = detail["mechanism"]
        lines.append(f"- 早主体末层零正进展且 F-PER 零分拒选 {b['zero']}/{b['n']}（严格零写入 {b['zero_write']}/{b['n']}），L1 二阶矩配对 {b['paired']}/{b['n']}。")
        for row in abd["mechanism"]:
            last = "、".join(f"(dW={_num(x['delta_norm'])}, G={_num(x['G'])}, K={_num(x['K'])}, J={_num(x['J'])})" for x in row["last"])
            lines.append(f"- {row['case_id']} L31 短程、全程为 {last}。")
            for mode in ("plain", "proxy"):
                values = [" / ".join(map(_num, (r["G"], r["K"], r["kl"]["audit"]))) for r in row[mode]]
                lines.append(f"- {row['case_id']} L1 {'原生' if mode == 'plain' else '代理二阶矩'}"
                             f"（进展 / 估计 KL / 审计 KL），短程 {values[0]}，全程 {values[1]}。")
    if "endpoints" in detail:
        e = detail["endpoints"]
        lines += [f"- 覆盖 {e['coverage']}/{e['n']}，换库一致 {e['agree']}/{e['n']}，同库一致 {e['repeat']}/{e['n']}。",
                  f"- 热定位中位数 {_num(e['median'])} 秒，P95 {_num(e['p95'])} 秒，最多评估 {e['max_layers']} 层。",
                  f"- 重建有符号组差 {_num(e['d'])}，逐题绝对差均值 {_num(e['abs_case'])}。",
                  f"- 完整配对分母 {e['n']}；各指标差值均按 0–1 量纲。"]
        lines.extend(f"- {k} 差值 {_num(v)}。" for k, v in e["effects"].items())
        for k, v in e["variants"].items():
            endpoints = "，".join(f"{m} {_num(x)}" for m, x in v["metrics"].items())
            lines.append(f"- {k} 与主公式选层一致 {v['agree']}/{e['n']}，可用端点 {v['n']}/{e['n']}：{endpoints}。")
    return lines or ["尚无完整阶段结果。"]


def report(root, n_cases=12, n_audit=6):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        abd, ce, screens, capacities = {}, {}, {}, {}
        for g in (*R2_GROUPS, *R2_EXTRA):
            for stage, dest in (("gate_abd", abd), ("gate_ce", ce)):
                path = root / g / f"{stage}.json"
                if path.exists():
                    data = assets.read_json(path)
                    if (data["n_cases"], data["n_audit"]) == (min(7, n_cases) if g in R2_EXTRA else n_cases,
                                                              n_audit):
                        dest[g] = data
            pool = root / g / "pool.json"
            if pool.exists():
                manifest = assets.read_json(pool)
                distinct = manifest.get("distinct_canonical_keys", len({row[1] for row in manifest["pool"]}))
                capacities[g] = (len(manifest["pool"]), min(7, n_cases) if g in R2_EXTRA else n_cases, distinct)
            baseline = root / g / "baseline.json"
            if baseline.exists():
                screens[g] = assets.read_json(baseline)["screening"]
        state = assess_r2(abd, ce, n_cases, n_audit)
        if any(size < required for g, (size, required, _) in capacities.items() if g in R2_GROUPS):
            state["decision"] = "正式组独立原题容量不足"
        limits = {
            "A": "每组相关有定义 ≥5/6，中位数 ≥0.60；前四分之一分摊命中每组 ≥4/6、总计 ≥24/30",
            "B": "6/6 早主体末层零写入且绝对进展 ≤1e−6，L1 原生与代理二阶矩短程、全程配对；双 Llama 灾难各 ≤1/12",
            "C": "相对固定层 H、Eff 宏差 ≥−0.03、−5 pp，最差组 ≥−0.10、−10 pp；相对原生 H ≥+0.05、"
                 "代码退化 ≤−5 pp、知识退化 ≤+2 pp；相对 PER-R1 的 Eff >0、H ≥0；覆盖每组 ≥11/12",
            "D": "全层最优 J>1e−6 每组 ≥5/6；保真比 ≥0.90 每组 ≥4/6、总计 ≥24/30",
            "E": "换库一致每组 ≥9/12、总计 ≥48/60，组差绝对值均值 ≤0.03、最大值 ≤0.05；"
                 "同库一致 60/60；每组热定位中位数 ≤5 秒、P95 ≤10 秒，评估层数 ≤12",
        }
        lines = ["# F-PER 第二轮开发集可行性报告", "", f"结论：{state['decision']}。", "",
                 f"每个主组计划 {n_cases} 题，其中全层审计 {n_audit} 题。", "",
                 "| 门控 | 正式门槛 | 判定 |", "| --- | --- | --- |"]
        lines.extend(f"| {k}′ | {limits[k]} | {v} |" for k, v in state["gates"].items())
        if state["totals"]:
            lines += ["", "## 五组汇总", ""]
            for k, v in state["totals"].items():
                den = {"agree": 5*n_cases, "top": 5*n_audit, "faithful": 5*n_audit}.get(k)
                lines.append(f"- {k}：{_num(v)}" + (f" / {den}" if den else ""))
        for g, detail in state["details"].items():
            label = "补充诊断（不计入宏平均）" if g in R2_EXTRA else "主实验组"
            lines += ["", f"## {label} {g}", ""]
            if g in capacities:
                size, required, distinct = capacities[g]
                if distinct < size:
                    lines.append(f"历史排除与哈希拆分后有 {size} 条未暴露独立请求（覆盖 {distinct} 道全新规范原问题），"
                                 f"计划筛选 {required} 条合格请求。")
                else:
                    lines.append(f"历史排除与哈希拆分后有 {size} 道独立原题，计划筛选 {required} 道合格题。")
            if g in screens:
                s = screens[g]
                lines.append(f"基线筛查 {s['筛查数']} 道，合格 {s['合格数']} 道，排除 {s['排除数']} 道，"
                             f"筛选率 {s['筛选率']:.1%}。")
                for reason, count in s.get("明细", {}).items():
                    lines.append(f"- {reason}：{count}/{s['筛查数']}。")
            lines += _group_lines(detail, abd.get(g))
        path = root / "feasibility_r2_report_zh.md"
        temp = path.with_suffix(".tmp")
        temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temp.replace(path)
        return state
