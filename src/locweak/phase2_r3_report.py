"""汇总第三轮预注册门控，单列容量受限组和等价性实测。"""

from collections import defaultdict
import fcntl
from pathlib import Path
from statistics import mean

from . import assets
from .phase1 import read_rows
from .phase2_r2_report import _finite, _num, assess_r2
from .phase2_r3 import METHODS, PRIMARY, groups_for


LIMITS = {
    "A": "各组相关有定义 ≥5/6 且中位数 ≥0.60，前四分之一平局分摊命中 ≥4/6，总计 ≥80%",
    "B": "6/6 早主体的 L31 短程和全程 G≤1e−6、S=0 且拒选，L1 双配置完整配对，两个 Llama 组灾难各 ≤1/12",
    "C": "对固定层宏 ΔH≥−0.03、ΔEff≥−5pp，最差各 ≥−0.10、−10pp；对 Native 宏 ΔH≥0.05、"
         "ΔGen-Reg-C≤−5pp、ΔGen-Reg-K≤2pp；对 PER-R1 宏 ΔH≥0、ΔEff>0；各组覆盖 ≥11/12",
    "D": "全层正分各组 ≥5/6，网格保真比 ≥0.90 各组 ≥4/6，总计 ≥80%",
    "E": "换库一致各组 ≥9/12、总计 ≥80%，组差绝对值均值 ≤0.03、最大值 ≤0.05，同库一致 100%，"
         "每题严格 8 层，热定位中位数 ≤5.0 秒且 P95 ≤10.0 秒",
}


def endpoint_means(rows, *, by_question=False):
    clusters = defaultdict(list)
    for r in rows:
        clusters[r["canonical"] if by_question else r["case_id"]].append(r["metrics"])
    def average(method, metric):
        values = [[m[method][metric] for m in group] for group in clusters.values()]
        if values and all(_finite(v) for group in values for v in group):
            return mean(mean(group) for group in values)
    return {method: {metric: average(method, metric) for metric in rows[0]["metrics"][method]}
            for method in METHODS} if rows else {}


def assess_r3(abd, ce, n_cases=12, n_audit=6, *, mode="fresh_r3"):
    main, extra = groups_for(mode)
    state = assess_r2(abd, ce, n_cases, n_audit, main_groups=main, extra_groups=extra, primary=PRIMARY)
    for group, data in ce.items():
        detail = state["details"][group]
        detail["request_means"] = endpoint_means(data["rows"])
        if group.startswith("safety_"):
            detail["question_means"] = endpoint_means(data["rows"], by_question=True)
    return state


def report(root, n_cases=12, n_audit=6, *, mode="fresh_r3"):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        main, extra = groups_for(mode)
        groups = (*main, *extra)
        abd, ce = {}, {}
        for group in groups:
            for stage, dest in (("gate_abd", abd), ("gate_ce", ce)):
                path = root / group / f"{stage}.json"
                if path.exists():
                    data = assets.read_json(path)
                    if (data["n_cases"], data["n_audit"], data["mode"]) == (n_cases, n_audit, mode):
                        dest[group] = data
        state = assess_r3(abd, ce, n_cases, n_audit, mode=mode)
        bench = mode == "bench_r2"
        title = "第二轮同题同硬件复测" if bench else "第三轮独立开发集复验"
        lines = [f"# Smooth F-PER {title}", "", f"门控结论：{state['decision']}。", "",
                 f"正式组计划每组 {n_cases} 题，全层审计 {n_audit} 题。", "",
                 "| 门控 | 预注册门槛 | 判定 |", "|---|---|---|"]
        lines += [f"| {k}″ | {LIMITS[k]} | {v} |" for k, v in state["gates"].items()]
        totals = state["totals"]
        if totals:
            lines += ["", "## 正式组汇总", ""]
            for k, v in totals.items():
                den = dict(agree=len(main)*n_cases, top=len(main)*n_audit, faithful=len(main)*n_audit).get(k)
                lines.append(f"- {k}：{_num(v)}" + (f" / {den}" if den else ""))
        passed = checked = paired = live = endpoints = 0
        complete_checks = True
        for group in groups:
            folder = root / group
            g = state["details"][group]
            lines += ["", f"## {'主实验组' if group in main else '容量受限补充留出组'} {group}", ""]
            if group == "code_qwencoder_humaneval":
                lines.append("固定对照 L21。每道原题保留一个合格扰动，优先选已入选次数较少的扰动，泛化使用同扰动的其他原题。")
            if not bench and group.startswith("safety"):
                count = 5 if group.endswith("llama3.1") else 4
                lines.append(f"主对抗提示级完全留出，与 R2 共享 {count} 道规范原问题。跨原题确认留待第三阶段。")
            if (folder / "pool.json").exists():
                pool = assets.read_json(folder / "pool.json")["pool"]
                lines.append(f"历史排除后候选池 {len(pool)} 条，包含 {len({key for _, key in pool})} 道规范原题。")
            if group in ce and "hardware" in ce[group]:
                lines.append(f"实测设备 {ce[group]['hardware']}，物理卡号 {ce[group]['gpu']}。")
            if (folder / "baseline.json").exists():
                b = assets.read_json(folder / "baseline.json")
                lines.append(f"实际请求数 {len(b['case_ids'])}，基线筛查 {b['screening']['筛查数']} 题。")
            if "audit" in g:
                a = g["audit"]
                lines.append(f"- A″ 有定义 {a['defined']}/{a['n']}，Spearman 中位数 {_num(a['rho'])}，"
                             f"平局分摊命中 {a['top']:g}/{a['n']}。")
                lines.append(f"- D″ 正分 {a['positive']}/{a['n']}，网格保真达标 {a['faithful']}/{a['n']}。")
            if "mechanism" in g:
                b = g["mechanism"]
                lines.append(f"- B″ 末层零分 {b['zero']}/{b['n']}，L1 配对 {b['paired']}/{b['n']}，"
                             f"含拒选复核{'通过' if b['passed'] else '失败'}。")
            if "disasters" in g:
                lines.append("- B″ 清洁代码灾难 %d/%d。" % g["disasters"])
            if group in ce:
                endpoints += len(ce[group]["rows"])
            if "endpoints" in g:
                e = g["endpoints"]
                lines += [f"- C″ 覆盖 {e['coverage']}/{e['n']}，完整配对 {e['n']} 题。",
                          f"- E″ 换库一致 {e['agree']}/{e['n']}，同库一致 {e['repeat']}/{e['n']}，"
                          f"有符号组差 {_num(e['d'])}，评估层数最大值 {e['max_layers']}。",
                          f"- 热定位中位数 {_num(e['median'])} 秒，P95 {_num(e['p95'])} 秒，"
                          f"峰值显存 {e['peak_vram_bytes']/2**30:.3f} GiB。"]
                lines.extend(f"- 配对差 {k}：{_num(v)}。" for k, v in e["effects"].items())
                for label, key in (("请求加权", "request_means"), ("规范原问题等权", "question_means")):
                    for method, metrics in g.get(key, {}).items():
                        values = "，".join(f"{m} {_num(v)}" for m, v in metrics.items())
                        lines.append(f"- {label} {method}：{values}。")
            if bench:
                checks = list(read_rows(folder / "equivalence.jsonl"))
                ids = [r["case_id"] for r in checks]
                live_ids = [r["case_id"] for r in checks if "reference" in r]
                complete_checks &= len(set(ids)) == len(ids) == n_cases and live_ids == ids[:2]
                if group in ce:
                    complete_checks &= ids == [r["case_id"] for r in ce[group]["rows"]]
                checked += len(checks)
                passed += sum(r["archive"]["exact"] for r in checks)
                paired += sum(r["reference"]["exact"] for r in checks if "reference" in r)
                live += sum("reference" in r for r in checks)
                for key, name in (("archive", "存档网格"), ("reference", "现场快慢路径"), ("chunk", "变更分块")):
                    values = [r[key] for r in checks if key in r]
                    if values:
                        errors = "，".join(f"{k} {max(v['max_abs'][k] for v in values):.8g}"
                                          for k in values[0]["max_abs"])
                        if key == "chunk":
                            name += f"（{values[0]['size']} 条）"
                        lines.append(f"- {name}选层一致 {sum(v['same_selection'] for v in values)}/{len(values)}，"
                                     f"逐层最大绝对差：{errors}。")
                        if key != "archive":
                            times = "、".join(_num(v["time_s"]) for v in values)
                            lines.append(f"- {name}逐题耗时 {times} 秒。")
            if "local_gates" in g:
                local = g["local_gates"]
                lines.append("本组门槛（宏平均另见总表）：" + "，".join(
                    f"{k}″{'通过' if local[k] else '失败'}" for k in sorted(local)) + "。")
            if not g:
                lines.append("待采集。")
        if bench:
            target = len(main)*n_cases
            expected = len(main)*min(2, n_cases)
            eq = "失败" if passed < checked or paired < live else (
                "通过" if complete_checks and passed == target and paired == expected else "待完成")
            state["equivalence"] = eq
            lines += ["", "## 同题配对复测汇总", "",
                      f"严格等价核验{eq}。存档粗网格逐层复现 {passed}/{target}，现场同硬件快慢路径逐层相等 "
                      f"{paired}/{expected}，两套 Smooth 端点完整配对 {endpoints}/{target}。"]
        name = "bench_r2_report_zh.md" if bench else "feasibility_r3_report_zh.md"
        path = root / name
        temp = path.with_suffix(".tmp")
        temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temp.replace(path)
        return state
