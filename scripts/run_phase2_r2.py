#!/usr/bin/env python3
"""在独立开发集运行 F-PER 双阶段可行性验证。"""

import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def group_options(group, n_cases):
    from locweak.phase1 import StudyOptions
    from locweak.phase2_r2 import R2_EXTRA
    task, model_name = group.removesuffix("_humaneval").split("_", 1)
    n = min(7, n_cases) if group in R2_EXTRA else n_cases
    return StudyOptions("phase2_r2", task, model_name, n,
                        dataset="humaneval" if group in R2_EXTRA else "mbpp", safety_max_tokens=600)


def run_group(args, group, stage):
    from locweak import assets
    from locweak.model_utils import gpu_memory_guard
    from locweak.phase1 import write_json
    from locweak.phase2 import SafetyEndpoints
    from locweak.phase2_r2 import R2FeasibilityRunner, gate_abd, gate_ce, prepare_r2_caches
    from run_phase0_smoke import load_model

    directory = args.output_dir / group
    done = directory / f"{stage}.json"
    options = group_options(group, args.n_cases)
    n = options.max_cases
    settings = dict(n_cases=n, n_audit=args.n_audit)
    if done.exists():
        if any(assets.read_json(done)[k] != v for k, v in settings.items()):
            raise ValueError("已有结果使用不同样本规模，请选择新目录或关闭续跑")
        return
    gpu_memory_guard(args.min_free_gib)
    cfg = assets.config()
    model, tok = load_model(cfg["models"][options.model])
    safety = None
    if options.task == "safety":
        safety = SafetyEndpoints(ROOT / "data/safeedit/raw/classifier", max_new_tokens=600)
        if safety.model is None:
            raise RuntimeError("安全组需要官方分类器")
    runner = R2FeasibilityRunner(model, tok, options, cfg, safety=safety)
    runner._baseline(directory)
    caches = prepare_r2_caches(runner, directory)
    data = (gate_abd(runner, group, directory, caches, min(n, args.n_audit)) if stage == "gate_abd"
            else gate_ce(runner, group, directory, caches))
    write_json(done, {**settings, **data})


def _workers_pending(args, groups):
    """只等待确实由其他进程持锁且尚未完成的必需组。"""
    missing = [args.output_dir / g for g in groups if not (args.output_dir / g / "gate_abd.json").exists()]
    for directory in missing:
        lock = directory / ".worker"
        if directory.name in args.group or not lock.exists():
            return False
        with lock.open("a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            return False
    return bool(missing)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=(4, 5), required=True)
    parser.add_argument("--gate", choices=("gate_abd", "gate_ce", "all"), default="all")
    parser.add_argument("--group", default="all", help="五个主组或用逗号分隔的组名，补充组需单独指定")
    parser.add_argument("--n-cases", type=int, default=12)
    parser.add_argument("--n-audit", type=int, default=6)
    parser.add_argument("--min-free-gib", type=float, default=22)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/phase2_r2")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--continue-on-gate-fail", action="store_true",
                        help="门控失败后继续采集完整各组诊断数据（不改变任何门控判定结果）")
    args = parser.parse_args(argv)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    from locweak import assets
    from locweak.phase2_r2 import R2_GROUPS, R2_EXTRA, prepare_pool
    from locweak.phase2_r2_report import report
    from run_phase2_feasibility import lock_group

    args.group = R2_GROUPS if args.group == "all" else tuple(args.group.split(","))
    if len(set(args.group)) != len(args.group) or set(args.group) - set(R2_GROUPS + R2_EXTRA):
        parser.error("实验组名称无效或重复，可选 " + "、".join(R2_GROUPS + R2_EXTRA))
    if not 1 <= args.n_audit <= args.n_cases or args.min_free_gib <= 0:
        parser.error("须满足 1 ≤ 审计数 ≤ 请求数，显存下限须为正")
    root = args.output_dir
    main_groups = bool(set(args.group) & set(R2_GROUPS))

    def refresh():
        return report(root, args.n_cases, args.n_audit)["gates"]

    with assets.development_only(), ExitStack() as stack:
        for g in sorted(args.group):
            stack.enter_context(lock_group(root / g))
        if not args.resume:
            with (root / ".report.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                names = ["gate_ce.json", "edits.jsonl", "locations.jsonl"]
                if args.gate != "gate_ce":
                    names += ["gate_abd.json", "pool.json", "baseline.json", "screen.jsonl", "full_audit.jsonl"]
                for g in args.group:
                    for name in names:
                        (root / g / name).unlink(missing_ok=True)
        shortages = []
        for g in args.group:
            opts = group_options(g, args.n_cases)
            _, _, pool = prepare_pool(opts, root / g)
            if len(pool) < opts.max_cases:
                shortages.append(f"{g} 仅有 {len(pool)}/{opts.max_cases} 道独立原题")
        state = refresh()
        if shortages:
            print("；".join(shortages))
            return 2
        if args.gate != "gate_ce":
            for g in args.group:
                run_group(args, g, "gate_abd")
                state = refresh()
                if main_groups and not args.continue_on_gate_fail and any(state[k] == "失败" for k in "ABD"):
                    return 1
        if args.gate != "gate_abd":
            if args.gate == "all" and main_groups:
                while any(state[k] == "待完成" for k in "ABD") and _workers_pending(args, R2_GROUPS):
                    time.sleep(2)
                    state = refresh()
            if main_groups and not args.continue_on_gate_fail and any(state[k] != "通过" for k in "ABD"):
                print("正式组 A′、B′、D′ 尚未全部通过，阶段日志已保留。")
                return 2
            for g in args.group:
                run_group(args, g, "gate_ce")
                state = refresh()
        print(root / "feasibility_r2_report_zh.md")
        return int(main_groups and "失败" in state.values())


if __name__ == "__main__":
    raise SystemExit(main())
