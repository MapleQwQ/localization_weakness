#!/usr/bin/env python3
"""在开发集上运行 Smooth F-PER 同题基准或独立复验。"""

import argparse
import fcntl
from contextlib import ExitStack
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]


def run_group(args, group, stage):
    from locweak import assets
    from locweak.model_utils import gpu_memory_guard
    from locweak.phase1 import StudyOptions, write_json
    from locweak.phase2 import SafetyEndpoints
    from locweak.phase2_r3 import R3FeasibilityRunner, gate_abd, gate_ce, reference_banks
    from run_phase0_smoke import load_model
    import torch

    directory = args.output_dir / group
    done = directory / f"{stage}.json"
    if done.exists():
        return
    task, model_name = group.removesuffix("_humaneval").split("_", 1)
    dataset = "humaneval" if group.endswith("_humaneval") else "mbpp"
    options = StudyOptions("phase2_r3", task, model_name, args.n_cases, dataset=dataset, safety_max_tokens=600)
    gpu_memory_guard(args.min_free_gib)
    cfg = assets.config()
    model, tok = load_model(cfg["models"][model_name])
    safety = None
    if task == "safety":
        safety = SafetyEndpoints(ROOT / "data/safeedit/raw/classifier", max_new_tokens=600)
        if safety.model is None:
            raise RuntimeError("安全组需要官方分类器")
    runner = R3FeasibilityRunner(model, tok, options, cfg, safety=safety)
    runner.prepare(directory, group, args.mode)
    banks = reference_banks()
    if stage == "gate_abd":
        data = gate_abd(runner, group, directory, banks, args.n_audit, args.mode)
    else:
        data = gate_ce(runner, group, directory, banks, args.mode, args.kl_chunk_size)
    write_json(done, dict(**data, mode=args.mode, n_cases=args.n_cases, n_audit=args.n_audit,
                          n_actual=len(runner.cases), gpu=args.gpu, hardware=torch.cuda.get_device_name(0)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, choices=(4, 5), required=True)
    parser.add_argument("--mode", choices=("bench_r2", "fresh_r3"), required=True)
    parser.add_argument("--gate", choices=("gate_abd", "gate_ce", "all"), default="all")
    parser.add_argument("--group", default="all", help="组名，可用逗号分隔")
    parser.add_argument("--n-cases", type=int, default=12)
    parser.add_argument("--n-audit", type=int, default=6)
    parser.add_argument("--kl-chunk-size", type=int, default=4, help="复测前两题的附加分块，正式门控固定为 4")
    parser.add_argument("--min-free-gib", type=float, default=22)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--continue-on-gate-fail", action="store_true")
    args = parser.parse_args(argv)
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")

    from locweak import assets
    from locweak.phase1 import write_json
    from locweak.phase2_r3 import groups_for
    from locweak.phase2_r3_report import report
    from run_phase2_feasibility import lock_group

    main_groups, extra = groups_for(args.mode)
    allowed = (*main_groups, *extra)
    groups = allowed if args.group == "all" else tuple(args.group.split(","))
    if set(groups) - set(allowed) or len(groups) != len(set(groups)):
        parser.error("实验组无效或重复，可选 " + "、".join(allowed))
    if not 1 <= args.n_audit <= args.n_cases <= 12 or min(args.kl_chunk_size, args.min_free_gib) <= 0:
        parser.error("须满足 1 ≤ 审计数 ≤ 请求数 ≤ 12，分块及显存下限须为正")
    if args.mode == "fresh_r3" and args.kl_chunk_size != 4:
        parser.error("独立复验使用冻结分块 4，附加分块实测请使用同题复测模式")
    default = "phase2_r3_bench" if args.mode == "bench_r2" else "phase2_r3"
    root = args.output_dir = (args.output_dir or ROOT / "results" / default).resolve()
    history = (ROOT / "results/phase2_r2").resolve()
    if root.is_relative_to(history) or history.is_relative_to(root):
        parser.error("输出目录须独立于第二轮结果")
    settings = dict(mode=args.mode, n_cases=args.n_cases, n_audit=args.n_audit,
                    kl_chunk_size=args.kl_chunk_size, gpu=args.gpu)
    with assets.development_only(), ExitStack() as stack:
        for group in sorted(groups):
            folder = root / group
            if folder.is_symlink():
                parser.error("组目录须为独立实体目录")
            stack.enter_context(lock_group(folder))
            manifest = folder / "run.json"
            if not manifest.exists() and any(p.name != ".worker" for p in folder.iterdir()):
                parser.error("已有组目录缺少第三轮运行配置，请选择独立输出目录")
            changed = manifest.exists() and assets.read_json(manifest) != settings
            if changed and (args.resume or args.gate == "gate_ce"):
                parser.error("续跑参数与现有组记录不符")
            if not args.resume:
                with (root / ".report.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    names = ["gate_ce.json", "equivalence.jsonl"]
                    if args.gate != "gate_ce":
                        names += ["gate_abd.json", "pool.json", "baseline.json", "screen.jsonl", "full_audit.jsonl"]
                    for name in (*names, "locations.jsonl", "edits.jsonl"):
                        (folder / name).unlink(missing_ok=True)
            write_json(manifest, settings)
        def refresh():
            return report(root, args.n_cases, args.n_audit, mode=args.mode)
        state = refresh()
        for stage in ("gate_abd", "gate_ce"):
            if args.gate not in ("all", stage):
                continue
            for group in groups:
                if stage == "gate_ce" and group in main_groups and not args.continue_on_gate_fail:
                    if not (root / group / "gate_abd.json").exists() or any(state["gates"][k] == "失败" for k in "ABD"):
                        print("前置门控尚未通过，已保留诊断记录。")
                        return 2
                run_group(args, group, stage)
                state = refresh()
        print(root / ("bench_r2_report_zh.md" if args.mode == "bench_r2" else "feasibility_r3_report_zh.md"))
        return int("失败" in state["gates"].values() or state.get("equivalence") == "失败")


if __name__ == "__main__":
    raise SystemExit(main())
