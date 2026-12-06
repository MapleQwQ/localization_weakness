#!/usr/bin/env python3
"""在独立开发样本上验证 PER 的方向、曲率、编辑效果和稳定性。"""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import replace
import fcntl
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
GROUPS = ("factual_llama3.1", "factual_qwen3-8B", "safety_llama3.1", "safety_qwen3-8B", "code_qwencoder")


def groups(value):
    names = GROUPS if value == "all" else tuple(value.split(","))
    if not names or len(set(names)) != len(names) or set(names) - set(GROUPS):
        raise argparse.ArgumentTypeError("请选择 all 或用逗号分隔的不重复实验组")
    return names


@contextmanager
def lock_group(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / ".worker").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def pending_workers(root, own, n):
    from locweak import assets
    for g in set(GROUPS) - set(own):
        summary = root / g / "ab.json"
        if summary.exists() and assets.read_json(summary)["n_cases"] == n:
            continue
        path = root / g / ".worker"
        if path.exists():
            with path.open("a") as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
    return False


def run_group(args, group, stage):
    from locweak import assets
    from locweak.editors import ROMEEditor
    from locweak.locators import PERLocator
    from locweak.model_utils import device_of, gpu_memory_guard
    from locweak.phase1 import StudyOptions, write_json
    from locweak.phase2 import FeasibilityRunner, SafetyEndpoints, gate_ab, gate_cde, prepare_banks
    from phase15_gpu5_factual import build_proxy_mom2
    from run_phase0_smoke import load_model

    directory = args.output_dir / group
    done = directory / f"{stage}.json"
    if done.exists():
        if assets.read_json(done)["n_cases"] != args.n_cases:
            raise ValueError("已有日志的样本规模不同，请选择新目录或关闭续跑")
        return
    gpu_memory_guard(args.min_free_gib)
    task, model_name = group.split("_", 1)
    cfg = assets.config()
    model, tok = load_model(cfg["models"][model_name])
    options = StudyOptions("feasibility", task, model_name, args.n_cases, dataset="mbpp",
                           safety_max_tokens=600)
    safety = None
    if task == "safety":
        safety = SafetyEndpoints(ROOT / "data/safeedit/raw/classifier", max_new_tokens=600)
        if safety.model is None:
            raise RuntimeError("安全评估需要本地官方分类器")
    runner = FeasibilityRunner(model, tok, options, cfg, safety=safety)
    runner._baseline(directory)
    if len(runner.cases) != args.n_cases:
        raise RuntimeError(f"{group} 仅筛得 {len(runner.cases)} 个独立开发样本，需要 {args.n_cases} 个")
    banks, caches = prepare_banks(runner, directory, stage == "cde")
    locator = PERLocator(runner.editor, caches["estimation"].to(device_of(model)))
    payload = dict(n_cases=args.n_cases)
    if stage == "ab":
        proxy = None
        if group == "factual_llama3.1":
            folder = ROOT / "results/phase15/proxy_mom2_llama3.1"
            if not (folder / "layer_1.pt").exists():
                folder = directory / "proxy_mom2"
                build_proxy_mom2(model, tok, assets.read_json(ROOT / "data/general/mmlu_200.json"), [1], folder)
            proxy = ROMEEditor(replace(runner.rome, mom2_adjustment=True,
                                       mom2_path=str(folder / "layer_{layer}.pt"), mom2_ridge=.01))
        payload["rows"] = gate_ab(runner, group, directory, locator, banks["audit"], proxy)
    else:
        rebuilt = PERLocator(runner.editor, caches["audit"].to(device_of(model)))
        payload["rows"], payload["swap"] = gate_cde(runner, group, directory, locator, rebuilt)
    write_json(done, payload)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "双卡可分别指定互不重叠的组。可先分别运行 gate_ab，汇总通过后再运行 gate_cde。"
        "使用 all 时，并发进程会在完成全部组的 A/B 后继续。"))
    parser.add_argument("--gpu", type=int, choices=(4, 5), required=True, help="物理显卡编号")
    parser.add_argument("--min-free-gib", type=float, default=22, help="最低可用显存，默认 22 GiB")
    parser.add_argument("--group", type=groups, default=GROUPS, help="all 或逗号分隔的组名，可选 " + "、".join(GROUPS))
    parser.add_argument("--gate", choices=("gate_ab", "gate_cde", "all"), default="all", help="执行阶段")
    parser.add_argument("--n-cases", type=int, default=12, help="每组独立开发请求数，默认 12")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results/phase2_feasibility", help="结果目录")
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True, help="按日志续跑，默认开启")
    args = parser.parse_args(argv)
    if args.n_cases < 1 or args.min_free_gib <= 0:
        parser.error("样本数与显存下限必须为正")
    os.environ.update(CUDA_VISIBLE_DEVICES=str(args.gpu), HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
    from locweak import assets
    from locweak.phase2_report import report
    root = args.output_dir
    with assets.development_only(), ExitStack() as stack:
        for group in sorted(args.group):
            stack.enter_context(lock_group(root / group))
        if not args.resume:
            names = ["cde.json", "locations.jsonl"]
            if args.gate != "gate_cde":
                names += ["ab.json", "baseline.json", "audit.jsonl", "edits.jsonl", "screen.jsonl",
                          "estimation.pt", "audit.pt", "estimation_anchors.json", "audit_anchors.json"]
            else:
                names += ["edits.jsonl"]
            for g in args.group:
                for name in names:
                    (root / g / name).unlink(missing_ok=True)
        state = report(root, args.n_cases)
        if args.gate != "gate_cde":
            for g in args.group:
                run_group(args, g, "ab")
                state = report(root, args.n_cases)
                if any(state[k] in ("失败", "试运行未达标") for k in "AB"):
                    return 1
        if args.gate != "gate_ab":
            # A disjoint worker may still be publishing the last prerequisite.
            while (args.gate == "all" and "待完成" in (state["A"], state["B"])
                   and pending_workers(root, args.group, args.n_cases)):
                time.sleep(2)
                state = report(root, args.n_cases)
            state = report(root, args.n_cases)
            if any(state[k] not in ("通过", "试运行达标") for k in "AB"):
                print("A/B 尚未全部通过，已保留阶段日志。")
                return 2
            for g in args.group:
                run_group(args, g, "cde")
                state = report(root, args.n_cases)
        print(root / "feasibility_report_zh.md")
        return int(any(v in ("失败", "证据不足", "试运行未达标") for v in state.values()))


if __name__ == "__main__":
    raise SystemExit(main())
