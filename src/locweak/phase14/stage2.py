"""Read-only Fresh-20 inputs, production resource checks and durable Stage 2 journals."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..dsv_prod import covariance
from ..dsv_prod import editors as ed
from ..dsv_prod import r9_fresh20_runner as r9
from ..dsv_prod import step6_v3_runner as native
from ..dsv_prod.bank import PRESERVATION
from ..dsv_prod.core import score_dsv
from ..dsv_prod.r9_data import trajectories
from ..dsv_prod.registry import FRESH20, PHASE, ROOT, TAGS
from ..empirical.config import PHASE7_MODELS, checkpoint_identity
from ..empirical.journal import journal, merged
from ..model_utils import get_num_layers
from ..phase4_utils import atomic_write, file_sha, save
from .run_m1_m4 import plain

DEST = ROOT / "results/phase14_mech"
METRICS = ("h_score", "eff", "gen", "loc", "kr")
RANK = ("ROME", "AlphaEdit")
# Production pins its own journals in r9.frozen. Pin the verified R9 additions too.
R9_SHA = {
    "gpt-j-6b": (
        "f287570c94f3ea9587176f8c4bbdf240c5b243e6022593e33f1401f9bdaad24d",
        "9505082c5e3c229816a905d93d4eaff4150217da360b5890f9a2f4e13b17a35e",
    ),
    "llama3.1": (
        "2e2644c0d7dcb4bf547cfc574913ec1b810e2bf3e18d5d17c58a5ab878bd6ebc",
        "842cfa067b9f0df9851010a1601e1c5bf10001597e3eb61202eb66e80ca104bf",
    ),
    "qwen3-8B": (
        "e0828e2cf015d48910f9af812cfe45cc1756f488781c03b7da345ba394c45072",
        "0938db3673dc859f4e63b6739e9c9159eeede224566783495076a6a4c88fa273",
    ),
}


@dataclass
class Source:
    tag: str
    meta: dict
    base: dict
    points: dict
    plans: dict
    records: dict
    configs: dict

    @property
    def depth(self):
        return self.meta["depth"]

    def identity(self, task):
        modules = {
            "m5": ("m5_multilayer",),
            "raw": ("raw_fresh20", "m3_smoothing", "m5_multilayer"),
            "fidelity": (
                "fidelity_and_kn",
                "forecast",
                "kn_diagnosis",
                "../dsv_prod/rank_one",
                "../empirical/alphaedit_editor",
            ),
        }
        return {
            "tag": self.tag,
            "task": task,
            "production": list(r9.FROZEN[self.tag]),
            "r9": list(R9_SHA[self.tag]),
            "checkpoint": self.meta["identity"]["model"],
            "code": {
                m: file_sha(Path(__file__).parent / (m + ".py"))
                for m in ("stage2", *modules[task])
            },
        }

    def validate(self, points, expected):
        r9.validate_points(
            points, expected, self.configs, self.depth, len(self.meta["panel"])
        )


def source(tag):
    meta, base, points = r9.frozen(tag)
    if (
        checkpoint_identity(PHASE7_MODELS[tag].path)
        != meta["identity"]["model"]["checkpoint_identity"]
    ):
        raise ValueError("Local checkpoint differs from verified Fresh-20")
    records = trajectories(tag, fresh_only=True)
    directory = r9.DEST / "fresh20" / tag
    if (
        tuple(file_sha(directory / f"{k}.jsonl") for k in ("endpoints", "placements"))
        != R9_SHA[tag]
    ):
        raise ValueError(f"Changed R9 journals for {tag}")
    identity = r9.descriptor(tag, records)
    for name in ("placements", "endpoints"):
        if json.loads((directory / f"{name}.identity.json").read_text()) != identity:
            raise ValueError(f"Stale R9 {tag}/{name}")
    configs = {e: ed.config(tag, e) for e in ed.EDITORS}
    plans = merged(directory, "placements", r9.KEY)
    keys = r9.verify_choices(plans, FRESH20, configs, meta["depth"])
    new = merged(directory, "endpoints", r9.POINT)
    r9.validate_points(
        new, keys - points.keys(), configs, meta["depth"], len(meta["panel"])
    )
    return Source(tag, meta, base, points | new, plans, records, configs)


def raw_scores(row, production=False):
    d = row["dsv"]
    return score_dsv(
        *(d[k] for k in ("A", "phi_pos", "sigma_ctx", "G_cap")),
        ablation=None if production else "Nom",
    ).R


def live(src, device, task, shard):
    tag = src.tag
    model, tok, identity = native.load_model_bf16(tag, device_map={"": device})
    requests = {r.id: (r, n) for r, n in native.cases(tag, identity)}
    moments, cov = covariance.load_moments(
        model,
        tag,
        identity,
        PHASE / "r8_step6_part2/cov_scaled",
        DEST / "cov_meta" / task / str(shard),
    )
    if not cov["resident"] or any(
        m.inverse.device != native.device_of(model) for m in moments
    ):
        raise RuntimeError("Production requires resident covariance")
    templates = ed.templates(model, tok)
    panel = native.PreparedMMLUPanel(model, tok, batch_size=64)
    r9.check_live(src.meta, identity, cov, get_num_layers(model), templates, panel)
    return model, tok, requests, moments, templates, panel


def read(src, task, keys=r9.POINT):
    directory = DEST / task
    if json.loads((directory / f"{src.tag}.identity.json").read_text()) != src.identity(
        task
    ):
        raise ValueError(f"Stale {task} journal")
    return merged(directory, src.tag, keys)


def complete(src, task, needed, args):
    with journal(
        DEST / task,
        src.tag,
        src.identity(task),
        r9.POINT,
        shard=args.shard,
        shards=args.shards,
    ) as (done, append):
        if not done <= needed:
            raise ValueError("Unexpected Stage 2 endpoints")
        ordered = sorted(needed, key=lambda k: (k[2], k[1], k[0]))
        todo = [k for k in ordered[args.shard :: args.shards] if k not in done]
        print(
            src.tag,
            task,
            "needed",
            len(needed),
            "pending on worker",
            len(todo),
            flush=True,
        )
        if not todo:
            return
        model, tok, requests, moments, templates, panel = live(
            src, args.device, task, args.shard
        )
        preservation = None
        if any(e == "UnKE-k10" for _, e, _ in todo):
            preservation = ed.block_data(model, tok, PRESERVATION, range(src.depth))
        before = {}
        for j, (i, e, p) in enumerate(todo, 1):
            req, neighbors = requests[i]
            if i not in before:
                before[i] = native.compute_target_nll(
                    model, tok, req.prompt, req.target
                )
            panel.prepare_layer(model, p)
            point = native.endpoint(
                model,
                tok,
                req,
                neighbors,
                e,
                p,
                src.configs[e],
                panel,
                before[i],
                src.records[i].req,
                moments=moments,
                contexts=templates,
                plan=src.base[i, e].get("plan"),
                preservation=preservation,
            )
            if not point["weight_restored"]:
                raise AssertionError("Unrestored endpoint")
            append(point)
            print(src.tag, task, j, len(todo), i, e, p, point["h_score"], flush=True)


def report(stem, data, lines):
    save(DEST / f"report_{stem}.json", plain(data))
    atomic_write(
        DEST / f"report_{stem}.md",
        lambda f: f.write(("\n".join(lines) + "\n").encode()),
    )


def cli(run, evaluate, argv=None):
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--model", choices=TAGS)
    action.add_argument("--evaluate", action="store_true")
    parser.add_argument("--device", type=torch.device, default="cuda:0")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args(argv)
    if args.evaluate:
        return evaluate()
    if not 0 <= args.shard < args.shards or args.device.type != "cuda":
        parser.error("Expected a valid worker index and CUDA device")
    return run(source(args.model), args)


def fmt(value):
    return "—" if value is None or not np.isfinite(value) else f"{value:.6g}"
