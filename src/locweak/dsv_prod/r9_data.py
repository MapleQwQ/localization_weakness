"""Read only registered development trajectories. Keep audit data out of deployment."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..types import EditRequest
from .espe import det_sub4
from .registry import PHASE, TAGS, development
from .verify_dev100 import EDITORS, TIMES

DEST = PHASE / "r9_espe"
SIGNATURES = {
    "gpt-j-6b": (
        "65a1dd6e574d00a00ad42775398378dfef3b50d4f65d516b86488a12b02e0591",
        "7ee093a053f16fefab866f87dfc90a4b20294424a6e655e13abfec7aaf1083bd",
    ),
    "llama3.1": (
        "858daea646003245c218b8131f0ac5dc842fd8bf7cc0d6c44f9dc0b1e53601bd",
        "28d59c1016afb66d553352230367b4218cfe06d5f6fc1e5e046a12503ba665de",
    ),
    "qwen3-8B": (
        "cce1f8ada43a62a88d77d008c7444f2122bc3f8bc1bdc95e558a0e72e1a6e716",
        "4b270094dd49c5e4d28f363a80ab7e94f350581a6f52080fd27e1cb6fb81b007",
    ),
}


@dataclass(frozen=True)
class RequestProbes:
    req: EditRequest
    sub: tuple[str, ...]


@dataclass(frozen=True)
class Trajectory(RequestProbes):
    m_pos: np.ndarray
    d_sub: np.ndarray
    path: Path
    pilot: bool


def trajectories(tag, *, fresh_only=False):
    panels, facts, models = development()
    sources = ("fresh20",) if fresh_only else ("pilot20", "fresh20", "rep60")
    rows = {}
    for source in sources:
        pilot = source == "pilot20"
        for i in panels[source]:
            r = facts[i]
            req = EditRequest(i, r["task"], r["prompt"], r["target"], subject=r["subject"])
            path = PHASE / ("r6" if pilot else "r6_blind") / source / tag / f"{i}.npz"
            with np.load(path) as a:
                m = json.loads(str(a["meta"]))
                sub = tuple(m["sub4"] if pilot else (p["prompt"] for p in m["quality"]["probes"]))
                if (
                    m["model"] != tag
                    or m["identity"] != models[tag]
                    or m["panel"] != source
                    or m["signature"] != SIGNATURES[tag][int(not pilot)]
                    or m["case_id"] != i
                    or m["subject"] != req.subject
                    or m["target"] != req.target
                    or (not pilot and m["prompt"] != req.prompt)
                    or len(set(sub)) != 4
                    or m["editors"] != list(EDITORS)
                    or m["steps"] != [*TIMES, "stop"]
                    or m["active"] != (7 if pilot else [7, 4])
                ):
                    raise ValueError(f"Stale trajectory {path}")
                if fresh_only:
                    rows[i] = RequestProbes(req, sub)
                    continue
                post = a["margins" if pilot else "margins_k7"][:, TIMES.index(20), :, -7:]
                rows[i] = Trajectory(req, sub, post[..., :3], post[..., 3:] - a["m0"][-4:], path, pilot)
    return rows


def overlap(records):
    """Audit the historical paired definition and the stricter union across all cases/models."""
    panels, facts, _ = development()
    local = {
        (tag, i): {r["locality"][j][0] for j in r["base_correct_loc_indices"][tag]}
        for tag in TAGS
        for i, r in facts.items()
    }
    union = set.union(*local.values())
    paired, global_hits = [], []
    for tag in TAGS:
        for i in panels["dev100"]:
            row = records[tag][i]
            if union.intersection(det_sub4(row.req)):
                raise ValueError(f"DetSub4 locality overlap {tag}/{i}")
            for q in row.sub:
                if q in union:
                    global_hits.append((tag, i, q))
                if q in local[tag, i]:
                    paired.append((tag, i, q))

    def clean(hits):
        affected = {h[1] for h in hits}
        return [i for i in panels["dev100"] if i not in affected]

    return {
        "DetSub4": [],
        "paired": paired,
        "global_hits": global_hits,
        "clean95": clean(paired),
        "clean_global": clean(global_hits),
    }
