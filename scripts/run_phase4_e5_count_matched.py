#!/usr/bin/env python3
"""Secondary E5 arm: 100% exact-count (0/1/2) closest-margin unrelated real-entity witness control."""
from phase4_cli import bind_requested_gpu

if __name__ == "__main__":
    bind_requested_gpu()

from itertools import combinations
import numpy as np

from phase4_b2_runtime import (
    E4, E5, H, TAGS, assets, bank_for, cell, cli, difference, estimate, logbook,
    paired_blocks, paired_report, set_solver, summarize_blocks,
)
from phase4_runtime import editor_id, model_id, model_tag
from run_phase4_e4_factual_independent import MANIFEST, POOL, factual_setup, probe_witnesses
from run_phase4_e5_witness_and_corr import FIELDS
from locweak.phase4_utils import file_sha, freeze, lock

OUT = E5 / "count_matched"


def match_closest_count(semantic, candidates):
    ordered = lambda s: (s["margin"], s["length"], s["tie"])
    sem = sorted(semantic, key=ordered)
    if not sem:
        return []
    pool = {}
    for t in sem:
        for c in sorted(candidates, key=lambda x: (abs(x["margin"] - t["margin"]), abs(x["length"] - t["length"]), x["tie"]))[:24]:
            pool[c["entity"]] = c
    best, chosen = None, None
    for sub in combinations(pool.values(), len(sem)):
        sub = sorted(sub, key=ordered)
        dists = [abs(a["margin"] - b["margin"]) for a, b in zip(sem, sub)]
        lcost = sum(abs(a["length"] - b["length"]) for a, b in zip(sem, sub))
        rank = (sum(dists), lcost, tuple(sorted(s["tie"] for s in sub)))
        if best is None or rank < best:
            best, chosen = rank, sub
    return chosen


def analyze(rows):
    blocks = paired_blocks(rows, FIELDS, "semantic", "unrelated")
    primary = summarize_blocks(blocks, FIELDS)
    dists = [abs(a - b) for r in rows for a, b in zip(r["margins"], r["control_margins"], strict=True)]
    diag = {}
    for arm in ("semantic", "unrelated"):
        diag[arm] = dict(
            top_layer_flip_requests=sum(r[arm + "_top_flips"] > 0 for r in rows),
            vetoes=sum(r[arm + "_veto"] for r in rows),
            locality_rescues=sum(r[arm]["Loc-Reg"] < r["smooth"]["Loc-Reg"] for r in rows if None not in (r[arm]["Loc-Reg"], r["smooth"]["Loc-Reg"])),
            locality_harms=sum(r[arm]["Loc-Reg"] > r["smooth"]["Loc-Reg"] for r in rows if None not in (r[arm]["Loc-Reg"], r["smooth"]["Loc-Reg"])),
        )
    return dict(
        n_model_requests=len(rows),
        exact_count_matched=sum(len(r["margins"]) == len(r["control_margins"]) for r in rows),
        median_margin_distance=float(np.median(dists)) if dists else None,
        mean_margin_distance=estimate(dists),
        paired=primary,
        per_model={
            t: {k: estimate(difference(r["semantic"][k], r["unrelated"][k]) for r in rows if r["model"] == t) for k in FIELDS}
            for t in TAGS
        },
        diagnostics=diag,
        arms={
            t: {
                arm: {k: estimate(r[arm][k] for r in rows if r["model"] == t) for k in FIELDS}
                for arm in ("smooth", "semantic", "unrelated")
            }
            for t in TAGS
        },
    )


def run(args):
    runner, _ = factual_setup(args)
    tag = runner.options.model
    search_rows = {r["case_id"]: r for r in assets.read_jsonl(E5 / tag / "opportunity_search.jsonl")}
    matched = {}
    for r in runner.cases:
        s = search_rows[r.id]
        sel = match_closest_count(s["semantic"], s["candidates"])
        assert sel is not None and len(sel) == len(s["semantic"])
        matched[r.id] = dict(semantic=s["semantic"], unrelated=sel)
    freeze(OUT / tag / "matched_count_w0.json", dict(manifest=file_sha(MANIFEST), model=model_id(tag), arms=matched))
    kl = bank_for(runner)
    for solver in ("adjusted", "plain"):
        set_solver(runner, solver)
        probes = logbook(
            OUT / tag / solver,
            "unrelated_probes",
            [file_sha(OUT / tag / "matched_count_w0.json"), editor_id(runner, 0)],
            "case_id",
        )
        sem_probes = {r["case_id"]: r for r in assets.read_jsonl(E4 / tag / solver / "semantic_probes.jsonl")}
        rows = []
        for r in runner.cases:
            m = matched[r.id]
            sem = sem_probes[r.id]
            if (r.id,) not in probes.rows:
                probes.put(dict(case_id=r.id, **probe_witnesses(runner, r, kl, m["unrelated"])))
            con = probes.rows[r.id,]
            assert sem["smooth"] == con["smooth"]
            rows.append(dict(
                case_id=r.id,
                model=tag,
                margins=sorted(x["margin"] for x in m["semantic"]),
                control_margins=sorted(x["margin"] for x in m["unrelated"]),
                semantic_top_flips=sem["top_flips"],
                semantic_veto=sem["veto"],
                unrelated_top_flips=con["top_flips"],
                unrelated_veto=con["veto"],
                smooth=cell(runner, E4 / tag, r, sem["smooth"]),
                semantic=cell(runner, E4 / tag, r, sem["selected"]),
                unrelated=cell(runner, E4 / tag, r, con["selected"]),
            ))
        paired_report(OUT, f"count_matched_{solver}", tag, rows, analyze)


def main():
    p = cli(__doc__, ("run",))
    args = p.parse_args()
    with lock(OUT / model_tag(args) / ".worker.lock"):
        run(args)


if __name__ == "__main__":
    main()
