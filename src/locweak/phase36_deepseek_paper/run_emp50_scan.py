"""Layer-outer independent Phase 7 edits on the common-valid panel."""

from collections import defaultdict
from dataclasses import replace

import torch

from ..empirical.fast_eval import compute_target_nll, reference_cache
from ..empirical.runner import _endpoint
from ..phase4_utils import freeze
from . import config as c
from .emp50_prepare import request


def scan_jobs(panel, tag, i, n):
    cases = c.selected(panel, tag)
    for layer in range(c.DEPTHS[tag]):
        for j, row in enumerate(cases):
            if (layer * len(cases) + j) % n == i:
                for ed in c.PRIMARY:
                    yield f"{ed}/{row['id']}/{layer}", row, ed, layer


def run(args):
    panel = c.load_emp50()
    tag = args.model
    digest = panel["manifest_hash"]
    with c.journal(c.EMP, f"scan_{tag}", digest, args) as (seen, commit):
        jobs = [
            job
            for job in scan_jobs(panel, tag, args.shard_idx, args.num_shards)
            if job[0] not in seen
        ]
        path = c.EMP / f"w0_down_proj_norms_{tag}.json"
        if not jobs and path.exists():
            return
        model, tok = c.load_model(tag, args.device)
        freeze(
            path,
            {
                "model": tag,
                "manifest_hash": digest,
                "norms": [
                    torch.linalg.vector_norm(c.weight(model, l).float()).item()
                    for l in range(c.DEPTHS[tag])
                ],
            },
        )
        if not jobs:
            return
        bank = reference_cache(model, tok)
        mmlu = c.panel_for(tag, model, tok)
        editors = c.make_editors(tag)
        layers = defaultdict(list)
        for _, row, ed, l in jobs:
            layers[row["id"], ed].append(l)
        before = {}
        prepared = {}
        for row in c.selected(panel, tag):
            req = request(row)
            for ed in c.PRIMARY:
                if pending := layers.get((req.id, ed)):
                    if req.id not in before:
                        before[req.id] = compute_target_nll(
                            model, tok, req.prompt, req.target
                        )
                    cache = editors[ed].w0_cache(model, tok, req, pending)
                    prepared[req.id, ed] = replace(
                        req, metadata={**req.metadata, f"_w0_{ed}_cache": cache}
                    )
        last = None
        for key, row, ed, l in jobs:
            if last != l:
                mmlu.prepare_layer(model, l)
                last = l
            req = prepared[row["id"], ed]
            v = _endpoint(
                model,
                tok,
                req,
                row["base_correct_loc_indices"][tag],
                editors[ed],
                l,
                before[req.id],
                bank,
                mmlu,
                probe_steps=None,
                verify_parity=False,
            )
            if v["h_score"] is None:
                raise ValueError(key)
            commit(
                key,
                model=tag,
                editor=ed,
                case_id=req.id,
                layer=l,
                relation_id=req.metadata["relation_id"],
                split="empirical",
                weight_restored=True,
                h=v["h_score"],
                kl_ref=v["kl_global"],
                **v,
            )


if __name__ == "__main__":
    run(c.parser().parse_args())
