"""CT, FiDAL (down@1 & all@1) and 20-step WilKE locators on Phase 37 New-50."""

from dataclasses import asdict

from ..phase36_deepseek_paper.emp50_prepare import request
from ..phase36_deepseek_paper.run_emp50_locators import METHODS, locator
from . import config as c


def run(args):
    panel = c.load_emp100()
    tag = args.model
    model = None
    all_cases = panel["new_50"][: args.limit] if args.limit is not None else panel["new_50"]
    cases = all_cases[args.shard_idx :: args.num_shards]
    for name in METHODS if args.locator == "all" else (args.locator,):
        loc = locator(tag, name)
        with c.journal(c.EMP100, f"loc_{tag}_{name}", panel["manifest_hash"], args) as (
            seen,
            commit,
        ):
            for row in cases:
                req = request(row)
                if req.id in seen:
                    continue
                if model is None:
                    model, tok = c.load_model(tag, args.device)
                if name == "wilke":
                    req.metadata["_w0_rome_cache"] = loc.rome.w0_cache(
                        model, tok, req, range(loc.scanning_ceiling)
                    )
                result = loc.locate(model, tok, req)
                scores = result.per_layer_scores
                meta = result.metadata
                extra = {}
                if name == "fidal":
                    extra = {
                        **meta["eq4_picks"],
                        "winning_module": meta["eq4_all_at_1"]["module"],
                    }
                commit(
                    req.id,
                    case_id=req.id,
                    model=tag,
                    method=name,
                    split="empirical_new50",
                    layer=result.selected_layers[0],
                    scores=scores,
                    score_array=[scores[i] for i in range(len(scores))],
                    metadata=meta,
                    cost=asdict(result.cost),
                    **extra,
                )


if __name__ == "__main__":
    p = c.parser()
    p.add_argument("--locator", choices=(*METHODS, "all"), default="all")
    run(p.parse_args())
