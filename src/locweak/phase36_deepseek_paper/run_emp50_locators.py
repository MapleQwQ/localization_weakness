"""Phase 7 CT, FiDAL and 20-step WilKE. Keep full profiles for CPU diagnostics."""

from dataclasses import asdict, replace

from ..locators.fidal_loc import FiDALLocator
from ..locators.rome_ct import ROMECTLocator
from ..locators.wilke import WilKELocator
from . import config as c
from .emp50_prepare import request

METHODS = ("ct", "fidal", "wilke")


def locator(tag, name):
    if name == "ct":
        return ROMECTLocator(samples=10, window=10, seed=42)
    if name == "fidal":
        return FiDALLocator(
            steps=60, lr=1e-4, seed=42, top_k=1, init_std=0.02, formula="eq4"
        )
    if name != "wilke":
        raise ValueError(name)
    hp = replace(
        c.make_editors(tag)["rome"].hparams,
        v_num_grad_steps=20,
        v_weight_decay=0.5,
        mom2_ridge=0.01,
        proxy_mom2_cache=str(c.cov_dir(tag)),
    )
    return WilKELocator(scanning_ceiling=c.DEPTHS[tag] // 2, rome_config=hp)


def run(args):
    panel = c.load_emp50()
    tag = args.model
    model = None
    cases = c.selected(panel, tag)[args.shard_idx :: args.num_shards]
    for name in METHODS if args.locator == "all" else (args.locator,):
        loc = locator(tag, name)
        with c.journal(c.EMP, f"loc_{tag}_{name}", panel["manifest_hash"], args) as (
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
                    split="empirical",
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
