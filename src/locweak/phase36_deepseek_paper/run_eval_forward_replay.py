"""No-edit Gen3 replay. Shard whole banks and splits to keep original batch boundaries."""

import numpy as np
import torch

from ..assets import read_json
from ..phase4_utils import fingerprint, freeze
from ..phase16_eval.ros_frozen import (
    FrozenContextFactor,
    gen3_contexts,
    score_layer_from_dual,
)
from ..phase16_eval.run_cal import capture_keys_all_layers
from ..phase21_oprank.oprank_frozen import (
    compute_transfer_spillover_single_layer,
    score_oprank_from_arrays,
)
from ..phase21_oprank.run_m1_m2_locators import _extract_duals_at_layer
from ..phase28_fixed.common import DYNAMIC, P21, STATIC
from ..phase28_fixed.run_static_ablations_locate import select_static_modal_layer
from ..phase35_deepseek import run_oprank_ros_multibank as ref
from ..types import EditRequest
from . import config as c

RR = "r_rome"
RR_PATH = c.REPLAY / "deepseek_r_rome_picks.json"
CTRL = c.REPLAY / "deepseek_controls_ties_parity.json"
TRANSFER = "Static-TransferOnly"


def transfer_path(tag):
    return c.REPLAY / f"multibank_transfer_only_{tag}.json"


def integer_tie(scores):
    a = np.asarray(scores, float)
    valid = np.isfinite(a)
    if not valid.any():
        raise ValueError("No finite scores")
    ranks = np.full(len(a), -1, dtype=int)
    ranks[valid] = np.rint(a[valid] * (valid.sum() - 1)).astype(int)
    return {
        "integer_layer": int(ranks.argmax()),
        "integer_ties": int((ranks == ranks.max()).sum()),
        "valid_mask": valid.tolist(),
    }


def summary(a):
    x = np.asarray(a, float)
    x = x[np.isfinite(x)]
    return {
        "n": len(x),
        "mean": float(x.mean()),
        "median": float(np.median(x)),
        "max": float(x.max()),
        "p95": float(np.percentile(x, 95)),
    }


def finite(a):
    return np.where(np.isfinite(a), a, None).tolist()


class Replay:
    def __init__(self, tag, device):
        self.tag = tag
        self.depth = c.DEPTHS[tag]
        self.model, self.tok = c.load_model(tag, device)
        self.editors = c.make_editors(tag)
        self.device = device
        self.factors = {}
        self.resident = (
            torch.cuda.mem_get_info(device)[0]
            > sum(p.stat().st_size for p in c.cov_dir(tag).glob("*layer_*.pt"))
            + 10 * 2**30
        )

    def factors_for(self, l):
        if l in self.factors:
            return self.factors[l]
        pair = tuple(
            torch.load(
                c.cov_dir(self.tag) / f"{prefix}_{l}.pt",
                map_location="cpu",
                weights_only=True,
                mmap=True,
            ).to(self.device)
            for prefix in ("layer", "null_u_layer")
        )
        if self.resident:
            self.factors[l] = pair
        return pair

    def capture(self, rows):
        pairs = [(r["subject"], q) for r in rows for q in gen3_contexts(r["prompt"])]
        probes = torch.cat(
            [
                capture_keys_all_layers(
                    self.model, self.tok, pairs[i : i + 24], self.depth
                )
                for i in range(0, len(pairs), 24)
            ]
        ).view(len(rows), 3, self.depth, -1)
        keys = []
        for r in rows:
            req = EditRequest(
                id=r["case_id"],
                task="factual",
                subject=r["subject"],
                prompt=r["prompt"],
                target=r.get("target_new", r.get("target", "")),
            )
            keys.append(
                {
                    ed: self.editors[ed].w0_cache(
                        self.model, self.tok, req, range(self.depth)
                    )["keys"]
                    for ed in c.PRIMARY
                }
            )
        return probes, keys

    def duals(self, probes, keys):
        for l in range(self.depth):
            pair = self.factors_for(l)
            for i, k in enumerate(keys):
                d = _extract_duals_at_layer(
                    k["rome"][l],
                    k["alphaedit"][l],
                    *pair,
                    self.editors["alphaedit"].hparams.l2,
                )
                yield i, l, probes[i, :, l], d

    def bank(self, rows, eds):
        probes, keys = self.capture(rows)
        contexts = [
            FrozenContextFactor.build(probes[:, :, l]) for l in range(self.depth)
        ]
        values = {ed: np.empty((20, self.depth, 2)) for ed in eds}
        for i, l, pk, d in self.duals(probes, keys):
            neg = contexts[l].bare_neg[[j for j in range(20) if j != i]]
            for ed in eds:
                values[ed][i, l] = compute_transfer_spillover_single_layer(
                    pk[1:], neg, d[ed]
                )
        result = {}
        for ed, v in values.items():
            scores = [score_oprank_from_arrays(*pair.T) for pair in v]
            full = select_static_modal_layer([s["OpRank-AllL"] for s in scores])
            expected = ref.static_summary(v)
            check_votes(full, expected)
            result[ed] = {
                STATIC: full,
                TRANSFER: select_static_modal_layer(
                    [s["OpRank-TransferOnly"] for s in scores]
                ),
            }
        return result, contexts

    def vectors(self, rows, contexts, placeholder=False):
        if placeholder:
            rows = [
                dict(r, target_new="__PLACEHOLDER__", target="__PLACEHOLDER__")
                for r in rows
            ]
        probes, keys = self.capture(rows)
        shape = (len(rows), self.depth)
        values = {
            ed: np.empty((*shape, 2))
            for ed in (c.PRIMARY if placeholder else c.FIXED_LAYERS)
        }
        ros = np.empty(shape)
        same, cross, ae = np.empty((3, *shape))
        for i, l, pk, d in self.duals(probes, keys):
            for ed, v in values.items():
                v[i, l] = compute_transfer_spillover_single_layer(
                    pk[1:], contexts[l].bare_neg, d[ed]
                )
            if not placeholder:
                ros[i, l] = score_layer_from_dual(pk, d[RR], contexts[l])["ros_unit"]
                same[i, l] = abs(
                    torch.dot(d["rome"], keys[i]["rome"][l][0].float()).item() - 1
                )
                cross[i, l] = abs(torch.dot(d["rome"], pk[0].float()).item() - 1)
                ae[i, l] = torch.dot(d["alphaedit"], pk[0].float()).item()
        result = {}
        for i, row in enumerate(rows):
            vector = result[row["case_id"]] = {}
            for ed, v in values.items():
                t, b = v[i].T
                s = score_oprank_from_arrays(t, b)["OpRank-AllL"]
                vector[ed] = dict(
                    T=finite(t), B=finite(b), S=s, layer=ref.choose(s), **integer_tie(s)
                )
            if not placeholder:
                vector["bare_ae"] = ref.choose(finite(ae[i]))
                vector["ROS"] = ref.choose(finite(ros[i]))
        return (
            result
            if placeholder
            else (result, {"same_key": finite(same), "gen3": finite(cross)})
        )

    def split(self, ds, manifest):
        bank, contexts = self.bank(c.ds.load_dataset_payload(ds)["bank"], [RR])
        rows = c.ds.valid_rows(manifest, ds)
        vectors, errors = self.vectors(rows, contexts)
        other = self.vectors(rows, contexts, True)
        frozen = c.ds.checked_output(
            c.ds.LOC / f"oprank_ros_{ds}.json", fingerprint(manifest)
        )["picks"]
        picks = {}
        for cid, v in vectors.items():
            for ed in c.PRIMARY:
                if (
                    not v[ed]["layer"]
                    == other[cid][ed]["layer"]
                    == frozen[ed][cid]["OpRank-AllL"]
                ):
                    raise ValueError(f"Dynamic parity failed {ds}/{ed}/{cid}")
            picks[cid] = {
                STATIC: bank[RR][STATIC]["selected_layer"],
                DYNAMIC: v[RR]["layer"],
                "ROS": v["ROS"],
            }
        return {
            "vectors": vectors,
            "errors": errors,
            "checked": 2 * len(rows),
            "picks": picks,
            "static": bank[RR][STATIC],
        }


def check_votes(full, ref_vote):
    votes = ref_vote.get("bank_picks", ref_vote.get("picks"))
    if (
        len(full["bank_picks"]) != 20
        or full["bank_picks"] != votes
        or full["selected_layer"] != ref_vote["selected_layer"]
    ):
        raise ValueError("Full-policy vote parity failed")


def saved_banks(tag):
    if tag == c.DEEP:
        data = c.ds.checked_output(c.ds.MULTIBANK, fingerprint(c.ds.load_manifest()))
        return {ds: data["datasets"][ds]["banks"] for ds in ("cf_sealed", "zsre")}
    data = read_json(P21 / f"multibank/static_banks_{tag}.json")
    if data["manifest_sha256"] != c.ds.BANK_SHA:
        raise ValueError("Stale bank manifest")
    return {"cf_sealed": data["cf"], "zsre": data["zsre"]}


@torch.no_grad()
def run(args):
    tag = args.model
    identity = fingerprint(c.verify_frozen())
    extra = ref.extra_banks()
    historic = saved_banks(tag)
    jobs = [(fam, bid) for fam in extra for bid in c.ds.BANK_IDS]
    if tag == c.DEEP:
        manifest = c.ds.load_manifest()
        jobs.extend((ds, None) for ds in c.ds.ALL_DATASETS)
    engine = None
    stem = f"forward_{tag}"
    with c.journal(c.REPLAY, stem, identity, args) as (seen, commit):
        for ds, bid in jobs[args.shard_idx :: args.num_shards]:
            key = f"{ds}/{bid}"
            if key in seen:
                continue
            if engine is None:
                engine = Replay(tag, args.device)
            if bid:
                data, _ = engine.bank(extra[ds][bid], c.PRIMARY)
                for ed in c.PRIMARY:
                    check_votes(data[ed][STATIC], historic[ds][bid]["editors"][ed])
            else:
                data = engine.split(ds, manifest)
            commit(key, data=data)
    done = c.collect(c.REPLAY, stem, identity)
    if len(done) != len(jobs):
        return
    banks = {
        fam: {bid: done[f"{fam}/{bid}"]["data"] for bid in c.ds.BANK_IDS}
        for fam in extra
    }
    freeze(
        transfer_path(tag),
        {"model": tag, "manifest_hash": identity, "banks": banks, "checked_votes": 800},
    )
    if tag == c.DEEP:
        splits = {ds: done[f"{ds}/None"]["data"] for ds in c.ds.ALL_DATASETS}
        checked = sum(v["checked"] for v in splits.values())
        if checked != 1654:
            raise ValueError("Incomplete target-placeholder replay")
        errors = {
            k: summary(np.concatenate([v["errors"][k] for v in splits.values()]))
            for k in ("same_key", "gen3")
        }
        freeze(
            RR_PATH,
            {
                "manifest_hash": identity,
                "datasets": {
                    ds: {"picks": v["picks"], "static": v["static"]}
                    for ds, v in splits.items()
                },
            },
        )
        freeze(
            CTRL,
            {
                "manifest_hash": identity,
                "datasets": {ds: v["vectors"] for ds, v in splits.items()},
                "normalization": errors,
                "placeholder_parity": checked,
                "dynamic_parity": checked,
            },
        )


if __name__ == "__main__":
    run(c.parser().parse_args())
