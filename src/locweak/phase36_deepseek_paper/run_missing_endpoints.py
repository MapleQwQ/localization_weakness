"""Freeze the deduplicated endpoint union and run a model/editor shard."""

from collections import defaultdict
from itertools import product

from ..assets import read_json
from ..phase4_utils import fingerprint, freeze
from ..phase28_fixed import analyze_fixed_revision as ref
from ..phase28_fixed.common import (
    DYNAMIC,
    P16,
    P21,
    STATIC,
    family,
    load_merged_primary_endpoints,
    read_replay,
)
from ..phase28_fixed.run_missing_endpoints import evaluate_one, prepare_request
from ..phase35_deepseek import run_endpoints as old
from . import config as c
from .run_eval_forward_replay import (
    CTRL,
    RR,
    RR_PATH,
    TRANSFER,
    integer_tie,
    transfer_path,
)

PLAN = c.OUT / "missing_endpoints_plan.json"
EP = c.OUT / "missing_endpoints"
BARE = "Bare Resp. Only"
INTEGER = "Integer OpRank"


def deep_cache():
    manifest = c.ds.load_manifest()
    plan = read_json(old.PLAN)
    if plan != old.build_plan(manifest):
        raise ValueError("Phase 35 plan drift")
    cache = old.read_done(plan, old.pins(manifest, plan))
    if len(cache) != 19143 or set(cache) != set(map(tuple, plan["jobs"])):
        raise ValueError("Incomplete Phase 35")
    return plan["choices"], {
        (ds, c.DEEP, ed, cid, l): r for (ds, ed, cid, l), r in cache.items()
    }


def strata(ds, ids):
    records = {r["case_id"]: r for r in c.ds.load_dataset_payload(ds)["test"]}
    groups = defaultdict(list)
    for cid in sorted(ids):
        g = records[cid]["relation_id"] if family(ds) == "cf_sealed" else ds
        groups[str(g)].append(cid)
    return {k: v for k, v in groups.items() if len(v) > 1}


def swap_jobs(choices, tag=c.DEEP):
    for ds, eds in choices.items():
        for group in strata(ds, eds["rome"]).values():
            for ed in c.PRIMARY:
                layers = {eds[ed][cid][DYNAMIC] for cid in group}
                for cid, l in product(group, layers):
                    yield ds, tag, ed, cid, l


def deduplicate(sources, cached):
    jobs = set()
    counts = {}
    for name, source in sources.items():
        raw = list(source)
        unique = set(raw)
        missing = unique - cached
        new = missing - jobs
        counts[name] = {
            "requested": len(raw),
            "unique": len(unique),
            "already_cached": len(unique) - len(missing),
            "overlap": len(missing) - len(new),
            "new_unique": len(new),
        }
        jobs.update(new)
    return sorted(jobs), counts


def historical_plan(tag):
    static = read_replay(tag)
    lga = read_json(P16 / f"cal/lga_and_bank_{tag}.json")["datasets"]
    banks = read_json(P21 / f"multibank/static_banks_{tag}.json")
    controls = read_json(P21 / f"controls/targeted_controls_{tag}.json")
    if any(d["manifest_sha256"] != c.ds.BANK_SHA for d in (banks, controls)):
        raise ValueError("Stale bank")
    choices = {}
    vectors = {}
    for ds in c.ds.ALL_DATASETS:
        ids = sorted(r["case_id"] for r in c.ds.load_dataset_payload(ds)["test"])
        ext = ref.external(ds, tag, ids)
        op = ref.index_locators([P21 / f"locators/oprank_{ds}_{tag}.jsonl"], ids)
        ros = (
            ref.index_locators([P16 / f"locators/ros_{ds}_{tag}.jsonl"], ids)
            if ds in c.ds.PRIMARY_DATASETS
            else op
        )
        fam = family(ds)
        ctrl = controls["datasets"][ds]
        choices[ds] = {ed: {} for ed in c.FIXED_LAYERS}
        vectors[ds] = {}
        for cid in ids:
            vectors[ds][cid] = {}
            for ed in c.FIXED_LAYERS:
                policy = ref.plans_for_case(
                    ds,
                    tag,
                    ed,
                    cid,
                    ext[cid],
                    op[cid]["editors"],
                    ros[cid]["editors"],
                    lga[fam]["lga_layer"],
                    static[fam],
                )
                scores = op[cid]["editors"][ed]["oprank_scores"]
                vectors[ds][cid][ed] = dict(
                    layer=policy[DYNAMIC], S=scores, **integer_tie(scores)
                )
                if ed == "alphaedit":
                    policy[BARE] = ctrl["bare_delivery_only"][ed][cid]["layer"]
                if ed != RR and ds in c.ds.MULTIBANK_DATASETS:
                    for bid in c.ds.BANK_IDS:
                        policy[f"{STATIC}/{bid}"] = banks[
                            "cf" if fam == "cf_sealed" else "zsre"
                        ][bid]["editors"][ed]["selected_layer"]
                        policy[f"{DYNAMIC}/{bid}"] = ctrl["same_bank_alll"][ed][bid][
                            cid
                        ]
                choices[ds][ed][cid] = policy
    return choices, vectors


def replay(path):
    data = read_json(path)
    if data["manifest_hash"] != fingerprint(c.verify_frozen()):
        raise ValueError(f"Stale replay {path}")
    return data


def inputs():
    deep, cache = deep_cache()
    rr = replay(RR_PATH)["datasets"]
    ctrl = replay(CTRL)
    if ctrl["placeholder_parity"] != 1654 or ctrl["dynamic_parity"] != 1654:
        raise ValueError("Incomplete replay")
    choices = {c.DEEP: deep}
    vectors = {c.DEEP: ctrl["datasets"]}
    for ds, eds in deep.items():
        eds[RR] = {}
        for cid, base in eds["rome"].items():
            v = vectors[c.DEEP][ds][cid]
            eds[RR][cid] = {
                **{
                    m: base[m] for m in ("LGA", "CT", ref.FIDAL, "FiDAL-all@1", "WilKE")
                },
                "Fixed": 5,
                "Random": c.ds.deterministic_random_layer(ds, RR, cid),
                **rr[ds]["picks"][cid],
            }
            eds["alphaedit"][cid][BARE] = v["bare_ae"]
            for ed in c.PRIMARY:
                for m in ref.FOCAL:
                    for source, suffix in zip(c.PRIMARY, ref.SHARED):
                        eds[ed][cid][ref.control_name(m, suffix)] = eds[source][cid][m]
    for tag in c.MODELS[1:]:
        choices[tag], vectors[tag] = historical_plan(tag)
        for ds, ed in product(c.ds.ALL_DATASETS, c.FIXED_LAYERS):
            cache.update(
                {
                    (ds, tag, ed, cid, l): r
                    for (cid, l), r in load_merged_primary_endpoints(
                        ds, tag, ed
                    ).items()
                }
            )
    for tag, sets in choices.items():
        banks = replay(transfer_path(tag))
        if banks["checked_votes"] != 800 or banks["model"] != tag:
            raise ValueError("Incomplete transfer votes")
        for ds, eds in sets.items():
            for ed, cases in eds.items():
                for cid, p in cases.items():
                    v = vectors[tag][ds][cid][ed]
                    if v["layer"] != p[DYNAMIC]:
                        raise ValueError("Dynamic pick drift")
                    p[INTEGER] = v["integer_layer"]
                    if ed != RR and ds in c.ds.MULTIBANK_DATASETS:
                        for bid in c.ds.BANK_IDS:
                            p[f"{TRANSFER}/{bid}"] = banks["banks"][family(ds)][bid][
                                ed
                            ][TRANSFER]["selected_layer"]
                    if any(
                        type(l) != int or not 0 <= l < c.DEPTHS[tag] for l in p.values()
                    ):
                        raise ValueError(f"Invalid policy {ds}/{tag}/{ed}/{cid}")
    return choices, cache, vectors


def group(tag, ed):
    return f"{tag}_{RR if ed == RR else 'primary'}"


def assignments(jobs, n):
    groups = defaultdict(list)
    for ds, tag, ed, cid, l in jobs:
        groups[group(tag, ed)].append((ds, ed, cid, l))
    return {key: old.balanced_shards(batch, n) for key, batch in groups.items()}


def build_plan(choices, cache, n):
    sources = {
        "dynamic_swaps": list(swap_jobs(choices[c.DEEP])),
        "r_rome": [],
        "bare_ae": [],
        "integer_deepseek": [],
        "integer_historical": [],
        "transfer_only": [],
    }
    for tag, sets in choices.items():
        for ds, eds in sets.items():
            for ed, cases in eds.items():
                for cid, p in cases.items():
                    key = (ds, tag, ed, cid)
                    if tag == c.DEEP:
                        if ed == RR:
                            sources["r_rome"].extend((*key, p[m]) for m in ref.METHODS)
                        if ed == "alphaedit":
                            sources["bare_ae"].append((*key, p[BARE]))
                    if p[INTEGER] != p[DYNAMIC]:
                        sources[
                            "integer_deepseek"
                            if tag == c.DEEP
                            else "integer_historical"
                        ].append((*key, p[INTEGER]))
                    if ed != RR and ds in c.ds.MULTIBANK_DATASETS:
                        sources["transfer_only"].extend(
                            (*key, p[f"{TRANSFER}/{bid}"]) for bid in c.ds.BANK_IDS
                        )
    jobs, counts = deduplicate(sources, cache.keys())
    if (
        counts["dynamic_swaps"]["new_unique"] != 10679
        or counts["r_rome"]["requested"] != 8270
    ):
        raise ValueError(counts)
    return {
        "frozen": c.verify_frozen(),
        "choices_hash": fingerprint(choices),
        "jobs": jobs,
        "counts": counts,
        "total": len(jobs),
        "num_shards": n,
        "assignments": assignments(jobs, n),
    }


def read_plan():
    plan = read_json(PLAN)
    digest = plan.pop("plan_hash")
    if fingerprint(plan) != digest or plan["frozen"] != c.verify_frozen():
        raise ValueError("Stale endpoint plan")
    return plan, digest


def execute(args, plan, digest):
    tag = args.model
    stem = f"{tag}_{args.editor_group}"
    schedule = (
        plan["assignments"]
        if args.num_shards == plan["num_shards"]
        else assignments(plan["jobs"], args.num_shards)
    )
    if stem not in schedule:
        return
    with c.journal(EP, stem, digest, args) as (seen, commit):
        todo = [
            tuple(j)
            for j in schedule[stem][args.shard_idx]
            if "/".join(map(str, j)) not in seen
        ]
        if not todo:
            return
        manifest = c.ds.load_manifest()
        data = {}
        for ds in {j[0] for j in todo}:
            rows = (
                c.ds.valid_rows(manifest, ds)
                if tag == c.DEEP
                else c.ds.load_dataset_payload(ds)["test"]
            )
            for row in rows:
                data[ds, row["case_id"]] = row
        model, tok = c.load_model(tag, args.device)
        panel = c.panel_for(tag, model, tok)
        editors = c.make_editors(tag)
        needed = defaultdict(list)
        for ds, ed, cid, l in todo:
            needed[ds, ed, cid].append(l)
        reqs = {}
        last = None
        for ds, ed, cid, l in sorted(todo, key=lambda j: (j[-1], j[1], j[0], j[2])):
            if last != l:
                panel.prepare_layer(model, l)
                last = l
            row = data[ds, cid]
            key = ds, ed, cid
            if key not in reqs:
                reqs[key] = prepare_request(
                    row, model, tok, editors[ed], ed, sorted(needed[key])
                )
            if tag == c.DEEP:
                record = old.evaluate_one(
                    (*key, l),
                    row,
                    model,
                    tok,
                    editors[ed],
                    panel,
                    reqs[key],
                    {"model": tag},
                )
            else:
                record = evaluate_one(
                    (ds, tag, ed, cid, l),
                    row,
                    model,
                    tok,
                    editors[ed],
                    panel,
                    reqs[key],
                )
            if (
                record["n_mmlu_base_correct"] != c.MMLU[tag]
                or not record["weight_restored"]
            ):
                raise ValueError(key)
            commit(f"{ds}/{ed}/{cid}/{l}", **record)
            if l == max(needed[key]):
                del reqs[key]


def main():
    p = c.parser(False)
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--model", choices=c.MODELS)
    p.add_argument("--editor-group", choices=["primary", RR])
    args = p.parse_args()
    c.ds.check_shard(args.shard_idx, args.num_shards)
    if args.plan_only:
        choices, cache, _ = inputs()
        plan = build_plan(choices, cache, args.num_shards)
        freeze(PLAN, dict(**plan, plan_hash=fingerprint(plan)))
        print(plan["counts"], plan["total"])
    elif args.model and args.editor_group:
        execute(args, *read_plan())
    else:
        p.error("Specify --plan-only or --model and --editor-group")


if __name__ == "__main__":
    main()
