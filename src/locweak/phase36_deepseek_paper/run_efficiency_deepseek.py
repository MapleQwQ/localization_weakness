"""Exclusive A100 benchmark. Checkpoint each complete warmed timing series."""

import gc
from statistics import median
from time import perf_counter

import torch

from ..editors.rome_editor import _load_proxy_factor
from ..empirical.alphaedit_editor import _basis
from ..locators.lga_loc import compute_lga_layer_scores, select_lga_layer
from ..model_utils import measure_cost
from ..phase4_utils import fingerprint, freeze
from ..phase16_eval.datasets import to_edit_request, to_locator_input
from ..phase16_eval.run_cal import build_dataset_bank_factors, capture_keys_all_layers
from ..phase21_oprank import run_fixed_efficiency as bench
from ..phase28_fixed.run_lga_wikicf_efficiency import check_exclusive
from ..phase35_deepseek.run_external_locators import make_locator
from . import config as c

DEPTH = c.DEPTHS[c.DEEP]
ORDER = ("rome", "r_rome", "alphaedit")
EXTERNAL = {"CT": "ct", "FiDAL": "fidal", "WilKE": "wilke"}


def factor_sizes(tag):
    result = {}
    for ed, prefix in (("rome", "layer"), ("alphaedit", "null_u_layer")):
        sizes = [
            (c.cov_dir(tag) / f"{prefix}_{l}.pt").stat().st_size
            for l in range(c.DEPTHS[tag])
        ]
        result[ed] = {
            "bytes": sum(sizes),
            "gib": sum(sizes) / 2**30,
            "layer_bytes": sizes,
        }
    return result


def timed(model, fn):
    with measure_cost(model) as cost:
        bench._sync()
        start = perf_counter()
        result = fn()
        bench._sync()
        elapsed = perf_counter() - start
    return result, {"time_s": elapsed, "peak_vram_gib": cost.peak_vram_bytes / 2**30}


def lga(model, tok, cal, device):
    def profile(row):
        return compute_lga_layer_scores(
            model,
            tok,
            row["prompt"],
            row.get("original_target") or row["target"],
            row["target"],
            convention="upstream",
        )

    profile(cal[0])
    torch.cuda.synchronize(device)
    check_exclusive(device)
    torch.cuda.reset_peak_memory_stats(device)
    times, profiles = [], []
    start = perf_counter()
    for row in cal:
        t = perf_counter()
        profiles.append(profile(row))
        torch.cuda.synchronize(device)
        times.append(perf_counter() - t)
    pick = select_lga_layer(profiles)
    torch.cuda.synchronize(device)
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated(device) / 2**30
    check_exclusive(device)
    if pick != 3:
        raise ValueError("WikiCF LGA drift")
    return {
        "model": c.DEEP,
        "dataset": "wiki_cf",
        "gpu_name": torch.cuda.get_device_name(device),
        "n_requests": len(cal),
        "selected_layer": pick,
        "offline_setup_s": elapsed,
        "median_s": median(times),
        "peak_allocated_gib": peak,
        "request_times_s": times,
        "case_ids": [r["case_id"] for r in cal],
        "warmup": cal[0]["case_id"],
    }


def benchmark(model, tok, payload, args, needed, commit):
    bank = payload["bank"]
    rows = payload["test"][:20]
    warm = payload["test"][20]
    editors = c.make_editors(c.DEEP)
    hp = (editors["rome"].hparams, editors["alphaedit"].hparams)

    def record(key, value):
        check_exclusive(args.device)
        commit(key, value=value)

    def bare():
        keys = capture_keys_all_layers(
            model, tok, [(b["subject"], b["prompt"]) for b in bank], DEPTH
        )
        return [keys[:, l].contiguous() for l in range(DEPTH)]

    keys, btime = timed(model, bare)
    factors, rtime = timed(
        model, lambda: build_dataset_bank_factors(model, tok, bank, DEPTH)
    )
    if "banks" in needed:
        record("banks", {"oprank_bank20_bare_keys": btime, "ros_bank20_build": rtime})

    def static(ed, resident):
        v = bench._time_static_full_setup(model, tok, bank, DEPTH, *hp, ed, resident)
        if v["selected_layer"] != {"rome": 2, "alphaedit": 7}[ed]:
            raise ValueError(f"WikiCF Static drift {ed}")
        return v

    def edit(row, ed, l):
        return bench._single_edit_measured(
            model, tok, editors[ed], to_edit_request(row), l
        )

    def series(locate, eds, external=False):
        locate(warm)
        bench._sync()
        times = []
        peak = 0
        e2e = {ed: [] for ed in eds}
        peaks = dict.fromkeys(eds, 0)
        for row in rows:
            with measure_cost(model) as cost:
                dt, pick = locate(row)
            peak = max(peak, int(cost.peak_vram_bytes))
            times.append(dt)
            for ed in eds:
                t, p = edit(row, ed, pick)
                peaks[ed] = max(peaks[ed], peak, p)
                e2e[ed].append(t + dt)
        out = bench._pack(times, peak)
        for ed in eds:
            prefix = f"e2e_{ed}" if external else "e2e"
            out[prefix + "_median_s"] = median(e2e[ed])
            out[prefix + "_peak_vram_gib"] = peaks[ed] / 2**30
        return out

    def online(fn, ed, resident, bank_data):
        def locate(row):
            return fn(
                model,
                tok,
                to_edit_request(row),
                to_locator_input(row),
                DEPTH,
                *hp,
                bank_data,
                ed,
                resident,
            )

        return series(locate, [ed] if resident else [])

    for ed in c.PRIMARY:
        if f"oprank_static_setup_streaming/{ed}" in needed:
            record(f"oprank_static_setup_streaming/{ed}", static(ed, None))
    for ed in c.PRIMARY:
        if f"oprank_streaming/{ed}" in needed:
            record(
                f"oprank_streaming/{ed}", online(bench._time_oprank_one, ed, None, keys)
            )
    for label, name in EXTERNAL.items():
        if f"baselines/{label}" not in needed:
            continue
        loc = make_locator(name)

        def locate(row, loc=loc, name=name):
            req = to_edit_request(row)
            bench._sync()
            t = perf_counter()
            if name == "wilke":
                req.metadata["_w0_rome_cache"] = loc.rome.w0_cache(
                    model, tok, req, range(loc.scanning_ceiling)
                )
            result = loc.locate(model, tok, req)
            bench._sync()
            dt = perf_counter() - t
            return dt, result.metadata.get("eq4_picks", {}).get(
                "down@1", result.selected_layers[0]
            )

        record(f"baselines/{label}", series(locate, c.PRIMARY, True))
    for ed in ORDER:
        if f"edit_native/{ed}" in needed:
            layer = c.FIXED_LAYERS[ed]
            edit(warm, ed, layer)
            times, peaks = zip(*(edit(r, ed, layer) for r in rows))
            record(f"edit_native/{ed}", bench._pack(list(times), max(peaks)))
    for ed in ORDER:
        if f"resident/{ed}" not in needed:
            continue
        gc.collect()
        torch.cuda.empty_cache()
        prefix = "null_u_layer" if ed == "alphaedit" else "layer"

        def preload(prefix=prefix):
            return [
                torch.load(
                    c.cov_dir(c.DEEP) / f"{prefix}_{l}.pt",
                    map_location="cpu",
                    weights_only=True,
                ).to(args.device)
                for l in range(DEPTH)
            ]

        resident, cost = timed(model, preload)
        value = {}
        if ed in c.PRIMARY:
            value["oprank_static_setup_resident"] = static(ed, resident)
        for key, fn, bank_data in (
            ("oprank_resident", bench._time_oprank_one, keys),
            ("ros_resident", bench._time_ros_one, factors),
        ):
            value[key] = dict(
                **online(fn, ed, resident, bank_data),
                factor_preload_s=cost["time_s"],
                preload_peak_vram_gib=cost["peak_vram_gib"],
            )
        record(f"resident/{ed}", value)
        del resident


def run(args):
    payload = c.ds.load_dataset_payload("wiki_cf")
    ids = [r["case_id"] for r in payload["test"][:21]]
    if (
        ids[20] != "wiki_cf_598"
        or "wiki_cf_161" not in ids[:20]
        or len(payload["cal"]) != 20
    ):
        raise ValueError("Changed efficiency panel")
    name = torch.cuda.get_device_name(args.device)
    if (
        "A100" not in name
        or torch.cuda.get_device_properties(args.device).total_memory < 78 * 2**30
    ):
        raise RuntimeError("Requires an exclusive A100-80GB")
    identity = fingerprint([c.verify_frozen(), payload, name])
    jobs = [
        "banks",
        *(
            f"{k}/{ed}"
            for k in ("oprank_static_setup_streaming", "oprank_streaming")
            for ed in c.PRIMARY
        ),
        *(f"baselines/{k}" for k in EXTERNAL),
        *(f"{k}/{ed}" for k in ("edit_native", "resident") for ed in ORDER),
        "lga",
    ]
    with c.journal(c.EFF, "benchmark", identity, args) as (seen, commit):
        needed = set(jobs[args.shard_idx :: args.num_shards]) - seen.keys()
        if needed:
            torch.empty(1, device=args.device)
            check_exclusive(args.device)
            model, tok = c.load_model(c.DEEP, args.device)
            check_exclusive(args.device)
            if needed - {"lga"}:
                benchmark(model, tok, payload, args, needed, commit)
            if "lga" in needed:
                # A fresh model process in Phase 28 has no edit factors resident.
                _load_proxy_factor.cache_clear()
                _basis.cache_clear()
                del model, tok
                gc.collect()
                torch.cuda.empty_cache()
                model, tok = c.load_model(c.DEEP, args.device)
                commit("lga", value=lga(model, tok, payload["cal"], args.device))
    done = c.collect(c.EFF, "benchmark", identity)
    if set(done) != set(jobs):
        return
    report = dict(
        model=c.DEEP,
        dataset="wiki_cf",
        n_requests=20,
        vram_accounting="nested_measure_cost_accumulated_separating_loc_and_e2e",
        case_ids=ids[:20],
        warmup=ids[20],
        gpu_name=name,
        factor_sizes=factor_sizes(c.DEEP),
        **done["banks"]["value"],
    )
    for key in jobs[1:-1]:
        block, ed = key.split("/")
        v = done[key]["value"]
        for k, value in (v if block == "resident" else {block: v}).items():
            report.setdefault(k, {})[ed] = value
    freeze(c.EFF / f"fixed_efficiency_{c.DEEP}.json", report)
    freeze(c.EFF / f"lga_wikicf_{c.DEEP}.json", done["lga"]["value"])


if __name__ == "__main__":
    args = c.parser(False).parse_args()
    with torch.cuda.device(args.device):
        run(args)
