"""Phase 17 Stage 2: Pre-edit locator collection on blind formal test sets.

Two modes:
  --mode ros_oprank : Fast forward-only capture for frozen ROS-Unit-AllL (20-Bank Gen3, All-20-Neg),
                      ALL ROS ablations (Mid, IsoRaw, IsoTrace, Diag, NoDenom, NoNeg, Wiki48,
                      Smooth), scale-matched operator controls (PlainKey, SwappedEditor-Raw,
                      SwappedEditor-Unit, ShuffledDual-Unit[0..2], RandomDir-Unit[0..2]),
                      and OpRank-AllL across ALL 4 datasets x 3 editors (~3 min/model!).
  --mode external   : Published external locators CT, FiDAL (both down@1 and all@1), WilKE
                      (model-only, shared across all 3 editors), plus internal DSV-Raw &
                      DSV-Smoothed (ROME & AlphaEdit). Fully sharded & resumable!
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from ..dsv_prod import rank_one as dsv_r1
from ..dsv_prod.bank import WIKIBANK48, contexts as wiki_contexts
from ..dsv_prod.registry import ROOT
from ..editors.rome_editor import ROMEEditor
from ..empirical.alphaedit_editor import SingleLayerAlphaEditEditor
from ..empirical.config import PHASE7_MODELS, alphaedit_config_for, load_model_bf16, rome_config_for
from ..empirical.runner import _cov
from ..locators.fidal_loc import FiDALLocator
from ..locators.rome_ct import ROMECTLocator
from ..locators.wilke import WilKELocator
from ..method_v9 import trajectory as tr
from ..model_utils import get_num_layers
from ..phase14 import m3_smoothing as m3
from ..phase4_utils import atomic_write
from .datasets import ALL_DATASETS, PREP_DIR, to_edit_request, to_locator_input
from .r_rome_upstream import extract_r_rome_dual
from .ros_frozen import (
    FrozenContextFactor,
    gen3_contexts,
    plain_key_dual,
    random_delivery_matched_duals,
    scale_match_dual,
    score_layer_from_dual,
    select_best_layer_strict,
    shuffled_delivery_matched_duals,
)
from .run_cal import build_dataset_bank_factors, capture_keys_all_layers
from .screen_knowedit import ensure_gpu_ready

LOC_OUT_DIR = ROOT / "results/phase16_formal/locators"
CTRL_SEEDS = (0, 1, 2)


def _rank_norm(vals: np.ndarray) -> np.ndarray:
    """Rank-normalize finite values in [0, 1] (higher = better), matching OpRank-AllL."""
    out = np.full_like(vals, np.nan, dtype=np.float64)
    good = np.isfinite(vals)
    if good.sum() <= 1:
        out[good] = 0.5
        return out
    order = np.argsort(vals[good], kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.linspace(0.0, 1.0, len(order))
    out[good] = ranks
    return out


def _apply_geo_smooth(scores: list[float | None]) -> list[float | None]:
    arr = np.array([np.nan if s is None else float(s) for s in scores], dtype=np.float64)
    if not np.isfinite(arr).any():
        return [None] * len(scores)
    sm = m3.geo(arr[None, :])[0]
    return [float(v) if np.isfinite(v) else None for v in sm]


@torch.no_grad()
def run_ros_and_oprank(tag: str, device: str) -> None:
    """Forward-only ROS-Unit-AllL + all ablations + scale-matched controls + OpRank across all 4 datasets."""
    LOC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    done_marker = LOC_OUT_DIR / f"ros_oprank_{tag}.done"
    if done_marker.exists():
        print(f"[skip] {done_marker} exists", flush=True)
        return

    ensure_gpu_ready(device, min_free_gb=25.0)
    t0 = perf_counter()
    model, tok, _ = load_model_bf16(tag, device_map={"": device})
    depth = get_num_layers(model)
    cov_dir, _ = _cov(tag)
    hp_rome = rome_config_for(tag, cov_dir, None)
    hp_ae = alphaedit_config_for(tag, cov_dir, None)

    # Build WikiBank48 factor once for bank-sensitivity ablation
    wb_pairs = [(subj, q) for subj, bare in WIKIBANK48 for q in wiki_contexts(bare)]
    wb_chunks = [capture_keys_all_layers(model, tok, wb_pairs[i : i + 24], depth) for i in range(0, len(wb_pairs), 24)]
    wb_keys = torch.cat(wb_chunks, dim=0).view(len(WIKIBANK48), 3, depth, -1)
    wiki48_factors = [FrozenContextFactor.build(wb_keys[:, :, l, :]) for l in range(depth)]

    for ds in ALL_DATASETS:
        out_path = LOC_OUT_DIR / f"ros_{ds}_{tag}.jsonl"
        if out_path.exists():
            print(f"[skip] {out_path.name} exists", flush=True)
            continue
        t_ds = perf_counter()
        payload = json.loads((PREP_DIR / f"{ds}.json").read_text())
        test_rows = payload["test"]
        # STRICT DATA ISOLATION: ROS sees ONLY LocatorInput(case_id, subject, prompt)
        loc_inputs = [to_locator_input(r) for r in test_rows]
        reqs = [to_edit_request(r) for r in test_rows]

        # Build dataset's frozen 20-Bank Gen3 factors
        bank_factors = build_dataset_bank_factors(model, tok, payload["bank"], depth)

        # Capture Gen3 positive keys for all test requests in batches (zero target access!)
        pos_pairs = [(inp.subject, q) for inp in loc_inputs for q in gen3_contexts(inp.prompt)]
        pos_chunks = [capture_keys_all_layers(model, tok, pos_pairs[i : i + 24], depth) for i in range(0, len(pos_pairs), 24)]
        pos_keys_all = torch.cat(pos_chunks, dim=0).view(len(loc_inputs), 3, depth, -1)  # [N, 3, L, d_ff]

        # Capture editor W0 keys once per request (purely input-side; never uses target!)
        rome_keys = [tr.w0_cache(model, tok, req, "rome", hp_rome)["keys"] for req in reqs]
        ae_keys = [tr.w0_cache(model, tok, req, "alphaedit", hp_ae)["keys"] for req in reqs]

        # Outer loop = layer so covariance / null-space factor loads ONCE per layer!
        n_test = len(loc_inputs)
        # Per-request per-editor score arrays
        method_names = (
            "ROS-Unit-AllL",
            "ROS-Unit-NoNeg",
            "ROS-Mid",
            "ROS-IsoRaw",
            "ROS-IsoTrace",
            "ROS-Diag",
            "ROS-NoDenom",
            "ROS-Wiki48",
            "PlainKey",
            "SwappedEditor-Raw",
            "SwappedEditor-Unit",
            "OpRank-AllL",
        )
        # Store [N, L] float/None lists per editor & method
        scores_store: dict[str, dict[str, list[list[float | None]]]] = {
            ed: {
                **{m: [[None] * depth for _ in range(n_test)] for m in method_names},
                **{f"ShuffledDual-Unit-s{s}": [[None] * depth for _ in range(n_test)] for s in CTRL_SEEDS},
                **{f"RandomDir-Unit-s{s}": [[None] * depth for _ in range(n_test)] for s in CTRL_SEEDS},
            }
            for ed in ("rome", "r_rome", "alphaedit")
        }
        # OpRank raw transfer & spillover buffers [N, L]
        op_transfer = {ed: np.full((n_test, depth), np.nan, dtype=np.float64) for ed in ("rome", "r_rome", "alphaedit")}
        op_spill = {ed: np.full((n_test, depth), np.nan, dtype=np.float64) for ed in ("rome", "r_rome", "alphaedit")}

        for l in range(depth):
            bf = bank_factors[l]
            wf = wiki48_factors[l]
            # Preload layer factors once!
            rome_factor = torch.load(
                Path(hp_rome.proxy_mom2_cache) / f"layer_{l}.pt", map_location="cpu", weights_only=True
            ).to(pos_keys_all.device)
            ae_basis = torch.load(
                Path(hp_ae.cov_cache_dir) / f"null_u_layer_{l}.pt", map_location="cpu", weights_only=True
            ).to(pos_keys_all.device)

            for i in range(n_test):
                cid = loc_inputs[i].case_id
                pk = pos_keys_all[i, :, l, :]  # [3, d_ff]
                k0 = pk[0]

                # Exact W0 duals for all 3 editors at layer l
                rk = torch.stack(rome_keys[i][l])  # [3, d_ff]
                k_avg = rk.mean(0).float()
                u_r = torch.cholesky_solve(k_avg.to(rome_factor.dtype)[:, None], rome_factor).squeeze(1).float()
                u_r = torch.nn.functional.normalize(u_r, dim=0)
                den_rome = float(torch.dot(rk[0].float(), u_r).item())
                den_rrome = float(torch.dot(k_avg, u_r).item())
                d_rome = (u_r / den_rome) if abs(den_rome) >= 1e-8 else torch.full_like(u_r, float("nan"))
                d_rrome = (u_r / den_rrome) if abs(den_rrome) >= 1e-8 else torch.full_like(u_r, float("nan"))

                ak = ae_keys[i][l].float()
                u_ae = ae_basis @ (ae_basis.T @ ak)
                d_ae = u_ae / (hp_ae.l2 + torch.dot(ak, u_ae))

                duals = {"rome": d_rome, "r_rome": d_rrome, "alphaedit": d_ae}
                swap_of = {"rome": "alphaedit", "r_rome": "alphaedit", "alphaedit": "rome"}

                for ed in ("rome", "r_rome", "alphaedit"):
                    d_own = duals[ed]
                    res = score_layer_from_dual(pk, d_own, bf)
                    scores_store[ed]["ROS-Unit-AllL"][i][l] = res["ros_unit"]
                    scores_store[ed]["ROS-Unit-NoNeg"][i][l] = res["ros_unit_noneg"]
                    scores_store[ed]["ROS-Mid"][i][l] = res["ros_mid"]
                    scores_store[ed]["ROS-IsoRaw"][i][l] = res["ros_iso_raw"]
                    scores_store[ed]["ROS-IsoTrace"][i][l] = res["ros_iso_trace"]
                    scores_store[ed]["ROS-Diag"][i][l] = res["ros_diag"]
                    scores_store[ed]["ROS-NoDenom"][i][l] = res["ros_nodenom"]

                    # WikiBank48 ablation
                    res_w48 = score_layer_from_dual(pk, d_own, wf)
                    scores_store[ed]["ROS-Wiki48"][i][l] = res_w48["ros_unit"]

                    # OpRank transfer (mean of 2 non-bare prefixes) & spillover (mean abs over 20 bank bare keys)
                    if torch.isfinite(d_own).all():
                        p_vec = pk @ d_own
                        op_transfer[ed][i, l] = float(p_vec[1:].mean().item())
                        op_spill[ed][i, l] = float((bf.bare_neg @ d_own).abs().mean().item())

                    # Scale-matched operator specificity controls (matched to own bare delivery!)
                    bare_del = res["bare_delivery"]
                    if bare_del is not None and math.isfinite(bare_del) and bare_del > 0.0:
                        d_pk = plain_key_dual(k0, bare_del)
                        scores_store[ed]["PlainKey"][i][l] = score_layer_from_dual(pk, d_pk, bf)["ros_unit"]

                        d_sw = duals[swap_of[ed]]
                        scores_store[ed]["SwappedEditor-Raw"][i][l] = score_layer_from_dual(pk, d_sw, bf)["ros_unit"]
                        d_sw_unit = scale_match_dual(d_sw, k0, bare_del)
                        scores_store[ed]["SwappedEditor-Unit"][i][l] = score_layer_from_dual(pk, d_sw_unit, bf)["ros_unit"]

                        shufs = shuffled_delivery_matched_duals(d_own, k0, bare_del, tag, ed, cid, l, seeds=CTRL_SEEDS)
                        rands = random_delivery_matched_duals(k0, bare_del, tag, ed, cid, l, seeds=CTRL_SEEDS)
                        for s_idx, s in enumerate(CTRL_SEEDS):
                            scores_store[ed][f"ShuffledDual-Unit-s{s}"][i][l] = score_layer_from_dual(pk, shufs[s_idx], bf)["ros_unit"]
                            scores_store[ed][f"RandomDir-Unit-s{s}"][i][l] = score_layer_from_dual(pk, rands[s_idx], bf)["ros_unit"]

            del rome_factor, ae_basis

        # Finalize OpRank-AllL and ROS-Unit+Smooth, then pick winning layers & save per subject
        lines = []
        for i in range(n_test):
            cid = loc_inputs[i].case_id
            rec = {"dataset": ds, "model": tag, "case_id": cid, "editors": {}}
            for ed in ("rome", "r_rome", "alphaedit"):
                # OpRank-AllL: rank(transfer) + rank(-spillover)
                r_tr = _rank_norm(op_transfer[ed][i])
                r_sp = _rank_norm(-op_spill[ed][i])
                op_sc = [float(a + b) if (np.isfinite(a) and np.isfinite(b)) else None for a, b in zip(r_tr, r_sp)]
                scores_store[ed]["OpRank-AllL"][i] = op_sc

                # Optional smoothed extension (strictly secondary)
                ros_sm_sc = _apply_geo_smooth(scores_store[ed]["ROS-Unit-AllL"][i])

                picks: dict[str, int | None] = {}
                statuses: dict[str, str] = {}
                ties: dict[str, int] = {}
                for mname, mat in scores_store[ed].items():
                    dec = select_best_layer_strict(mat[i])
                    picks[mname] = dec.selected_layer
                    statuses[mname] = dec.status
                    if mname == "ROS-Unit-AllL":
                        ties[mname] = dec.tie_count
                dec_sm = select_best_layer_strict(ros_sm_sc)
                picks["ROS-Unit+Smooth"] = dec_sm.selected_layer
                statuses["ROS-Unit+Smooth"] = dec_sm.status

                rec["editors"][ed] = {
                    "picks": picks,
                    "statuses": statuses,
                    "ros_tie_count": ties.get("ROS-Unit-AllL", 0),
                    "ros_scores": scores_store[ed]["ROS-Unit-AllL"][i],
                }
            lines.append(json.dumps(rec))

        payload_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        atomic_write(out_path, lambda s, b=payload_bytes: s.write(b))
        # Log quick summary of ROS picks distribution
        for ed in ("rome", "alphaedit", "r_rome"):
            ps = [json.loads(ln)["editors"][ed]["picks"]["ROS-Unit-AllL"] for ln in lines]
            infeas = sum(1 for p in ps if p is None)
            top3 = Counter(p for p in ps if p is not None).most_common(3)
            print(f"[ros] {ds}/{tag}/{ed}: N={n_test}, infeasible={infeas}, top3_layers={top3} ({perf_counter()-t_ds:.1f}s)", flush=True)

    atomic_write(done_marker, lambda s: s.write(f"done in {perf_counter()-t0:.1f}s\n".encode("utf-8")))


def _load_done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                done.add(str(json.loads(line)["case_id"]))
    return done


def run_external_locators(
    tag: str,
    dataset: str,
    locator_group: str,
    device: str,
    shard: int = 0,
    shards: int = 1,
) -> None:
    """Run published external locators (ct_fidal, wilke) or internal dsv on blind test set (sharded)."""
    LOC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LOC_OUT_DIR / f"ext_{locator_group}_{dataset}_{tag}_s{shard}of{shards}.jsonl"

    payload = json.loads((PREP_DIR / f"{dataset}.json").read_text())
    test_rows = payload["test"]
    my_rows = [r for idx, r in enumerate(test_rows) if idx % shards == shard]
    done = _load_done_ids(out_path)
    todo = [r for r in my_rows if str(r["case_id"]) not in done]
    if not todo:
        print(f"[skip] {out_path.name} already complete ({len(done)}/{len(my_rows)})", flush=True)
        return

    ensure_gpu_ready(device, min_free_gb=25.0)
    t0 = perf_counter()
    model, tok, _ = load_model_bf16(tag, device_map={"": device})
    cov_dir, _ = _cov(tag)
    hp_rome = rome_config_for(tag, cov_dir, None)
    hp_ae = alphaedit_config_for(tag, cov_dir, None)

    ct_loc = ROMECTLocator(samples=10, window=10, seed=42)
    fidal_loc = FiDALLocator(steps=60, lr=1e-4, seed=42, top_k=1, formula="eq4")
    wilke_loc = WilKELocator(scanning_ceiling=PHASE7_MODELS[tag].wilke_ceiling, rome_config=hp_rome)
    dsv_bank = dsv_r1.bank_keys(model, tok) if locator_group == "dsv" else None

    with out_path.open("a", encoding="utf-8") as fh:
        for idx, row in enumerate(todo, 1):
            cid = str(row["case_id"])
            req = to_edit_request(row)
            rec: dict = {"dataset": dataset, "model": tag, "case_id": cid}

            if locator_group == "ct_fidal":
                ct_res = ct_loc.locate(model, tok, req)
                fd_res = fidal_loc.locate(model, tok, req)
                rec["CT"] = int(ct_res.selected_layers[0])
                rec["CT_time_s"] = float(ct_res.cost.time_s)
                rec["FiDAL-down@1"] = int(fd_res.metadata["eq4_picks"]["down@1"])
                rec["FiDAL-all@1"] = int(fd_res.metadata["eq4_picks"]["all@1"])
                rec["FiDAL-all@1_module"] = str(fd_res.metadata["selected_modules"]["all@1"])
                rec["FiDAL_time_s"] = float(fd_res.cost.time_s)
            elif locator_group == "wilke":
                # Pre-populate exact W0 cache once across scanning ceiling (bit-identical math, ~2x faster)
                req.metadata["_w0_rome_cache"] = wilke_loc.rome.w0_cache(
                    model, tok, req, range(wilke_loc.scanning_ceiling)
                )
                wk_res = wilke_loc.locate(model, tok, req)
                rec["WilKE"] = int(wk_res.selected_layers[0])
                rec["WilKE_time_s"] = float(wk_res.cost.time_s)
            elif locator_group == "dsv":
                t_d0 = perf_counter()
                dr = dsv_r1.locate(model, tok, req, "rome", hp_rome, bank=dsv_bank)
                da = dsv_r1.locate(model, tok, req, "alphaedit", hp_ae, bank=dsv_bank)
                rec["DSV-Smoothed_rome"] = dr["anchor"]
                rec["DSV-Raw_rome"] = dr["ablations"]["Nom"] if "ablations" in dr else None
                rec["DSV-Smoothed_alphaedit"] = da["anchor"]
                rec["DSV-Raw_alphaedit"] = da["ablations"]["Nom"] if "ablations" in da else None
                rec["DSV_time_s"] = perf_counter() - t_d0
            else:
                raise ValueError(f"Unknown locator_group: {locator_group}")

            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            if idx % 10 == 0 or idx == len(todo):
                print(
                    f"[ext:{locator_group}] {dataset}/{tag} s{shard}/{shards}: {idx}/{len(todo)} ({perf_counter()-t0:.1f}s)",
                    flush=True,
                )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("ros_oprank", "external"), required=True)
    ap.add_argument("--model", choices=tuple(PHASE7_MODELS.keys()), required=True)
    ap.add_argument("--dataset", choices=ALL_DATASETS)
    ap.add_argument("--group", choices=("ct_fidal", "wilke", "dsv"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()
    if args.mode == "ros_oprank":
        run_ros_and_oprank(args.model, args.device)
    else:
        run_external_locators(args.model, args.dataset, args.group, args.device, args.shard, args.shards)


if __name__ == "__main__":
    main()
