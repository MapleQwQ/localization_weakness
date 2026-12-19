"""Run frozen OpRank-AllL + ablations + OpRank-Static + ROS (M1 & M2), and M2 external locators."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import torch

from ..dsv_prod.registry import ROOT
from ..empirical.config import PHASE7_MODELS, alphaedit_config_for, load_model_bf16, rome_config_for
from ..empirical.runner import _cov
from ..locators.fidal_loc import FiDALLocator
from ..locators.rome_ct import ROMECTLocator
from ..locators.wilke import WilKELocator
from ..method_v9 import trajectory as tr
from ..model_utils import get_num_layers
from ..phase4_utils import atomic_write
from ..phase16_eval.datasets import ALL_DATASETS as M1_DATASETS, PREP_DIR as P16_PREP_DIR, to_edit_request, to_locator_input
from ..phase16_eval.ros_frozen import (
    FrozenContextFactor,
    gen3_contexts,
    score_layer_from_dual,
    select_best_layer_strict,
)
from ..phase16_eval.run_cal import build_dataset_bank_factors, capture_keys_all_layers
from ..phase16_eval.screen_knowedit import ensure_gpu_ready
from ..types import EditRequest
from .oprank_frozen import (
    compute_oprank_controls_single_layer,
    compute_transfer_spillover_single_layer,
    score_oprank_from_arrays,
    select_oprank_static_from_bank,
)
from .prepare_m2_splits import M2_PREP_DIR, P21_OUT_DIR

M2_DATASETS = ("cf_confirm", "zsre_confirm")
ALL_P21_DATASETS = (*M1_DATASETS, *M2_DATASETS)
LOC_DIR = P21_OUT_DIR / "locators"


def load_dataset_payload(ds: str) -> dict[str, Any]:
    if ds in M1_DATASETS:
        return json.loads((P16_PREP_DIR / f"{ds}.json").read_text())
    return json.loads((M2_PREP_DIR / f"{ds}.json").read_text())


def _extract_duals_at_layer(
    rome_keys_l: list[torch.Tensor],
    ae_key_l: torch.Tensor,
    rome_factor: torch.Tensor,
    ae_basis: torch.Tensor,
    ae_l2: float,
) -> dict[str, torch.Tensor]:
    rk = torch.stack(rome_keys_l)  # [3, d_ff]
    k_avg = rk.mean(0).float()
    u_r = torch.cholesky_solve(k_avg.to(rome_factor.dtype)[:, None], rome_factor).squeeze(1).float()
    u_r = torch.nn.functional.normalize(u_r, dim=0)
    den_rome = float(torch.dot(rk[0].float(), u_r).item())
    den_rrome = float(torch.dot(k_avg, u_r).item())
    d_rome = (u_r / den_rome) if abs(den_rome) >= 1e-8 else torch.full_like(u_r, float("nan"))
    d_rrome = (u_r / den_rrome) if abs(den_rrome) >= 1e-8 else torch.full_like(u_r, float("nan"))

    ak = ae_key_l.float()
    u_ae = ae_basis @ (ae_basis.T @ ak)
    d_ae = u_ae / (ae_l2 + torch.dot(ak, u_ae))
    return {"rome": d_rome, "r_rome": d_rrome, "alphaedit": d_ae}


@torch.no_grad()
def run_oprank_all(tag: str, device: str) -> None:
    """Compute frozen OpRank-AllL + 5 ablations + zero-label OpRank-Static + ROS-Unit-AllL across M1 & M2."""
    LOC_DIR.mkdir(parents=True, exist_ok=True)
    done_marker = LOC_DIR / f"oprank_all_{tag}.done"
    if done_marker.exists():
        print(f"[skip] {done_marker.name} exists", flush=True)
        return

    ensure_gpu_ready(device, min_free_gb=25.0)
    t0 = perf_counter()
    model, tok, _ = load_model_bf16(tag, device_map={"": device})
    depth = get_num_layers(model)
    cov_dir, _ = _cov(tag)
    hp_rome = rome_config_for(tag, cov_dir, None)
    hp_ae = alphaedit_config_for(tag, cov_dir, None)

    static_summary: dict[str, Any] = {}
    static_path = LOC_DIR / f"oprank_static_{tag}.json"
    if static_path.exists():
        static_summary = json.loads(static_path.read_text())

    for ds in ALL_P21_DATASETS:
        out_path = LOC_DIR / f"oprank_{ds}_{tag}.jsonl"
        if out_path.exists() and ds in static_summary:
            print(f"[skip] {out_path.name} exists", flush=True)
            continue

        t_ds = perf_counter()
        payload = load_dataset_payload(ds)
        test_rows = payload["test"]
        bank_rows = payload["bank"]
        loc_inputs = [to_locator_input(r) for r in test_rows]
        reqs = [to_edit_request(r) for r in test_rows]

        # Build frozen 20-Bank Gen3 factors (and capture bank Gen3 keys + bank editor keys for OpRank-Static!)
        bank_factors = build_dataset_bank_factors(model, tok, bank_rows, depth)
        m_bank = len(bank_rows)
        bank_pairs = [(b["subject"], q) for b in bank_rows for q in gen3_contexts(b["prompt"])]
        bank_chunks = [capture_keys_all_layers(model, tok, bank_pairs[i : i + 24], depth) for i in range(0, len(bank_pairs), 24)]
        bank_keys_all = torch.cat(bank_chunks, dim=0).view(m_bank, 3, depth, -1)  # [M, 3, L, d_ff]

        # Build EditRequest objects for bank items (zero target used by w0_cache!)
        bank_reqs = [
            EditRequest(id=str(b["case_id"]), task="factual", subject=str(b["subject"]), prompt=str(b["prompt"]), target=" placeholder")
            for b in bank_rows
        ]
        bank_rome_keys: list[dict | None] = []
        bank_ae_keys: list[dict | None] = []
        for r in bank_reqs:
            try:
                rk_b = tr.w0_cache(model, tok, r, "rome", hp_rome)["keys"]
                ak_b = tr.w0_cache(model, tok, r, "alphaedit", hp_ae)["keys"]
                bank_rome_keys.append(rk_b)
                bank_ae_keys.append(ak_b)
            except Exception:
                bank_rome_keys.append(None)
                bank_ae_keys.append(None)

        # Capture test Gen3 keys and editor W0 keys
        pos_pairs = [(inp.subject, q) for inp in loc_inputs for q in gen3_contexts(inp.prompt)]
        pos_chunks = [capture_keys_all_layers(model, tok, pos_pairs[i : i + 24], depth) for i in range(0, len(pos_pairs), 24)]
        pos_keys_all = torch.cat(pos_chunks, dim=0).view(len(loc_inputs), 3, depth, -1)
        rome_keys = [tr.w0_cache(model, tok, r, "rome", hp_rome)["keys"] for r in reqs]
        ae_keys = [tr.w0_cache(model, tok, r, "alphaedit", hp_ae)["keys"] for r in reqs]

        n_test = len(loc_inputs)
        eds = ("rome", "r_rome", "alphaedit")
        swap_of = {"rome": "alphaedit", "r_rome": "alphaedit", "alphaedit": "rome"}

        # Buffers for test OpRank + controls + ROS
        buf_t = {ed: {k: np.full((n_test, depth), np.nan) for k in ("own", "swapped_raw", "swapped_unit", "plain_key_unit")} for ed in eds}
        buf_p = {ed: {k: np.full((n_test, depth), np.nan) for k in ("own", "swapped_raw", "swapped_unit", "plain_key_unit")} for ed in eds}
        ros_scores = {ed: [[None] * depth for _ in range(n_test)] for ed in eds}

        # Buffers for zero-label OpRank-Static (leave-one-out over 20 unlabeled bank items)
        bank_t = {ed: np.full((m_bank, depth), np.nan) for ed in eds}
        bank_p = {ed: np.full((m_bank, depth), np.nan) for ed in eds}

        for l in range(depth):
            bf = bank_factors[l]
            rome_factor = torch.load(
                Path(hp_rome.proxy_mom2_cache) / f"layer_{l}.pt", map_location="cpu", weights_only=True
            ).to(pos_keys_all.device)
            ae_basis = torch.load(
                Path(hp_ae.cov_cache_dir) / f"null_u_layer_{l}.pt", map_location="cpu", weights_only=True
            ).to(pos_keys_all.device)

            # 1. Leave-one-out OpRank on the 20 unlabeled bank items -> OpRank-Static
            bank_bare_l = bf.bare_neg  # [M, d_ff]
            for j in range(m_bank):
                if bank_rome_keys[j] is None or bank_ae_keys[j] is None:
                    continue
                duals_b = _extract_duals_at_layer(bank_rome_keys[j][l], bank_ae_keys[j][l], rome_factor, ae_basis, hp_ae.l2)
                other_mask = [k for k in range(m_bank) if k != j]
                neg_loo = bank_bare_l[other_mask]
                pk_nb = bank_keys_all[j, 1:3, l, :]
                for ed in eds:
                    tv, pv = compute_transfer_spillover_single_layer(pk_nb, neg_loo, duals_b[ed])
                    bank_t[ed][j, l] = tv
                    bank_p[ed][j, l] = pv

            # 2. Test items: OpRank + 5 ablations + ROS-Unit-AllL
            for i in range(n_test):
                pk = pos_keys_all[i, :, l, :]  # [3, d_ff]
                duals = _extract_duals_at_layer(rome_keys[i][l], ae_keys[i][l], rome_factor, ae_basis, hp_ae.l2)
                for ed in eds:
                    d_own = duals[ed]
                    d_sw = duals[swap_of[ed]]
                    ctrls = compute_oprank_controls_single_layer(pk, bank_bare_l, d_own, d_sw)
                    for ck, (tv, pv) in ctrls.items():
                        buf_t[ed][ck][i, l] = tv
                        buf_p[ed][ck][i, l] = pv
                    ros_scores[ed][i][l] = score_layer_from_dual(pk, d_own, bf)["ros_unit"]

            del rome_factor, ae_basis

        # Finalize OpRank-Static for this (dataset, model, editor)
        static_summary[ds] = {}
        for ed in eds:
            st_l, st_picks, st_means = select_oprank_static_from_bank(bank_t[ed], bank_p[ed])
            static_summary[ds][ed] = {
                "oprank_static_layer": st_l,
                "bank_picks": st_picks,
                "bank_pick_counts": dict(Counter(st_picks)),
                "bank_mean_scores": st_means,
            }

        # Verify 100% bit-for-bit parity with Phase 17 OpRank-AllL on M1 datasets!
        p17_check = None
        if ds in M1_DATASETS:
            p17_path = ROOT / f"results/phase16_formal/locators/ros_{ds}_{tag}.jsonl"
            if p17_path.exists():
                p17_check = {json.loads(ln)["case_id"]: json.loads(ln)["editors"] for ln in p17_path.read_text().splitlines() if ln.strip()}

        lines = []
        parity_mismatches = 0
        for i in range(n_test):
            cid = loc_inputs[i].case_id
            rec: dict[str, Any] = {"dataset": ds, "model": tag, "case_id": cid, "editors": {}}
            for ed in eds:
                sc_own = score_oprank_from_arrays(buf_t[ed]["own"][i], buf_p[ed]["own"][i])
                sc_sw_raw = score_oprank_from_arrays(buf_t[ed]["swapped_raw"][i], buf_p[ed]["swapped_raw"][i])["OpRank-AllL"]
                sc_sw_unit = score_oprank_from_arrays(buf_t[ed]["swapped_unit"][i], buf_p[ed]["swapped_unit"][i])["OpRank-AllL"]
                sc_pk_unit = score_oprank_from_arrays(buf_t[ed]["plain_key_unit"][i], buf_p[ed]["plain_key_unit"][i])["OpRank-AllL"]

                picks = {
                    "OpRank-AllL": select_best_layer_strict(sc_own["OpRank-AllL"]).selected_layer,
                    "OpRank-TransferOnly": select_best_layer_strict(sc_own["OpRank-TransferOnly"]).selected_layer,
                    "OpRank-SpilloverOnly": select_best_layer_strict(sc_own["OpRank-SpilloverOnly"]).selected_layer,
                    "OpRank-Swapped-Raw": select_best_layer_strict(sc_sw_raw).selected_layer,
                    "OpRank-Swapped-Unit": select_best_layer_strict(sc_sw_unit).selected_layer,
                    "OpRank-PlainKey-Unit": select_best_layer_strict(sc_pk_unit).selected_layer,
                    "OpRank-Static": static_summary[ds][ed]["oprank_static_layer"],
                    "ROS-Unit-AllL": select_best_layer_strict(ros_scores[ed][i]).selected_layer,
                }
                if p17_check is not None:
                    if picks["OpRank-AllL"] != p17_check[cid][ed]["picks"]["OpRank-AllL"]:
                        parity_mismatches += 1
                rec["editors"][ed] = {
                    "picks": picks,
                    "oprank_scores": sc_own["OpRank-AllL"],
                }
            lines.append(json.dumps(rec))

        if p17_check is not None and parity_mismatches > 0:
            raise RuntimeError(f"Parity mismatch vs Phase 17 OpRank-AllL on {ds}/{tag}: {parity_mismatches}!")

        payload_bytes = ("\n".join(lines) + "\n").encode("utf-8")
        atomic_write(out_path, lambda s, b=payload_bytes: s.write(b))
        atomic_write(static_path, lambda s, b=json.dumps(static_summary, indent=2).encode(): s.write(b))
        print(
            f"[oprank] {ds}/{tag}: N={n_test}, parity_mismatches={parity_mismatches}, "
            f"OpRank-Static=(R:L{static_summary[ds]['rome']['oprank_static_layer']}, "
            f"AE:L{static_summary[ds]['alphaedit']['oprank_static_layer']}, "
            f"rR:L{static_summary[ds]['r_rome']['oprank_static_layer']}) ({perf_counter()-t_ds:.1f}s)",
            flush=True,
        )

    atomic_write(done_marker, lambda s: s.write(f"done in {perf_counter()-t0:.1f}s\n".encode()))


def _load_done_ids(path: Path) -> set[str]:
    done: set[str] = set()
    if path.exists():
        for ln in path.read_text().splitlines():
            if ln.strip():
                done.add(str(json.loads(ln)["case_id"]))
    return done


def run_m2_external(tag: str, dataset: str, locator_name: str, device: str, shard_idx: int, num_shards: int) -> None:
    """Run CT, FiDAL-down@1, or WilKE on M2 untouched dataset (sharded, resumable)."""
    LOC_DIR.mkdir(parents=True, exist_ok=True)
    out_path = LOC_DIR / f"ext_{dataset}_{tag}_{locator_name}_s{shard_idx}of{num_shards}.jsonl"
    done_marker = LOC_DIR / f"ext_{dataset}_{tag}_{locator_name}_s{shard_idx}of{num_shards}.done"
    if done_marker.exists():
        print(f"[skip] {done_marker.name} exists", flush=True)
        return

    ensure_gpu_ready(device, min_free_gb=25.0)
    t0 = perf_counter()
    model, tok, _ = load_model_bf16(tag, device_map={"": device})
    cov_dir, _ = _cov(tag)
    hp_rome = rome_config_for(tag, cov_dir, None)

    payload = load_dataset_payload(dataset)
    test_rows = [r for i, r in enumerate(payload["test"]) if i % num_shards == shard_idx]
    done_ids = _load_done_ids(out_path)
    pending = [r for r in test_rows if str(r["case_id"]) not in done_ids]
    if not pending:
        atomic_write(done_marker, lambda s: s.write(b"done\n"))
        return

    if locator_name == "ct":
        loc = ROMECTLocator(samples=10, window=10, seed=42)
    elif locator_name == "fidal":
        loc = FiDALLocator(steps=60, lr=1e-4, seed=42, top_k=1, formula="eq4")
    elif locator_name == "wilke":
        loc = WilKELocator(scanning_ceiling=PHASE7_MODELS[tag].wilke_ceiling, rome_config=hp_rome)
    else:
        raise ValueError(f"Unknown locator {locator_name}")

    with out_path.open("a", encoding="utf-8") as fh:
        for idx_i, r in enumerate(pending):
            req = to_edit_request(r)
            cid = str(r["case_id"])
            if locator_name == "wilke":
                req.metadata["_w0_rome_cache"] = loc.rome.w0_cache(model, tok, req, range(loc.scanning_ceiling))
            res = loc.locate(model, tok, req)
            if locator_name == "fidal":
                meta = res.metadata or {}
                eq4 = meta.get("eq4_picks", {})
                out_row = {
                    "dataset": dataset,
                    "model": tag,
                    "case_id": cid,
                    "FiDAL-down@1": int(eq4.get("down@1", res.selected_layers[0])),
                    "FiDAL-all@1": int(eq4.get("all@1", res.selected_layers[0])),
                }
            elif locator_name == "ct":
                out_row = {"dataset": dataset, "model": tag, "case_id": cid, "CT": int(res.selected_layers[0])}
            else:
                out_row = {"dataset": dataset, "model": tag, "case_id": cid, "WilKE": int(res.selected_layers[0])}
            fh.write(json.dumps(out_row) + "\n")
            fh.flush()
            if (idx_i + 1) % 10 == 0 or (idx_i + 1) == len(pending):
                print(f"[{locator_name}] {dataset}/{tag} s{shard_idx}/{num_shards}: {idx_i+1}/{len(pending)} ({perf_counter()-t0:.1f}s)", flush=True)

    atomic_write(done_marker, lambda s: s.write(f"done in {perf_counter()-t0:.1f}s\n".encode()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("oprank_all", "m2_external"), required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--locator", default=None)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    if args.mode == "oprank_all":
        run_oprank_all(args.model, args.device)
    else:
        run_m2_external(args.model, args.dataset, args.locator, args.device, args.shard_idx, args.num_shards)


if __name__ == "__main__":
    main()
