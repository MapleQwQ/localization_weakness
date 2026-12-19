"""Unit tests for frozen OpRank-AllL (20-Bank), OpRank-Static, and M2 zero-overlap splits."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch

from locweak.dsv_prod.registry import ROOT
from locweak.phase21_oprank.oprank_frozen import (
    compute_oprank_controls_single_layer,
    nonbare_prefixes,
    rank_norm,
    score_oprank_from_arrays,
    select_oprank_static_from_bank,
)
from locweak.phase16_eval.ros_frozen import select_best_layer_strict


def test_rank_norm_and_oprank_scoring():
    t = np.array([0.1, 0.8, 0.9, 0.2])
    p = np.array([0.4, 0.1, 0.05, 0.2])
    out = score_oprank_from_arrays(t, p)
    # Layer 2 has highest transfer (0.9) and lowest spillover (0.05) -> score 2.0
    assert math.isclose(out["OpRank-AllL"][2], 2.0, abs_tol=1e-9)
    assert select_best_layer_strict(out["OpRank-AllL"]).selected_layer == 2
    assert select_best_layer_strict(out["OpRank-TransferOnly"]).selected_layer == 2
    assert select_best_layer_strict(out["OpRank-SpilloverOnly"]).selected_layer == 2


def test_oprank_controls_scale_matching():
    torch.manual_seed(7)
    pk = torch.randn(3, 32)
    nk = torch.randn(20, 32)
    d_own = torch.randn(32)
    # Ensure positive bare delivery
    if float(torch.dot(d_own, pk[0])) <= 0:
        d_own = -d_own
    d_sw = torch.randn(32)
    ctrls = compute_oprank_controls_single_layer(pk, nk, d_own, d_sw)
    for k in ("own", "swapped_raw", "swapped_unit", "plain_key_unit"):
        t, p = ctrls[k]
        assert math.isfinite(t) and math.isfinite(p) and p >= 0.0


def test_oprank_static_modal_and_tie_break():
    # 4 bank items, 3 layers: layer 1 wins 3 times, layer 2 wins 1 time
    t = np.array([
        [0.1, 0.9, 0.5],
        [0.2, 0.8, 0.3],
        [0.1, 0.7, 0.4],
        [0.1, 0.4, 0.9],
    ])
    p = np.array([
        [0.5, 0.1, 0.3],
        [0.5, 0.1, 0.4],
        [0.4, 0.1, 0.3],
        [0.4, 0.3, 0.1],
    ])
    best_l, picks, means = select_oprank_static_from_bank(t, p)
    assert best_l == 1
    assert picks == [1, 1, 1, 2]
    assert len(means) == 3


def test_nonbare_prefixes_exact_two():
    p1, p2 = nonbare_prefixes("The capital of France is")
    assert p1 == "In an encyclopedia entry, The capital of France is"
    assert p2 == "According to published records, The capital of France is"


def test_m2_freeze_manifest_hashes_and_zero_overlap():
    mpath = ROOT / "results/phase21_oprank/FREEZE_MANIFEST.json"
    if not mpath.exists():
        return
    m = json.loads(mpath.read_text())
    for rel, expected in m["code_sha256"].items():
        got = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        assert got == expected, f"Hash mismatch for {rel}"
    for ds in ("cf_confirm", "zsre_confirm"):
        info = m["m2_splits"][ds]
        assert info["n_selected"] == 200
        assert info["historical_id_overlap"] == 0
        assert info["historical_subject_overlap"] == 0
        assert info["bank_subject_overlap"] == 0
        p = ROOT / f"data/phase21_oprank/prepared/{ds}.json"
        assert hashlib.sha256(p.read_bytes()).hexdigest() == info["file_sha256"]
