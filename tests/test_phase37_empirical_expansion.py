"""Unit tests for Phase 37 Empirical-100 deterministic sampling & sharding."""

from types import SimpleNamespace

from locweak.phase37_empirical_expansion import config as c
from locweak.phase37_empirical_expansion import prepare_emp100, run_emp100_scan


def _req(cid, rel, subj):
    return SimpleNamespace(id=str(cid), subject=subj, metadata={"relation_id": rel})


def test_allocate_new50_balanced_and_shortfall_round_robin():
    valid = {}
    # 10 relations: R0 has only 3 valid subjects, R1..R9 have 8..16 valid subjects
    for idx in range(10):
        rel = f"P{idx:02d}"
        count = 3 if idx == 0 else (7 + idx)
        valid[rel] = [_req(f"{idx}_{j}", rel, f"Subj_{idx}_{j}") for j in range(count)]

    chosen, counts, shortfall = prepare_emp100.allocate_new50(
        valid, used_subjects={"ExistingSubj"}, target_total=50, per_rel_target=5
    )
    assert len(chosen) == 50
    assert len({r.id for r in chosen}) == 50
    assert len({r.subject for r in chosen}) == 50
    assert counts["P00"] == 3
    assert sum(counts.values()) == 50
    # Shortfall of 2 should be drawn from largest remaining pools: P09 (16-5=11) then P08 (15-5=10) & P09 (10)
    assert len(shortfall) == 2
    assert shortfall[0]["relation_id"] == "P09"
    # Second shortfall: P08 and P09 both have 10 remaining -> tie broken by rel ascending -> P08
    assert shortfall[1]["relation_id"] == "P08"


def test_allocate_new50_deduplicates_subjects_across_relations():
    valid = {
        "P01": [_req(1, "P01", "SharedEntity"), _req(2, "P01", "UniqueA")],
        "P02": [_req(3, "P02", "SharedEntity"), _req(4, "P02", "UniqueB"), _req(5, "P02", "UniqueC")],
    }
    chosen, counts, _ = prepare_emp100.allocate_new50(
        valid, used_subjects=set(), target_total=4, per_rel_target=2
    )
    assert len(chosen) == 4
    assert len({r.subject for r in chosen}) == 4
    assert counts == {"P01": 2, "P02": 2}


def test_scan_jobs_partition_complete_and_disjoint():
    panel = {"new_50": [{"id": str(i)} for i in range(50)]}
    for tag, depth in c.DEPTHS.items():
        all_keys = []
        for s in range(4):
            keys = [job[0] for job in run_emp100_scan.scan_jobs(panel, tag, s, 4)]
            all_keys.extend(keys)
        assert len(all_keys) == 50 * depth * 2
        assert len(set(all_keys)) == 50 * depth * 2


def test_frozen_pins_intact():
    pins = c.verify_frozen()
    assert pins["emp50_manifest_hash"] == c.EMP50_MANIFEST_SHA
