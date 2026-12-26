"""Run with CUDA_VISIBLE_DEVICES="" and python -m unittest locweak.phase50_gpu.test_cpu."""

import json
import os
import unittest
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from . import plan_and_load as plan
from . import run_exp2_interventions as interventions
from . import run_exp3_zsre as zsre
from .run_exp1_worker import pending
from .run_parity_gate import compare


@unittest.skipUnless(
    os.getenv("CUDA_VISIBLE_DEVICES") == "", "CPU checks require CUDA to be hidden"
)
class Phase50Tests(unittest.TestCase):
    def test_plans(self):
        core = plan.checked_plan(plan.CORE)
        bonus = plan.checked_plan(plan.BONUS)
        self.assertEqual(core["shard_totals"], [4619, 4789, 4141, 4127])
        self.assertEqual(bonus["datasets"], {plan.CF: 343, plan.ZS: 555})
        self.assertEqual(len(bonus["tasks"]), 20)
        self.assertTrue(plan.plan_keys(core).isdisjoint(plan.plan_keys(bonus)))

    def test_request_selection(self):
        rows = interventions.select_requests()
        self.assertEqual(rows, interventions.select_requests())
        counts = Counter(r["metadata"]["relation_id"] for r in rows)
        self.assertEqual(sorted(counts.values()), [3] * 10)
        totals = [
            sum((hi - lo) * len(interventions.cells(tag)) * 3 for tag, lo, hi in group)
            for group in interventions.SHARDS
        ]
        self.assertEqual(totals, [600, 432, 408, 360])
        print("Exp 2", len(rows), "requests", dict(counts), totals)

    def test_zsre(self):
        banks = zsre.reference_banks()
        zsre.audit_disjoint(banks)
        self.assertEqual(list(banks), zsre.BANKS)
        self.assertEqual(
            sum(len(r["same_subject"]) for b in banks.values() for r in b), 440
        )
        self.assertEqual(zsre.expected_layers()["bank_07"], 2)
        jobs = [
            (cid, j)
            for batch in zsre.screening_batches(zsre.targets())
            for cid, j, _ in batch
            if cid
        ]
        self.assertEqual(len(set(jobs)), 400)
        print(
            "Exp 3a 400 screen prompts. Exp 3b 220 reference requests, 440 prompts, zero missing or overlap."
        )

    def test_reject_unsafe_gpu_before_allocation(self):
        with patch.object(plan.torch, "zeros") as alloc:
            for value in ("", "4", "0,5", "6,1", "7", "0,1", "-1", "GPU-id"):
                with (
                    patch.object(plan.os, "getenv", return_value=value),
                    self.assertRaises(RuntimeError),
                ):
                    plan.yield_and_acquire_gpu()
            alloc.assert_not_called()

    def test_loader_and_resume(self):
        task = plan.read_json(plan.CORE)["tasks"][0]
        ds, m, e, i, l = key = plan.task_keys(task)[0]
        r = {
            "dataset": ds,
            "model": m,
            "editor": e,
            "case_id": i,
            "layer": l,
            "weight_restored": True,
            "eff": 1,
            "gen": 1,
            "loc": 1,
            "kr": 1,
            "h_score": 1,
        }
        with (
            TemporaryDirectory() as tmp,
            patch.object(plan.r2, "load_all_endpoints", side_effect=dict) as historical,
        ):
            core = Path(tmp) / "core"
            bonus = Path(tmp) / "bonus"
            core.mkdir()
            bonus.mkdir()
            file = core / f"{ds}_{m}_{e}_L{l}_s{task['shard_id']}.jsonl"
            with patch.object(
                plan, "DIRECTORIES", {plan.CORE: core, plan.BONUS: bonus}
            ):
                for bad in (
                    dict(r, weight_restored=False),
                    dict(r, h_score=0),
                    dict(r, h_score=float("nan")),
                ):
                    file.write_text(json.dumps(bad))
                    with self.assertRaises(ValueError):
                        plan.load_phase50_endpoints()
                file.write_text(json.dumps(r))
                self.assertNotIn(key, pending([task], core, {})[m][0][-1])
                (bonus / "duplicate.jsonl").write_text(json.dumps(r))
                self.assertEqual(plan.load_phase50_endpoints(False), {key: r})
                with self.assertRaises(ValueError):
                    plan.load_phase50_endpoints()
                historical.side_effect = lambda: {key: r}
                with self.assertRaises(ValueError):
                    plan.load_phase50_endpoints(False)

    def test_gate_zero_score_components_and_counts(self):
        ref = next(
            r for r in plan.read_json(plan.MANIFEST)["parity"] if r["h_score"] == 0
        )
        ds, m, e, i, l = ref["key"]
        r = dict(
            ref, dataset=ds, model=m, editor=e, case_id=i, layer=l, weight_restored=True
        )
        compare(r, ref)
        for bad in (dict(r, eff=0), dict(r, n_mmlu_retained=0)):
            with self.assertRaises(AssertionError):
                compare(bad, ref)
