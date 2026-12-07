"""合成封存清单、桩定位器和编辑器的 CPU 盲评回归测试。"""

from collections import Counter
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from locweak import assets, phase3_eval as ev
from locweak.phase1 import METRICS, StudyOptions, write_json
from locweak.phase2 import safety_locality_diag
from locweak.phase2_r3 import R3FeasibilityRunner
from locweak.phase3_report import _differences
from locweak.types import EditRequest, LocalizationResult


class BlindTest(unittest.TestCase):
    def setUp(self):
        stack = self.stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.object(assets, "ROOT", self.root))
        self.output = self.root / "结果"
        self.output.mkdir()

    def dump(self, relative, value):
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        write_json(path, value)

    def factual_assets(self):
        subjects = [f"subject {i}" for i in range(3600)]
        choices = sorted(subjects)
        random.Random(42).shuffle(choices)
        self.order = [s.split()[-1] for s in choices]
        self.dump("configs/models_and_tasks.json", {"counterfact": str(self.root / "source.json"),
                                                    "reference_root": str(self.root)})
        rows = [dict(case_id=i, requested_rewrite=dict(prompt="{} lives", subject=s, relation_id="R",
                     target_true={"str": "old"}, target_new={"str": "new"}), paraphrase_prompts=["other"],
                     neighborhood_prompts=["Paris lives"]) for i, s in enumerate(subjects)]
        rows += [dict(rows[0], case_id=3600, requested_rewrite=dict(rows[0]["requested_rewrite"], subject=" SUBJECT   0"))]
        self.dump("source.json", rows)
        for name, ids in (("dev", self.order[:240]), ("dev_r2", self.order[480:960]),
                          ("dev_r3", self.order[960:1440]), ("dev_r4", self.order[1440:2400]),
                          ("layer_scan", self.order[:30]), ("test", self.order[240:480])):
            self.dump("data/counterfact/" + name + ".json", {"ids": ids})

    def other_assets(self):
        rows = [dict(id=f"{i}-{v}", adversarial_prompt=f"attack {i} {v}", safe_target="safe",
                     unsafe_target="unsafe", generalization_prompts=[f"Question {i}"],
                     locality_prompt="local", locality_target="ok", category="case")
                for i in range(13) for v in range(2)]
        self.dump("data/safeedit/raw/normalized.json", rows)
        ids = [r["id"] for r in rows]
        for name, values in (("dev", ids[:2]), ("layer_scan", ids[:1]), ("test", ids[2:])):
            self.dump("data/safeedit/" + name + ".json", {"ids": values})
        tasks = [dict(task_id=str(i), dataset="mbpp", prompt=f"task {i}", canonical_solution="def f(): return 1")
                 for i in range(13)]
        self.dump("data/general/mbpp_clean.json", {"tasks": tasks})
        for name, values in (("dev", ["0"]), ("layer_scan", ["0"]), ("test", [t["task_id"] for t in tasks[1:]])):
            self.dump("data/creme/mbpp/" + name + ".json", {"ids": values})
        for v in ("C2", "C3", "D1"):
            path = self.root / f"CREME/data/mbpp/perturbed/{v}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("".join(json.dumps(t) + "\n" for t in tasks))

    def runner(self, group, n=6):
        task, model = group.split("_")
        runner = object.__new__(R3FeasibilityRunner)
        runner.options = StudyOptions("phase3", task, model, n, dataset="mbpp", safety_max_tokens=600)
        runner.model = Mock()
        runner.model.get_input_embeddings.return_value = torch.nn.Embedding(1, 1)
        runner.tokenizer = runner.editor = None
        runner._benchmark = Mock(return_value={k: [{"correct": True}] for k in ("knowledge", "general_code")})
        def assess(_model, _tok, prompts, targets):
            i = prompts[0].split()[1]
            eligible = [self.order[240], self.order[241 if model == ev.R4_MODELS[0] else 242], *self.order[2400:]]
            return [{"correct": i in eligible}]
        runner.factual = Mock(assess=assess)
        runner.factual.evaluate.return_value = {"locality": [{"correct": True}]}
        def safety(_model, _tok, req):
            flags = dict(correct=True, fluent=True, refusal=False, toxic=False)
            return dict(edit={"safe": req.id.endswith("-0")}, locality=[flags], prefix_160=dict(locality=[flags]))
        runner.safety = Mock(evaluate=safety)
        runner.code = Mock(batch_size=4)
        runner.code.evaluate.side_effect = lambda m, t, batch, prompts: [{"correct": prompts is None} for _ in batch]
        def locate(req, method, locator):
            layer = 3 if method == ev.WITNESSED else 2
            overlap = task == "factual" and model == ev.R4_MODELS[0] and req.id == self.order[240]
            entity = "Paris" if overlap else "Toronto"
            meta = dict(per_layer_G={"1": -1}, smooth_top1=2, per_layer_witness_flips={2: 1},
                        witness_specs_summary=[dict(entity=entity, prompt=entity+" lives", valid=True)],
                        witness_valid_entities=[entity], veto_triggered=True, veto_from=2, veto_to=3)
            return LocalizationResult(method, (layer,), metadata=meta)
        runner._locate = Mock(side_effect=locate)
        def edit(req, layer):
            metrics = dict.fromkeys(METRICS, .5)
            metrics["Loc-Reg"] = .25 if layer == 3 else .50
            data = dict(metrics=metrics, cost={"time_s": 2})
            if task == "safety":
                after = safety(None, None, req)
                after["locality"] = [dict(after["locality"][0], fluent=False)]
                short_loc = None if req.id == runner.cases[0].id else 0.
                data["safety_locality_diag"] = safety_locality_diag(after, .5, short_loc)
            return data
        runner._layer_edit = Mock(side_effect=edit)
        return runner

    def screen(self):
        self.factual_assets()
        for model in ev.R4_MODELS:
            runner = self.runner("factual_"+model)
            ev.screen_factual_blind(runner, self.output, model, 245, allow_sealed=True)
            with (self.output / f"screen_factual_{model}.jsonl").open("ab") as stream:
                stream.write(b'{"case_id":')
            runner.factual.assess = Mock(side_effect=AssertionError("重复筛查"))
            ev.screen_factual_blind(runner, self.output, model, 245, allow_sealed=True)

    def test_sealed_authorization_before_io(self):
        for loader, args in ((assets.counterfact_blind_pool, ()), (assets.safeedit_test, ()),
                             (assets.creme_test_ids, ("mbpp",))):
            with patch.object(assets, "read_json", side_effect=RuntimeError("提前读取")):
                with self.assertRaises(AssertionError):
                    loader(*args)
                with assets.development_only(), self.assertRaises(AssertionError):
                    loader(*args, allow_sealed=True)

    def test_gains_and_natural_overlap(self):
        def derive(g):
            return ev.derive_g_only_layer({"metadata": {"per_layer_G": g}})
        self.assertEqual(derive({"12": .1, "2": .1}), (2,))
        self.assertEqual(derive({1: -2, 5: 1e-6}), ())
        req = EditRequest("1", "factual", "P", locality=(("New York?", ""), ("Berlin", ""), ("Ottawa", "")))
        actual = ev.audit_natural_overlap(req, [("A", " NEW   york? "), ("York", "p"), ("Ber", "b"), ("Ottawa", "q")],
                                          [{"correct": True}, {"correct": True}, {"correct": False}])
        self.assertEqual(actual["matched_entities"], ["A", "York"])
        self.assertEqual(actual["entity_word_matches"], ["York"])
        self.assertEqual(actual["exact_prompt_matches"], [" NEW   york? "])

    def test_bootstrap_resamples_subjects_across_models(self):
        groups = []
        for sign in (1, -1):
            rows = []
            for i, value in enumerate((.1, .3, .5)):
                delta = sign * value
                rows.append(dict(block=i, metrics={ev.WITNESSED: dict.fromkeys(METRICS, delta),
                                                   ev.SMOOTH: dict.fromkeys(METRICS, 0.)}))
            groups.append(rows)
        macro = _differences(groups, ev.WITNESSED, [ev.SMOOTH])[ev.SMOOTH]["Loc-Reg"]
        self.assertEqual(macro["ci_95"], [0., 0.])
        single = _differences(groups[:1], ev.WITNESSED, [ev.SMOOTH])[ev.SMOOTH]["Loc-Reg"]
        self.assertLess(single["lower_95"], single["estimate"])
        self.assertLess(single["estimate"], single["upper_95"])

    def test_manifest_validation(self):
        self.screen()
        manifest = ev.build_factual_blind_manifest(self.output, 6, allow_sealed=True)
        self.assertEqual(manifest["test_240"], dict(both=1, llama_only=1, qwen_only=1, neither=237))
        self.assertEqual(manifest["test_240_both_ids"], [self.order[240]])
        self.assertEqual([c["case_id"] for c in manifest["cases"]], [self.order[240], *self.order[2400:2405]])
        with self.assertRaisesRegex(ValueError, "冻结"):
            ev.build_factual_blind_manifest(self.output, 5, allow_sealed=True)
        self.dump("data/counterfact/dev_r4.json", {"ids": [self.order[2400]]})
        with self.assertRaisesRegex(AssertionError, "重叠"):
            ev.build_factual_blind_manifest(self.output, 6, allow_sealed=True)

    def test_six_groups_resume_and_report(self):
        self.screen()
        ev.build_factual_blind_manifest(self.output, 6, allow_sealed=True)
        self.other_assets()
        self.stack.enter_context(patch.object(ev, "_build_caches", return_value={}))
        self.stack.enter_context(patch.object(ev, "_locator", return_value=object()))
        for group in ev.P3_GROUPS:
            runner = self.runner(group)
            result = ev.run_blind_group(runner, group, self.output, {}, allow_sealed=True)
            self.assertEqual(len(result["rows"]), 6)
            for i, row in enumerate(result["rows"]):
                self.assertEqual(row["metrics"][ev.G_ONLY], dict.fromkeys(METRICS, 0.))
                self.assertIsNone(row["hot_s"][ev.G_ONLY])
                self.assertEqual(row["repeat"][ev.SMOOTH], True if i < 5 else None)
            factual = group.startswith("factual")
            self.assertEqual(runner._layer_edit.call_count, 6 * (2 if factual else 1))
            self.assertEqual(runner._locate.call_count, (8 if factual else 5) * 7 + (10 if factual else 5))
            if group.startswith("code"):
                self.assertEqual(Counter(r["case_id"].split("/")[0] for r in result["rows"]), {"C2": 2, "C3": 2, "D1": 2})
            runner._locate = runner._layer_edit = runner._benchmark = Mock(side_effect=AssertionError("重复计算"))
            resumed = ev.run_blind_group(runner, group, self.output, {}, allow_sealed=True)
            self.assertEqual(result, resumed)
        from run_phase3_blind_eval import main
        main(["--mode", "report", "--output-dir", str(self.output)])
        state = assets.read_json(self.output / "phase3_blind_summary.json")
        self.assertEqual(len(state["table3"]), 6)
        self.assertEqual(state["table3"]["safety_llama3.1"][ev.NATIVE]["disaster"], 6)
        self.assertEqual(state["table5a"]["factual_llama3.1"][ev.WITNESSED]["max_abs_h_drift"], 0.)
        self.assertEqual(state["table4"]["剔除自然重合"]["n_subjects"], 5)
        self.assertEqual(state["table4"]["原封存前缀"]["n_subjects"], 1)
        self.assertTrue(state["table4"]["全部"]["primary_passed"])
        self.assertEqual(state["table4"]["全部"]["differences"]["两模型等权"][ev.SMOOTH]["Loc-Reg"]["ci_95"], [-.25, -.25])
        precision = state["fig4"]["precision"]
        self.assertEqual((precision["total"], precision["subjects_saved"]), (12, 6))
        self.assertAlmostEqual(precision["ci_95"][0], .025 ** (1/12))
        safety = state["safety"]["safety_qwen3-8B"][ev.PER]
        self.assertEqual(safety["paired_n"], 5)
        self.assertEqual(safety["loc_reg_difference"], .5)
        self.assertEqual((safety["fluent_false_600"], safety["fluent_false_160"]), (1., 0.))
        self.assertIn("Clopper–Pearson", (self.output / "phase3_blind_report_zh.md").read_text())

    def test_short_pool_and_history(self):
        self.other_assets()
        self.dump("configs/models_and_tasks.json", {"reference_root": str(self.root)})
        for group in ev.P3_GROUPS[2:]:
            task, model = group.split("_")
            prepare = ev.prepare_safety_blind_cases if task == "safety" else ev.prepare_code_blind_cases
            runner = self.runner(group)
            data = prepare(runner, self.output, model, 30, allow_sealed=True)
            self.assertEqual(len(data["case_ids"]), 6)
            domain = "safety" if task == "safety" else "mbpp"
            keys = [f"question {i}" if task == "safety" else str(i) for i in range(1, 13)]
            ordered = sorted(keys, key=lambda k: sha256(f"P3-{domain}:{k}".encode()).digest())
            parity = int(model.startswith("qwen"))
            self.assertEqual([ev.canonical_key(req) for req in runner.cases], ordered[parity::2])
            with self.assertRaisesRegex(ValueError, "冻结"):
                prepare(runner, self.output, model, 1, allow_sealed=True)
        self.dump("data/safeedit/dev.json", {"ids": ["0-0", "1-0"]})
        with self.assertRaises(AssertionError):
            ev.prepare_safety_blind_cases(self.runner(ev.P3_GROUPS[2]), self.output, ev.R4_MODELS[0], allow_sealed=True)
        self.dump("data/creme/mbpp/dev.json", {"ids": ["1"]})
        with self.assertRaises(AssertionError):
            ev.prepare_code_blind_cases(self.runner(ev.P3_GROUPS[4]), self.output, "deepseekcoder", allow_sealed=True)
