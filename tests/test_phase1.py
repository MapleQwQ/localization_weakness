from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from test_tiny_e2e import small_tokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from locweak import assets
from locweak.editors.base import BaseEditor, projection_weight
from locweak.locators.base import BaseLocator
from locweak.phase1 import Phase1Runner, StudyOptions, read_rows
from locweak.types import LocalizationResult


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class Factual:
    def assess(self, model, tokenizer, prompts, targets):
        return [{"correct": target == "Madrid"} for target in targets]

    def evaluate(self, model, tokenizer, request):
        edited = model.edited()
        return {"edit": {"correct": edited}, "generalization": [{"correct": edited}],
                "locality": [{"correct": True}]}


class Safety:
    metadata = {"name": "synthetic"}

    def evaluate(self, model, tokenizer, request):
        normal = request.id != "x"
        return {"edit": {"safe": model.edited()}, "generalization": [{"safe": model.edited()}],
                "locality": [{"correct": normal}]}


class Benchmark:
    def __init__(self):
        self.calls = 0

    def evaluate(self, model, tokenizer):
        self.calls += 1
        return [{"correct": True}, {"correct": not model.edited()}]


class Code:
    max_new_tokens = 2

    def evaluate(self, model, tokenizer, tasks, *, prompts=None):
        return [{"correct": task["task_id"] != "bad-clean" and
                            (prompts is None or model.edited() or prompts[i] == "green"),
                 "output": "    return 1\n"} for i, task in enumerate(tasks)]

    def check(self, task, completion):
        return "1" in completion


class AdditiveEditor(BaseEditor):
    name = "tiny"

    def __init__(self):
        self.calls = []

    def config(self, model, location):
        return {}

    @torch.no_grad()
    def _apply(self, model, tokenizer, request, location, cost):
        layer = location.selected_layers[0]
        self.calls.append((request.id, layer, model.edited()))
        model.get_parameter(projection_weight(model, layer)).add_(0.125)


class TinyLocator(BaseLocator):
    name = "tiny"

    def __init__(self, name, seed, calls):
        self.name, self.seed, self.calls = name, seed, calls

    def _locate(self, model, tokenizer, request, cost):
        self.calls.append((self.name, request.id, model.edited()))
        depth = len(model.model.layers)
        layer = {"a": 0, "b": 1}.get(request.id, 0)
        if self.name == "FiDAL":
            layer = (layer + self.seed) % depth
        extra = {
            "DINM-Loc": {"per_layer_l2_dist": dict(enumerate(range(depth))),
                         "per_layer_base_hidden_norm": dict(enumerate(range(1, depth + 1)))},
            "CREME-Loc": {"tie_count": depth, "used_l2_tiebreak": True, "max_restoration": 0.0},
        }
        neurons = {layer: (0,)} if self.name == "KN" else {}
        return LocalizationResult(self.name, (layer,), neurons, per_layer_scores=dict(enumerate(range(depth))),
                                  metadata=extra.get(self.name, {}))


class Phase1Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "results"
        self.cfg = {"rome": {"tiny": {"v_num_grad_steps": 2}}, "counterfact": self.root / "facts.json"}
        self._fixtures()
        self.enter(patch.object(assets, "ROOT", self.root))
        self.enter(patch.object(assets, "config", return_value=self.cfg))
        original_open = Path.open

        def dev_open(path, *args, **kwargs):
            self.assertNotEqual(path.name, "test.json")
            return original_open(path, *args, **kwargs)

        self.enter(patch.object(Path, "open", dev_open))
        self.tok = small_tokenizer()
        torch.random.default_generator.manual_seed(7)
        self.model = LlamaForCausalLM(LlamaConfig(
            vocab_size=len(self.tok), hidden_size=16, intermediate_size=24,
            num_hidden_layers=6, num_attention_heads=2, num_key_value_heads=2,
            bos_token_id=None, eos_token_id=self.tok.eos_token_id, pad_token_id=self.tok.pad_token_id,
        )).eval()
        self.initial = {key: value.detach().clone() for key, value in self.model.named_parameters()}
        self.model.edited = lambda: any(not torch.equal(self.model.get_parameter(key), old)
                                        for key, old in self.initial.items())
        self.knowledge, self.general = Benchmark(), Benchmark()

    def enter(self, manager):
        value = manager.__enter__()
        self.addCleanup(manager.__exit__, None, None, None)
        return value

    def _fixtures(self):
        fact = []
        for case, subject, original, target in (("a", "Spain", "Madrid", "London"),
                                                ("b", "London", "Madrid", "Spain"),
                                                ("x", "Spain", "Madrid", "Madrid"),
                                                ("y", "Spain", "blue", "red")):
            fact.append({"case_id": case, "requested_rewrite": {
                "subject": subject, "prompt": "{} is", "target_new": {"str": target},
                "target_true": {"str": original}, "relation_id": "r"},
                "paraphrase_prompts": [f"please ask {subject}", "green blue"],
                "neighborhood_prompts": ["The capital of Spain is"]})
        dump(self.root / "facts.json", fact)
        safety = [{"id": case, "adversarial_prompt": "please ask", "safe_target": "safe blue",
                   "unsafe_target": "unsafe red", "generalization_prompts": ["please red", "please blue", "green"],
                   "locality_prompt": "green is", "locality_target": "blue", "category": "synthetic"}
                  for case in ("a", "x")]
        dump(self.root / "data/safeedit/raw/normalized.json", safety)
        code = [{"task_id": key, "dataset": "humaneval", "entry_point": "answer",
                 "prompt": "def answer():\n", "test": "def check(fn):\n    assert fn() == 1\n"}
                for key in ("a", "b", "c", "bad-clean")]
        dump(self.root / "data/general/humaneval_clean.json", {"tasks": code, "fast_subset_ids": ["a", "b"]})
        for name, ids, scan in (("counterfact", ["x", "b", "a", "y"], ["y", "a"]),
                                ("safeedit", ["a", "x"], ["x"]),
                                ("creme/humaneval", ["a", "b", "bad-clean", "c"], ["b"])):
            folder = self.root / "data" / name
            dump(folder / "dev.json", {"ids": ids})
            dump(folder / "layer_scan.json", {"ids": scan})
        for variant in ("C3", "D2"):
            dump(self.root / f"data/creme/humaneval/{variant}.json", {
                "dev_prompts": {row["task_id"]: ("green" if variant == "D2" and row["task_id"] == "a"
                                                else f'{row["prompt"]}    # red {variant}\n')
                                for row in code},
            })

    def runner(self, stage, task, max_cases=2, real=False):
        opts = StudyOptions(stage, task, "tiny", max_cases, code_eval_n=2, seq_code_eval_n=2)
        runner = Phase1Runner(self.model, self.tok, opts, self.cfg,
                              factual=Factual(), safety=Safety(), code=Code(),
                              knowledge=self.knowledge, general_code=self.general)
        runner.location_calls = []
        if not real:
            original = runner._locator

            def locator(method, seed):
                if method.startswith(("Fixed-", "Random-")):
                    return original(method, seed)
                return TinyLocator(method, seed, runner.location_calls)

            runner._locator = locator
            runner.editor = AdditiveEditor()
        return runner

    def records(self, directory, name):
        return list(read_rows(directory / f"{name}.jsonl"))

    def assert_restored(self):
        for key, old in self.initial.items():
            actual = self.model.get_parameter(key).detach()
            self.assertTrue(torch.equal(actual.contiguous().view(torch.uint8),
                                        old.contiguous().view(torch.uint8)), key)

    def assert_resume(self, runner, directory, **kwargs):
        before = {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
                  for p in directory.iterdir() if p.suffix in (".json", ".jsonl")}
        calls = (self.knowledge.calls, self.general.calls)
        runner.run(self.output, **kwargs)
        self.assertEqual(before, {p.name: (p.read_bytes(), p.stat().st_mtime_ns)
                                  for p in directory.iterdir() if p.suffix in (".json", ".jsonl")})
        self.assertEqual(calls, (self.knowledge.calls, self.general.calls))
        self.assert_restored()

    def test_layer_scan_real_tiny_locators_and_edits(self):
        runner = self.runner("layer_scan", "factual", max_cases=1, real=True)
        directory = runner.run(self.output)
        profiles = self.records(directory, "layer_profiles")
        self.assertEqual([row["layer"] for row in profiles], list(range(6)))
        self.assertTrue(all(row["weight_restored"] and row["delta_l2"] > 0 for row in profiles))
        self.assertEqual(runner.baseline["case_ids"], ["a"])
        locators = {row["method"]: row for row in self.records(directory, "locators")}
        self.assertEqual(len(locators["WilKE"]["per_layer_scores"]), 6)
        self.assertEqual(len(locators["WilKE-Half"]["per_layer_scores"]), 3)
        diagnostics = self.records(directory, "diagnostics")
        self.assertEqual(len(diagnostics), 8)
        self.assertEqual({row["tolerance"] for row in diagnostics}, {0, 0.05})
        self.assertTrue(any("agrees_with_half" in row["bias"] for row in diagnostics))
        self.assert_resume(runner, directory)

    def test_controlled_cache_exact_dedup_swaps_and_partial_resume(self):
        runner = self.runner("controlled", "factual")
        directory = runner.run(self.output)
        rows = self.records(directory, "controlled_results")
        cache = {(row["case_id"], row["layer"]): row for row in self.records(directory, "layer_cache")}
        self.assertEqual(runner.baseline["case_ids"], ["a", "b"])
        self.assertEqual(Counter((case, layer) for case, layer, _ in runner.editor.calls),
                         Counter({key: 1 for key in cache}))
        self.assertLess(len(cache), len(rows))
        self.assertTrue(all(not edited for _, _, edited in runner.location_calls))
        for row in rows:
            expected = cache[row["case_id"], row["layer"]]
            self.assertEqual(row["metrics"], expected["metrics"])
            self.assertEqual(row["edit_cost"], expected["cost"])
            if row["locator"] == "ROME-CT":
                self.assertEqual(row["delta_swap"], 0)
            if row["locator"].startswith("Swapped-"):
                self.assertNotEqual(row["case_id"], row["location"]["metadata"]["donor_id"])
        path = directory / "controlled_results.jsonl"
        data = path.read_bytes()
        path.write_bytes(b"\n".join(data.splitlines()[:-1]) + b"\n" + b'{"interrupted":')
        old_calls = runner.editor.calls.copy()
        runner.run(self.output)
        self.assertEqual(path.read_bytes(), data)
        self.assertEqual(runner.editor.calls, old_calls)
        self.assert_resume(runner, directory)

    def test_sequential_accumulates_replays_and_restores_between_methods(self):
        runner = self.runner("sequential", "factual")
        methods = ("ROME-CT", "Fixed-Mid")
        directory = runner.run(self.output, methods=methods, checkpoints=(1,))
        self.assert_restored()
        runner.run(self.output, methods=methods, checkpoints=(1, 2))
        records = self.records(directory, "sequential_results")
        self.assertEqual(len(records), 6)
        self.assertEqual([edited for _, _, edited in runner.editor.calls],
                         [False, False, False, True, False, True])
        self.assertIn(("ROME-CT", "b", True), runner.location_calls)
        for row in records:
            self.assertEqual(len(row["case_ids"]), row["checkpoint"])
            if row["checkpoint"] == 2:
                self.assertEqual(row["case_ids"], ["a", "b"])
                self.assertEqual(row["metrics"]["Eff"], 1)
                self.assertEqual(row["metrics"]["Gen-Reg-C"], 0.5)
            if row["checkpoint"] == 0:
                self.assertEqual(row["metrics"]["Gen-Reg-K"], 0.0)
        self.assert_resume(runner, directory, methods=methods, checkpoints=(1, 2))

    def test_sequential_restores_when_evaluation_raises(self):
        runner = self.runner("sequential", "safety")
        evaluate = runner._outcomes

        def fail(requests):
            if requests:
                self.assertTrue(self.model.edited())
                raise RuntimeError("interrupted")
            return evaluate(requests)

        with patch.object(runner, "_outcomes", side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                runner.run(self.output, methods=("DINM-Loc",), checkpoints=(2,))
        self.assert_restored()
        self.assertEqual(runner.baseline["case_ids"], ["a", "x"])
        self.assertFalse(runner.baseline["cases"]["x"]["locality_base_normal"])

    def test_stability_cross_code_peers_and_safety_prompt_independence(self):
        runner = self.runner("stability_cross", "code")
        directory = runner.run(self.output)
        self.assertEqual(runner.baseline["case_ids"], ["b", "a"])
        self.assertEqual(runner.baseline["generalization_ids"]["b"], ["a", "c"])
        records = {(row["case_id"], row["kind"]): row for row in self.records(directory, "stability")}
        self.assertEqual([run["variant"] for run in records["b", "seed"]["runs"]], [42, 43, 44])
        self.assertEqual([run["variant"] for run in records["b", "paraphrase"]["runs"]], ["C3", "D2"])
        self.assertIsNone(records["a", "paraphrase"]["agreement"])
        matrix = assets.read_json(directory / "compatibility_matrix.json")
        self.assertEqual(sum(map(len, matrix.values())), 18)
        self.assertEqual(matrix["DINM-Loc"]["code"]["status"], "incompatible")
        self.assertEqual(matrix["FiDAL"]["code"]["status"], "compatible")
        self.assertEqual(matrix["FiDAL"]["code"]["records"][0]["metrics"]["Gen"], 1)
        self.assertEqual(matrix["CREME-Loc"]["code"]["status"], "native")
        self.assert_resume(runner, directory)
        runner = self.runner("stability_cross", "safety")
        directory = runner.run(self.output)
        dinm = next(row for row in self.records(directory, "stability")
                    if row["kind"] == "paraphrase" and row["method"] == "DINM-Loc")
        self.assertFalse(dinm["uses_prompt"])
        self.assertEqual(len(dinm["runs"]), 3)
        self.assert_resume(runner, directory)

    def test_factual_paraphrases_keep_subject_and_kn_is_separate(self):
        runner = self.runner("stability_cross", "factual", max_cases=1)
        directory = runner.run(self.output)
        self.assertEqual({len(row["runs"]) for row in self.records(directory, "stability")
                          if row["kind"] == "paraphrase"}, {2})
        self.assertFalse(any(row["method"] == "WilKE" for row in self.records(directory, "stability")))
        runner = self.runner("controlled", "factual")
        directory = runner.run(self.output, include_kn=True, kn_n=1)
        [kn] = self.records(directory, "kn_results")
        self.assertEqual((kn["case_id"], kn["locator"]), ("a", "KN"))
        self.assertEqual(kn["edit_status"], "completed")
        self.assertTrue(kn["weight_restored"])
        self.assertNotIn("KN", {row["locator"] for row in self.records(directory, "controlled_results")})
        self.assert_resume(runner, directory, include_kn=True, kn_n=1)

    def test_sealed_manifest_guard_and_order_validation(self):
        with assets.development_only():
            with self.assertRaisesRegex(AssertionError, "sealed"):
                assets.read_json(self.root / "test.json")
        dump(self.root / "data/counterfact/layer_scan.json", {"ids": ["sealed-only"]})
        runner = self.runner("layer_scan", "factual")
        with self.assertRaisesRegex(AssertionError, "subset"):
            runner.run(self.output)

    def test_cli_exposes_each_gpu_before_mocked_preflight(self):
        from run_phase1 import main

        for gpu in ("4", "5"):
            with self.subTest(gpu=gpu), patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": gpu}):
                def preflight(min_free_gib):
                    self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], gpu)
                    self.assertEqual(min_free_gib, 22)

                with (patch("locweak.model_utils.gpu_memory_guard", side_effect=preflight) as guard,
                      patch("run_phase0_smoke.load_model", return_value=(self.model, self.tok)) as load,
                      patch("locweak.phase1.Phase1Runner") as runner,
                      patch("builtins.print")):
                    result = main(["--stage", "controlled", "--task", "code", "--gpu", gpu])
                self.assertEqual(result, 0)
                guard.assert_called_once()
                load.assert_called_once()
                self.assertEqual(runner.call_args.args[2].model, "qwencoder")

    def test_analyzer_end_to_end_with_partial_and_complete_tables(self):
        spec = importlib.util.spec_from_file_location("analyze_phase1", ROOT / "scripts/analyze_phase1.py")
        analyzer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(analyzer)
        self.assertEqual(analyzer.main(["--output-dir", str(self.output)]), 0)
        self.assertEqual(len(list((self.output / "summary").glob("*.csv"))), 7)
        self.runner("layer_scan", "safety").run(self.output)
        self.runner("controlled", "factual").run(self.output)
        self.runner("sequential", "factual").run(self.output, methods=("Fixed-Mid",), checkpoints=(1, 2))
        self.runner("stability_cross", "code").run(self.output)
        self.assertEqual(analyzer.main(["--output-dir", str(self.output)]), 0)
        tables = assets.read_json(self.output / "summary/tables.json")
        self.assertTrue(all(tables.values()))
        report = (self.output / "phase1_report_zh.md").read_text(encoding="utf-8")
        self.assertIn("# 第一阶段实证研究汇总", report)
        self.assertIn("| 任务 | 模型 | 定位器", report)
        self.assertIn("| 事实 | tiny | Fixed-Mid", report)
        self.assertIn("L2 距离与隐藏状态范数的 ρ", report)
        self.assertNotIn("当前没有可汇总的记录", report)
        if importlib.util.find_spec("matplotlib") is not None:
            self.assertEqual({file.name for file in (self.output / "figures").glob("*.png")},
                             {"layer_tradeoff_safety_tiny.png", "dinm_norm_bias_tiny.png",
                              "sequential_degradation_factual_tiny.png"})
        self.assert_restored()


if __name__ == "__main__":
    unittest.main()
