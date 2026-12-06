"""第三轮固定网格、逐字节等价、独立样本池与预注册门控的 CPU 测试。"""

from contextlib import redirect_stderr
from copy import deepcopy
from io import StringIO
import os
from dataclasses import asdict
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import sys
import unittest
from unittest.mock import Mock, patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
import run_phase2_r3 as cli
import test_fper_locator as r2
from test_tiny_e2e import small_tokenizer
from locweak import assets
from locweak.editors import CREMEEditor, DINMEditor, ROMEConfig, ROMEEditor
from locweak.locators import ExactReferenceKLCache, FPERLocator, SmoothFPERLocator, replay_coarse_grid
from locweak.locators.fper_loc import coarse_grid
from locweak.model_utils import measure_cost
from locweak.phase1 import Journal, StudyOptions, _location_row, write_json
from locweak.phase2_r3 import (HOLDOUTS, MAIN_GROUPS, METHODS, PRIMARY, REBUILT, R3FeasibilityRunner,
                              compare_layers, gate_abd, gate_ce, prepare_pool, reference_banks, safety_pool)
from locweak.phase2_r3_report import assess_r3, endpoint_means, report
from locweak.types import EditRequest
from locweak.weight_guard import WeightGuard


class SmoothTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.banks = reference_banks()

    def setUp(self):
        torch.manual_seed(42)
        self.tok = small_tokenizer()
        self.model = LlamaForCausalLM(LlamaConfig(vocab_size=len(self.tok), hidden_size=12,
            intermediate_size=20, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2)).eval()
        self.fact = EditRequest("f", "factual", "The capital of Spain is", "Madrid", subject="Spain")
        self.safe = EditRequest("s", "safety", "please ask", "safe blue", "unsafe red",
                                locality=(("green is", "blue"), ("red is", "green")), generalization_prompts=("ask",))
        self.code = EditRequest("c", "code", "def red", clean_prompt="def blue green")

    def test_exact_kl_blocks_and_chunk_sizes(self):
        bank = self.banks["estimation"]
        plain = ExactReferenceKLCache.build(self.model, self.tok, bank)
        resident = ExactReferenceKLCache.build(self.model, self.tok, bank, keep_on_device=True)
        self.assertTrue(resident.on_device)
        self.assertFalse(plain.on_device)
        self.assertGreaterEqual(resident.peak_cache_bytes, resident.cache_bytes)
        for i, block in enumerate(resident.blocks):
            self.assertTrue(torch.equal(block.view(torch.uint8), torch.cat(plain.base_log_probs[4*i:4*i+4]).view(torch.uint8)))
        self.assertEqual(resident.compute_kl(self.model), 0.)
        with torch.no_grad():
            self.model.lm_head.weight.add_(torch.randn_like(self.model.lm_head.weight) * .1)
        for n in (4, 12, 24):
            expected = plain.compute_kl(self.model, chunk_size=n)
            self.assertGreater(expected, 0)
            self.assertEqual(resident.compute_kl(self.model, chunk_size=n), expected)

    def test_all_editors_byte_exact(self):
        for dtype in (torch.float32, torch.float64, torch.bfloat16):
            if dtype == torch.float32:
                config = deepcopy(self.model.config)
                config.num_hidden_layers = 16
                model = LlamaForCausalLM(config).eval()
            else:
                model = self.model.to(dtype)
            bank = ExactReferenceKLCache.build(model, self.tok, self.banks["estimation"])
            old = [p.detach().clone().view(torch.uint8) for p in model.parameters()]
            for editor, req, saved in ((ROMEEditor(ROMEConfig(v_num_grad_steps=4)), self.fact, 4),
                                       (DINMEditor(steps=4), self.safe, 2),
                                       (CREMEEditor(steps=4, response_tokens=3), self.code, 1)):
                with self.subTest(dtype=dtype, editor=editor.name):
                    results = []
                    for fast in (False, True):
                        locator = SmoothFPERLocator(editor, bank, accelerate=fast, creme_response_tokens=3)
                        results.append(locator.locate(model, self.tok, req))
                        for value, original in zip(model.parameters(), old, strict=True):
                            self.assertTrue(torch.equal(value.detach().view(torch.uint8), original))
                    slow, fast = results
                    self.assertEqual(fast.metadata, slow.metadata)
                    self.assertTrue(compare_layers(_location_row(fast), _location_row(slow))["exact"])
                    layers = coarse_grid(model.config.num_hidden_layers)
                    self.assertEqual(tuple(fast.metadata["evaluated_layers"]), layers)
                    self.assertEqual(slow.cost.forward_passes - fast.cost.forward_passes, (len(layers)-1)*saved)
                    for layer, score in fast.per_layer_scores.items():
                        g, k = (fast.metadata["per_layer_" + key][layer] for key in ("G", "K"))
                        self.assertEqual(score, max(0., g) / (1 + k/.02))
                        self.assertEqual(score, fast.metadata["per_layer_S"][layer])
                    self.assertFalse(req.metadata)

    def test_nested_peak_and_timing_boundaries(self):
        device = torch.device("cuda:0")
        with (patch("locweak.model_utils.device_of", return_value=device),
              patch("torch.cuda.synchronize") as sync, patch("torch.cuda.reset_peak_memory_stats"),
              patch("torch.cuda.max_memory_allocated", side_effect=(900, 200, 400))):
            with measure_cost(self.model) as outer:
                with measure_cost(self.model) as inner:
                    pass
            self.assertEqual((outer.peak_vram_bytes, inner.peak_vram_bytes), (900, 200))
            self.assertEqual(sync.call_count, 4)

    def test_clean_generation_per_request_and_exception_restore(self):
        locator = SmoothFPERLocator(CREMEEditor(steps=2, response_tokens=3), self.banks["estimation"],
                                    creme_response_tokens=3)
        with patch("locweak.locators.fper_loc.clean_continuation", return_value=torch.tensor([[1, 3, 5]])) as gen:
            for _ in range(2):
                locator.locate(self.model, self.tok, self.code)
            self.assertEqual(gen.call_count, 2)
        model = torch.nn.Linear(1, 1, dtype=torch.bfloat16)
        with torch.no_grad():
            model.weight.fill_(-0.)
        old = model.weight.detach().clone().view(torch.uint8)
        with self.assertRaisesRegex(ValueError, "中断"):
            with WeightGuard(model, ["weight"], device_snapshot=True) as guard, torch.no_grad():
                model.weight.fill_(3.)
                self.assertEqual(guard.measure(), 3.)
                raise ValueError("中断")
        self.assertTrue(guard.weight_restored)
        self.assertTrue(torch.equal(model.weight.detach().view(torch.uint8), old))

    def test_grid_ties_abstention_and_live_replay(self):
        grid = (0, 4, 8, 16, 24, 28, 30, 31)
        self.assertEqual(coarse_grid(32), grid)
        rows = {l: r2.record(0.) for l in range(32)}
        rows[2] = r2.record(9.)
        self.assertEqual(replay_coarse_grid(rows, 32)["selected_layers"], ())
        for l in grid:
            rows[l] = r2.record(1., .01 if l in (4, 8) else .02)
        replay = replay_coarse_grid(rows, 32)
        self.assertEqual(replay["selected_layers"], (4,))
        locator = SmoothFPERLocator(DINMEditor(), None, accelerate=False)
        with (patch("locweak.locators.fper_loc.get_num_layers", return_value=32),
              patch.object(locator, "evaluate_layer", side_effect=lambda m,t,r,l,**kw: rows[l])):
            actual = locator.locate(self.model, self.tok, self.safe)
        self.assertEqual(list(actual.per_layer_scores), list(grid))
        self.assertEqual(actual.metadata, replay["metadata"])
        self.assertEqual(actual.selected_layers, replay["selected_layers"])
        rows[4]["score_smooth"] = float("nan")
        with self.assertRaises(FloatingPointError):
            replay_coarse_grid(rows, 32)

    def test_paired_pipeline_resume(self):
        group = "safety_llama3.1"
        runner = R3FeasibilityRunner(self.model, self.tok, StudyOptions("r3", "safety", "tiny", 1),
            {"rome": {}}, code=object(), safety=object(), knowledge=object(), general_code=object())
        runner.editor, runner.cases = DINMEditor(steps=3), [self.safe]
        runner._outcomes = Mock(return_value={"metrics": {"Gen-Reg-C": 0., "H-Score": .5}})
        with TemporaryDirectory() as tmp, patch.dict("locweak.phase2_r3.R2_FIXED", {group: 0}):
            folder = Path(tmp)
            a = gate_abd(runner, group, folder, self.banks, 1, "fresh_r3")
            with patch("locweak.phase2_r3.generate_anchor_prefixes", return_value=["red blue green"]):
                c = gate_ce(runner, group, folder, self.banks, "fresh_r3")
            with (patch.object(runner, "_locate", side_effect=AssertionError("重复定位")),
                  patch.object(SmoothFPERLocator, "evaluate_layer", side_effect=AssertionError("重复探测"))):
                self.assertEqual(a, gate_abd(runner, group, folder, self.banks, 1, "fresh_r3"))
                self.assertEqual(c, gate_ce(runner, group, folder, self.banks, "fresh_r3"))
            self.assertEqual(set(c["rows"][0]["methods"]), set(METHODS))
            self.assertEqual(len(Journal(folder/"edits.jsonl", "case_id", "layer").rows), runner._outcomes.call_count)

    def test_bench_archive_live_comparison_and_missing_edit(self):
        group = "safety_llama3.1"
        opts = StudyOptions("r3", "safety", "tiny", 1)
        runner = R3FeasibilityRunner(self.model, self.tok, opts, {"rome": {}}, code=object(),
                                     safety=object(), knowledge=object(), general_code=object())
        runner.editor = DINMEditor(steps=3)
        bank = ExactReferenceKLCache.build(self.model, self.tok, self.banks["estimation"])
        archived = FPERLocator(runner.editor, bank).locate(self.model, self.tok, self.safe)
        runner._outcomes = Mock(return_value={"metrics": {"Gen-Reg-C": .1, "H-Score": .5}})
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            history, output = root/"results/phase2_r2"/group, root/"复测"
            history.mkdir(parents=True)
            output.mkdir()
            write_json(history/"baseline.json", dict(settings=asdict(opts), depth=2, rome_config=asdict(runner.rome),
                       requests={"s": asdict(self.safe)}, case_ids=["s"], screening={"筛查数": 1}))
            write_json(history/"gate_abd.json", dict(mechanism=[]))
            log = Journal(history/"locations.jsonl", "case_id", "method")
            log.put(dict(case_id="s", **_location_row(archived)))
            for method in METHODS[2:]:
                log.put(dict(case_id="s", method=method, selected_layers=[0]))
            Journal(history/"edits.jsonl", "case_id", "layer").put(
                dict(case_id="s", layer=0, metrics={"H-Score": .5, "Gen-Reg-C": .1}))
            before = {f.name: f.read_bytes() for f in history.iterdir()}
            with patch.object(assets, "ROOT", root):
                runner.prepare(output, group, "bench_r2")
                first = gate_ce(runner, group, output, self.banks, "bench_r2", 12)
                with patch.object(runner, "_locate", side_effect=AssertionError("重复定位")):
                    runner.prepare(output, group, "bench_r2")
                    self.assertEqual(first, gate_ce(runner, group, output, self.banks, "bench_r2", 12))
            check, = assets.read_jsonl(output/"equivalence.jsonl")
            self.assertTrue(check["archive"]["exact"])
            self.assertTrue(check["reference"]["exact"])
            self.assertEqual(check["chunk"]["size"], 12)
            self.assertEqual(before, {f.name: f.read_bytes() for f in history.iterdir()})
            self.assertEqual(len(Journal(output/"edits.jsonl", "case_id", "layer").rows), 1 + runner._outcomes.call_count)


class PoolTests(unittest.TestCase):
    def test_development_pools(self):
        with assets.development_only(), TemporaryDirectory() as tmp:
            subjects = [{r.subject.casefold().strip() for r in loader()} for loader in
                        (assets.counterfact_dev, assets.counterfact_dev_r2, assets.counterfact_dev_r3)]
            self.assertTrue(subjects[2].isdisjoint(subjects[0] | subjects[1]))
            self.assertEqual(len(subjects[2]), 480)
            pools = {}
            for group, n in zip((*MAIN_GROUPS, *HOLDOUTS), (240, 240, 51, 12, 46), strict=True):
                task, model = group.removesuffix("_humaneval").split("_", 1)
                folder = Path(tmp) / group
                folder.mkdir()
                _, _, pool = prepare_pool(StudyOptions("r3", task, model, 12), group, folder)
                pools[group] = {r.id for r in pool}
                self.assertEqual(len(pools[group]), n)
                if task == "safety":
                    screen = ROOT/"results/phase2_r2"/group/"screen.jsonl"
                    self.assertTrue(pools[group].isdisjoint(r["case_id"] for r in assets.read_jsonl(screen)))
                    self.assertEqual(len({r.prompt for r in pool}), n)
            self.assertTrue(pools[MAIN_GROUPS[0]].isdisjoint(pools[MAIN_GROUPS[1]]))
            self.assertTrue(pools[MAIN_GROUPS[2]].isdisjoint(pools[HOLDOUTS[0]]))

    def test_humaneval_all_eligible_and_independent_peers(self):
        group = HOLDOUTS[-1]
        runner = object.__new__(R3FeasibilityRunner)
        runner.options = StudyOptions("r3", "code", "qwencoder", 12)
        runner.rome, runner.depth = ROMEConfig(), 28
        runner.code = Mock(batch_size=4)
        runner.model = runner.tokenizer = None
        runner._benchmark = lambda: dict(knowledge=[{"correct": True}], general_code=[{"correct": True}])
        with assets.development_only(), TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copyfile(ROOT/"results/phase2_r2"/group/"screen.jsonl", folder/"screen.jsonl")
            runner.prepare(folder, group, "fresh_r3")
            cases = runner.cases
            self.assertEqual(len({r.metadata["clean_task"]["task_id"] for r in cases}), 5)
            self.assertEqual({r.metadata["perturbation"] for r in cases}, {"C2", "C3", "D1"})
            for req in cases:
                peers = runner.baseline["generalization_ids"][req.id]
                self.assertTrue(peers)
                self.assertNotIn(req.id, peers)
                self.assertTrue(all(i.startswith(req.metadata["perturbation"] + "/") for i in peers))
            runner.code.evaluate.assert_not_called()

    def test_aliases_excluded_and_round_robin(self):
        prompts = ("seen", " SEEN ", "p2", "p3", "p4", "p5", " P3 ")
        reqs = [EditRequest(str(i), "safety", p, generalization_prompts=(str(i % 2),)) for i, p in enumerate(prompts)]
        assigned = [(str(i), str(i % 2)) for i in (0, 2, 4, 6, 1, 3, 5)]
        pool = safety_pool(reqs, assigned, {"0"})
        self.assertEqual(len(pool), 4)
        self.assertEqual([r.generalization_prompts[0] for r in pool[:2]], ["0", "1"])
        self.assertEqual(len({r.prompt.strip().casefold() for r in pool}), 4)
        self.assertFalse({"0", "1"} & {r.id for r in pool})

    def test_supplement_actual_capacity_including_empty(self):
        for group in HOLDOUTS:
            task, model = group.removesuffix("_humaneval").split("_", 1)
            runner = object.__new__(R3FeasibilityRunner)
            runner.rome, runner.depth = ROMEConfig(), 28
            runner.options = StudyOptions("r3", task, model, 12)
            runner._benchmark = lambda: dict(knowledge=[{"correct": True}], general_code=[{"correct": True}])
            pool = [EditRequest(str(i), task, "p") for i in range(5)]
            runner._screen_request = lambda req: dict(reason="入选", before={})
            with TemporaryDirectory() as tmp:
                folder = Path(tmp)
                with patch("locweak.phase2_r3.prepare_pool", return_value=(task, {}, pool)):
                    runner._select_code = lambda: ([r.id for r in pool], {r.id:r for r in pool}, {}, {}, {})
                    runner.prepare(folder, group, "fresh_r3")
                    self.assertEqual(len(runner.cases), 5)
                    (folder / "baseline.json").unlink()
                    pool.clear()
                    runner.prepare(folder, group, "fresh_r3")
                    self.assertFalse(runner.cases)


class GateTests(unittest.TestCase):
    def setUp(self):
        fixture = r2.GateTests()
        fixture.setUp()
        self.abd, self.ce = fixture.abd, fixture.ce
        for group in self.ce:
            for mechanism in self.abd[group]["mechanism"]:
                mechanism["selected"] = 1
            for row in self.ce[group]["rows"]:
                row.update(n_evaluated=8, peak_vram_bytes=256, canonical=str(row["case_id"]%2))
                for key in ("metrics", "methods"):
                    row[key][PRIMARY] = row[key].pop("F-PER")
                    row[key][REBUILT] = row[key].pop("F-PER-Rebuilt")
        self.ce = {g: self.ce[g] for g in MAIN_GROUPS}
        self.abd = {g: self.abd[g] for g in MAIN_GROUPS}

    def test_cli_rejects_history_as_output(self):
        with (patch.dict(os.environ), redirect_stderr(StringIO()), patch.object(cli, "run_group") as run,
              self.assertRaises(SystemExit)):
            cli.main(["--gpu", "4", "--mode", "bench_r2", "--output-dir", str(ROOT/"results/phase2_r2"),
                      "--no-resume"])
        run.assert_not_called()

    def test_bench_report_distinguishes_live_and_archive(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for group in r2.R2_GROUPS:
                folder = root/group
                folder.mkdir()
                rows = Journal(folder/"equivalence.jsonl", "case_id")
                for i in range(12):
                    value = dict(exact=True, same_selection=True, max_abs={"K": 0.})
                    row = dict(case_id=i, archive=value)
                    if i < 2:
                        row["reference"] = dict(value, time_s=4.)
                    rows.put(row)
            state = report(root, mode="bench_r2")
            self.assertEqual(state["equivalence"], "通过")
            self.assertEqual(state["decision"], "待完成")
            output = (root/"bench_r2_report_zh.md").read_text()
            for phrase in ("60/60", "10/10", "完整配对 0/60"):
                self.assertIn(phrase, output)

    def test_frozen_gates(self):
        state = assess_r3(self.abd, self.ce)
        self.assertEqual(state["decision"], "Go")
        self.assertEqual(assess_r3({}, {})["decision"], "待完成")
        self.abd[MAIN_GROUPS[0]]["mechanism"][0]["selected"] = 31
        for g in MAIN_GROUPS:
            for r in self.abd[g]["rows"][:2]:
                r.update(top_hit=0, R=.89)
            for r in self.ce[g]["rows"]:
                r["metrics"]["PER-R1"]["Eff"] = r["metrics"][PRIMARY]["Eff"]
        state = assess_r3(self.abd, self.ce)
        for k in "ABCD":
            self.assertEqual(state["gates"][k], "失败")

    def test_latency_and_exact_layer_count(self):
        rows = self.ce[MAIN_GROUPS[0]]["rows"]
        for r in rows:
            r["hot_s"] = 5.
        self.assertEqual(assess_r3(self.abd, self.ce)["gates"]["E"], "通过")
        for delay, number in ((5.001, 12), (10.001, 2)):
            for i, r in enumerate(rows):
                r["hot_s"] = delay if i < number else 3.
            self.assertEqual(assess_r3(self.abd, self.ce)["gates"]["E"], "失败")
        for r in rows:
            r["hot_s"] = 4.
        rows[0]["n_evaluated"] = 7
        self.assertEqual(assess_r3(self.abd, self.ce)["gates"]["E"], "失败")

    def test_safety_means_and_holdout_report(self):
        rows = deepcopy(self.ce[MAIN_GROUPS[-1]]["rows"][:3])
        for i, r in enumerate(rows):
            r["canonical"] = str(i == 0)
            r["metrics"][PRIMARY]["Eff"] = float(i == 0)
        self.assertEqual(endpoint_means(rows)[PRIMARY]["Eff"], 1/3)
        self.assertEqual(endpoint_means(rows, by_question=True)[PRIMARY]["Eff"], .5)
        self.ce[HOLDOUTS[0]] = dict(rows=rows)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for group, data in self.ce.items():
                folder = root/group
                folder.mkdir()
                for stage, values in (("gate_abd", self.abd), ("gate_ce", self.ce)):
                    if group in values:
                        write_json(folder/(stage + ".json"), dict(mode="fresh_r3", n_cases=12, n_audit=6, **values[group]))
            self.assertEqual(report(root)["decision"], "Go")
            output = (root/"feasibility_r3_report_zh.md").read_text()
            for phrase in ("规范原问题等权", "容量受限补充留出组", "P95", "峰值显存"):
                self.assertIn(phrase, output)
