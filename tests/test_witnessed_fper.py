"""冻结见证原语、否决分支与配对确认流水线的 CPU 测试。"""

from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from test_tiny_e2e import small_tokenizer
from locweak import assets, phase2_r4 as r4
from locweak.editors import ROMEConfig, ROMEEditor
from locweak.locators import CONTROL_WITNESSES, SmoothFPERLocator, WitnessedSmoothFPERLocator
from locweak.locators import witness
from locweak.locators.fper_loc import coarse_grid
from locweak.phase1 import Journal, read_rows, write_json
from locweak.phase2_r2 import R2FeasibilityRunner
from locweak.phase2_r4_report import MACRO, assess, clopper_pearson, paired_subject_bootstrap, report
from locweak.types import CostRecord, EditRequest, LocalizationResult
import run_phase2_r4 as cli


FACT = EditRequest("f", "factual", "The capital of Spain is", "London", "Madrid", "Spain")


class WitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.random.default_generator.manual_seed(17)
        cls.tok = small_tokenizer()
        cls.model = LlamaForCausalLM(LlamaConfig(vocab_size=len(cls.tok), hidden_size=12,
            intermediate_size=16, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2)).eval()
        cls.editor = ROMEEditor(ROMEConfig(v_num_grad_steps=2, context_templates=("{}",)))

    def test_parser(self):
        text = '\n \t\n [none];N/A, "Unknown",  new  YORK ; ;' + "A"*81 + "; ['Alpha.'];ALPHA; `Beta`. ; Gamma\nDelta"
        self.assertEqual(witness.parse_witnesses(text, "New York"), ["Alpha", "Beta"])
        self.assertEqual(witness.parse_witnesses(text, "New York", 3), ["Alpha", "Beta", "Gamma"])
        self.assertEqual(witness.parse_witnesses("A"*80, "B", 1), ["A"*80])
        for text, limit in [("a", 0), ("a", -1), ("\t\n", 2), ("unknown\nValid", 2)]:
            self.assertEqual(witness.parse_witnesses(text, "S", limit), [])

    def test_generation_prompt_early_stop_and_fallback(self):
        design = (ROOT / "docs/phase2_r4_method_design.md").read_text()
        self.assertIn("   " + witness.WITNESS_PROMPT.replace("\n", "\n   ").replace("   \n", "\n"), design)
        tokens = {51: "Alpha, ", 52: "Beta\n", 53: "Extra"}
        def decode(ids, **_):
            return "".join(tokens[int(i)] for i in ids)
        def generate(input_ids, stopping_criteria, do_sample, max_new_tokens, **_):
            self.assertFalse(do_sample)
            self.assertEqual(max_new_tokens, 20)
            for token in tokens:
                input_ids = torch.cat([input_ids, torch.tensor([[token]])], dim=1)
                if stopping_criteria(input_ids, None):
                    break
            self.assertEqual(token, 52)
            return input_ids
        def plain(input_ids, do_sample, max_new_tokens):
            return torch.cat([input_ids, torch.tensor([list(tokens)])], dim=1)
        with patch.object(self.tok, "decode", side_effect=decode):
            for impl in (generate, plain):
                with patch.object(self.model, "generate", new=impl):
                    result = witness.generate_semantic_witnesses(self.model, self.tok, FACT)
                    self.assertEqual(result[0], ["Alpha", "Beta"])
                    self.assertEqual(result[1], "Alpha, Beta\n" + ("Extra" if impl is plain else ""))
                    self.assertGreater(result[2], 0.)

    def test_huggingface_generation_on_cpu(self):
        qwen = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(self.tok), hidden_size=16, head_dim=8,
            intermediate_size=24, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            pad_token_id=self.tok.pad_token_id, eos_token_id=self.tok.eos_token_id)).eval()
        for model in (self.model, qwen):
            entities, raw, elapsed = witness.generate_semantic_witnesses(model, self.tok, FACT, max_new_tokens=2)
            self.assertEqual(entities, witness.parse_witnesses(raw.partition("\n")[0], FACT.subject))
            self.assertGreater(elapsed, 0.)

    def test_frozen_locator_configuration(self):
        runner, model = Mock(editor=self.editor), r4.R4_MODELS[0]
        caches = dict(estimation=object(), audit=object())
        for method in r4.R4_METHODS[:5]:
            locator = r4._locator(runner, method, model, caches)
            self.assertIs(locator.kl_cache, caches["audit" if method.endswith("-Rebuilt") else "estimation"])
            self.assertEqual(locator.kl_chunk_size, 12)
            self.assertTrue(locator.accelerate)
            if method.startswith("Witnessed"):
                self.assertIsInstance(locator, WitnessedSmoothFPERLocator)
                self.assertEqual(locator.witness_mode, "control" if method == r4.CONTROL else "semantic")
        for model, layer in zip(r4.R4_MODELS, (24, 5)):
            self.assertEqual(r4._locator(runner, r4.FIXED, model, caches).layer, layer)

    def test_multitoken_scores_and_strict_flips(self):
        req = replace(FACT, prompt="Spain is Spain", original_target="red blue")
        old, new = witness.encode_witness_pair(self.tok, self.model, req.prompt, req.original_target, req.target)
        self.assertEqual(old[0].shape[1] - old[1], 2)
        for ids, start in (old, new):
            with torch.no_grad():
                logits = self.model(ids).logits[0].log_softmax(-1)
            expected = sum(float(logits[j-1, ids[0, j]]) for j in range(start, ids.shape[1])) / (ids.shape[1]-start)
            self.assertAlmostEqual(witness.score_encoded(self.model, (ids, start)), expected, places=6)
        with patch.object(witness, "score_encoded_batch", return_value=[-1., -2., -2., -2.]):
            specs, _ = witness.build_witness_specs(self.model, self.tok, req, ["blue", "red"])
        self.assertEqual([s["valid"] for s in specs], [True, False])
        self.assertEqual(specs[0]["prompt"], "blue is Spain")
        # Also verify batched scoring matches unbatched score_encoded on real model
        batched = witness.score_encoded_batch(self.model, [old, new], pad_id=self.tok.pad_token_id)
        unbatched = [witness.score_encoded(self.model, old), witness.score_encoded(self.model, new)]
        for b, u in zip(batched, unbatched, strict=True):
            self.assertAlmostEqual(b, u, places=5)
        for values, count in [([-2., -1.], 1), ([-1., -1.], 0), ([-1., -2.], 0)]:
            with patch.object(witness, "score_encoded_batch", return_value=values):
                flips, details, _ = witness.evaluate_witness_flips(self.model, specs[:1])
            self.assertEqual((flips, details[0]["flipped"]), (count, bool(count)))
        for invalid in (replace(req, subject=""), replace(req, subject="other"), replace(req, original_target="")):
            self.assertEqual(witness.build_witness_specs(None, None, invalid, ["x"]), ([], 0.))

    def search(self, flips, *, scores=(1., .9, .8, .5, .49, .4, .3, .2), kl=None, valid=True,
               request=FACT, mode="semantic"):
        grid = coarse_grid(32)
        kl = [.01]*8 if kl is None else kl
        locator = WitnessedSmoothFPERLocator(self.editor, None, accelerate=False, witness_mode=mode)
        def evaluate(model, tok, req, layer, *, post_edit_probe=None, **kwargs):
            if post_edit_probe is not None:
                post_edit_probe(layer, layer)
            j = grid.index(layer)
            return dict(J=scores[j], S=scores[j], K=kl[j])
        def specs(model, tok, req, entities):
            return [dict(entity=e, valid=valid, encoded_old=torch.tensor(1), encoded_new=torch.tensor(2))
                    for e in entities], .25
        with (patch("locweak.locators.fper_loc.get_num_layers", return_value=32),
              patch.object(locator, "evaluate_layer", side_effect=evaluate),
              patch.object(witness, "generate_semantic_witnesses", return_value=(["Paris"], "Paris", .5)) as gen,
              patch.object(witness, "build_witness_specs", side_effect=specs),
              patch.object(witness, "evaluate_witness_flips", side_effect=lambda l, s: (flips[grid.index(l)], [], .1)) as probe):
            result = locator.locate(self.model, self.tok, request)
        json.dumps(result.metadata, allow_nan=False)
        return result, gen.call_count, probe.call_count

    def test_veto_rules_and_boundaries(self):
        grid = coarse_grid(32)
        for flips, kl, expected in [
            ([0]*8, None, 0), ([1, 0, 0, 0, 0, 0, 0, 0], None, 1),
            ([1, 0, 1, 0, 0, 0, 0, 0], [.1, .021, .01, .02, .01, .01, .01, .01], 3),
            ([1, 1, 1, 1, 0, 0, 0, 0], None, 0), ([1]*8, None, 0),
        ]:
            with self.subTest(expected=expected, flips=flips):
                result, gen, probes = self.search(flips, kl=kl)
                self.assertEqual((result.selected_layers, gen, probes), ((grid[expected],), 1, 8))
                meta = result.metadata
                self.assertEqual(meta["per_layer_witness_flips"], dict(zip(grid, flips)))
                self.assertEqual(meta["veto_triggered"], expected != 0)
                self.assertEqual(meta["veto_to"], grid[expected] if expected else None)
                self.assertEqual(meta["veto_from"], 0 if expected else None)
                self.assertEqual(meta["smooth_ranked"], list(grid))
        result, _, _ = self.search([1]*8, scores=[1e-6]*8)
        self.assertEqual(result.selected_layers, ())
        self.assertFalse(result.metadata["veto_triggered"])

    def test_control_invalid_and_bypass(self):
        result, gen, probes = self.search([0]*8, mode="control")
        self.assertEqual((gen, probes, result.method), (0, 8, "Witnessed-Control"))
        self.assertEqual(tuple(result.metadata["witness_valid_entities"]), CONTROL_WITNESSES)
        self.assertEqual(CONTROL_WITNESSES, ("Ovrel", "Kethra"))
        result, gen, probes = self.search([1]*8, valid=False)
        self.assertEqual((gen, probes, result.selected_layers), (1, 0, (0,)))
        self.assertEqual(result.metadata["witness_valid_count"], 0)
        for req in (replace(FACT, task="safety"), replace(FACT, subject="missing"), replace(FACT, original_target="")):
            result, gen, probes = self.search([], request=req)
            self.assertEqual((gen, probes, result.metadata["witness_applied"]), (0, 0, False))
            self.assertEqual(result.selected_layers, (0,))

    def test_probe_inside_live_edit_and_restoration(self):
        params = [p.detach().clone() for p in self.model.parameters()]
        def changed():
            return any(not torch.equal(before, p) for before, p in zip(params, self.model.parameters()))
        def probe(model, valid):
            self.assertTrue(changed())
            return 0, [], .1
        cache = Mock()
        cache.compute_kl.return_value = 0.
        locator = WitnessedSmoothFPERLocator(self.editor, cache, witness_mode="control")
        with (patch.object(witness, "build_witness_specs", return_value=([dict(valid=True, entity="Ovrel")], 0.)),
              patch.object(witness, "evaluate_witness_flips", side_effect=probe) as mocked):
            result = locator.locate(self.model, self.tok, FACT)
        self.assertEqual(mocked.call_count, 2)
        self.assertFalse(changed())
        self.assertEqual(result.metadata["kl_chunk_size"], 12)
        smooth = SmoothFPERLocator(self.editor, cache).locate(self.model, self.tok, FACT)
        self.assertEqual(result.per_layer_scores, smooth.per_layer_scores)
        self.assertEqual(result.selected_layers, smooth.selected_layers)
        self.assertEqual(cache.compute_kl.call_args_list[-1].kwargs, {})

    def test_r4_development_asset(self):
        with assets.development_only():
            pool = list(assets.counterfact_dev_r4())
            with self.assertRaisesRegex(AssertionError, "sealed"):
                assets.read_json(Path("test.json"))
        self.assertEqual(len(pool), 960)
        self.assertEqual(len({r.subject.casefold() for r in pool}), 960)
        self.assertEqual([r.id for r in pool], assets.read_json(ROOT / "data/counterfact/dev_r4.json")["ids"])


class Runner:
    _screen_request = R2FeasibilityRunner._screen_request
    def __init__(self, name):
        self.name = name
        self.model, self.tokenizer, self.editor = object(), object(), object()
        self.events = []
        self.factual = Mock()
        self.factual.assess.side_effect = lambda model, tok, prompts, targets: [
            {"correct": prompts[0] != "p s1" or self.name != r4.R4_MODELS[1]}]
        self.factual.evaluate.side_effect = lambda model, tok, req: dict(locality=[{"correct": req.id != "2"}])

    def _benchmark(self):
        self.events.append("基线")
        return dict(knowledge=[], general_code=[])

    def _locate(self, req, method, *, locator):
        self.events.append(method)
        layer = 1 if method in (r4.WITNESSED, r4.W_REBUILT) else 0
        meta = dict(witness_valid_entities=["实体"], veto_triggered=True, smooth_top1=0, veto_from=0, veto_to=1)
        return LocalizationResult(method, (layer,), metadata=meta, cost=CostRecord(time_s=4.25, peak_vram_bytes=123))

    def _layer_edit(self, req, layer):
        self.events.append("编辑")
        return dict(cost=dict(time_s=1.+layer), metrics={"Loc-Reg": .1 if layer else .5, "Eff": 1., "Gen": 1.,
                                                        "Gen-Reg": .1, "H-Score": .83 if layer else .75})


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))
        self.pool = [EditRequest(str(i), "factual", f"p s{i}", "new" if i else " OLD ", "old", f"s{i}",
                                 metadata={"relation_id": "P" + str(i % 3)}) for i in range(36)]
        self.mock(r4.assets, "counterfact_dev_r4", return_value=self.pool)
        for name in ("counterfact_dev", "counterfact_dev_r2", "counterfact_dev_r3"):
            self.mock(r4.assets, name, return_value=[])
        self.runners = {m: Runner(m) for m in r4.R4_MODELS}

    def mock(self, obj, name, **kw):
        return self.stack.enter_context(patch.object(obj, name, **kw))

    def screen(self, n):
        for name, runner in self.runners.items():
            r4.screen_dev_r4(runner, self.root, name, n)

    def paired(self):
        self.screen(36)
        return r4.build_paired_manifest(self.root)

    def test_screen_resume_prefix_and_immutability(self):
        self.screen(18)
        with self.assertRaisesRegex(ValueError, "前缀"):
            r4.build_paired_manifest(self.root)
        self.screen(36)
        for runner in self.runners.values():
            self.assertEqual(runner.factual.assess.call_count, 35)
        manifest = r4.build_paired_manifest(self.root)
        self.assertEqual([r["case_id"] for r in manifest["cases"]], [str(i) for i in range(3, 33)])
        self.assertEqual(manifest["relation_counts"], {"P0": 10, "P1": 10, "P2": 10})
        original = (self.root / "paired_30.json").read_bytes()
        with self.assertRaisesRegex(ValueError, "冻结"):
            r4.build_paired_manifest(self.root, 29)
        with patch.object(assets, "counterfact_dev", return_value=[self.pool[4]]), self.assertRaisesRegex(ValueError, "重叠"):
            r4.build_paired_manifest(self.root)
        path = self.root / f"screen_{r4.R4_MODELS[0]}.jsonl"
        rows = [r for r in read_rows(path) if r["case_id"] != "7"]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        with self.assertRaisesRegex(ValueError, "前缀"):
            r4.build_paired_manifest(self.root)
        self.assertEqual(original, (self.root / "paired_30.json").read_bytes())

    def confirm(self):
        manifest = self.paired()
        self.mock(r4, "_build_caches", return_value={"estimation": "估计", "audit": "审计"})
        self.mock(r4, "_locator", return_value=None)
        data = {m: r4.run_confirm_model(runner, m, self.root, {}) for m, runner in self.runners.items()}
        return manifest, data

    def test_confirmation_and_chinese_report(self):
        manifest, data = self.confirm()
        for m, runner in self.runners.items():
            self.assertEqual(runner.events.count("编辑"), 60)
            self.assertEqual(runner.events.count(r4.WITNESSED), 61)
            self.assertGreater(runner.events.index(r4.PER), max(i for i, e in enumerate(runner.events) if e == r4.CONTROL))
            folder = self.root / f"factual_{m}"
            locs = list(read_rows(folder / "locations.jsonl"))
            self.assertEqual(len(locs), 8*30)
            self.assertTrue(all(r["repeat"] for r in locs if r["method"] in (r4.WITNESSED, r4.SMOOTH, r4.CONTROL)))
            self.assertEqual({r["edit_time_s"] for r in read_rows(folder / "edits.jsonl")}, {1., 2.})
            runner.events.clear()
            self.assertEqual(r4.run_confirm_model(runner, m, self.root, {}), data[m])
            self.assertFalse(runner.events)
        data[r4.R4_MODELS[0]]["rows"].reverse()
        self.assertTrue(assess(manifest, data)["passed"])
        with patch("run_phase0_smoke.load_model", side_effect=AssertionError("CPU 阶段不得加载模型")):
            for mode in ("pair_r4", "report"):
                self.assertEqual(cli.main(["--mode", mode, "--output-dir", str(self.root)]), 0)
        state = assets.read_json(self.root / "confirm_r4_summary.json")
        self.assertEqual(state["gates"], {f"G{i}": True for i in range(1, 6)})
        self.assertEqual(state["precision"]["saved"], 60)
        self.assertEqual(state["tables"][MACRO][r4.WITNESSED]["end_to_end_p95"], 6.25)
        markdown = (self.root / "confirm_r4_report_zh.md").read_text()
        self.assertIn("精确二项", markdown)
        self.assertIn("60/60", markdown)
        self.assertIn("旧样本回归", markdown)

    def test_gates_fail_and_pair_validation(self):
        manifest, data = self.confirm()
        data = deepcopy(data)
        for row in data[r4.R4_MODELS[0]]["rows"]:
            row["metrics"][r4.WITNESSED].update({"Loc-Reg": 1., "H-Score": .1})
            row["methods"][r4.W_REBUILT] = 0
            row["hot_s"][r4.WITNESSED] = 5.01
        state = assess(manifest, data)
        self.assertEqual(state["gates"], {f"G{i}": False for i in range(1, 6)})
        self.assertEqual((state["precision"]["saved"], state["precision"]["harmed"]), (30, 30))
        row = data[r4.R4_MODELS[0]]["rows"][0]
        row["subject"] = "异名"
        with self.assertRaisesRegex(ValueError, "主体"):
            assess(manifest, data)

    def test_strict_primary_bounds_and_zero_veto(self):
        manifest, data = self.confirm()
        for group in data.values():
            for r in group["rows"]:
                r["metrics"][r4.WITNESSED]["H-Score"] = 0.
                r["metrics"][r4.SMOOTH]["H-Score"] = .02
        state = assess(manifest, data)
        self.assertFalse(state["gates"]["G1"])
        self.assertTrue(state["gates"]["G2"])
        for group in data.values():
            for r in group["rows"]:
                r["methods"][r4.WITNESSED] = r["methods"][r4.SMOOTH]
                r["metrics"][r4.WITNESSED] = r["metrics"][r4.SMOOTH]
                r["witness"].update(veto_triggered=False, veto_from=None, veto_to=None)
        state = assess(manifest, data)
        self.assertFalse(state["gates"]["G1"] or state["gates"]["G3"])
        self.assertEqual(state["audit"], [])
        self.assertIsNone(state["precision"]["ci_95"])

    def test_swap_and_latency_inclusive_thresholds(self):
        manifest, data = self.confirm()
        rows = data[r4.R4_MODELS[0]]["rows"]
        rows[0]["methods"].update({r4.W_REBUILT: 0, r4.S_REBUILT: 1})
        for row in rows:
            row["hot_s"][r4.WITNESSED] = 5.
        gates = assess(manifest, data)["gates"]
        self.assertTrue(gates["G4"] and gates["G5"])
        rows[0]["methods"][r4.S_REBUILT] = 0
        self.assertFalse(assess(manifest, data)["gates"]["G4"])

    def test_bootstrap_and_precision(self):
        blocks = {"a": [1., -1.], "b": [-1., 1.]}
        self.assertEqual(paired_subject_bootstrap(blocks), dict(estimate=0., upper_95=0., lower_95=0., ci_95=[0., 0.]))
        a = paired_subject_bootstrap({"a": [0., 2.], "b": [2., 4.]})
        self.assertEqual(a["estimate"], 2.)
        self.assertEqual(a["ci_95"], [1., 3.])
        self.assertEqual(a, paired_subject_bootstrap({"a": 1., "b": 3.}))
        self.assertIsNone(clopper_pearson(0, 0))
        self.assertAlmostEqual(clopper_pearson(1, 1)[0], .025)
        self.assertAlmostEqual(clopper_pearson(0, 1)[1], .975)
        self.assertAlmostEqual(clopper_pearson(5, 10)[0], .1870860284)
        with self.assertRaises(ValueError):
            paired_subject_bootstrap({"a": [1., float("nan")]})

    def test_regression_readonly_archive_and_missing_layers(self):
        model = r4.R4_MODELS[0]
        runner = self.runners[model]
        history = self.root / "results/phase2_r3" / f"factual_{model}"
        history.mkdir(parents=True)
        requests = {r.id: asdict(r) for r in self.pool[:12]}
        write_json(history / "baseline.json", dict(case_ids=list(requests), requests=requests))
        locs = Journal(history / "locations.jsonl", "case_id", "method")
        edits = Journal(history / "edits.jsonl", "case_id", "layer")
        for req in self.pool[:12]:
            locs.put(dict(case_id=req.id, method=r4.SMOOTH, selected_layers=[0]))
            edits.put(dict(case_id=req.id, layer=0, **runner._layer_edit(req, 0)))
        original = {p: p.read_bytes() for p in history.iterdir()}
        output = self.root / "r4"
        self.mock(assets, "ROOT", new=self.root)
        self.mock(r4, "_build_caches", return_value={})
        self.mock(r4, "_locator", return_value=None)
        runner.events.clear()
        data = r4.run_regress_r3(runner, model, output, {})
        self.assertEqual(data["checks"]["smooth_reproduced"], 12)
        self.assertEqual(data["checks"]["bank_agreement"], 12)
        self.assertEqual(runner.events.count("编辑"), 12)
        self.assertEqual({p: p.read_bytes() for p in history.iterdir()}, original)
        runner.events.clear()
        self.assertEqual(r4.run_regress_r3(runner, model, output, {}), data)
        self.assertFalse(runner.events)
