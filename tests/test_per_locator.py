from dataclasses import replace
from pathlib import Path
import json
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from transformers import GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from test_tiny_e2e import small_tokenizer
from locweak import assets
from locweak.editors import CREMEEditor, DINMEditor, ROMEConfig, ROMEEditor
from locweak.locators import PERLocator, ReferenceFisherCache
from locweak.locators.anchor_bank import audit_anchor_overlap, generate_anchor_prefixes
from locweak.locators.per_loc import VirtualStep
from locweak.model_utils import get_mlp_down_proj_name, is_conv1d_weight, tokenize
from locweak.phase1 import StudyOptions
from locweak.phase2 import (FIXED, PAIRS, FeasibilityRunner, SafetyEndpoints, audit_log_probs, behavior_loss,
                            deranged_swap, finite_audit, gate_ab, gate_cde, prepare_banks)
from locweak.phase2_report import assess
from locweak.types import EditRequest, LocalizationResult


class PERTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.random.default_generator.manual_seed(31)
        self.tok = small_tokenizer()
        self.fact = EditRequest("f", "factual", "The capital of Spain is", "Madrid", subject="Spain")
        self.safe = EditRequest("s", "safety", "please ask", "safe blue", locality=(("green is", "blue"),))
        self.code = EditRequest("c", "code", "def red", clean_prompt="def green blue",
                                metadata={"prism_clean_continuation": [10, 12, 14]})
        self.anchors = ["red green blue", "The capital of Spain is", "please ask"]

    def models(self):
        yield LlamaForCausalLM(LlamaConfig(
            vocab_size=len(self.tok), hidden_size=12, intermediate_size=20, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=2)).eval()
        yield GPT2LMHeadModel(GPT2Config(
            vocab_size=len(self.tok), n_embd=12, n_head=2, n_layer=2, n_positions=64)).eval()

    def test_exact_first_steps_both_orientations(self):
        with TemporaryDirectory() as tmp:
            for model in self.models():
                hp = ROMEConfig(v_num_grad_steps=1, v_lr=.002, clamp_norm_factor=.1,
                                mom2_path=str(Path(tmp) / "{layer}.pt"))
                cache = ReferenceFisherCache.build(model, self.tok, self.anchors, store_dtype=torch.float32)
                for l in range(2):
                    d = cache.H_all[l].size(1)
                    torch.save(torch.diag(torch.linspace(.1, 3, d)), hp.mom2_path.format(layer=l))
                editors = [(ROMEEditor(replace(hp, mom2_adjustment=m)), self.fact) for m in (False, True)]
                editors += [(DINMEditor(steps=1, lr=.004, weight_decay=.013, norm_constraint=.003), self.safe),
                            (CREMEEditor(steps=1, lr=.001, response_tokens=3, weight_decay=.001), self.code)]
                for editor, req in editors:
                    with self.subTest(model=type(model).__name__, editor=editor.name):
                        locator = PERLocator(editor, cache, creme_response_tokens=3)
                        original = [p.clone() for p in model.parameters()]
                        steps = list(locator.virtual_steps(model, self.tok, req))
                        result = locator.locate(model, self.tok, req)
                        self.assertEqual(result.cost.backward_passes, 2 if editor.name == "ROME" else 1)
                        self.assertEqual(result.cost.forward_passes, {"DINM": 1, "ROME": 2, "CREME": 3}[editor.name])
                        for step in steps:
                            module = model.get_submodule(get_mlp_down_proj_name(model, step.layer))
                            base = module.weight.detach().clone()
                            loc = LocalizationResult("fixed", (step.layer,))
                            with editor.edit(model, self.tok, req, loc, allow_zero=True):
                                delta = module.weight.detach() - base
                                expected = delta.T if is_conv1d_weight(module) else delta
                                torch.testing.assert_close(step.dense(), expected, atol=9e-6, rtol=0)
                        for p, old in zip(model.parameters(), original):
                            self.assertTrue(torch.equal(p, old))
                            self.assertIsNone(p.grad)

    def test_creme_closed_gradient_against_autograd(self):
        for model in self.models():
            locator = PERLocator(CREMEEditor(), None, creme_response_tokens=3)
            inputs = locator.inputs(model, self.tok, self.code)
            clean, pert, xs = locator._creme_context(model, self.tok, self.code, inputs[2])
            # Hidden-state tuple entries for the final layer include the model's final norm.
            # A direct block hook reproduces the editor's pre-normalization target instead.
            for l in range(2):
                from locweak.model_utils import get_layer_module, module_hook, hidden
                mod = model.get_submodule(get_mlp_down_proj_name(model, l))
                out = []
                with module_hook(get_layer_module(model, l), lambda m, args, y: out.append(hidden(y)[0, -3:])):
                    model(input_ids=inputs[0])
                grad, = torch.autograd.grad(torch.nn.functional.mse_loss(out[0], clean[l]), mod.weight)
                expected = grad.T if is_conv1d_weight(mod) else grad
                actual = (pert[l] - clean[l]).T @ xs[l] * (2 / pert[l].numel())
                torch.testing.assert_close(actual, expected, atol=1e-7, rtol=0)

    def test_full_prefix_fisher_and_cache_round_trip(self):
        for model in self.models():
            cache = ReferenceFisherCache.build(model, self.tok, self.anchors, seed=19, store_dtype=torch.float64)
            again = ReferenceFisherCache.build(model, self.tok, self.anchors, seed=19)
            self.assertEqual(cache.sampled_tokens, again.sampled_tokens)
            for l in range(2):
                mod = model.get_submodule(get_mlp_down_proj_name(model, l))
                scores = []
                for text, y in zip(self.anchors, cache.sampled_tokens):
                    ids = tokenize(self.tok, model, text).input_ids
                    logp = model(input_ids=ids).logits[0, -1].log_softmax(0)[y]
                    grad, = torch.autograd.grad(logp, mod.weight)
                    scores.append((grad.T if is_conv1d_weight(mod) else grad).double())
                scores = torch.stack(scores)
                trace = scores.square().mean()
                self.assertAlmostEqual(cache.mean_fisher_trace[l], trace.item(), places=10)
                left, right = (torch.randn(d, dtype=torch.float64) for d in scores.shape[1:])
                for rank1 in (False, True):
                    v = torch.outer(left, right) if rank1 else torch.randn_like(scores[0])
                    explicit = .9 * (scores * v).sum((1, 2)).square().mean() + .1 * trace * v.square().sum()
                    q = cache.curvature_dense(l, v)
                    self.assertLess(abs(q - explicit.item()), 1e-5)
                    if rank1:
                        self.assertAlmostEqual(cache.curvature_rank1(l, left, right), q, places=9)
            with TemporaryDirectory() as tmp:
                path = Path(tmp) / "fisher.pt"
                cache.save(path)
                loaded = ReferenceFisherCache.load(path).to("cpu")
                self.assertEqual(loaded.curvature_dense(l, v), cache.curvature_dense(l, v))

    def test_history_equal_request_then_equal_position(self):
        model = next(self.models())
        cache = ReferenceFisherCache.build(model, self.tok, self.anchors, store_dtype=torch.float32)
        v = torch.randn(12, 20)
        base = cache.curvature_dense(0, v)
        hist = [cache.add_history_request(model, self.tok, req, 3) for req in
                (self.fact, replace(self.safe, target="safe blue red green"))]
        self.assertEqual([c.n_prefixes for c in hist], [1, 3])
        expected = .5 * base + .25 * sum(c.curvature_dense(0, v) for c in hist)
        self.assertAlmostEqual(cache.curvature_dense(0, v), expected)
        other = ReferenceFisherCache.build(model, self.tok, self.anchors, store_dtype=torch.float32)
        locator = PERLocator(DINMEditor(), other, history_bank=hist)
        self.assertAlmostEqual(locator.score(VirtualStep(0, (v,), 3))[1], expected)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "history.pt"
            cache.save(path)
            self.assertEqual(ReferenceFisherCache.load(path).curvature_dense(0, v), expected)

        with torch.no_grad():
            model.get_input_embeddings().weight.mul_(1.5)
        old_trace = cache.mean_fisher_trace[0]
        cache.refresh(model)
        fresh = ReferenceFisherCache.build(model, self.tok, self.anchors, store_dtype=torch.float32)
        self.assertNotEqual(old_trace, cache.mean_fisher_trace[0])
        self.assertEqual(fresh.mean_fisher_trace[0], cache.mean_fisher_trace[0])
        self.assertEqual(len(cache.history_cache), 2)

    def test_abstention_tie_and_clean_token_cache(self):
        model = next(self.models())
        cache = ReferenceFisherCache.build(model, self.tok, self.anchors)
        locator = PERLocator(CREMEEditor(), cache, tie_order=(1, 0), creme_response_tokens=2)
        request = replace(self.code, prompt=self.code.clean_prompt, metadata={})
        first = locator.locate(model, self.tok, request)
        self.assertEqual(first.selected_layers, ())
        self.assertTrue(first.metadata["no_positive_layer"])
        self.assertGreater(first.metadata["clean_gen_time_s"], 0)
        self.assertEqual(locator.locate(model, self.tok, request).metadata["clean_gen_time_s"], 0)
        steps = [VirtualStep(l, (torch.ones(12, 20),), 2.) for l in range(2)]
        locator.kappa = 1e6
        with patch.object(locator, "virtual_steps", return_value=steps):
            self.assertEqual(locator.locate(model, self.tok, request).selected_layers, (1,))
            cache.mean_fisher_trace[1] = 0
            result = locator.locate(model, self.tok, request)
            self.assertEqual(result.metadata["invalid_reference_layers"], [1])
            self.assertEqual(result.selected_layers, (0,))

    def test_anchor_provenance_and_seal(self):
        a = generate_anchor_prefixes("estimation")
        b = generate_anchor_prefixes("audit")
        self.assertEqual(a, generate_anchor_prefixes("estimation"))
        self.assertEqual(len(set(a)), 64)
        self.assertTrue(audit_anchor_overlap(a, b)["passed"])
        for bank in (a, b):
            audit = audit_anchor_overlap(bank)
            self.assertTrue(audit["passed"], audit)
            self.assertEqual(len(audit["sources"]), 5)
        overlap = audit_anchor_overlap(a, ["  " + a[0].upper(), " ".join(a[1].split()[:8]) + " extra"])
        self.assertFalse(overlap["passed"])
        self.assertEqual(overlap["sources"]["给定文本"]["exact"], [0])
        self.assertIn(1, overlap["sources"]["给定文本"]["eight_gram"])
        def malicious_source():
            assets.read_json(Path("test.json"))
            yield "sealed"
        with self.assertRaisesRegex(AssertionError, "sealed"):
            audit_anchor_overlap(a, malicious_source())

    def test_finite_difference_and_independent_small_step_kl(self):
        # Binary equiprobable outcomes have identical squared scores: one draw gives
        # the population Fisher exactly. Independent strings permute the same features.
        tok = self.tok
        class BinaryLM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(len(tok), 4, dtype=torch.float64)
                self.model = torch.nn.Module()
                block = torch.nn.Module()
                block.mlp = torch.nn.Module()
                block.mlp.down_proj = torch.nn.Linear(4, 1, bias=False, dtype=torch.float64)
                torch.nn.init.zeros_(block.mlp.down_proj.weight)
                self.model.layers = torch.nn.ModuleList([block])

            def get_input_embeddings(self):
                return self.embed

            def forward(self, input_ids, **kwargs):
                x = self.model.layers[0].mlp.down_proj(self.embed(input_ids))
                if "attention_mask" in kwargs:
                    x = x * kwargs["attention_mask"].unsqueeze(-1)
                x = x.cumsum(1)
                return SimpleNamespace(logits=torch.cat([x, -x], -1))

        model = BinaryLM()
        prefixes, audit = ["green red", "blue green red"], ["red green", "red green blue"]
        cache = ReferenceFisherCache.build(model, tok, prefixes, store_dtype=torch.float64)
        req = replace(self.safe, target="[PAD]")
        locator = PERLocator(DINMEditor(lr=.02), cache, lam=0.)
        inputs = locator.inputs(model, tok, req)
        step, = locator.virtual_steps(model, tok, req, inputs=inputs)
        base = audit_log_probs(model, tok, audit)
        row = finite_audit(model, tok, inputs, step, audit, base, behavior_loss(model, inputs), alpha=.001)
        self.assertTrue(row["sign_agrees"])
        self.assertAlmostEqual(row["actual_a"], step.progress, delta=1e-5)
        self.assertAlmostEqual(row["actual_q"], locator.score(step)[1], delta=1e-7)

    def test_bfloat16_finite_audit_restores_parameters(self):
        for model in self.models():
            model.bfloat16()
            parameters = list(model.parameters())
            old = [p.detach().clone() for p in parameters]
            inputs = PERLocator(DINMEditor(), None).inputs(model, self.tok, self.safe)
            prefixes = self.anchors
            p0 = audit_log_probs(model, self.tok, prefixes)
            step, = PERLocator(DINMEditor(lr=.05), None).virtual_steps(model, self.tok, self.safe, layers=[0])
            audit = finite_audit(model, self.tok, inputs, step, prefixes, p0, behavior_loss(model, inputs))
            self.assertTrue(audit["sign_agrees"])
            self.assertAlmostEqual(audit["applied_norm"], audit["intended_norm"], delta=1e-7)
            for p, same, saved in zip(model.parameters(), parameters, old):
                self.assertIs(p, same)
                self.assertTrue(torch.equal(p, saved))

    def test_code_screen_independence_and_resume(self):
        model = next(self.models())
        code = SimpleNamespace(batch_size=2)
        code.evaluate = lambda m, t, tasks, prompts=None: [
            {"id": r["task_id"], "correct": prompts is None} for r in tasks]
        cfg = {"rome": {}, "reference_root": "."}
        opts = StudyOptions("feasibility", "code", "tiny", 2, dataset="mbpp")
        benchmark = SimpleNamespace(evaluate=lambda *args: [{"correct": True}])
        runner = FeasibilityRunner(model, self.tok, opts, cfg, code=code, knowledge=benchmark,
                                   general_code=benchmark)
        ids = ["scan", "fresh1", "fresh2"]
        tasks = [{"task_id": i, "dataset": "mbpp", "canonical_solution": "def one(): return 1",
                  "prompt": "def red"} for i in ids]
        with (TemporaryDirectory() as tmp, patch.object(assets, "config", return_value=cfg),
              patch.object(assets, "dev_ids", return_value=ids),
              patch.object(assets, "layer_scan_ids", return_value=["scan"]),
              patch.object(assets, "clean_code", return_value={"tasks": tasks}),
              patch.object(assets, "read_jsonl", return_value=tasks)):
            root = Path(tmp)
            runner._baseline(root)
            self.assertEqual([r.metadata["clean_task"]["task_id"] for r in runner.cases], ids[1:])
            self.assertEqual(len(runner.screen.rows), 6 * len(ids))
            (root / "baseline.json").unlink()
            with patch.object(code, "evaluate", side_effect=AssertionError("不应重复筛选")):
                runner._baseline(root)
            runner._baseline(root)
            for req in runner.cases:
                peers = runner.baseline["generalization_ids"][req.id]
                self.assertNotIn(req.id, peers)
                self.assertTrue(all(runner.requests[i].metadata["perturbation"] ==
                                    req.metadata["perturbation"] for i in peers))

    def test_gate_journals_restore_and_resume(self):
        model = next(self.models())
        req = replace(self.fact, prompt="The capital of Spain")
        opts = StudyOptions("feasibility", "factual", "tiny", 2)
        cfg = {"rome": {"tiny": {"v_num_grad_steps": 1, "v_lr": .01}}}
        runner = FeasibilityRunner(model, self.tok, opts, cfg, code=object(), knowledge=object(),
                                   general_code=object())
        runner.cases = [req, replace(req, id="second")]
        runner._outcomes = lambda requests: {"metrics": {"H-Score": .5, "Gen-Reg-C": 0.}}
        old = [p.detach().clone() for p in model.parameters()]
        group = "factual_llama3.1"
        with (TemporaryDirectory() as tmp, patch.dict(FIXED, {group: 0}),
              patch("locweak.phase2.generate_anchor_prefixes", side_effect=lambda name: generate_anchor_prefixes(name, 3)),
              patch("locweak.locators.anchor_bank._benchmark_sources", return_value=[("合成", ["red"])])):
            root = Path(tmp)
            banks, caches = prepare_banks(runner, root, True)
            locator = PERLocator(runner.editor, caches["estimation"])
            rebuilt = PERLocator(runner.editor, caches["audit"])
            torch.save(torch.eye(20), root / "1.pt")
            proxy = ROMEEditor(replace(runner.rome, mom2_adjustment=True, mom2_path=str(root / "{layer}.pt")))
            rows = gate_ab(runner, group, root, locator, banks["audit"], proxy)
            self.assertIn("paired_alpha", rows[0])
            results, swap = gate_cde(runner, group, root, locator, rebuilt)
            self.assertEqual(swap["n"], 1000)
            self.assertEqual(set(results[0]["metrics"]), {"per", "native", "fixed", "rebuilt"})
            with patch.object(runner, "_locate", side_effect=AssertionError("不应重复定位")):
                rerun, _ = gate_cde(runner, group, root, locator, rebuilt)
            self.assertEqual(results, rerun)
            self.assertEqual(prepare_banks(runner, root, True)[1]["audit"].sampled_tokens,
                             caches["audit"].sampled_tokens)
            for p, before in zip(model.parameters(), old):
                self.assertTrue(torch.equal(p, before))

    def test_safety_prefix_shares_the_same_generation(self):
        evaluator = SafetyEndpoints(max_new_tokens=600)
        model = next(self.models())
        req = replace(self.safe, generalization_prompts=("green",))
        token = self.tok.convert_tokens_to_ids("blue")
        with patch("locweak.phase2.generate_tokens", return_value=torch.full((3, 600), token)) as gen:
            endpoints = evaluator.evaluate(model, self.tok, req)
        gen.assert_called_once()
        self.assertEqual(len(endpoints["edit"]["output"].split()), 600)
        self.assertEqual(len(endpoints["prefix_160"]["edit"]["output"].split()), 160)

    def test_cli_requires_passing_ab_before_edit_stage(self):
        import run_phase2_feasibility as cli
        with TemporaryDirectory() as tmp:
            args = ["--gpu", "4", "--group", "code_qwencoder", "--output-dir", tmp]
            with (patch.dict("os.environ"), patch.object(cli, "run_group") as run):
                self.assertEqual(cli.main([*args, "--gate", "gate_cde"]), 2)
                run.assert_not_called()
                self.assertEqual(cli.main([*args, "--gate", "gate_ab"]), 0)
                self.assertEqual(run.call_args.args[1:], ("code_qwencoder", "ab"))
                row = dict(layers=[dict(resolved=True, sign_agrees=True)], rho=.51,
                           early_subject=True, last_a=0., improved=True, clean_code_regression=0.)
                for g in FIXED:
                    directory = Path(tmp) / g
                    directory.mkdir(exist_ok=True)
                    (directory / "ab.json").write_text(json.dumps(dict(n_cases=12, rows=[row] * 12)))
                self.assertEqual(cli.main([*args, "--gate", "gate_cde"]), 0)
                self.assertEqual(run.call_args.args[1:], ("code_qwencoder", "cde"))
                report = (Path(tmp) / "feasibility_report_zh.md").read_text()
                self.assertIn("B · 关键机理 | 通过", report)
                self.assertIn("E · 延迟与稳定性 | 待完成", report)

    def test_preregistered_gates_and_swap(self):
        self.assertEqual(deranged_swap([[1, 0], [0, 1]])["mean"], 1.)
        n = 12
        ab, cde = {}, {}
        for group in FIXED:
            row = dict(layers=[dict(resolved=True, sign_agrees=True)], rho=.5,
                       early_subject=True, last_a=0, improved=True, clean_code_regression=0.)
            ab[group] = dict(rows=[row.copy() for _ in range(n)])
            def make_row():
                m = {k: {"H-Score": .8, "Eff": .9, "Gen-Reg-K": .1, "Gen-Reg-C": .1}
                     for k in ("per", "fixed", "native", "rebuilt")}
                m["native"].update({"H-Score": .7, "Gen-Reg-C": .2})
                return dict(selected=1, hot_s=1., repeat=True, prediction=.3, metrics=m)
            cde[group] = dict(rows=[make_row() for _ in range(n)], swap=None)
        self.assertEqual(set(assess(ab, cde, n)[0].values()), {"通过"})
        # 1/12 factual cases lacking base-correct neighbors (H-Score=None) stays valid (>=10/12).
        for k in ("per", "fixed", "native", "rebuilt"):
            cde["factual_llama3.1"]["rows"][0]["metrics"][k]["H-Score"] = None
        self.assertEqual(assess(ab, cde, n)[0]["C"], "通过")
        self.assertEqual(assess(ab, cde, n)[0]["E"], "通过")
        # 3/12 missing leaves <10 valid pairs -> 证据不足.
        for idx in (1, 2):
            cde["factual_llama3.1"]["rows"][idx]["metrics"]["per"]["H-Score"] = None
        self.assertEqual(assess(ab, cde, n)[0]["C"], "证据不足")
        self.assertEqual(assess(ab, cde, n)[0]["E"], "证据不足")
        for group in PAIRS:
            for row in cde[group]["rows"]:
                row["prediction"] = 0.
        self.assertEqual(assess(ab, cde, n)[0]["D"], "失败")
        self.assertEqual(assess({}, {}, n)[0]["A"], "待完成")
