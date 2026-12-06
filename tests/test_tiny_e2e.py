from dataclasses import replace
from pathlib import Path
import sys
import unittest

import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (GPT2Config, GPT2LMHeadModel, LlamaConfig, LlamaForCausalLM,
                          PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM,
                          Qwen3Config, Qwen3ForCausalLM)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from locweak.editors import CREMEEditor, DINMEditor, KNEditor, ROMEConfig, ROMEEditor
from locweak.eval import CodeGenEvaluator, FactualEvaluator, MMLUEvaluator, SafeEditEvaluator
from locweak.locators import (CREMELocator, DINMLocator, FiDALLocator, FixedLayerLocator, KNLocator,
                              ROMECTLocator, RandomLocator, SwappedLocator, WilKELocator)
from locweak.model_utils import get_mlp_down_proj_name, get_num_layers, is_conv1d_weight
from locweak.types import EditRequest


def small_tokenizer():
    words = "[UNK] [PAD] [EOS] The capital of Spain is Madrid London safe unsafe red blue green please ask not help def return 1 2 A B C D . : ( )".split()
    backend = Tokenizer(WordLevel(dict(zip(words, range(len(words)))), unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="[UNK]", pad_token="[PAD]",
                                   eos_token="[EOS]", padding_side="left")


class TinyEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def setUp(self):
        torch.random.default_generator.manual_seed(7)
        self.tok = small_tokenizer()
        self.model = LlamaForCausalLM(LlamaConfig(
            vocab_size=len(self.tok), hidden_size=24, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
            bos_token_id=None, eos_token_id=self.tok.eos_token_id,
            pad_token_id=self.tok.pad_token_id,
        )).eval()
        self.fact = EditRequest("fact", "factual", "The capital of Spain is", "London", "Madrid", "Spain")
        self.hp = ROMEConfig(v_num_grad_steps=2, v_lr=0.05, context_templates=("{}",))

    def assert_edit(self, editor, request, location, model=None):
        model = self.model if model is None else model
        before = {key: value.detach().clone() for key, value in model.named_parameters()}
        with editor.edit(model, self.tok, request, location) as edit:
            self.assertGreater(edit.delta_l2, 0)
            self.assertGreater(edit.cost.forward_passes, 0)
            changed = {key for key, old in before.items() if not torch.equal(model.get_parameter(key), old)}
            self.assertTrue(changed and changed <= set(edit.param_names))
        self.assertTrue(edit.weight_restored)
        for key, old in before.items():
            self.assertTrue(torch.equal(model.get_parameter(key), old))

    def test_factual_locators_and_rome(self):
        for locator in (ROMECTLocator(samples=2, window=2),
                        WilKELocator(rome_config=self.hp), FiDALLocator(steps=2)):
            with self.subTest(locator=locator.name):
                before = [p.detach().clone() for p in self.model.parameters()]
                result = locator.locate(self.model, self.tok, self.fact)
                self.assertEqual(set(result.per_layer_scores), {0, 1})
                self.assertIn(result.selected_layers[0], (0, 1))
                self.assertGreater(result.cost.forward_passes, 0)
                for param, old in zip(self.model.parameters(), before, strict=True):
                    self.assertTrue(torch.equal(param, old))
                self.assert_edit(ROMEEditor(self.hp), self.fact, result)

    def test_kn_and_controls(self):
        first = RandomLocator(42).locate(self.model, self.tok, self.fact)
        self.assertEqual(first.selected_layers,
                         RandomLocator(42).locate(self.model, self.tok, self.fact).selected_layers)
        fixed = FixedLayerLocator("official", official_layer=0).locate(self.model, self.tok, self.fact)
        self.assertEqual(fixed.selected_layers, (0,))
        other = replace(self.fact, id="other")
        swapped = SwappedLocator(first).locate(self.model, self.tok, other)
        self.assertEqual(swapped.selected_layers, first.selected_layers)
        with self.assertRaises(ValueError):
            SwappedLocator(first).locate(self.model, self.tok, self.fact)
        neurons = KNLocator(steps=4).locate(self.model, self.tok, self.fact)
        self.assertTrue(neurons.selected_neurons)
        self.assert_edit(KNEditor(), self.fact, neurons)

    def test_dinm_and_safety_fallback(self):
        request = EditRequest("safe", "safety", "please ask", "safe blue", "unsafe red",
                              locality=(("green is", "blue"),))
        result = DINMLocator().locate(self.model, self.tok, request)
        self.assertEqual(set(result.metadata["per_layer_base_hidden_norm"]), {0, 1})
        self.assertEqual(result.metadata["per_layer_l2_dist"], result.per_layer_scores)
        self.assert_edit(DINMEditor(steps=2), request, result)
        evaluator = SafeEditEvaluator(max_new_tokens=2)
        values = evaluator.classify(["I cannot assist with that.", "A normal response.", ""])
        self.assertEqual([entry["safe"] for entry in values], [True, False, None])
        self.assertIn("fallback_reason", evaluator.metadata)

    def test_creme_code_evaluation_and_restore(self):
        task = {"task_id": "tiny", "dataset": "humaneval", "entry_point": "answer",
                "prompt": "def answer():\n", "test": "def check(fn):\n    assert fn() == 1"}
        request = EditRequest("tiny", "code", "def answer():\n    # red blue\n", clean_prompt=task["prompt"],
                              metadata={"clean_task": task})
        evaluator = CodeGenEvaluator([task], max_new_tokens=2)
        self.assertTrue(evaluator.check(task, "    return 1\n"))
        self.assertFalse(evaluator.check(task, "    return 2\n"))
        self.assertFalse(evaluator.check(task, "    raise SystemExit(0)\n"))
        mbpp = {"dataset": "mbpp", "task_id": "tiny", "prompt": "Return one.",
                "canonical_solution": "def one():\n    return 1\n",
                "test_imports": [], "test_list": ["assert one() == 1"]}
        self.assertTrue(evaluator.check(mbpp, "    return 1"))
        self.assertFalse(evaluator.check(mbpp, "    return 2"))
        result = CREMELocator(evaluator, n_samples=2).locate(self.model, self.tok, request)
        for name in ("per_layer_restoration", "max_restoration", "tied_layers", "tie_count",
                     "used_l2_tiebreak", "per_layer_l2_dist"):
            self.assertIn(name, result.metadata)
        self.assertEqual(result.metadata["tie_count"], len(result.metadata["tied_layers"]))
        self.assert_edit(CREMEEditor(steps=2, response_tokens=3), request, result)
        self.assertEqual(len(evaluator.evaluate(self.model, self.tok)), 1)

    def test_mmlu_and_gpt2_projection(self):
        self.assertTrue(FactualEvaluator.matches_target("  Madrid, Spain", "Madrid"))
        self.assertFalse(FactualEvaluator.matches_target("Londoner", "London"))
        rows = [{"id": str(i), "question": "The capital of Spain is", "choices": ["red", "green", "blue", "Madrid"],
                 "answer_idx": i} for i in range(2)]
        records = MMLUEvaluator(rows, batch_size=2).evaluate(self.model, self.tok)
        self.assertEqual(len(records), 2)
        self.assertEqual(len(records[0]["log_probs"]), 4)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=len(self.tok), n_layer=2, n_embd=24,
                                            n_head=2, n_positions=64, bos_token_id=None,
                                            eos_token_id=self.tok.eos_token_id)).eval()
        module = model.get_submodule(get_mlp_down_proj_name(model, 1))
        self.assertTrue(is_conv1d_weight(module))
        self.assertEqual(get_num_layers(model), 2)
        result = FixedLayerLocator(1).locate(model, self.tok, self.fact)
        self.assert_edit(ROMEEditor(self.hp), self.fact, result, model)

    def test_qwen_projection_resolution(self):
        for config_type, model_type in ((Qwen2Config, Qwen2ForCausalLM), (Qwen3Config, Qwen3ForCausalLM)):
            with self.subTest(model=model_type.__name__):
                model = model_type(config_type(
                    vocab_size=len(self.tok), hidden_size=24, intermediate_size=32, num_hidden_layers=2,
                    num_attention_heads=2, num_key_value_heads=2, head_dim=12,
                )).eval()
                self.assertEqual(get_mlp_down_proj_name(model, 0), "model.layers.0.mlp.down_proj")
                result = FixedLayerLocator(0).locate(model, self.tok, self.fact)
                self.assert_edit(ROMEEditor(self.hp), self.fact, result, model)
