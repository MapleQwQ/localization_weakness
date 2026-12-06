import sys
from pathlib import Path
import unittest

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from locweak.weight_guard import WeightGuard


class WeightGuardTests(unittest.TestCase):
    def test_restores_same_dtype_signed_zero_and_reports_actual_delta(self):
        model = torch.nn.Linear(2, 1, bias=False, dtype=torch.bfloat16)
        with torch.no_grad():
            model.weight.copy_(torch.tensor([[-0.0, 1.0]]))
        old = model.weight.detach().clone()
        with WeightGuard(model, ["weight"]) as guard, torch.no_grad():
            model.weight.fill_(2.0)
        self.assertTrue(guard.weight_restored)
        self.assertAlmostEqual(guard.delta_l2, 5**0.5)
        self.assertTrue(torch.equal(model.weight, old))
        self.assertTrue(torch.signbit(model.weight[0, 0]))

    def test_restores_after_exception(self):
        model = torch.nn.Linear(3, 2)
        before = {key: value.detach().clone() for key, value in model.named_parameters()}
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with WeightGuard(model, before) as guard, torch.no_grad():
                model.weight.add_(1)
                model.bias.sub_(1)
                raise RuntimeError("abort")
        self.assertTrue(guard.weight_restored)
        for key, value in before.items():
            self.assertTrue(torch.equal(model.get_parameter(key), value))

    def test_rejects_noop_and_nonfinite_edit(self):
        model = torch.nn.Linear(1, 1)
        old = model.weight.clone()
        with self.assertRaisesRegex(AssertionError, "nonzero edit"):
            with WeightGuard(model, ["weight"]):
                pass
        with self.assertRaisesRegex(AssertionError, "nonzero edit"):
            with WeightGuard(model, ["weight"]), torch.no_grad():
                model.weight.fill_(float("inf"))
        self.assertTrue(torch.equal(model.weight, old))

    def test_resolves_float64_delta(self):
        model = torch.nn.Linear(1, 1, dtype=torch.float64)
        with torch.no_grad():
            model.weight.fill_(1.0)
        with WeightGuard(model, ["weight"]) as guard, torch.no_grad():
            model.weight.add_(1e-10)
        self.assertGreater(guard.delta_l2, 0)
        self.assertTrue(guard.weight_restored)
