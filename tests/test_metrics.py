import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from locweak.metrics import (
    compute_agreement_rate, compute_avoidable_damage, compute_cost_ratio, compute_delta_swap,
    compute_diagnostics, compute_edit_metrics, compute_h_score, compute_recovery,
    compute_regression_rate, compute_spearman_rho, compute_top_k_hit,
)


class MetricsTests(unittest.TestCase):
    def test_regression_uses_only_baseline_passes(self):
        self.assertEqual(compute_regression_rate([1, 1, 0], [0, 1, 1]), 0.5)
        self.assertIsNone(compute_regression_rate([0, 0], [1, 0]))
        with self.assertRaises(ValueError):
            compute_regression_rate([True], [])

    def test_harmonic_score_and_missing_values(self):
        self.assertAlmostEqual(compute_h_score(1.2, 0.5, 0, 0.5), 4 / 6)
        self.assertEqual(compute_h_score(-0.1, 1, 0, 0), 0)
        self.assertIsNone(compute_h_score(1, 1, None, 0))
        metrics = compute_edit_metrics(1, 0.5, ([1], [1]), ([1], [0]), ([1], [1]))
        self.assertEqual(metrics.as_columns()["Gen-Reg"], 0.5)
        self.assertAlmostEqual(metrics.h_score, 4 / 6)

    def test_diagnostics(self):
        self.assertAlmostEqual(compute_spearman_rho({0: 1, 1: 2, 2: 3}, {0: 3, 1: 2, 2: 1}), -1)
        self.assertIsNone(compute_spearman_rho([1, 1], [1, 2]))
        self.assertTrue(compute_top_k_hit(1, {0: 0.7, 1: 0.7, 2: 0.2}))
        self.assertFalse(compute_top_k_hit(2, {0: 0.7, 1: 0.7, 2: 0.2}))
        self.assertAlmostEqual(compute_delta_swap(0.7, 0.4), 0.3)
        self.assertAlmostEqual(compute_avoidable_damage(0, {0: 1, 1: 1, 2: 0},
                                                      {0: 0.5, 1: 0.1, 2: 0}), 0.4)
        self.assertEqual(compute_agreement_rate([1, 1, 2]), 1 / 3)
        self.assertEqual(compute_cost_ratio(1, 3), 0.25)
        self.assertIsNone(compute_recovery(0.5, 0.5, 0.8))
        self.assertEqual(compute_recovery(0.8, 0.4, 1.0), 1.0)

    def test_combined_diagnostic_record(self):
        a = compute_edit_metrics(1, 1, ([1], [1]), ([1], [1]), ([1], [1]))
        b = compute_edit_metrics(1, 0.5, ([1], [0]), ([1], [1]), ([1], [1]))
        record = compute_diagnostics({0: 2, 1: 1}, {0: a, 1: b}, 1,
                                     swapped=1, selections=[1, 1, 2], localization_s=1, editing_s=3)
        self.assertAlmostEqual(record.score_effect_rho, 1)
        self.assertFalse(record.top_20_hit)
        self.assertEqual(record.delta_swap, -1)
        self.assertEqual(record.avoidable_loc_damage, 1)
        self.assertEqual(record.agreement, 1 / 3)
