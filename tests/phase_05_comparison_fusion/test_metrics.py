from __future__ import annotations

import unittest

from stock_predictor.phase_05_comparison_fusion.evaluation.metrics import calculate_metrics_table

from tests.phase_05_comparison_fusion.helpers import prediction_frame


class MetricsTests(unittest.TestCase):
    def test_metrics_table_contains_bias_and_raw_requirement_metrics(self) -> None:
        metrics = calculate_metrics_table(prediction_frame())

        self.assertIn("mse", metrics.columns)
        self.assertIn("mae", metrics.columns)
        self.assertIn("r2", metrics.columns)
        self.assertIn("direction_accuracy", metrics.columns)
        self.assertIn("under_prediction_share", metrics.columns)
        self.assertEqual(set(metrics["split"]), {"validation", "test"})


if __name__ == "__main__":
    unittest.main()
