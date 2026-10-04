from __future__ import annotations

import unittest

import pandas as pd

from stock_predictor.phase_02_statistical_models.evaluation import (
    build_prediction_frame,
    calculate_metrics_table,
    calculate_stability_table,
)


class Phase02EvaluationTests(unittest.TestCase):
    def test_prediction_frame_and_metrics_include_strategy_fields(self) -> None:
        split_frame = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", periods=4, freq="D"),
                "symbol": ["NVDA"] * 4,
                "split": ["test"] * 4,
                "close": [101.0, 99.0, 103.0, 104.0],
                "previous_close": [100.0, 101.0, 99.0, 103.0],
            }
        )

        predictions = build_prediction_frame(
            split_frame=split_frame,
            y_pred=pd.Series([102.0, 100.0, 102.0, 106.0]).to_numpy(),
            model_name="example",
            target_column="close",
        )
        metrics = calculate_metrics_table(
            predictions,
            timings={"example": {"training_seconds": 1.0, "inference_seconds": 0.2}},
        )
        stability = calculate_stability_table(predictions)

        self.assertIn("strategy_return", predictions.columns)
        self.assertEqual(float(metrics.loc[0, "mse"]), 1.75)
        self.assertEqual(float(metrics.loc[0, "mae"]), 1.25)
        self.assertIn("sharpe_ratio", metrics.columns)
        self.assertEqual(set(stability["market_regime"]), {"up_or_flat_day", "down_day"})


if __name__ == "__main__":
    unittest.main()
