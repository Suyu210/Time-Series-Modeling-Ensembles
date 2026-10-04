from __future__ import annotations

import unittest

import pandas as pd

from stock_predictor.phase_05_comparison_fusion.fusion.trend_residual import build_trend_residual_predictions


class TrendResidualTests(unittest.TestCase):
    def test_trend_residual_matches_weighted_prediction_formula(self) -> None:
        predictions = pd.DataFrame(
            [
                _prediction("prophet", 100.0),
                _prediction("xgboost", 110.0),
                _prediction("lstm", 120.0),
            ]
        )
        weights = pd.DataFrame(
            [
                _weight("prophet", 0.2),
                _weight("xgboost", 0.3),
                _weight("lstm", 0.5),
            ]
        )

        fused = build_trend_residual_predictions(predictions, weights, anchor_model="prophet")

        self.assertAlmostEqual(float(fused["y_pred"].iloc[0]), 113.0)


def _prediction(model_name: str, y_pred: float) -> dict[str, object]:
    return {
        "date": pd.Timestamp("2026-01-02"),
        "feature_date": pd.Timestamp("2026-01-01"),
        "symbol": "NVDA",
        "model_name": model_name,
        "source_phase": "test",
        "split": "test",
        "y_true": 115.0,
        "y_pred": y_pred,
        "previous_close": 100.0,
        "actual_return": 0.15,
        "predicted_return": y_pred / 100.0 - 1.0,
        "position": 1.0,
        "strategy_return": 0.15,
    }


def _weight(model_name: str, weight: float) -> dict[str, object]:
    return {
        "date": pd.Timestamp("2026-01-02"),
        "split": "test",
        "symbol": "NVDA",
        "primary_scenario": "short_momentum",
        "scenario_flags": "short_momentum",
        "scenario_confidence": 0.8,
        "model_name": model_name,
        "base_weight": weight,
        "scenario_weight": weight,
    }


if __name__ == "__main__":
    unittest.main()
