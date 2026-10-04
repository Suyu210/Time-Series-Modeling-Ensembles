from __future__ import annotations

import unittest

from stock_predictor.phase_05_comparison_fusion.fusion.weighted_average import (
    build_weighted_average_predictions,
    calculate_validation_weights,
)

from tests.phase_05_comparison_fusion.helpers import prediction_frame


class WeightedAverageTests(unittest.TestCase):
    def test_validation_weighted_average_prefers_lower_error_model(self) -> None:
        predictions = prediction_frame()
        weights = calculate_validation_weights(predictions)

        xgboost_weight = float(weights.loc[weights["model_name"] == "xgboost", "base_weight"].iloc[0])
        arima_weight = float(weights.loc[weights["model_name"] == "arima", "base_weight"].iloc[0])
        self.assertGreater(xgboost_weight, arima_weight)

        fused = build_weighted_average_predictions(predictions, weights)
        self.assertEqual(set(fused["model_name"]), {"baseline_fusion"})
        self.assertEqual(len(fused), 6)


if __name__ == "__main__":
    unittest.main()
