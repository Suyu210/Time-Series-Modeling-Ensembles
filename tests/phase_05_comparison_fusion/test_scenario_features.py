from __future__ import annotations

import unittest

from stock_predictor.phase_05_comparison_fusion.fusion.scenario_features import build_scenario_features

from tests.phase_05_comparison_fusion.helpers import prediction_frame, processed_frame


class ScenarioFeatureTests(unittest.TestCase):
    def test_training_calibration_cannot_fall_back_to_test_prices(self) -> None:
        frame = processed_frame()
        frame.loc[frame["split"] == "train", "close"] = float("nan")
        with self.assertRaisesRegex(ValueError, "requires usable training"):
            build_scenario_features(frame, prediction_frame())

    def test_build_scenario_features_is_one_row_per_target_date(self) -> None:
        features = build_scenario_features(processed_frame(), prediction_frame())

        self.assertEqual(len(features), 6)
        self.assertIn("prediction_dispersion", features.columns)
        self.assertIn("price_level", features.columns)
        self.assertNotIn("y_true", features.columns)
        self.assertTrue(features["price_level"].between(0.0, 1.0).all())


if __name__ == "__main__":
    unittest.main()
