from __future__ import annotations

import unittest

from stock_predictor.phase_05_comparison_fusion.fusion.scenario_features import build_scenario_features
from stock_predictor.phase_05_comparison_fusion.fusion.scenario_predictor import predict_scenarios

from tests.phase_05_comparison_fusion.helpers import prediction_frame, processed_frame


class ScenarioPredictorTests(unittest.TestCase):
    def test_predict_scenarios_outputs_primary_flags_and_scores(self) -> None:
        features = build_scenario_features(processed_frame(), prediction_frame())
        scenarios = predict_scenarios(features)

        self.assertEqual(len(scenarios), len(features))
        self.assertIn("primary_scenario", scenarios.columns)
        self.assertIn("scenario_scores", scenarios.columns)
        self.assertTrue(scenarios["scenario_confidence"].between(0.0, 1.0).all())

    def test_growth_repricing_assumption_adds_overlay_flag(self) -> None:
        features = build_scenario_features(processed_frame(), prediction_frame())
        scenarios = predict_scenarios(features, growth_repricing_assumption=True)

        self.assertTrue(scenarios["growth_repricing_assumption"].all())
        self.assertTrue((scenarios["growth_repricing_strength"] == 1.0).all())
        self.assertTrue(scenarios["scenario_flags"].str.contains("growth_repricing").all())


if __name__ == "__main__":
    unittest.main()
