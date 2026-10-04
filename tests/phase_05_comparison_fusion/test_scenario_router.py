from __future__ import annotations

import unittest

from stock_predictor.phase_05_comparison_fusion.fusion.scenario_features import build_scenario_features
from stock_predictor.phase_05_comparison_fusion.fusion.scenario_predictor import predict_scenarios
from stock_predictor.phase_05_comparison_fusion.fusion.scenario_router import (
    build_model_profiles,
    build_scenario_weights,
)
from stock_predictor.phase_05_comparison_fusion.fusion.weighted_average import calculate_validation_weights

from tests.phase_05_comparison_fusion.helpers import prediction_frame, processed_frame


class ScenarioRouterTests(unittest.TestCase):
    def test_safe_profiles_weights_and_predictions_ignore_test_comparison(self) -> None:
        import pandas as pd
        from stock_predictor.phase_05_comparison_fusion.fusion.trend_residual import build_trend_residual_predictions

        predictions = prediction_frame()
        scenarios = predict_scenarios(build_scenario_features(processed_frame(), predictions), growth_repricing_assumption=True)
        base = calculate_validation_weights(predictions)
        sample = _sample_enhancement_profiles()
        poisoned = sample.copy()
        for column in poisoned.columns.difference(["model_name"]):
            poisoned[column] = 10000.0
        safe_profiles = [build_model_profiles(predictions, frame) for frame in (sample, poisoned)]
        pd.testing.assert_frame_equal(*safe_profiles)
        safe_weights = [build_scenario_weights(predictions, scenarios, base, frame) for frame in safe_profiles]
        pd.testing.assert_frame_equal(*safe_weights)
        outputs = [build_trend_residual_predictions(predictions, frame) for frame in safe_weights]
        pd.testing.assert_frame_equal(*outputs)
        self.assertNotEqual(
            build_model_profiles(predictions, sample, "retrospective_test_informed").to_json(),
            build_model_profiles(predictions, poisoned, "retrospective_test_informed").to_json(),
        )

    def test_scenario_weights_sum_to_one_per_date(self) -> None:
        predictions = prediction_frame()
        features = build_scenario_features(processed_frame(), predictions)
        scenarios = predict_scenarios(features)
        weights = build_scenario_weights(
            predictions=predictions,
            scenario_frame=scenarios,
            base_weights=calculate_validation_weights(predictions),
            model_profiles=build_model_profiles(predictions),
        )

        grouped = weights.groupby(["date", "split"])["scenario_weight"].sum()
        for value in grouped:
            self.assertAlmostEqual(float(value), 1.0)

    def test_growth_repricing_overlay_strengthens_effective_growth_repricing_experts(self) -> None:
        predictions = prediction_frame()
        features = build_scenario_features(processed_frame(), predictions)
        base_weights = calculate_validation_weights(predictions)
        profiles = build_model_profiles(predictions)
        plain_scenarios = predict_scenarios(features, growth_repricing_assumption=False)
        growth_scenarios = predict_scenarios(features, growth_repricing_assumption=True)

        plain_weights = build_scenario_weights(
            predictions=predictions,
            scenario_frame=plain_scenarios,
            base_weights=base_weights,
            model_profiles=profiles,
        )
        growth_weights = build_scenario_weights(
            predictions=predictions,
            scenario_frame=growth_scenarios,
            base_weights=base_weights,
            model_profiles=profiles,
        )

        plain_average = plain_weights.groupby("model_name")["scenario_weight"].mean()
        growth_average = growth_weights.groupby("model_name")["scenario_weight"].mean()
        self.assertGreater(growth_average["xgboost"], plain_average["xgboost"])
        self.assertGreater(growth_average["lstm"], plain_average["lstm"])
        self.assertGreater(growth_average["transformer"], plain_average["transformer"])
        self.assertLess(growth_average["arima"], plain_average["arima"])

    def test_growth_repricing_overlay_rewards_models_that_reduce_underprediction(self) -> None:
        predictions = prediction_frame()
        features = build_scenario_features(processed_frame(), predictions)
        scenarios = predict_scenarios(features, growth_repricing_assumption=True)
        sample_enhancement = _sample_enhancement_profiles()
        weights = build_scenario_weights(
            predictions=predictions,
            scenario_frame=scenarios,
            base_weights=calculate_validation_weights(predictions),
            model_profiles=build_model_profiles(predictions, sample_enhancement, profile_mode="retrospective_test_informed"),
        )

        averages = weights.groupby("model_name")["scenario_weight"].mean()
        self.assertGreater(averages["lstm"], averages["prophet"])
        self.assertGreater(averages["transformer"], averages["random_forest"])


def _sample_enhancement_profiles():
    import pandas as pd

    return pd.DataFrame(
        [
            {"model_name": "lstm", "mae_change_pct": -0.8, "mse_change_pct": -0.9, "mean_error_5y": 0.4, "under_prediction_share_5y": 0.46},
            {"model_name": "transformer", "mae_change_pct": -0.7, "mse_change_pct": -0.9, "mean_error_5y": 0.9, "under_prediction_share_5y": 0.51},
            {"model_name": "xgboost", "mae_change_pct": -0.18, "mse_change_pct": -0.27, "mean_error_5y": 9.1, "under_prediction_share_5y": 0.85},
            {"model_name": "prophet", "mae_change_pct": -0.22, "mse_change_pct": -0.43, "mean_error_5y": 0.9, "under_prediction_share_5y": 0.54},
            {"model_name": "random_forest", "mae_change_pct": 0.01, "mse_change_pct": 0.01, "mean_error_5y": 10.1, "under_prediction_share_5y": 0.85},
            {"model_name": "arima", "mae_change_pct": -0.05, "mse_change_pct": -0.08, "mean_error_5y": 12.0, "under_prediction_share_5y": 0.82},
        ]
    )


if __name__ == "__main__":
    unittest.main()
