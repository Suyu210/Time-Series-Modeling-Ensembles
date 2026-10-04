from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stock_predictor.shared.sample_enhancement_visualization import (
    write_enhanced_prediction_figures,
    write_sample_enhancement_figures,
)


class SampleEnhancementVisualizationTests(unittest.TestCase):
    def test_write_sample_enhancement_figures(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            comparison_path = root / "comparison.csv"
            figure_dir = root / "figures"
            _comparison_frame().to_csv(comparison_path, index=False)

            figure_paths = write_sample_enhancement_figures(
                comparison_path=comparison_path,
                figure_dir=figure_dir,
                symbol="NVDA",
            )

            self.assertEqual(
                set(figure_paths),
                {"absolute_error", "error_change_pct", "bias_underprediction", "runtime_cost"},
            )
            for path in figure_paths.values():
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 0)

    def test_write_enhanced_prediction_figures(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            prediction_paths = {
                "P2": root / "p2.csv",
                "P3": root / "p3.csv",
                "P4": root / "p4.csv",
            }
            for phase, path in prediction_paths.items():
                _prediction_frame(phase).to_csv(path, index=False)

            figure_paths = write_enhanced_prediction_figures(
                prediction_paths=prediction_paths,
                figure_dir=root / "figures",
                symbol="NVDA",
            )

            self.assertEqual(
                set(figure_paths),
                {"enhanced_predictions_all_models", "enhanced_predictions_by_phase"},
            )
            for path in figure_paths.values():
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 0)


def _comparison_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "phase": "P2",
                "phase_name": "traditional_statistical_models",
                "model_name": "arima",
                "test_rows_1y": 39,
                "test_rows_5y": 39,
                "mse_1y": 100.0,
                "mse_5y": 80.0,
                "mse_change_pct": -0.2,
                "mae_1y": 8.0,
                "mae_5y": 7.0,
                "mae_change_pct": -0.125,
                "rmse_1y": 10.0,
                "rmse_5y": 8.94,
                "r2_1y": -1.0,
                "r2_5y": -0.6,
                "r2_delta": 0.4,
                "direction_accuracy_1y": 0.5,
                "direction_accuracy_5y": 0.55,
                "backtest_return_1y": 0.01,
                "backtest_return_5y": 0.02,
                "mean_error_1y": 6.0,
                "mean_error_5y": 4.0,
                "mean_error_delta": -2.0,
                "under_prediction_share_1y": 0.8,
                "under_prediction_share_5y": 0.6,
                "under_prediction_share_delta": -0.2,
                "training_seconds_1y": 1.0,
                "training_seconds_5y": 4.0,
                "inference_seconds_1y": 0.01,
                "inference_seconds_5y": 0.02,
            },
            {
                "phase": "P4",
                "phase_name": "deep_learning_models",
                "model_name": "lstm",
                "test_rows_1y": 39,
                "test_rows_5y": 39,
                "mse_1y": 300.0,
                "mse_5y": 150.0,
                "mse_change_pct": -0.5,
                "mae_1y": 15.0,
                "mae_5y": 10.0,
                "mae_change_pct": -0.333333,
                "rmse_1y": 17.32,
                "rmse_5y": 12.25,
                "r2_1y": -4.0,
                "r2_5y": -1.0,
                "r2_delta": 3.0,
                "direction_accuracy_1y": 0.5,
                "direction_accuracy_5y": 0.5,
                "backtest_return_1y": 0.0,
                "backtest_return_5y": 0.0,
                "mean_error_1y": 12.0,
                "mean_error_5y": 9.0,
                "mean_error_delta": -3.0,
                "under_prediction_share_1y": 1.0,
                "under_prediction_share_5y": 1.0,
                "under_prediction_share_delta": 0.0,
                "training_seconds_1y": 2.0,
                "training_seconds_5y": 9.0,
                "inference_seconds_1y": 0.01,
                "inference_seconds_5y": 0.02,
            },
        ]
    )


def _prediction_frame(phase: str) -> pd.DataFrame:
    rows = []
    model_names = {
        "P2": ["arima", "prophet"],
        "P3": ["random_forest", "xgboost"],
        "P4": ["lstm", "transformer"],
    }[phase]
    for index, date in enumerate(pd.date_range("2026-05-01", periods=8, freq="B")):
        actual = 190.0 + index * 2.0
        for offset, model_name in enumerate(model_names):
            rows.append(
                {
                    "date": date.date(),
                    "symbol": "NVDA",
                    "model_name": model_name,
                    "split": "test",
                    "y_true": actual,
                    "y_pred": actual - 1.5 - offset,
                    "previous_close": actual - 2.0,
                    "actual_return": 0.01,
                    "predicted_return": 0.005,
                    "position": 1.0,
                    "strategy_return": 0.01,
                }
            )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    unittest.main()
