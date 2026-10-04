from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stock_predictor.phase_03_machine_learning.pipeline import Phase03Config, run_phase_03


class Phase03E2ETests(unittest.TestCase):
    def test_pipeline_writes_machine_learning_outputs_with_injected_processed_data(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            processed_path = root / "data" / "processed" / "NVDA_daily_features.csv"
            split_path = root / "data" / "processed" / "NVDA_splits.json"
            processed_path.parent.mkdir(parents=True)

            frame = _synthetic_processed_frame(90)
            frame.to_csv(processed_path, index=False)
            split_path.write_text(json.dumps(_split_payload(frame), indent=2), encoding="utf-8")

            artifacts = run_phase_03(
                Phase03Config(
                    symbol="NVDA",
                    processed_data_path=processed_path,
                    split_metadata_path=split_path,
                    output_dir=root / "outputs",
                    rf_n_estimators_options=(10,),
                    rf_max_depth_options=(3,),
                    rf_min_samples_leaf_options=(1,),
                    xgb_n_estimators_options=(10,),
                    xgb_max_depth_options=(2,),
                    xgb_learning_rate_options=(0.1,),
                    dataset_version="nvda_5y_enhanced",
                )
            )

            self.assertTrue(artifacts.supervised_samples_path.exists())
            self.assertTrue(artifacts.predictions_path.exists())
            self.assertTrue(artifacts.metrics_path.exists())
            self.assertTrue(artifacts.feature_importance_path.exists())
            self.assertTrue(artifacts.pca_diagnostics_path.exists())
            self.assertTrue(artifacts.report_path.exists())
            self.assertIn("feature_importance", artifacts.figure_paths)
            self.assertIn("nvda_5y_enhanced", artifacts.metrics_path.parts)
            self.assertEqual(artifacts.report_path.name, "nvda_5y_enhanced.md")

            metrics = pd.read_csv(artifacts.metrics_path)
            self.assertIn("mse", metrics.columns)
            self.assertIn("backtest_return", metrics.columns)
            self.assertIn("mean_error", metrics.columns)
            self.assertIn("under_prediction_share", metrics.columns)
            self.assertEqual(set(metrics["model_name"]), {"random_forest", "xgboost"})


def _synthetic_processed_frame(rows: int) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=rows, freq="B")
    index = np.arange(rows, dtype=float)
    close = 100.0 + 0.25 * index + np.sin(index / 4.0)
    frame = pd.DataFrame(
        {
            "date": dates.date,
            "open": close - 0.5,
            "high": close + 1.0,
            "low": close - 1.0,
            "close": close,
            "adjusted_close": close,
            "volume": 1000.0 + index,
            "amount": close * (1000.0 + index),
            "symbol": ["NVDA"] * rows,
            "return_1d": pd.Series(close).pct_change(),
            "ma_5": pd.Series(close).rolling(5).mean(),
            "ma_10": pd.Series(close).rolling(10).mean(),
            "ma_20": pd.Series(close).rolling(20).mean(),
            "volatility_20": pd.Series(close).pct_change().rolling(20).std(),
            "rsi_14": 50.0 + np.sin(index / 6.0),
            "bollinger_mid_20": pd.Series(close).rolling(20).mean(),
            "bollinger_upper_20": pd.Series(close).rolling(20).mean() + 2.0,
            "bollinger_lower_20": pd.Series(close).rolling(20).mean() - 2.0,
            "macd": np.sin(index / 8.0),
            "macd_signal": np.sin(index / 9.0),
            "macd_hist": np.sin(index / 8.0) - np.sin(index / 9.0),
        }
    )
    frame["split"] = ["train"] * 63 + ["validation"] * 13 + ["test"] * (rows - 76)
    return frame


def _split_payload(frame: pd.DataFrame) -> dict[str, object]:
    payload: dict[str, object] = {
        "symbol": "NVDA",
        "source": "synthetic",
        "split_ratios": {"train": 0.7, "validation": 0.15, "test": 0.15},
        "splits": {},
    }
    splits: dict[str, object] = {}
    for split_name in ("train", "validation", "test"):
        split_frame = frame.loc[frame["split"] == split_name]
        splits[split_name] = {
            "rows": int(len(split_frame)),
            "start_date": str(split_frame["date"].iloc[0]),
            "end_date": str(split_frame["date"].iloc[-1]),
        }
    payload["splits"] = splits
    return payload


if __name__ == "__main__":
    unittest.main()
