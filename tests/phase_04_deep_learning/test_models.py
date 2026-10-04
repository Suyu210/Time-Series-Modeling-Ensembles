from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from stock_predictor.phase_04_deep_learning.data import load_phase_04_dataset
from stock_predictor.phase_04_deep_learning.models import fit_lstm_forecast, fit_transformer_forecast


class Phase04ModelTests(unittest.TestCase):
    def test_lstm_and_transformer_smoke_on_cpu(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            processed_path = root / "NVDA_daily_features.csv"
            split_path = root / "NVDA_splits.json"
            frame = _synthetic_processed_frame(80)
            frame.to_csv(processed_path, index=False)
            split_path.write_text(json.dumps(_split_payload(frame), indent=2), encoding="utf-8")

            dataset = load_phase_04_dataset(processed_path, split_path, sequence_length=8)
            lstm = fit_lstm_forecast(
                dataset,
                hidden_size=8,
                epochs=3,
                batch_size=8,
                patience=2,
                random_state=7,
                device="cpu",
            )
            transformer = fit_transformer_forecast(
                dataset,
                d_model=8,
                nhead=2,
                dim_feedforward=16,
                epochs=2,
                batch_size=8,
                patience=2,
                random_state=7,
                device="cpu",
            )

            self.assertEqual(lstm.model_name, "lstm")
            self.assertEqual(transformer.model_name, "transformer")
            self.assertEqual(len(lstm.validation_forecast), len(dataset.validation.metadata))
            self.assertEqual(len(transformer.test_forecast), len(dataset.test.metadata))
            self.assertIn("validation_loss", lstm.training_history.columns)
            self.assertEqual(len(lstm.lag_sensitivity), dataset.sequence_length)
            self.assertEqual(len(transformer.lag_sensitivity), dataset.sequence_length)


def _synthetic_processed_frame(rows: int) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=rows, freq="B")
    index = np.arange(rows, dtype=float)
    close = 100.0 + 0.2 * index + np.sin(index / 5.0)
    frame = pd.DataFrame(
        {
            "date": dates.date,
            "open": close - 0.4,
            "high": close + 0.8,
            "low": close - 0.8,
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
    frame["split"] = ["train"] * 56 + ["validation"] * 12 + ["test"] * (rows - 68)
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
