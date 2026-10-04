from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from stock_predictor.phase_02_statistical_models.models import fit_additive_trend_forecast


class Phase02ModelTests(unittest.TestCase):
    def test_additive_fallback_produces_forecasts_and_components(self) -> None:
        frame = _synthetic_frame(50)
        train = frame.iloc[:35].copy()
        validation = frame.iloc[35:42].copy()
        test = frame.iloc[42:].copy()

        result = fit_additive_trend_forecast(train, validation, test, target_column="close")

        self.assertEqual(result.model_name, "prophet_additive_fallback")
        self.assertEqual(len(result.validation_forecast), len(validation))
        self.assertEqual(len(result.test_forecast), len(test))
        self.assertIsNotNone(result.component_frame)
        assert result.component_frame is not None
        self.assertIn("trend", result.component_frame.columns)
        self.assertIn("weekly", result.component_frame.columns)


def _synthetic_frame(rows: int) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=rows, freq="B")
    index = np.arange(rows, dtype=float)
    close = 100.0 + 0.4 * index + np.sin(index / 3.0)
    split = ["train"] * 35 + ["validation"] * 7 + ["test"] * (rows - 42)
    return pd.DataFrame({"date": dates, "symbol": "NVDA", "close": close, "split": split[:rows]})


if __name__ == "__main__":
    unittest.main()
