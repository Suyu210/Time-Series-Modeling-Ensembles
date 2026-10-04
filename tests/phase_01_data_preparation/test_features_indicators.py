from __future__ import annotations

import unittest

import pandas as pd

from stock_predictor.phase_01_data_preparation.features.indicators import add_technical_indicators


class FeatureIndicatorTests(unittest.TestCase):
    def test_indicators_are_backward_looking(self) -> None:
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", periods=40, freq="D").date,
                "open": range(100, 140),
                "high": range(101, 141),
                "low": range(99, 139),
                "close": range(100, 140),
                "volume": [1000] * 40,
                "amount": [100000] * 40,
                "symbol": ["NVDA"] * 40,
            }
        )

        featured = add_technical_indicators(frame)

        self.assertIn("ma_5", featured.columns)
        self.assertIn("rsi_14", featured.columns)
        self.assertIn("macd", featured.columns)
        self.assertIn("bollinger_upper_20", featured.columns)
        self.assertAlmostEqual(featured.loc[4, "ma_5"], sum(range(100, 105)) / 5)
        self.assertAlmostEqual(featured.loc[5, "ma_5"], sum(range(101, 106)) / 5)
        self.assertTrue(pd.isna(featured.loc[3, "ma_5"]))


if __name__ == "__main__":
    unittest.main()
