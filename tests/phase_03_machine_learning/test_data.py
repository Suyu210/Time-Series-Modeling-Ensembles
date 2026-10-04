from __future__ import annotations

import unittest

import pandas as pd

from stock_predictor.phase_03_machine_learning.data import build_supervised_samples


class Phase03DataTests(unittest.TestCase):
    def test_supervised_samples_predict_next_day_without_leakage(self) -> None:
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", periods=5, freq="B"),
                "symbol": ["NVDA"] * 5,
                "split": ["train", "train", "validation", "validation", "test"],
                "close": [100.0, 101.0, 102.0, 103.0, 104.0],
                "ma_5": [99.0, 100.0, 101.0, 102.0, 103.0],
            }
        )

        samples = build_supervised_samples(frame, feature_columns=["close", "ma_5"], target_column="close")

        self.assertTrue((samples["target_date"] > samples["feature_date"]).all())
        self.assertEqual(float(samples.loc[0, "previous_close"]), 100.0)
        self.assertEqual(float(samples.loc[0, "target_close"]), 101.0)
        self.assertEqual(samples.loc[1, "split"], "validation")
        self.assertEqual(list(samples.columns), ["feature_date", "target_date", "symbol", "split", "previous_close", "target_close", "close", "ma_5"])


if __name__ == "__main__":
    unittest.main()
