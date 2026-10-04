from __future__ import annotations

import math
import unittest

import pandas as pd

from stock_predictor.phase_04_deep_learning.data import build_sequence_samples


class Phase04DataTests(unittest.TestCase):
    def test_sequence_samples_predict_target_day_without_leakage(self) -> None:
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", periods=6, freq="B"),
                "symbol": ["NVDA"] * 6,
                "split": ["train", "train", "train", "validation", "validation", "test"],
                "close": [100.0, 101.0, 102.0, 103.0, 104.0, 105.0],
                "ma_5": [99.0, 100.0, 101.0, 102.0, 103.0, 104.0],
            }
        )

        samples, x, y = build_sequence_samples(
            frame,
            feature_columns=["close", "ma_5"],
            target_column="close",
            sequence_length=3,
        )

        self.assertEqual(x.shape, (3, 3, 2))
        self.assertEqual(y.tolist(), [103.0, 104.0, 105.0])
        self.assertTrue((samples["target_date"] > samples["sequence_end_date"]).all())
        self.assertEqual(float(samples.loc[0, "previous_close"]), 102.0)
        self.assertEqual(float(samples.loc[0, "target_close"]), 103.0)
        self.assertEqual(samples.loc[0, "split"], "validation")
        self.assertEqual(samples.loc[2, "split"], "test")

    def test_log_return_target_uses_previous_close_as_anchor(self) -> None:
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", periods=5, freq="B"),
                "symbol": ["NVDA"] * 5,
                "split": ["train", "train", "train", "validation", "test"],
                "close": [100.0, 105.0, 110.0, 121.0, 133.1],
                "ma_5": [99.0, 100.0, 101.0, 102.0, 103.0],
            }
        )

        samples, _, y = build_sequence_samples(
            frame,
            feature_columns=["close", "ma_5"],
            target_column="close",
            target_mode="log_return",
            sequence_length=3,
        )

        self.assertEqual(samples.loc[0, "target_mode"], "log_return")
        self.assertAlmostEqual(float(samples.loc[0, "previous_close"]), 110.0)
        self.assertAlmostEqual(float(samples.loc[0, "target_close"]), 121.0)
        expected = math.log(121.0 / 110.0)
        self.assertAlmostEqual(float(samples.loc[0, "target_value"]), expected)
        self.assertAlmostEqual(float(y[0]), expected)


if __name__ == "__main__":
    unittest.main()
