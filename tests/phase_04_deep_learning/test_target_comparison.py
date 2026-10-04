from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stock_predictor.phase_04_deep_learning.visualization import write_target_mode_comparison_figure


class TargetComparisonTests(unittest.TestCase):
    def test_target_mode_comparison_writes_a_figure_for_common_test_models(self) -> None:
        dates = pd.date_range("2026-05-01", periods=3, freq="B")
        direct = _predictions(dates, [100.0, 102.0, 101.0])
        restored = _predictions(dates, [101.0, 101.0, 102.0])

        with tempfile.TemporaryDirectory() as temp_dir:
            figure_path = Path(temp_dir) / "comparison.png"
            result = write_target_mode_comparison_figure(direct, restored, figure_path, "NVDA")

            self.assertEqual(result, figure_path)
            self.assertTrue(figure_path.exists())
            self.assertGreater(figure_path.stat().st_size, 0)


def _predictions(dates: pd.DatetimeIndex, values: list[float]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": dates,
            "split": ["test"] * len(dates),
            "model_name": ["lstm"] * len(dates),
            "y_true": [100.0, 101.0, 103.0],
            "y_pred": values,
        }
    )
