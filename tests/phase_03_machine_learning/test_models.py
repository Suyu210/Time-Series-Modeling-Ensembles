from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from stock_predictor.phase_03_machine_learning.models import fit_random_forest_forecast, run_pca_diagnostics


class Phase03ModelTests(unittest.TestCase):
    def test_random_forest_and_pca_smoke(self) -> None:
        frame = _sample_frame(70)
        train = frame.iloc[:45].copy()
        validation = frame.iloc[45:55].copy()
        test = frame.iloc[55:].copy()
        feature_columns = ["feature_a", "feature_b", "feature_c"]

        result = fit_random_forest_forecast(
            train,
            validation,
            test,
            feature_columns,
            n_estimators_options=(10,),
            max_depth_options=(3,),
            min_samples_leaf_options=(1,),
            random_state=7,
        )
        pca = run_pca_diagnostics(train, validation, test, feature_columns, random_state=7)

        self.assertEqual(result.model_name, "random_forest")
        self.assertEqual(len(result.validation_forecast), len(validation))
        self.assertEqual(len(result.test_forecast), len(test))
        self.assertIn("importance", result.feature_importance.columns)
        self.assertEqual(len(pca), len(feature_columns))
        self.assertGreater(float(pca["cumulative_explained_variance"].iloc[-1]), 0.99)


def _sample_frame(rows: int) -> pd.DataFrame:
    index = np.arange(rows, dtype=float)
    return pd.DataFrame(
        {
            "feature_date": pd.date_range("2026-01-01", periods=rows, freq="B"),
            "target_date": pd.date_range("2026-01-02", periods=rows, freq="B"),
            "symbol": ["NVDA"] * rows,
            "split": ["train"] * rows,
            "previous_close": 100.0 + index,
            "target_close": 100.0 + 0.8 * index + np.sin(index / 3.0),
            "feature_a": index,
            "feature_b": np.sin(index / 4.0),
            "feature_c": np.cos(index / 5.0),
        }
    )


if __name__ == "__main__":
    unittest.main()
