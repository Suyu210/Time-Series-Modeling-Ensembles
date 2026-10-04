from __future__ import annotations

import unittest

import pandas as pd

from stock_predictor.phase_05_comparison_fusion.data.contracts import (
    validate_no_scenario_leakage,
    validate_processed_features,
    validate_standard_predictions,
)

from tests.phase_05_comparison_fusion.helpers import MODELS, prediction_frame, processed_frame


class Phase05ContractTests(unittest.TestCase):
    def test_processed_features_contract_accepts_p1_shape(self) -> None:
        validate_processed_features(processed_frame(), symbol="NVDA")

    def test_predictions_contract_rejects_missing_model(self) -> None:
        predictions = prediction_frame().loc[lambda df: df["model_name"] != "transformer"]

        with self.assertRaisesRegex(ValueError, "missing required models"):
            validate_standard_predictions(predictions, symbol="NVDA", required_models=MODELS)

    def test_scenario_leakage_guard_rejects_target_columns(self) -> None:
        frame = pd.DataFrame({"date": ["2026-01-01"], "y_true": [1.0]})

        with self.assertRaisesRegex(ValueError, "target-leaking"):
            validate_no_scenario_leakage(frame)


if __name__ == "__main__":
    unittest.main()
