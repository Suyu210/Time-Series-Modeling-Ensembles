from __future__ import annotations

import unittest

import pandas as pd

from stock_predictor.phase_01_data_preparation.data.cleaning import clean_price_frame
from stock_predictor.phase_01_data_preparation.data.schema import (
    PROCESSED_DATA_COLUMNS,
    STANDARD_PRICE_COLUMNS,
    validate_price_schema,
    validate_processed_data_contract,
)


class DataSchemaTests(unittest.TestCase):
    def test_clean_price_frame_returns_canonical_sorted_schema(self) -> None:
        frame = pd.DataFrame(
            {
                "Date": ["2026-01-03", "2026-01-01", "2026-01-02"],
                "Open": [3, 1, 2],
                "High": [4, 2, 3],
                "Low": [2, 0.5, 1.5],
                "Close": [3.5, 1.5, 2.5],
                "Volume": [300, 100, 200],
            }
        )

        cleaned = clean_price_frame(frame, symbol="NVDA")

        self.assertEqual(list(cleaned.columns), STANDARD_PRICE_COLUMNS)
        self.assertEqual(cleaned["symbol"].unique().tolist(), ["NVDA"])
        self.assertEqual([str(value) for value in cleaned["date"]], ["2026-01-01", "2026-01-02", "2026-01-03"])
        self.assertEqual(cleaned["amount"].tolist(), [150.0, 500.0, 1050.0])
        self.assertEqual(cleaned["adjusted_close"].tolist(), [1.5, 2.5, 3.5])
        self.assertTrue(validate_price_schema(cleaned).ok)

    def test_schema_validation_reports_missing_columns(self) -> None:
        result = validate_price_schema(pd.DataFrame({"date": ["2026-01-01"]}))

        self.assertFalse(result.ok)
        self.assertTrue(any("missing columns" in error for error in result.errors))

    def test_processed_contract_requires_features_and_splits(self) -> None:
        frame = pd.DataFrame(columns=PROCESSED_DATA_COLUMNS)
        frame.loc[0] = [
            "2026-01-01",
            1.0,
            2.0,
            0.5,
            1.5,
            1.5,
            100.0,
            150.0,
            "NVDA",
            0.01,
            1.0,
            1.0,
            1.0,
            0.02,
            50.0,
            1.0,
            1.2,
            0.8,
            0.1,
            0.1,
            0.0,
            "train",
        ]
        frame.loc[1] = frame.loc[0]
        frame.loc[1, "date"] = "2026-01-02"
        frame.loc[1, "split"] = "validation"
        frame.loc[2] = frame.loc[0]
        frame.loc[2, "date"] = "2026-01-03"
        frame.loc[2, "split"] = "test"

        self.assertTrue(validate_processed_data_contract(frame).ok)

        broken = frame.drop(columns=["ma_5"])
        result = validate_processed_data_contract(broken)
        self.assertFalse(result.ok)
        self.assertTrue(any("missing processed columns" in error for error in result.errors))


if __name__ == "__main__":
    unittest.main()
