from __future__ import annotations

import unittest

import pandas as pd

from stock_predictor.phase_01_data_preparation.data.splitting import assign_splits_from_metadata, assign_time_splits


class TimeSplitTests(unittest.TestCase):
    def test_assign_time_splits_is_chronological_and_complete(self) -> None:
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", periods=100, freq="D").date,
                "close": range(100),
            }
        )

        split_frame, metadata = assign_time_splits(frame)

        self.assertEqual(len(split_frame), 100)
        self.assertEqual(split_frame["split"].value_counts().to_dict(), {"train": 70, "test": 15, "validation": 15})
        self.assertLess(metadata.train_end, metadata.validation_start)
        self.assertLess(metadata.validation_end, metadata.test_start)

    def test_invalid_ratios_raise(self) -> None:
        frame = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=20, freq="D").date})

        with self.assertRaises(ValueError):
            assign_time_splits(frame, train_ratio=0.6, validation_ratio=0.2, test_ratio=0.3)

    def test_assign_splits_from_metadata_expands_train_window(self) -> None:
        frame = pd.DataFrame(
            {
                "date": pd.date_range("2025-12-01", periods=60, freq="D").date,
                "close": range(60),
            }
        )
        template = {
            "splits": {
                "train": {"rows": 20, "start_date": "2026-01-01", "end_date": "2026-01-20"},
                "validation": {"rows": 5, "start_date": "2026-01-21", "end_date": "2026-01-25"},
                "test": {"rows": 5, "start_date": "2026-01-26", "end_date": "2026-01-29"},
            }
        }

        split_frame, metadata = assign_splits_from_metadata(frame, template)

        self.assertEqual(set(split_frame["split"]), {"train", "validation", "test"})
        self.assertEqual(metadata.validation_start, "2026-01-21")
        self.assertEqual(metadata.test_end, "2026-01-29")
        self.assertGreater(metadata.train_rows, int(template["splits"]["train"]["rows"]))


if __name__ == "__main__":
    unittest.main()
