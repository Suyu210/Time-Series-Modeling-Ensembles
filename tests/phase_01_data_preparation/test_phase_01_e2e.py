from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path

import pandas as pd

from stock_predictor.phase_01_data_preparation.pipeline import Phase01Config, run_phase_01


class Phase01E2ETests(unittest.TestCase):
    def test_synthetic_source_requires_injection(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            with self.assertRaisesRegex(ValueError, "requires source_frame"):
                run_phase_01(Phase01Config(source="synthetic", output_dir=Path(temp_dir)))

    def test_synthetic_source_is_recorded_without_yahoo_attribution(self) -> None:
        frame = pd.DataFrame({
            "date": pd.date_range("2026-01-01", periods=60),
            "open": [100.0] * 60, "high": [102.0] * 60,
            "low": [99.0] * 60, "close": [101.0] * 60,
            "volume": [1000] * 60, "symbol": ["SYNTH"] * 60,
        })
        with tempfile.TemporaryDirectory() as temp_dir:
            result = run_phase_01(Phase01Config(source="synthetic", symbol="SYNTH", output_dir=Path(temp_dir)), source_frame=frame)
            metadata = json.loads(result.split_metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(metadata["source"], "synthetic")
            self.assertEqual(metadata["raw_source"], "injected")
            self.assertTrue(result.raw_data_path.name.startswith("synthetic_SYNTH"))

    def test_pipeline_writes_expected_artifacts_with_injected_data(self) -> None:
        source_frame = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", periods=60, freq="D").date,
                "open": [100 + value for value in range(60)],
                "high": [101 + value for value in range(60)],
                "low": [99 + value for value in range(60)],
                "close": [100.5 + value for value in range(60)],
                "volume": [1000 + value for value in range(60)],
                "symbol": ["NVDA"] * 60,
            }
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            config = Phase01Config(
                symbol="NVDA",
                start_date=date(2026, 1, 1),
                end_date=date(2026, 3, 1),
                output_dir=Path(temp_dir),
            )
            artifacts = run_phase_01(config, source_frame=source_frame)

            self.assertTrue(artifacts.raw_data_path.exists())
            self.assertTrue(artifacts.processed_data_path.exists())
            self.assertTrue(artifacts.split_metadata_path.exists())
            self.assertTrue(artifacts.report_path.exists())

            processed = pd.read_csv(artifacts.processed_data_path)
            self.assertIn("adjusted_close", processed.columns)
            self.assertIn("ma_5", processed.columns)
            self.assertIn("split", processed.columns)
            self.assertEqual(set(processed["split"]), {"train", "validation", "test"})
            self.assertIn("Yahoo Finance", artifacts.report_path.read_text(encoding="utf-8"))

    def test_pipeline_writes_dataset_versioned_artifacts(self) -> None:
        source_frame = pd.DataFrame(
            {
                "date": pd.date_range("2026-01-01", periods=60, freq="D").date,
                "open": [100 + value for value in range(60)],
                "high": [101 + value for value in range(60)],
                "low": [99 + value for value in range(60)],
                "close": [100.5 + value for value in range(60)],
                "volume": [1000 + value for value in range(60)],
                "symbol": ["NVDA"] * 60,
            }
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            config = Phase01Config(
                symbol="NVDA",
                start_date=date(2026, 1, 1),
                end_date=date(2026, 3, 1),
                output_dir=Path(temp_dir),
                dataset_version="nvda_5y_enhanced",
            )
            artifacts = run_phase_01(config, source_frame=source_frame)

            self.assertIn("nvda_5y_enhanced", artifacts.raw_data_path.parts)
            self.assertIn("nvda_5y_enhanced", artifacts.processed_data_path.parts)
            self.assertIn("phase_01_data_preparation", artifacts.report_path.parts)
            payload = json.loads(artifacts.split_metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(payload["dataset_version"], "nvda_5y_enhanced")
            self.assertEqual(payload["split_method"], "ratio")


if __name__ == "__main__":
    unittest.main()
