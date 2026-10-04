from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stock_predictor.phase_05_comparison_fusion.config import Phase05Config
from stock_predictor.phase_05_comparison_fusion.pipeline import run_phase_05

from tests.phase_05_comparison_fusion.helpers import write_pipeline_inputs


class Phase05PipelineSmokeTests(unittest.TestCase):
    def test_pipeline_runs_on_synthetic_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "outputs"
            write_pipeline_inputs(output_dir)

            artifacts = run_phase_05(Phase05Config(output_dir=output_dir))

            self.assertTrue(artifacts.predictions_path.exists())
            self.assertTrue(artifacts.metrics_path.exists())
            self.assertTrue(artifacts.scenario_features_path.exists())
            self.assertTrue(artifacts.report_path.exists())
            metrics = pd.read_csv(artifacts.metrics_path)
            self.assertIn("enhanced_fusion", set(metrics["model_name"]))
            self.assertIn("metric_comparison", artifacts.figure_paths)
            self.assertIn("strategy_metric_comparison", artifacts.figure_paths)
            self.assertIn("bias_underprediction", artifacts.figure_paths)
            self.assertTrue(all(path.exists() and path.stat().st_size > 0 for path in artifacts.figure_paths.values()))


if __name__ == "__main__":
    unittest.main()
