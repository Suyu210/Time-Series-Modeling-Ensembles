from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from stock_predictor.phase_06_reporting_demo.config import Phase06Config
from stock_predictor.phase_06_reporting_demo.pipeline import run_phase_06


class Phase06PipelineTests(unittest.TestCase):
    def test_phase_06_generates_final_reports_and_demo(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_dir = Path(temp_dir) / "outputs"
            _write_phase_06_inputs(output_dir)

            artifacts = run_phase_06(Phase06Config(output_dir=output_dir))

            paths = [
                artifacts.final_report_path,
                artifacts.demo_script_path,
                artifacts.reproducibility_guide_path,
                artifacts.artifact_index_path,
                artifacts.demo_html_path,
            ]
            self.assertTrue(all(path.exists() and path.stat().st_size > 0 for path in paths))

            report = artifacts.final_report_path.read_text(encoding="utf-8")
            self.assertIn("MSE", report)
            self.assertIn("unrecorded_historical", report)
            self.assertIn("does not make their information sets equivalent", report)
            self.assertIn("MAE", report)
            self.assertIn("R2", report)
            self.assertIn("Sharpe", report)
            self.assertIn("log_return", report)
            self.assertIn("not investment advice", report)

            script = artifacts.demo_script_path.read_text(encoding="utf-8")
            self.assertIn("same processed CSV", script)
            self.assertIn("return prediction", script)

            index = artifacts.artifact_index_path.read_text(encoding="utf-8")
            self.assertIn("P5 strategy metrics", index)
            self.assertIn("True", index)

            html = artifacts.demo_html_path.read_text(encoding="utf-8")
            self.assertIn("../figures/phase_05_comparison_fusion", html)


def _write_phase_06_inputs(output_dir: Path) -> None:
    symbol = "NVDA"
    version = "nvda_5y_enhanced"
    (output_dir / "data" / "processed" / version).mkdir(parents=True, exist_ok=True)
    (output_dir / "data" / "processed" / version / f"{symbol}_daily_features.csv").write_text("date,close,split\n2026-01-01,100,train\n", encoding="utf-8")
    (output_dir / "data" / "processed" / version / f"{symbol}_splits.json").write_text("{}", encoding="utf-8")

    metrics = pd.DataFrame(
        [
            _metric_row("transformer", 32.5, 4.4, 5.7, 0.66, 0.54, 0.9, 0.51, 0.0, 0.0),
            _metric_row("lstm", 32.8, 4.5, 5.8, 0.65, 0.54, 0.4, 0.46, 1.2, 0.05),
            _metric_row("enhanced_fusion", 38.6, 4.9, 6.2, 0.60, 0.64, 2.1, 0.64, 4.5, 0.16),
            _metric_row("prophet", 145.0, 10.2, 12.0, -0.4, 0.48, 0.9, 0.53, 0.6, 0.02),
        ]
    )
    _write_metrics(output_dir / "metrics" / "phase_02_statistical_models" / version / f"{symbol}_statistical_metrics.csv", metrics.loc[metrics["model_name"] == "prophet"])
    _write_metrics(output_dir / "metrics" / "phase_03_machine_learning" / version / f"{symbol}_machine_learning_metrics.csv", metrics.loc[metrics["model_name"] == "prophet"].assign(model_name="xgboost"))
    _write_metrics(output_dir / "metrics" / "phase_04_deep_learning" / version / f"{symbol}_deep_learning_metrics.csv", metrics.loc[metrics["model_name"].isin(["lstm", "transformer"])])
    _write_metrics(output_dir / "metrics" / "phase_05_comparison_fusion" / version / f"{symbol}_fusion_metrics.csv", metrics)

    sample = pd.DataFrame(
        [
            {"phase": "P4", "model_name": "lstm", "mae_change_pct": -0.8, "mse_change_pct": -0.9, "under_prediction_share_5y": 0.46},
            {"phase": "P4", "model_name": "transformer", "mae_change_pct": -0.7, "mse_change_pct": -0.9, "under_prediction_share_5y": 0.51},
        ]
    )
    _write_metrics(output_dir / "metrics" / "sample_enhancement" / f"{symbol}_1y_vs_5y_model_comparison.csv", sample)
    _write_metrics(output_dir / "predictions" / "phase_05_comparison_fusion" / version / f"{symbol}_fusion_predictions.csv", pd.DataFrame({"date": ["2026-01-01"], "actual": [100]}))

    figure_paths = [
        output_dir / "figures" / "phase_02_statistical_models" / version / f"{symbol}_phase_02_actual_vs_predicted.png",
        output_dir / "figures" / "phase_03_machine_learning" / version / f"{symbol}_phase_03_actual_vs_predicted.png",
        output_dir / "figures" / "phase_04_deep_learning" / version / f"{symbol}_phase_04_actual_vs_predicted.png",
        output_dir / "figures" / "phase_05_comparison_fusion" / version / f"{symbol}_phase_05_actual_vs_fusion.png",
        output_dir / "figures" / "phase_05_comparison_fusion" / version / f"{symbol}_phase_05_metric_comparison.png",
        output_dir / "figures" / "phase_05_comparison_fusion" / version / f"{symbol}_phase_05_strategy_metric_comparison.png",
        output_dir / "figures" / "phase_05_comparison_fusion" / version / f"{symbol}_phase_05_bias_underprediction.png",
        output_dir / "figures" / "phase_05_comparison_fusion" / version / f"{symbol}_phase_05_fusion_weights.png",
        output_dir / "figures" / "sample_enhancement" / f"{symbol}_sample_enhancement_error_change_pct.png",
    ]
    for path in figure_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fake-png")

    report_path = output_dir / "reports" / "phase_05_comparison_fusion" / f"{version}.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("# P5 report\n", encoding="utf-8")


def _metric_row(
    model_name: str,
    mse: float,
    mae: float,
    rmse: float,
    r2: float,
    direction: float,
    mean_error: float,
    under: float,
    sharpe: float,
    backtest: float,
) -> dict[str, object]:
    return {
        "model_name": model_name,
        "split": "test",
        "rows": 10,
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "direction_accuracy": direction,
        "mean_error": mean_error,
        "under_prediction_share": under,
        "sharpe_ratio": sharpe,
        "backtest_return": backtest,
    }


def _write_metrics(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)


if __name__ == "__main__":
    unittest.main()
