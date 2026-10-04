"""Artifact catalog helpers for phase 6."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ArtifactRecord:
    """A single artifact used by the final report or demo."""

    category: str
    label: str
    path: Path
    required: bool = True

    @property
    def exists(self) -> bool:
        return self.path.exists()

    @property
    def size_bytes(self) -> int:
        return self.path.stat().st_size if self.exists and self.path.is_file() else 0


def build_artifact_catalog(output_dir: Path, symbol: str, dataset_version: str) -> list[ArtifactRecord]:
    """Return the expected phase 6 evidence catalog."""

    metrics = output_dir / "metrics"
    figures = output_dir / "figures"
    reports = output_dir / "reports"
    predictions = output_dir / "predictions"

    return [
        ArtifactRecord("data", "P1 processed features", output_dir / "data" / "processed" / dataset_version / f"{symbol}_daily_features.csv"),
        ArtifactRecord("data", "P1 split metadata", output_dir / "data" / "processed" / dataset_version / f"{symbol}_splits.json"),
        ArtifactRecord("metrics", "P2 statistical metrics", metrics / "phase_02_statistical_models" / dataset_version / f"{symbol}_statistical_metrics.csv"),
        ArtifactRecord("metrics", "P3 machine learning metrics", metrics / "phase_03_machine_learning" / dataset_version / f"{symbol}_machine_learning_metrics.csv"),
        ArtifactRecord("metrics", "P4 deep learning metrics", metrics / "phase_04_deep_learning" / dataset_version / f"{symbol}_deep_learning_metrics.csv"),
        ArtifactRecord("metrics", "P5 fusion metrics", metrics / "phase_05_comparison_fusion" / dataset_version / f"{symbol}_fusion_metrics.csv"),
        ArtifactRecord("metrics", "Sample enhancement comparison", metrics / "sample_enhancement" / f"{symbol}_1y_vs_5y_model_comparison.csv"),
        ArtifactRecord("predictions", "P5 fusion predictions", predictions / "phase_05_comparison_fusion" / dataset_version / f"{symbol}_fusion_predictions.csv"),
        ArtifactRecord("figure", "P2 actual vs predicted", figures / "phase_02_statistical_models" / dataset_version / f"{symbol}_phase_02_actual_vs_predicted.png"),
        ArtifactRecord("figure", "P3 actual vs predicted", figures / "phase_03_machine_learning" / dataset_version / f"{symbol}_phase_03_actual_vs_predicted.png"),
        ArtifactRecord("figure", "P4 actual vs predicted", figures / "phase_04_deep_learning" / dataset_version / f"{symbol}_phase_04_actual_vs_predicted.png"),
        ArtifactRecord("figure", "P5 actual vs fusion", figures / "phase_05_comparison_fusion" / dataset_version / f"{symbol}_phase_05_actual_vs_fusion.png"),
        ArtifactRecord("figure", "P5 error and fit metrics", figures / "phase_05_comparison_fusion" / dataset_version / f"{symbol}_phase_05_metric_comparison.png"),
        ArtifactRecord("figure", "P5 strategy metrics", figures / "phase_05_comparison_fusion" / dataset_version / f"{symbol}_phase_05_strategy_metric_comparison.png"),
        ArtifactRecord("figure", "P5 bias and underprediction", figures / "phase_05_comparison_fusion" / dataset_version / f"{symbol}_phase_05_bias_underprediction.png"),
        ArtifactRecord("figure", "P5 fusion weights", figures / "phase_05_comparison_fusion" / dataset_version / f"{symbol}_phase_05_fusion_weights.png"),
        ArtifactRecord("figure", "Sample enhancement error change", figures / "sample_enhancement" / f"{symbol}_sample_enhancement_error_change_pct.png"),
        ArtifactRecord("report", "P5 delivery report", reports / "phase_05_comparison_fusion" / f"{dataset_version}.md"),
    ]
