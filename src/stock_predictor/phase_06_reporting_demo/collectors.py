"""Collect evidence from P1-P5 outputs for phase 6 reports."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from stock_predictor.phase_06_reporting_demo.asset_catalog import ArtifactRecord, build_artifact_catalog
from stock_predictor.phase_06_reporting_demo.config import Phase06Config


@dataclass(frozen=True)
class Phase06Evidence:
    """Evidence bundle consumed by final report builders."""

    config: Phase06Config
    fusion_metrics: pd.DataFrame
    sample_enhancement: pd.DataFrame
    p2_metrics: pd.DataFrame
    p3_metrics: pd.DataFrame
    p4_metrics: pd.DataFrame
    artifacts: list[ArtifactRecord]


def collect_phase_06_evidence(config: Phase06Config) -> Phase06Evidence:
    """Load P1-P5 outputs required by phase 6."""

    output_dir = Path(config.output_dir)
    symbol = config.symbol
    version = config.dataset_version
    metrics_dir = output_dir / "metrics"

    p2_metrics = _read_csv(metrics_dir / "phase_02_statistical_models" / version / f"{symbol}_statistical_metrics.csv")
    p3_metrics = _read_csv(metrics_dir / "phase_03_machine_learning" / version / f"{symbol}_machine_learning_metrics.csv")
    p4_metrics = _read_csv(metrics_dir / "phase_04_deep_learning" / version / f"{symbol}_deep_learning_metrics.csv")
    fusion_metrics = _read_csv(metrics_dir / "phase_05_comparison_fusion" / version / f"{symbol}_fusion_metrics.csv")
    sample_enhancement = _read_csv(metrics_dir / "sample_enhancement" / f"{symbol}_1y_vs_5y_model_comparison.csv")
    artifacts = build_artifact_catalog(output_dir, symbol=symbol, dataset_version=version)

    return Phase06Evidence(
        config=config,
        fusion_metrics=fusion_metrics,
        sample_enhancement=sample_enhancement,
        p2_metrics=p2_metrics,
        p3_metrics=p3_metrics,
        p4_metrics=p4_metrics,
        artifacts=artifacts,
    )


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"required phase 6 input is missing: {path}")
    return pd.read_csv(path)
