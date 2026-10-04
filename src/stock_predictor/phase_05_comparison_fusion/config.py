"""Configuration and path helpers for phase 5 fusion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from stock_predictor.shared.experiments import append_dataset_version, normalize_dataset_version


PHASE = "phase_05_comparison_fusion"
DEFAULT_MODELS = ("arima", "prophet", "random_forest", "xgboost", "lstm", "transformer")


@dataclass(frozen=True)
class Phase05Config:
    """Configuration for the phase 5 fusion pipeline."""

    symbol: str = "NVDA"
    output_dir: Path = Path("outputs")
    processed_data_path: Path | None = None
    dataset_version: str | None = None
    model_subset: tuple[str, ...] = DEFAULT_MODELS
    anchor_model: str = "prophet"
    run_mode: str = "research_evaluation"
    use_existing_predictions: bool = True
    regenerate_missing: bool = False
    growth_repricing_assumption: bool = True
    profile_mode: str = "validation_only"


def normalized_version(config: Phase05Config) -> str | None:
    """Return the normalized dataset version for a config."""

    return normalize_dataset_version(config.dataset_version)


def versioned_output_root(config: Phase05Config, section: str, phase: str = PHASE) -> Path:
    """Return a version-aware output root such as outputs/metrics/phase_05/..."""

    return append_dataset_version(config.output_dir / section / phase, normalized_version(config))


def report_path(config: Phase05Config) -> Path:
    """Return the version-aware phase 5 report path."""

    version = normalized_version(config)
    if version:
        return config.output_dir / "reports" / PHASE / f"{version}.md"
    return config.output_dir / "reports" / f"{PHASE}.md"


def resolve_processed_data_path(config: Phase05Config) -> Path:
    """Return the P1 processed features path consumed by phase 5."""

    if config.processed_data_path is not None:
        return config.processed_data_path
    root = append_dataset_version(config.output_dir / "data" / "processed", normalized_version(config))
    return root / f"{config.symbol.upper()}_daily_features.csv"


def phase_prediction_path(config: Phase05Config, phase: str) -> Path:
    """Return the prediction path for a source phase."""

    symbol = config.symbol.upper()
    version = normalized_version(config)
    root = append_dataset_version(config.output_dir / "predictions" / phase, version)
    filenames = {
        "phase_02_statistical_models": f"{symbol}_statistical_predictions.csv",
        "phase_03_machine_learning": f"{symbol}_machine_learning_predictions.csv",
        "phase_04_deep_learning": f"{symbol}_deep_learning_predictions.csv",
    }
    if phase not in filenames:
        raise ValueError(f"unknown source phase: {phase}")
    return root / filenames[phase]


def sample_enhancement_path(config: Phase05Config) -> Path:
    """Return the shared sample-enhancement comparison path."""

    return config.output_dir / "metrics" / "sample_enhancement" / f"{config.symbol.upper()}_1y_vs_5y_model_comparison.csv"
