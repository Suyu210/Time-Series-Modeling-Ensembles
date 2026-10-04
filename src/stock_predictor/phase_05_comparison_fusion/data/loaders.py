"""Load P1-P4 artifacts for phase 5 fusion."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from stock_predictor.phase_05_comparison_fusion.config import (
    Phase05Config,
    normalized_version,
    phase_prediction_path,
    resolve_processed_data_path,
    sample_enhancement_path,
)
from stock_predictor.phase_05_comparison_fusion.data.contracts import (
    validate_processed_features,
    validate_standard_predictions,
)


SOURCE_PHASES = (
    "phase_02_statistical_models",
    "phase_03_machine_learning",
    "phase_04_deep_learning",
)


@dataclass(frozen=True)
class Phase05Inputs:
    """Loaded inputs consumed by the phase 5 pipeline."""

    symbol: str
    dataset_version: str | None
    processed_features: pd.DataFrame
    predictions: pd.DataFrame
    sample_enhancement: pd.DataFrame
    source_paths: dict[str, Path]


def load_phase_05_inputs(config: Phase05Config) -> Phase05Inputs:
    """Load and validate P1-P4 artifacts for phase 5."""

    processed_path = resolve_processed_data_path(config)
    if not processed_path.exists():
        raise FileNotFoundError(f"missing processed feature file: {processed_path}")

    processed = pd.read_csv(processed_path)
    processed = _standardize_processed_features(processed)
    validate_processed_features(processed, symbol=config.symbol)

    frames: list[pd.DataFrame] = []
    source_paths: dict[str, Path] = {"processed_features": processed_path}
    for phase in SOURCE_PHASES:
        path = phase_prediction_path(config, phase)
        if not path.exists():
            raise FileNotFoundError(f"missing {phase} prediction file: {path}")
        raw = pd.read_csv(path)
        standardized = _standardize_prediction_frame(raw, phase=phase, processed_features=processed)
        frames.append(standardized)
        source_paths[phase] = path

    predictions = pd.concat(frames, ignore_index=True)
    predictions["model_name"] = predictions["model_name"].astype(str).str.lower()
    if config.model_subset:
        requested = {model.lower() for model in config.model_subset}
        predictions = predictions.loc[predictions["model_name"].isin(requested)].copy()

    validate_standard_predictions(predictions, symbol=config.symbol, required_models=config.model_subset)

    sample_path = sample_enhancement_path(config)
    use_sample = config.profile_mode == "retrospective_test_informed" and sample_path.exists()
    sample = pd.read_csv(sample_path) if use_sample else pd.DataFrame()
    if use_sample:
        source_paths["sample_enhancement"] = sample_path

    return Phase05Inputs(
        symbol=config.symbol.upper(),
        dataset_version=normalized_version(config),
        processed_features=processed,
        predictions=predictions,
        sample_enhancement=sample,
        source_paths=source_paths,
    )


def _standardize_processed_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"])
    result["symbol"] = result["symbol"].astype(str).str.upper()
    result["split"] = result["split"].astype(str)
    result = result.sort_values("date").reset_index(drop=True)
    return result


def _standardize_prediction_frame(
    frame: pd.DataFrame,
    phase: str,
    processed_features: pd.DataFrame,
) -> pd.DataFrame:
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"])
    result["symbol"] = result["symbol"].astype(str).str.upper()
    result["model_name"] = result["model_name"].astype(str).str.lower()
    result["split"] = result["split"].astype(str)
    if "feature_date" not in result.columns:
        result["feature_date"] = _infer_feature_dates(result["date"], processed_features)
    else:
        result["feature_date"] = pd.to_datetime(result["feature_date"])
    result["source_phase"] = phase
    result["model_information_protocol"] = (
        "split_block_forecast" if phase == "phase_02_statistical_models"
        else "rolling_observed_history_one_step"
    )

    for column in ("y_true", "y_pred", "previous_close", "actual_return", "predicted_return", "position", "strategy_return"):
        result[column] = pd.to_numeric(result[column], errors="coerce")

    columns = [
        "date",
        "feature_date",
        "symbol",
        "model_name",
        "source_phase",
        "model_information_protocol",
        "split",
        "y_true",
        "y_pred",
        "previous_close",
        "actual_return",
        "predicted_return",
        "position",
        "strategy_return",
    ]
    return result[columns].sort_values(["date", "model_name"]).reset_index(drop=True)


def _infer_feature_dates(target_dates: pd.Series, processed_features: pd.DataFrame) -> pd.Series:
    dates = pd.to_datetime(processed_features["date"]).sort_values().reset_index(drop=True)
    inferred: list[pd.Timestamp] = []
    for target_date in pd.to_datetime(target_dates):
        pos = int(dates.searchsorted(target_date, side="left")) - 1
        if pos < 0:
            raise ValueError(f"cannot infer feature_date before target date {target_date.date()}")
        inferred.append(pd.Timestamp(dates.iloc[pos]))
    return pd.Series(inferred, index=target_dates.index)
