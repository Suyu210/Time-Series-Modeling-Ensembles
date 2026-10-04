"""Input contract checks for phase 5 fusion."""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd


REQUIRED_PROCESSED_COLUMNS = {
    "date",
    "open",
    "high",
    "low",
    "close",
    "adjusted_close",
    "volume",
    "amount",
    "symbol",
    "return_1d",
    "ma_5",
    "ma_20",
    "volatility_20",
    "rsi_14",
    "bollinger_upper_20",
    "bollinger_lower_20",
    "macd_hist",
    "split",
}

REQUIRED_PREDICTION_COLUMNS = {
    "date",
    "feature_date",
    "symbol",
    "model_name",
    "split",
    "y_true",
    "y_pred",
    "previous_close",
    "actual_return",
    "predicted_return",
    "position",
    "strategy_return",
}


def validate_processed_features(frame: pd.DataFrame, symbol: str) -> None:
    """Validate the P1 processed feature contract."""

    missing = sorted(REQUIRED_PROCESSED_COLUMNS.difference(frame.columns))
    if missing:
        raise ValueError(f"processed features missing columns: {missing}")
    if frame.empty:
        raise ValueError("processed features are empty")
    symbols = set(frame["symbol"].astype(str).str.upper().unique())
    expected = symbol.upper()
    if symbols != {expected}:
        raise ValueError(f"processed feature symbol mismatch: expected {expected}, got {sorted(symbols)}")
    required_splits = {"train", "validation", "test"}
    splits = set(frame["split"].astype(str).unique())
    if not required_splits.issubset(splits):
        raise ValueError(f"processed features must include {sorted(required_splits)}, got {sorted(splits)}")
    dates = pd.to_datetime(frame["date"])
    if dates.duplicated().any():
        duplicates = frame.loc[dates.duplicated(), "date"].astype(str).head(5).tolist()
        raise ValueError(f"processed features contain duplicate dates: {duplicates}")


def validate_standard_predictions(
    predictions: pd.DataFrame,
    symbol: str,
    required_models: Iterable[str],
    tolerance: float = 1e-8,
) -> None:
    """Validate the unified P2/P3/P4 prediction matrix contract."""

    missing = sorted(REQUIRED_PREDICTION_COLUMNS.difference(predictions.columns))
    if missing:
        raise ValueError(f"predictions missing columns: {missing}")
    if predictions.empty:
        raise ValueError("predictions are empty")

    expected_symbol = symbol.upper()
    symbols = set(predictions["symbol"].astype(str).str.upper().unique())
    if symbols != {expected_symbol}:
        raise ValueError(f"prediction symbol mismatch: expected {expected_symbol}, got {sorted(symbols)}")

    required_model_set = {model.lower() for model in required_models}
    actual_models = set(predictions["model_name"].astype(str).str.lower().unique())
    missing_models = sorted(required_model_set.difference(actual_models))
    if missing_models:
        raise ValueError(f"predictions missing required models: {missing_models}")

    required_splits = {"validation", "test"}
    splits = set(predictions["split"].astype(str).unique())
    if not required_splits.issubset(splits):
        raise ValueError(f"predictions must include {sorted(required_splits)}, got {sorted(splits)}")

    duplicate_mask = predictions.duplicated(["date", "split", "model_name"])
    if duplicate_mask.any():
        duplicates = predictions.loc[duplicate_mask, ["date", "split", "model_name"]].head(5)
        raise ValueError(f"duplicate date/split/model predictions: {duplicates.to_dict(orient='records')}")

    reference_index: set[tuple[pd.Timestamp, str]] | None = None
    for model_name, group in predictions.groupby("model_name"):
        model_index = set(zip(pd.to_datetime(group["date"]), group["split"].astype(str), strict=False))
        if reference_index is None:
            reference_index = model_index
        elif model_index != reference_index:
            raise ValueError(f"model {model_name} does not share the same date/split index as other models")

    grouped = predictions.groupby(["date", "split"], sort=False)
    for column in ("y_true", "previous_close", "actual_return"):
        spread = grouped[column].agg(lambda values: float(np.nanmax(values) - np.nanmin(values)))
        bad = spread[spread > tolerance]
        if not bad.empty:
            key = bad.index[0]
            raise ValueError(f"column {column} is not aligned for date/split {key}")


def validate_no_scenario_leakage(scenario_features: pd.DataFrame) -> None:
    """Guard against scenario features that directly include target outcomes."""

    forbidden = {"y_true", "actual", "actual_return", "strategy_return", "residual", "error"}
    leaked = sorted(forbidden.intersection(scenario_features.columns))
    if leaked:
        raise ValueError(f"scenario features contain target-leaking columns: {leaked}")
