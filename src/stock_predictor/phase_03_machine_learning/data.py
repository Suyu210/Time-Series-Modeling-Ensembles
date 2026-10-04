"""Data loading and supervised sample construction for phase 3."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from stock_predictor.phase_01_data_preparation.data.schema import (
    TECHNICAL_FEATURE_COLUMNS,
    validate_processed_data_contract,
)


DEFAULT_FEATURE_COLUMNS = [
    "day_index",
    "open",
    "high",
    "low",
    "close",
    "adjusted_close",
    "volume",
    "amount",
    *TECHNICAL_FEATURE_COLUMNS,
]


@dataclass(frozen=True)
class Phase03Dataset:
    """Supervised P3 data split into train, validation, and test frames."""

    samples: pd.DataFrame
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    feature_columns: list[str]
    split_metadata: dict[str, Any]
    symbol: str
    target_column: str


def load_phase_03_dataset(
    processed_data_path: Path,
    split_metadata_path: Path,
    target_column: str = "close",
    feature_columns: list[str] | None = None,
) -> Phase03Dataset:
    """Load P1 processed data and convert it into one-day-ahead supervised samples."""

    if not processed_data_path.exists():
        raise FileNotFoundError(f"processed data not found: {processed_data_path}")
    if not split_metadata_path.exists():
        raise FileNotFoundError(f"split metadata not found: {split_metadata_path}")

    frame = pd.read_csv(processed_data_path)
    validation_result = validate_processed_data_contract(frame)
    if not validation_result.ok:
        raise ValueError("processed data failed contract validation: " + "; ".join(validation_result.errors))
    if target_column not in frame.columns:
        raise ValueError(f"target column not found: {target_column}")

    frame = frame.copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    if frame["date"].isna().any():
        raise ValueError("date column contains invalid values")
    frame = frame.sort_values("date").reset_index(drop=True)
    if frame["date"].duplicated().any():
        raise ValueError("date column contains duplicate values")

    symbols = sorted(set(frame["symbol"].astype(str)))
    if len(symbols) != 1:
        raise ValueError(f"phase 3 currently expects one symbol, got: {symbols}")

    frame["day_index"] = (frame["date"] - frame["date"].min()).dt.days.astype(float)
    selected_features = list(feature_columns or DEFAULT_FEATURE_COLUMNS)
    missing_features = [column for column in selected_features if column not in frame.columns]
    if missing_features:
        raise ValueError(f"missing feature columns: {', '.join(missing_features)}")

    split_payload = json.loads(split_metadata_path.read_text(encoding="utf-8"))
    samples = build_supervised_samples(frame, selected_features, target_column=target_column)
    if samples.empty:
        raise ValueError("supervised sample table is empty after leakage-safe alignment and NA removal")

    train = _split(samples, "train")
    validation = _split(samples, "validation")
    test = _split(samples, "test")
    if train.empty or validation.empty or test.empty:
        raise ValueError("train, validation, and test supervised splits must all be non-empty")

    return Phase03Dataset(
        samples=samples,
        train=train,
        validation=validation,
        test=test,
        feature_columns=selected_features,
        split_metadata=split_payload,
        symbol=symbols[0],
        target_column=target_column,
    )


def build_supervised_samples(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str = "close",
) -> pd.DataFrame:
    """Build rows where features at day t predict target at day t+1."""

    features = frame[["date", "symbol", "split", *feature_columns]].copy()
    target = frame[["date", "split", target_column]].shift(-1)

    samples = features.copy()
    samples = samples.rename(columns={"date": "feature_date"})
    samples["previous_close"] = frame[target_column]
    samples["target_date"] = target["date"]
    samples["target_split"] = target["split"]
    samples["target_close"] = target[target_column]
    samples["split"] = samples["target_split"]

    ordered_columns = [
        "feature_date",
        "target_date",
        "symbol",
        "split",
        "previous_close",
        "target_close",
        *feature_columns,
    ]
    samples = samples[ordered_columns]
    samples["feature_date"] = pd.to_datetime(samples["feature_date"], errors="coerce")
    samples["target_date"] = pd.to_datetime(samples["target_date"], errors="coerce")

    for column in ["previous_close", "target_close", *feature_columns]:
        samples[column] = pd.to_numeric(samples[column], errors="coerce")

    samples = samples.dropna(subset=["feature_date", "target_date", "split", "previous_close", "target_close", *feature_columns])
    samples = samples.loc[samples["target_date"] > samples["feature_date"]].copy()
    samples = samples.reset_index(drop=True)
    return samples


def _split(samples: pd.DataFrame, split_name: str) -> pd.DataFrame:
    return samples.loc[samples["split"].astype(str) == split_name].copy().reset_index(drop=True)
