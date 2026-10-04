"""Sequence-window data loading for phase 4 deep learning models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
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
class Phase04Split:
    """One scaled sequence split plus its unscaled target metadata."""

    metadata: pd.DataFrame
    x: np.ndarray
    y: np.ndarray
    y_scaled: np.ndarray


@dataclass(frozen=True)
class Phase04Dataset:
    """P4 sequence data split into train, validation, and test windows."""

    samples: pd.DataFrame
    train: Phase04Split
    validation: Phase04Split
    test: Phase04Split
    feature_columns: list[str]
    split_metadata: dict[str, Any]
    symbol: str
    target_column: str
    target_mode: str
    sequence_length: int
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    target_mean: float
    target_scale: float


def load_phase_04_dataset(
    processed_data_path: Path,
    split_metadata_path: Path,
    target_column: str = "close",
    target_mode: str = "price",
    sequence_length: int = 20,
    feature_columns: list[str] | None = None,
) -> Phase04Dataset:
    """Load P1 processed data and convert it into leakage-safe sequence windows."""

    normalized_target_mode = _normalize_target_mode(target_mode)
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2")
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
        raise ValueError(f"phase 4 currently expects one symbol, got: {symbols}")

    frame["day_index"] = (frame["date"] - frame["date"].min()).dt.days.astype(float)
    selected_features = list(feature_columns or DEFAULT_FEATURE_COLUMNS)
    missing_features = [column for column in selected_features if column not in frame.columns]
    if missing_features:
        raise ValueError(f"missing feature columns: {', '.join(missing_features)}")

    split_payload = json.loads(split_metadata_path.read_text(encoding="utf-8"))
    samples, x_raw, y = build_sequence_samples(
        frame=frame,
        feature_columns=selected_features,
        target_column=target_column,
        target_mode=normalized_target_mode,
        sequence_length=sequence_length,
    )
    if samples.empty:
        raise ValueError("sequence sample table is empty after leakage-safe alignment and NA removal")

    train_mask = samples["split"].astype(str) == "train"
    validation_mask = samples["split"].astype(str) == "validation"
    test_mask = samples["split"].astype(str) == "test"
    if not train_mask.any() or not validation_mask.any() or not test_mask.any():
        raise ValueError("train, validation, and test sequence splits must all be non-empty")

    train_x_raw = x_raw[train_mask.to_numpy()]
    feature_mean, feature_scale = _fit_feature_scaler(train_x_raw)
    target_mean, target_scale = _fit_target_scaler(y[train_mask.to_numpy()])

    x_scaled = _scale_features(x_raw, feature_mean, feature_scale)
    y_scaled = ((y - target_mean) / target_scale).astype(np.float32)

    return Phase04Dataset(
        samples=samples,
        train=_make_split(samples, x_scaled, y, y_scaled, train_mask),
        validation=_make_split(samples, x_scaled, y, y_scaled, validation_mask),
        test=_make_split(samples, x_scaled, y, y_scaled, test_mask),
        feature_columns=selected_features,
        split_metadata=split_payload,
        symbol=symbols[0],
        target_column=target_column,
        target_mode=normalized_target_mode,
        sequence_length=sequence_length,
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        target_mean=target_mean,
        target_scale=target_scale,
    )


def build_sequence_samples(
    frame: pd.DataFrame,
    feature_columns: list[str],
    target_column: str = "close",
    target_mode: str = "price",
    sequence_length: int = 20,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Build windows where days [t-L, t-1] predict the close at day t."""

    normalized_target_mode = _normalize_target_mode(target_mode)
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2")
    missing = [column for column in ["date", "symbol", "split", target_column, *feature_columns] if column not in frame.columns]
    if missing:
        raise ValueError(f"missing columns: {', '.join(missing)}")

    working = frame.copy()
    working["date"] = pd.to_datetime(working["date"], errors="coerce")
    for column in [target_column, *feature_columns]:
        working[column] = pd.to_numeric(working[column], errors="coerce")

    metadata_rows: list[dict[str, Any]] = []
    windows: list[np.ndarray] = []
    targets: list[float] = []

    for target_index in range(sequence_length, len(working)):
        window = working.iloc[target_index - sequence_length : target_index]
        target_row = working.iloc[target_index]
        feature_matrix = window[feature_columns].to_numpy(dtype=float)
        target_close = float(target_row[target_column])
        previous_close = float(window[target_column].iloc[-1])
        target_value = _build_target_value(
            previous_close=previous_close,
            target_close=target_close,
            target_mode=normalized_target_mode,
        )

        if np.isnan(feature_matrix).any() or np.isnan(target_close) or np.isnan(previous_close) or np.isnan(target_value):
            continue
        if pd.isna(target_row["date"]) or pd.isna(window["date"].iloc[0]) or pd.isna(window["date"].iloc[-1]):
            continue
        if not target_row["date"] > window["date"].iloc[-1]:
            continue

        metadata_rows.append(
            {
                "sequence_start_date": window["date"].iloc[0],
                "sequence_end_date": window["date"].iloc[-1],
                "target_date": target_row["date"],
                "symbol": str(target_row["symbol"]),
                "split": str(target_row["split"]),
                "previous_close": previous_close,
                "target_close": target_close,
                "target_value": target_value,
                "target_mode": normalized_target_mode,
                "sequence_length": int(sequence_length),
                "feature_count": int(len(feature_columns)),
            }
        )
        windows.append(feature_matrix.astype(np.float32))
        targets.append(target_value)

    samples = pd.DataFrame(metadata_rows)
    if not samples.empty:
        for column in ["sequence_start_date", "sequence_end_date", "target_date"]:
            samples[column] = pd.to_datetime(samples[column])
    if not windows:
        return samples, np.empty((0, sequence_length, len(feature_columns)), dtype=np.float32), np.empty((0,), dtype=np.float32)
    return samples.reset_index(drop=True), np.stack(windows).astype(np.float32), np.asarray(targets, dtype=np.float32)


def _normalize_target_mode(target_mode: str) -> str:
    normalized = str(target_mode).strip().lower()
    if normalized not in {"price", "log_return"}:
        raise ValueError("target_mode must be either 'price' or 'log_return'")
    return normalized


def _build_target_value(previous_close: float, target_close: float, target_mode: str) -> float:
    if target_mode == "price":
        return float(target_close)
    if previous_close <= 0.0 or target_close <= 0.0:
        return float("nan")
    return float(np.log(target_close / previous_close))


def _fit_feature_scaler(train_x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flattened = train_x.reshape(-1, train_x.shape[-1])
    feature_mean = flattened.mean(axis=0).astype(np.float32)
    feature_scale = flattened.std(axis=0).astype(np.float32)
    feature_scale = np.where(feature_scale < 1e-8, 1.0, feature_scale).astype(np.float32)
    return feature_mean, feature_scale


def _fit_target_scaler(train_y: np.ndarray) -> tuple[float, float]:
    target_mean = float(np.mean(train_y))
    target_scale = float(np.std(train_y))
    if target_scale < 1e-8:
        target_scale = 1.0
    return target_mean, target_scale


def _scale_features(x_raw: np.ndarray, feature_mean: np.ndarray, feature_scale: np.ndarray) -> np.ndarray:
    return ((x_raw - feature_mean.reshape(1, 1, -1)) / feature_scale.reshape(1, 1, -1)).astype(np.float32)


def _make_split(
    samples: pd.DataFrame,
    x_scaled: np.ndarray,
    y: np.ndarray,
    y_scaled: np.ndarray,
    mask: pd.Series,
) -> Phase04Split:
    index = mask.to_numpy()
    return Phase04Split(
        metadata=samples.loc[mask].copy().reset_index(drop=True),
        x=x_scaled[index].copy(),
        y=y[index].astype(np.float32).copy(),
        y_scaled=y_scaled[index].astype(np.float32).copy(),
    )
