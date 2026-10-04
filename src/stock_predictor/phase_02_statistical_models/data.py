"""Data loading contract for phase 2 statistical models."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from stock_predictor.phase_01_data_preparation.data.schema import validate_processed_data_contract


@dataclass(frozen=True)
class Phase02Dataset:
    """Processed P1 data split into train, validation, and test frames."""

    frame: pd.DataFrame
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame
    split_metadata: dict[str, Any]
    symbol: str
    target_column: str


def load_phase_02_dataset(
    processed_data_path: Path,
    split_metadata_path: Path,
    target_column: str = "close",
) -> Phase02Dataset:
    """Load and validate the P1 processed feature table for P2."""

    if not processed_data_path.exists():
        raise FileNotFoundError(f"processed data not found: {processed_data_path}")
    if not split_metadata_path.exists():
        raise FileNotFoundError(f"split metadata not found: {split_metadata_path}")

    frame = pd.read_csv(processed_data_path)
    validation = validate_processed_data_contract(frame)
    if not validation.ok:
        raise ValueError("processed data failed contract validation: " + "; ".join(validation.errors))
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
        raise ValueError(f"phase 2 currently expects one symbol, got: {symbols}")

    frame["previous_close"] = frame["close"].shift(1)

    split_payload = json.loads(split_metadata_path.read_text(encoding="utf-8"))
    _check_split_counts(frame, split_payload)

    train = _split(frame, "train")
    validation_frame = _split(frame, "validation")
    test = _split(frame, "test")
    if train.empty or validation_frame.empty or test.empty:
        raise ValueError("train, validation, and test splits must all be non-empty")

    return Phase02Dataset(
        frame=frame,
        train=train,
        validation=validation_frame,
        test=test,
        split_metadata=split_payload,
        symbol=symbols[0],
        target_column=target_column,
    )


def _split(frame: pd.DataFrame, split_name: str) -> pd.DataFrame:
    return frame.loc[frame["split"].astype(str) == split_name].copy().reset_index(drop=True)


def _check_split_counts(frame: pd.DataFrame, split_payload: dict[str, Any]) -> None:
    expected = split_payload.get("splits", {})
    for split_name, item in expected.items():
        if "rows" not in item:
            continue
        actual_rows = int((frame["split"].astype(str) == split_name).sum())
        expected_rows = int(item["rows"])
        if actual_rows != expected_rows:
            raise ValueError(
                f"split row count mismatch for {split_name}: expected {expected_rows}, got {actual_rows}"
            )
