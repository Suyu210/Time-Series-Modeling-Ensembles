"""Time-series split utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class SplitMetadata:
    """Metadata for a chronological train/validation/test split."""

    train_rows: int
    validation_rows: int
    test_rows: int
    train_start: str
    train_end: str
    validation_start: str
    validation_end: str
    test_start: str
    test_end: str

    def to_dict(self) -> dict[str, object]:
        return {
            "train": {
                "rows": self.train_rows,
                "start_date": self.train_start,
                "end_date": self.train_end,
            },
            "validation": {
                "rows": self.validation_rows,
                "start_date": self.validation_start,
                "end_date": self.validation_end,
            },
            "test": {
                "rows": self.test_rows,
                "start_date": self.test_start,
                "end_date": self.test_end,
            },
        }


def assign_time_splits(
    frame: pd.DataFrame,
    train_ratio: float = 0.7,
    validation_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[pd.DataFrame, SplitMetadata]:
    """Assign chronological train/validation/test labels."""

    _validate_ratios(train_ratio, validation_ratio, test_ratio)
    if len(frame) < 10:
        raise ValueError("at least 10 rows are required for a stable time split")

    split_frame = frame.sort_values("date").reset_index(drop=True).copy()
    row_count = len(split_frame)
    train_end = int(row_count * train_ratio)
    validation_end = train_end + int(row_count * validation_ratio)

    train_end = max(1, train_end)
    validation_end = max(train_end + 1, validation_end)
    validation_end = min(validation_end, row_count - 1)

    split_frame["split"] = "test"
    split_frame.loc[: train_end - 1, "split"] = "train"
    split_frame.loc[train_end : validation_end - 1, "split"] = "validation"

    metadata = _build_metadata(split_frame)
    return split_frame, metadata


def assign_splits_from_metadata(
    frame: pd.DataFrame,
    split_payload: dict[str, Any],
) -> tuple[pd.DataFrame, SplitMetadata]:
    """Assign splits by reusing validation/test date windows from existing metadata."""

    if len(frame) < 10:
        raise ValueError("at least 10 rows are required for a stable time split")

    validation_start = _split_date(split_payload, "validation", "start_date")
    validation_end = _split_date(split_payload, "validation", "end_date")
    test_start = _split_date(split_payload, "test", "start_date")
    test_end = _split_date(split_payload, "test", "end_date")
    if validation_start > validation_end:
        raise ValueError("validation start_date must be on or before validation end_date")
    if test_start > test_end:
        raise ValueError("test start_date must be on or before test end_date")
    if validation_end >= test_start:
        raise ValueError("validation window must end before test window starts")

    split_frame = frame.sort_values("date").reset_index(drop=True).copy()
    dates = pd.to_datetime(split_frame["date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("date column contains invalid values")

    split_frame["split"] = pd.NA
    split_frame.loc[dates < validation_start, "split"] = "train"
    split_frame.loc[dates.between(validation_start, validation_end), "split"] = "validation"
    split_frame.loc[dates.between(test_start, test_end), "split"] = "test"

    unmatched = split_frame.loc[split_frame["split"].isna(), "date"]
    if not unmatched.empty:
        raise ValueError(
            "split template does not cover all non-training rows; unmatched date range: "
            f"{unmatched.iloc[0]} to {unmatched.iloc[-1]}"
        )

    metadata = _build_metadata(split_frame)
    return split_frame, metadata


def _validate_ratios(train_ratio: float, validation_ratio: float, test_ratio: float) -> None:
    ratios = [train_ratio, validation_ratio, test_ratio]
    if any(ratio <= 0 for ratio in ratios):
        raise ValueError("split ratios must be positive")
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("split ratios must sum to 1.0")


def _split_date(split_payload: dict[str, Any], split_name: str, key: str) -> pd.Timestamp:
    try:
        value = split_payload["splits"][split_name][key]
    except KeyError as exc:
        raise ValueError(f"split metadata missing splits.{split_name}.{key}") from exc
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"split metadata has invalid date for splits.{split_name}.{key}: {value}")
    return pd.Timestamp(parsed).normalize()


def _build_metadata(frame: pd.DataFrame) -> SplitMetadata:
    groups = {name: group for name, group in frame.groupby("split", sort=False)}
    for required in ("train", "validation", "test"):
        if required not in groups or groups[required].empty:
            raise ValueError(f"{required} split is empty")

    train = groups["train"]
    validation = groups["validation"]
    test = groups["test"]

    return SplitMetadata(
        train_rows=int(len(train)),
        validation_rows=int(len(validation)),
        test_rows=int(len(test)),
        train_start=str(train["date"].iloc[0]),
        train_end=str(train["date"].iloc[-1]),
        validation_start=str(validation["date"].iloc[0]),
        validation_end=str(validation["date"].iloc[-1]),
        test_start=str(test["date"].iloc[0]),
        test_end=str(test["date"].iloc[-1]),
    )
