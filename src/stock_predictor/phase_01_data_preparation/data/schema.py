"""Canonical price data schema for the project."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class ColumnSpec:
    """Human-readable contract for a data column."""

    name: str
    dtype: str
    nullable: bool
    role: str
    description: str


@dataclass(frozen=True)
class FeatureSpec:
    """Human-readable contract for an engineered feature."""

    name: str
    source_columns: tuple[str, ...]
    lookback_window: int | None
    purpose: str
    leakage_rule: str


STANDARD_PRICE_COLUMNS = [
    "date",
    "open",
    "high",
    "low",
    "close",
    "adjusted_close",
    "volume",
    "amount",
    "symbol",
]

NUMERIC_PRICE_COLUMNS = ["open", "high", "low", "close", "adjusted_close", "volume", "amount"]

TECHNICAL_FEATURE_COLUMNS = [
    "return_1d",
    "ma_5",
    "ma_10",
    "ma_20",
    "volatility_20",
    "rsi_14",
    "bollinger_mid_20",
    "bollinger_upper_20",
    "bollinger_lower_20",
    "macd",
    "macd_signal",
    "macd_hist",
]

PROCESSED_DATA_COLUMNS = STANDARD_PRICE_COLUMNS + TECHNICAL_FEATURE_COLUMNS + ["split"]

MODEL_REQUIRED_COLUMNS = [
    "date",
    "symbol",
    "close",
    "adjusted_close",
    "split",
]

PRICE_FIELD_SPECS = [
    ColumnSpec("date", "date", False, "primary time key", "Trading date returned by the public data source."),
    ColumnSpec("open", "float", False, "raw market price", "Daily open price."),
    ColumnSpec("high", "float", False, "raw market price", "Daily high price."),
    ColumnSpec("low", "float", False, "raw market price", "Daily low price."),
    ColumnSpec("close", "float", False, "default target", "Daily close price, used as the default prediction target."),
    ColumnSpec(
        "adjusted_close",
        "float",
        False,
        "adjusted price reference",
        "Split/dividend-adjusted close when the source provides it; falls back to close if unavailable.",
    ),
    ColumnSpec("volume", "float", False, "liquidity", "Daily traded volume."),
    ColumnSpec(
        "amount",
        "float",
        False,
        "liquidity estimate",
        "Daily traded amount; for Yahoo Finance phase 1 this is estimated as close * volume.",
    ),
    ColumnSpec("symbol", "string", False, "entity key", "Ticker symbol, normalized to uppercase."),
]

TECHNICAL_FEATURE_SPECS = [
    FeatureSpec("return_1d", ("close",), 1, "Daily return for trend and risk features.", "Uses current and previous close only."),
    FeatureSpec("ma_5", ("close",), 5, "Short moving-average trend.", "Rolling window is backward-looking."),
    FeatureSpec("ma_10", ("close",), 10, "Medium-short moving-average trend.", "Rolling window is backward-looking."),
    FeatureSpec("ma_20", ("close",), 20, "Medium trend baseline.", "Rolling window is backward-looking."),
    FeatureSpec("volatility_20", ("return_1d",), 20, "Recent realized volatility.", "Rolling window is backward-looking."),
    FeatureSpec("rsi_14", ("close",), 14, "Momentum and overbought/oversold signal.", "Rolling window is backward-looking."),
    FeatureSpec("bollinger_mid_20", ("close",), 20, "Bollinger center line.", "Rolling window is backward-looking."),
    FeatureSpec("bollinger_upper_20", ("close",), 20, "Upper volatility band.", "Rolling window is backward-looking."),
    FeatureSpec("bollinger_lower_20", ("close",), 20, "Lower volatility band.", "Rolling window is backward-looking."),
    FeatureSpec("macd", ("close",), 26, "EMA trend difference.", "Uses exponential moving averages through the current row only."),
    FeatureSpec("macd_signal", ("macd",), 9, "MACD signal line.", "Uses MACD values through the current row only."),
    FeatureSpec("macd_hist", ("macd", "macd_signal"), None, "MACD momentum histogram.", "Uses same-row MACD and signal values only."),
]


@dataclass(frozen=True)
class SchemaValidationResult:
    """Result of a price schema validation pass."""

    ok: bool
    errors: list[str]


def validate_price_schema(frame: pd.DataFrame) -> SchemaValidationResult:
    """Validate that a price frame follows the project canonical schema."""

    errors: list[str] = []

    missing = [column for column in STANDARD_PRICE_COLUMNS if column not in frame.columns]
    if missing:
        errors.append(f"missing columns: {', '.join(missing)}")

    if "date" in frame.columns:
        dates = pd.to_datetime(frame["date"], errors="coerce")
        if dates.isna().any():
            errors.append("date contains invalid values")
        if not dates.is_monotonic_increasing:
            errors.append("date is not sorted ascending")
        if dates.duplicated().any():
            errors.append("date contains duplicates")

    for column in NUMERIC_PRICE_COLUMNS:
        if column in frame.columns and not pd.api.types.is_numeric_dtype(frame[column]):
            errors.append(f"{column} is not numeric")

    if "symbol" in frame.columns and frame["symbol"].isna().any():
        errors.append("symbol contains missing values")

    return SchemaValidationResult(ok=not errors, errors=errors)


def validate_processed_data_contract(frame: pd.DataFrame) -> SchemaValidationResult:
    """Validate the processed feature table consumed by model stages."""

    result = validate_price_schema(frame)
    errors = list(result.errors)

    missing = [column for column in PROCESSED_DATA_COLUMNS if column not in frame.columns]
    if missing:
        errors.append(f"missing processed columns: {', '.join(missing)}")

    for column in TECHNICAL_FEATURE_COLUMNS:
        if column in frame.columns and not pd.api.types.is_numeric_dtype(frame[column]):
            errors.append(f"{column} is not numeric")

    if "split" in frame.columns:
        allowed = {"train", "validation", "test"}
        actual = set(frame["split"].dropna().astype(str))
        unexpected = sorted(actual - allowed)
        missing_splits = sorted(allowed - actual)
        if unexpected:
            errors.append(f"split contains unexpected values: {', '.join(unexpected)}")
        if missing_splits:
            errors.append(f"split is missing values: {', '.join(missing_splits)}")

    return SchemaValidationResult(ok=not errors, errors=errors)
