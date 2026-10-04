"""Price data cleaning and quality reporting."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from stock_predictor.phase_01_data_preparation.data.schema import NUMERIC_PRICE_COLUMNS, STANDARD_PRICE_COLUMNS


@dataclass(frozen=True)
class DataQualitySummary:
    """Compact quality summary for a canonical price frame."""

    row_count: int
    start_date: str
    end_date: str
    duplicate_dates: int
    missing_by_column: dict[str, int]
    schema_errors: list[str]


def clean_price_frame(frame: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """Return a canonical, sorted, de-duplicated daily price frame."""

    cleaned = frame.copy()
    cleaned.columns = [str(column).strip().lower().replace(" ", "_") for column in cleaned.columns]

    rename_map = {
        "datetime": "date",
        "time": "date",
        "adj_close": "adjusted_close",
        "adj close": "adjusted_close",
        "adjusted close": "adjusted_close",
        "adjclose": "adjusted_close",
    }
    cleaned = cleaned.rename(columns=rename_map)

    for column in STANDARD_PRICE_COLUMNS:
        if column not in cleaned.columns:
            cleaned[column] = pd.NA

    cleaned["date"] = pd.to_datetime(cleaned["date"], errors="coerce").dt.date
    cleaned["symbol"] = cleaned["symbol"].fillna(symbol).astype(str).str.upper()

    for column in NUMERIC_PRICE_COLUMNS:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned["adjusted_close"] = cleaned["adjusted_close"].fillna(cleaned["close"])

    missing_amount = cleaned["amount"].isna() & cleaned["close"].notna() & cleaned["volume"].notna()
    cleaned.loc[missing_amount, "amount"] = cleaned.loc[missing_amount, "close"] * cleaned.loc[missing_amount, "volume"]

    cleaned = cleaned.dropna(subset=["date", "open", "high", "low", "close", "volume"])
    cleaned = cleaned.sort_values("date")
    cleaned = cleaned.drop_duplicates(subset=["date"], keep="last")
    cleaned = cleaned[STANDARD_PRICE_COLUMNS].reset_index(drop=True)
    return cleaned


def summarize_quality(frame: pd.DataFrame, schema_errors: list[str] | None = None) -> DataQualitySummary:
    """Build a quality summary for reports."""

    if frame.empty:
        return DataQualitySummary(
            row_count=0,
            start_date="",
            end_date="",
            duplicate_dates=0,
            missing_by_column={column: 0 for column in frame.columns},
            schema_errors=schema_errors or [],
        )

    dates = pd.to_datetime(frame["date"], errors="coerce")
    return DataQualitySummary(
        row_count=int(len(frame)),
        start_date=str(dates.min().date()),
        end_date=str(dates.max().date()),
        duplicate_dates=int(dates.duplicated().sum()),
        missing_by_column={column: int(frame[column].isna().sum()) for column in frame.columns},
        schema_errors=schema_errors or [],
    )
