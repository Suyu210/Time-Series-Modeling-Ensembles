"""Yahoo Finance daily price downloader using the public chart endpoint."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"


@dataclass(frozen=True)
class YahooFinanceClient:
    """Small Yahoo Finance chart API client.

    The project keeps this client dependency-light by using the Python standard
    library instead of requiring the optional yfinance package in phase 1.
    """

    timeout_seconds: int = 30

    def fetch_daily(self, symbol: str, start_date: date, end_date: date) -> pd.DataFrame:
        """Fetch daily OHLCV bars for a symbol between two inclusive dates."""

        if start_date >= end_date:
            raise ValueError("start_date must be earlier than end_date")

        period1 = _date_to_epoch_seconds(start_date)
        period2 = _date_to_epoch_seconds(end_date + timedelta(days=1))
        params = urlencode(
            {
                "period1": period1,
                "period2": period2,
                "interval": "1d",
                "events": "history",
                "includeAdjustedClose": "true",
            }
        )
        url = f"{YAHOO_CHART_URL.format(symbol=symbol.upper())}?{params}"
        request = Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36"
                )
            },
        )

        with urlopen(request, timeout=self.timeout_seconds) as response:
            payload = json.loads(response.read().decode("utf-8"))

        return _parse_chart_payload(payload, symbol.upper())


def _date_to_epoch_seconds(value: date) -> int:
    dt = datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    return int(dt.timestamp())


def _parse_chart_payload(payload: dict, symbol: str) -> pd.DataFrame:
    chart = payload.get("chart", {})
    errors = chart.get("error")
    if errors:
        raise RuntimeError(f"Yahoo Finance error: {errors}")

    results = chart.get("result") or []
    if not results:
        raise RuntimeError("Yahoo Finance returned no chart result")

    result = results[0]
    timestamps = result.get("timestamp") or []
    quote = (result.get("indicators", {}).get("quote") or [{}])[0]
    adjusted = (result.get("indicators", {}).get("adjclose") or [{}])[0]

    if not timestamps:
        raise RuntimeError("Yahoo Finance returned no price timestamps")

    frame = pd.DataFrame(
        {
            "date": pd.to_datetime(timestamps, unit="s", utc=True).date,
            "open": quote.get("open"),
            "high": quote.get("high"),
            "low": quote.get("low"),
            "close": quote.get("close"),
            "adjusted_close": adjusted.get("adjclose"),
            "volume": quote.get("volume"),
            "symbol": symbol,
        }
    )
    frame["amount"] = frame["close"] * frame["volume"]
    return frame
