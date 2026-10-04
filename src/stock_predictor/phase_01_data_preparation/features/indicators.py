"""Technical indicators used by phase 1 and later model stages."""

from __future__ import annotations

import pandas as pd


def add_technical_indicators(
    frame: pd.DataFrame,
    moving_average_windows: tuple[int, ...] = (5, 10, 20),
    rsi_window: int = 14,
    bollinger_window: int = 20,
    volatility_window: int = 20,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
) -> pd.DataFrame:
    """Add backward-looking technical indicators to a daily price frame."""

    featured = frame.copy()
    close = featured["close"]

    featured["return_1d"] = close.pct_change()
    for window in moving_average_windows:
        featured[f"ma_{window}"] = close.rolling(window=window, min_periods=window).mean()

    featured[f"volatility_{volatility_window}"] = featured["return_1d"].rolling(
        window=volatility_window,
        min_periods=volatility_window,
    ).std()

    featured[f"rsi_{rsi_window}"] = _rsi(close, window=rsi_window)

    middle = close.rolling(window=bollinger_window, min_periods=bollinger_window).mean()
    std = close.rolling(window=bollinger_window, min_periods=bollinger_window).std()
    featured[f"bollinger_mid_{bollinger_window}"] = middle
    featured[f"bollinger_upper_{bollinger_window}"] = middle + 2 * std
    featured[f"bollinger_lower_{bollinger_window}"] = middle - 2 * std

    ema_fast = close.ewm(span=macd_fast, adjust=False, min_periods=macd_fast).mean()
    ema_slow = close.ewm(span=macd_slow, adjust=False, min_periods=macd_slow).mean()
    featured["macd"] = ema_fast - ema_slow
    featured["macd_signal"] = featured["macd"].ewm(
        span=macd_signal,
        adjust=False,
        min_periods=macd_signal,
    ).mean()
    featured["macd_hist"] = featured["macd"] - featured["macd_signal"]
    return featured


def _rsi(close: pd.Series, window: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    average_gain = gain.rolling(window=window, min_periods=window).mean()
    average_loss = loss.rolling(window=window, min_periods=window).mean()
    relative_strength = average_gain / average_loss.where(average_loss != 0)
    rsi = 100 - (100 / (1 + relative_strength))
    rsi = rsi.mask((average_loss == 0) & (average_gain > 0), 100)
    rsi = rsi.mask((average_loss == 0) & (average_gain == 0), 50)
    return rsi
