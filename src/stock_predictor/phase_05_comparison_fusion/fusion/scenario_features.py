"""Scenario feature construction for phase 5 fusion."""

from __future__ import annotations

import numpy as np
import pandas as pd

from stock_predictor.phase_05_comparison_fusion.data.contracts import validate_no_scenario_leakage


SCENARIO_FEATURE_COLUMNS = [
    "trend_strength",
    "momentum_score",
    "volatility_level",
    "price_level",
    "band_position",
    "bollinger_width",
    "drawdown_state",
    "prediction_dispersion",
    "trend_anchor_gap",
    "sequence_vs_tree_gap",
    "max_model_deviation",
]


def build_scenario_features(
    processed_features: pd.DataFrame,
    predictions: pd.DataFrame,
    anchor_model: str = "prophet",
) -> pd.DataFrame:
    """Build leakage-safe scenario features for each prediction date."""

    processed = _prepare_processed_features(processed_features)
    processed_by_date = processed.set_index("date")
    train_close = processed.loc[processed["split"] == "train", "close"].astype(float).dropna().to_numpy()
    if len(train_close) == 0:
        raise ValueError("scenario price calibration requires usable training close values")

    rows: list[dict[str, object]] = []
    for (date, split), group in predictions.groupby(["date", "split"], sort=True):
        feature_date = pd.to_datetime(group["feature_date"]).max()
        if feature_date not in processed_by_date.index:
            raise ValueError(f"feature_date {feature_date.date()} is not present in processed features")
        feature_row = processed_by_date.loc[feature_date]
        model_predictions = group.set_index("model_name")["y_pred"].astype(float)
        market = _market_state_features(feature_row, train_close)
        model_state = _model_state_features(model_predictions, anchor_model=anchor_model)
        rows.append(
            {
                "date": pd.Timestamp(date),
                "feature_date": feature_date,
                "symbol": str(group["symbol"].iloc[0]).upper(),
                "split": str(split),
                **market,
                **model_state,
            }
        )

    result = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    validate_no_scenario_leakage(result)
    return result


def _prepare_processed_features(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["date"] = pd.to_datetime(result["date"])
    result = result.sort_values("date").reset_index(drop=True)
    result["rolling_max_20"] = result["close"].astype(float).rolling(20, min_periods=1).max()
    return result


def _market_state_features(row: pd.Series, train_close: np.ndarray) -> dict[str, float]:
    close = _safe_float(row.get("close"), default=np.nan)
    ma_5 = _safe_float(row.get("ma_5"), default=close)
    ma_20 = _safe_float(row.get("ma_20"), default=ma_5)
    volatility = _safe_float(row.get("volatility_20"), default=0.0)
    return_1d = _safe_float(row.get("return_1d"), default=0.0)
    rsi_14 = _safe_float(row.get("rsi_14"), default=50.0)
    macd_hist = _safe_float(row.get("macd_hist"), default=0.0)
    upper = _safe_float(row.get("bollinger_upper_20"), default=close)
    lower = _safe_float(row.get("bollinger_lower_20"), default=close)
    rolling_max = _safe_float(row.get("rolling_max_20"), default=close)

    price_level = float(np.mean(train_close <= close)) if np.isfinite(close) else 0.5
    trend_strength = _safe_ratio(ma_5 - ma_20, abs(ma_20))
    momentum_score = return_1d + _safe_ratio(macd_hist, close) + (rsi_14 - 50.0) / 100.0
    band_position = _safe_ratio(close - lower, upper - lower, default=0.5)
    band_position = float(np.clip(band_position, 0.0, 1.0))
    bollinger_width = _safe_ratio(upper - lower, close)
    drawdown_state = _safe_ratio(close, rolling_max, default=1.0) - 1.0

    return {
        "trend_strength": trend_strength,
        "momentum_score": momentum_score,
        "volatility_level": volatility,
        "price_level": price_level,
        "band_position": band_position,
        "bollinger_width": bollinger_width,
        "drawdown_state": drawdown_state,
    }


def _model_state_features(model_predictions: pd.Series, anchor_model: str) -> dict[str, float]:
    values = model_predictions.astype(float)
    median_pred = float(values.median())
    dispersion = _safe_ratio(float(values.std(ddof=0)), abs(median_pred))
    max_deviation = _safe_ratio(float((values - median_pred).abs().max()), abs(median_pred))
    anchor = float(values.get(anchor_model, median_pred))
    tree_values = values.reindex(["random_forest", "xgboost"]).dropna()
    sequence_values = values.reindex(["lstm", "transformer"]).dropna()
    tree_mean = float(tree_values.mean()) if not tree_values.empty else median_pred
    sequence_mean = float(sequence_values.mean()) if not sequence_values.empty else median_pred

    return {
        "prediction_dispersion": dispersion,
        "trend_anchor_gap": _safe_ratio(median_pred - anchor, abs(median_pred)),
        "sequence_vs_tree_gap": _safe_ratio(sequence_mean - tree_mean, abs(median_pred)),
        "max_model_deviation": max_deviation,
    }


def _safe_float(value: object, default: float) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if np.isfinite(result) else default


def _safe_ratio(numerator: float, denominator: float, default: float = 0.0) -> float:
    if denominator is None or not np.isfinite(denominator) or abs(denominator) < 1e-12:
        return default
    result = numerator / denominator
    return float(result) if np.isfinite(result) else default
