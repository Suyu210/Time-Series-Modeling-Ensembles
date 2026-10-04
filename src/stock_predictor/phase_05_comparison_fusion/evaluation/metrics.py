"""Unified metrics for phase 5 single models and fusion models."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


METRIC_COLUMNS = [
    "model_name",
    "split",
    "rows",
    "mse",
    "mae",
    "rmse",
    "r2",
    "direction_accuracy",
    "mean_error",
    "median_error",
    "under_prediction_share",
    "sharpe_ratio",
    "backtest_return",
]


def calculate_metrics_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate unified metrics by model and split."""

    rows: list[dict[str, float | int | str]] = []
    for (model_name, split), group in predictions.groupby(["model_name", "split"], sort=True):
        row = calculate_one_group(group)
        row.update({"model_name": str(model_name), "split": str(split)})
        rows.append(row)
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)


def calculate_one_group(group: pd.DataFrame) -> dict[str, float | int]:
    """Calculate error, direction, bias, and simple long/cash metrics."""

    y_true = group["y_true"].astype(float).to_numpy()
    y_pred = group["y_pred"].astype(float).to_numpy()
    residual = y_true - y_pred
    predicted_return = group["predicted_return"].astype(float).replace([np.inf, -np.inf], np.nan)
    actual_return = group["actual_return"].astype(float).replace([np.inf, -np.inf], np.nan)
    strategy_return = group["strategy_return"].astype(float).replace([np.inf, -np.inf], np.nan).dropna().to_numpy()

    mse = float(np.mean(residual**2))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(np.abs(residual)))
    denominator = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - np.sum(residual**2) / denominator) if denominator > 0.0 else math.nan

    valid_direction = predicted_return.notna() & actual_return.notna()
    if valid_direction.any():
        actual_direction = actual_return.loc[valid_direction].to_numpy() > 0.0
        forecast_direction = predicted_return.loc[valid_direction].to_numpy() > 0.0
        direction_accuracy = float(np.mean(actual_direction == forecast_direction))
    else:
        direction_accuracy = math.nan

    return {
        "rows": int(len(group)),
        "mse": mse,
        "mae": mae,
        "rmse": rmse,
        "r2": r2,
        "direction_accuracy": direction_accuracy,
        "mean_error": float(np.mean(residual)),
        "median_error": float(np.median(residual)),
        "under_prediction_share": float(np.mean(residual > 0.0)),
        "sharpe_ratio": _annualized_sharpe(strategy_return),
        "backtest_return": float(np.prod(1.0 + strategy_return) - 1.0) if len(strategy_return) else math.nan,
    }


def _annualized_sharpe(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return math.nan
    std = float(np.std(returns, ddof=1))
    if std == 0.0:
        return 0.0
    return float(np.mean(returns) / std * math.sqrt(252.0))
