"""Evaluation helpers for phase 4 deep learning predictions."""

from __future__ import annotations

import math
from typing import Mapping

import numpy as np
import pandas as pd


PREDICTION_COLUMNS = [
    "date",
    "sequence_start_date",
    "feature_date",
    "symbol",
    "model_name",
    "split",
    "y_true",
    "y_pred",
    "previous_close",
    "actual_return",
    "predicted_return",
    "position",
    "strategy_return",
]


def build_prediction_frame(
    split_metadata: pd.DataFrame,
    y_pred: np.ndarray,
    model_name: str,
) -> pd.DataFrame:
    """Create a standard prediction frame for one P4 model and split."""

    if len(split_metadata) != len(y_pred):
        raise ValueError(f"prediction length mismatch for {model_name}")

    result = pd.DataFrame(
        {
            "date": pd.to_datetime(split_metadata["target_date"]).to_numpy(),
            "sequence_start_date": pd.to_datetime(split_metadata["sequence_start_date"]).to_numpy(),
            "feature_date": pd.to_datetime(split_metadata["sequence_end_date"]).to_numpy(),
            "symbol": split_metadata["symbol"].astype(str).to_numpy(),
            "model_name": model_name,
            "split": split_metadata["split"].astype(str).to_numpy(),
            "y_true": split_metadata["target_close"].astype(float).to_numpy(),
            "y_pred": np.asarray(y_pred, dtype=float),
            "previous_close": split_metadata["previous_close"].astype(float).to_numpy(),
        }
    )
    result["actual_return"] = result["y_true"] / result["previous_close"] - 1.0
    result["predicted_return"] = result["y_pred"] / result["previous_close"] - 1.0
    result["position"] = np.where(result["predicted_return"] > 0.0, 1.0, 0.0)
    result["strategy_return"] = result["position"] * result["actual_return"]
    return result[PREDICTION_COLUMNS]


def calculate_metrics_table(
    predictions: pd.DataFrame,
    timings: Mapping[str, Mapping[str, float]],
) -> pd.DataFrame:
    """Calculate error, strategy, and runtime metrics by model and split."""

    rows: list[dict[str, float | int | str]] = []
    for (model_name, split), group in predictions.groupby(["model_name", "split"], sort=True):
        timing = timings.get(str(model_name), {})
        row = _calculate_one_group(group)
        row.update(
            {
                "model_name": str(model_name),
                "split": str(split),
                "training_seconds": float(timing.get("training_seconds", math.nan)),
                "inference_seconds": float(timing.get("inference_seconds", math.nan)),
            }
        )
        rows.append(row)

    columns = [
        "model_name",
        "split",
        "rows",
        "mse",
        "mae",
        "r2",
        "direction_accuracy",
        "mean_error",
        "median_error",
        "under_prediction_share",
        "sharpe_ratio",
        "backtest_return",
        "training_seconds",
        "inference_seconds",
    ]
    return pd.DataFrame(rows, columns=columns)


def calculate_stability_table(predictions: pd.DataFrame) -> pd.DataFrame:
    """Calculate split metrics by simple market regime."""

    frame = predictions.copy()
    frame["market_regime"] = np.where(frame["actual_return"] >= 0.0, "up_or_flat_day", "down_day")
    rows: list[dict[str, float | int | str]] = []
    for (model_name, split, regime), group in frame.groupby(["model_name", "split", "market_regime"], sort=True):
        row = _calculate_one_group(group)
        row.update({"model_name": str(model_name), "split": str(split), "market_regime": str(regime)})
        rows.append(row)

    columns = [
        "model_name",
        "split",
        "market_regime",
        "rows",
        "mse",
        "mae",
        "r2",
        "direction_accuracy",
        "mean_error",
        "median_error",
        "under_prediction_share",
        "sharpe_ratio",
        "backtest_return",
    ]
    return pd.DataFrame(rows, columns=columns)


def _calculate_one_group(group: pd.DataFrame) -> dict[str, float | int]:
    y_true = group["y_true"].astype(float).to_numpy()
    y_pred = group["y_pred"].astype(float).to_numpy()
    residual = y_true - y_pred
    predicted_return = group["predicted_return"].astype(float).replace([np.inf, -np.inf], np.nan)
    strategy_return = group["strategy_return"].astype(float).replace([np.inf, -np.inf], np.nan).dropna().to_numpy()

    mse = float(np.mean(residual**2))
    mae = float(np.mean(np.abs(residual)))
    mean_error = float(np.mean(residual))
    median_error = float(np.median(residual))
    under_prediction_share = float(np.mean(residual > 0.0))
    denominator = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - np.sum(residual**2) / denominator) if denominator > 0.0 else math.nan

    valid_direction = predicted_return.notna() & group["actual_return"].notna()
    if valid_direction.any():
        actual_direction = group.loc[valid_direction, "actual_return"].astype(float).to_numpy() > 0.0
        forecast_direction = group.loc[valid_direction, "predicted_return"].astype(float).to_numpy() > 0.0
        direction_accuracy = float(np.mean(actual_direction == forecast_direction))
    else:
        direction_accuracy = math.nan

    backtest_return = float(np.prod(1.0 + strategy_return) - 1.0) if len(strategy_return) else math.nan
    sharpe_ratio = _annualized_sharpe(strategy_return)

    return {
        "rows": int(len(group)),
        "mse": mse,
        "mae": mae,
        "r2": r2,
        "direction_accuracy": direction_accuracy,
        "mean_error": mean_error,
        "median_error": median_error,
        "under_prediction_share": under_prediction_share,
        "sharpe_ratio": sharpe_ratio,
        "backtest_return": backtest_return,
    }


def _annualized_sharpe(returns: np.ndarray) -> float:
    if len(returns) < 2:
        return math.nan
    std = float(np.std(returns, ddof=1))
    if std == 0.0:
        return 0.0
    return float(np.mean(returns) / std * math.sqrt(252.0))
