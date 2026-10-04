"""Validation-error weighted baseline fusion."""

from __future__ import annotations

import numpy as np
import pandas as pd


def calculate_validation_weights(predictions: pd.DataFrame, epsilon: float = 1e-8) -> pd.DataFrame:
    """Calculate inverse-validation-MAE weights for each model."""

    validation = predictions.loc[predictions["split"] == "validation"].copy()
    if validation.empty:
        raise ValueError("validation predictions are required to calculate fusion weights")
    rows: list[dict[str, float | str]] = []
    for model_name, group in validation.groupby("model_name", sort=True):
        residual = group["y_true"].astype(float) - group["y_pred"].astype(float)
        mae = float(np.mean(np.abs(residual)))
        rows.append({"model_name": str(model_name), "validation_mae": mae, "raw_weight": 1.0 / (mae + epsilon)})
    result = pd.DataFrame(rows)
    result["base_weight"] = result["raw_weight"] / result["raw_weight"].sum()
    return result[["model_name", "validation_mae", "base_weight"]]


def build_weighted_average_predictions(
    predictions: pd.DataFrame,
    weights: pd.DataFrame,
    model_name: str = "baseline_fusion",
) -> pd.DataFrame:
    """Build baseline weighted-average fusion predictions."""

    weight_map = weights.set_index("model_name")["base_weight"].astype(float).to_dict()
    rows: list[dict[str, object]] = []
    for (date, split), group in predictions.groupby(["date", "split"], sort=True):
        group = group.copy()
        group["weight"] = group["model_name"].map(weight_map).astype(float)
        y_pred = float(np.sum(group["y_pred"].astype(float) * group["weight"]))
        first = group.iloc[0]
        rows.append(_fusion_row(first, date=date, split=split, y_pred=y_pred, model_name=model_name))
    return pd.DataFrame(rows)


def _fusion_row(first: pd.Series, date: object, split: str, y_pred: float, model_name: str) -> dict[str, object]:
    previous_close = float(first["previous_close"])
    y_true = float(first["y_true"])
    actual_return = y_true / previous_close - 1.0
    predicted_return = y_pred / previous_close - 1.0
    position = 1.0 if predicted_return > 0.0 else 0.0
    return {
        "date": pd.Timestamp(date),
        "feature_date": pd.Timestamp(first["feature_date"]),
        "symbol": str(first["symbol"]).upper(),
        "model_name": model_name,
        "source_phase": "phase_05_comparison_fusion",
        "split": str(split),
        "y_true": y_true,
        "y_pred": y_pred,
        "previous_close": previous_close,
        "actual_return": actual_return,
        "predicted_return": predicted_return,
        "position": position,
        "strategy_return": position * actual_return,
    }
