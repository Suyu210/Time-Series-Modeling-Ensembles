"""Trend-anchor and residual-correction fusion."""

from __future__ import annotations

import numpy as np
import pandas as pd


def build_trend_residual_predictions(
    predictions: pd.DataFrame,
    scenario_weights: pd.DataFrame,
    anchor_model: str = "prophet",
    model_name: str = "enhanced_fusion",
) -> pd.DataFrame:
    """Build enhanced fusion predictions using a trend anchor plus weighted residuals."""

    weight_lookup = {
        (pd.Timestamp(date), str(split)): group.set_index("model_name")["scenario_weight"].astype(float)
        for (date, split), group in scenario_weights.groupby(["date", "split"])
    }
    rows: list[dict[str, object]] = []
    for (date, split), group in predictions.groupby(["date", "split"], sort=True):
        model_predictions = group.set_index("model_name")["y_pred"].astype(float)
        if anchor_model not in model_predictions.index:
            raise ValueError(f"anchor model {anchor_model} is missing for {date}/{split}")
        weights = weight_lookup[(pd.Timestamp(date), str(split))]
        weights = weights.reindex(model_predictions.index).fillna(0.0)
        if weights.sum() <= 0.0:
            raise ValueError(f"scenario weights sum to zero for {date}/{split}")
        weights = weights / weights.sum()
        trend_anchor = float(model_predictions[anchor_model])
        residual_correction = float(np.sum(weights * (model_predictions - trend_anchor)))
        y_pred = trend_anchor + residual_correction
        first = group.iloc[0]
        rows.append(_fusion_row(first, date=date, split=split, y_pred=float(y_pred), model_name=model_name))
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
