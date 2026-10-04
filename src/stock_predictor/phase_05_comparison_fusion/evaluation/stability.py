"""Scenario stability analysis for phase 5."""

from __future__ import annotations

import pandas as pd

from stock_predictor.phase_05_comparison_fusion.evaluation.metrics import calculate_one_group


def calculate_scenario_stability(
    predictions: pd.DataFrame,
    scenario_frame: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate model metrics by split and primary scenario."""

    scenarios = scenario_frame[
        ["date", "split", "primary_scenario", "scenario_confidence", "price_level", "prediction_dispersion"]
    ].copy()
    scenarios["date"] = pd.to_datetime(scenarios["date"])
    frame = predictions.merge(scenarios, on=["date", "split"], how="left")
    rows: list[dict[str, float | int | str]] = []
    for (model_name, split, scenario), group in frame.groupby(["model_name", "split", "primary_scenario"], dropna=False):
        row = calculate_one_group(group)
        row.update(
            {
                "model_name": str(model_name),
                "split": str(split),
                "primary_scenario": str(scenario),
                "avg_scenario_confidence": float(group["scenario_confidence"].mean()),
                "avg_price_level": float(group["price_level"].mean()),
                "avg_prediction_dispersion": float(group["prediction_dispersion"].mean()),
            }
        )
        rows.append(row)

    columns = [
        "model_name",
        "split",
        "primary_scenario",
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
        "avg_scenario_confidence",
        "avg_price_level",
        "avg_prediction_dispersion",
    ]
    return pd.DataFrame(rows, columns=columns)
