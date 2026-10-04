from __future__ import annotations

from pathlib import Path

import pandas as pd


MODELS = ("arima", "prophet", "random_forest", "xgboost", "lstm", "transformer")


def processed_frame() -> pd.DataFrame:
    rows = []
    dates = pd.date_range("2026-01-01", periods=12, freq="B")
    for index, date in enumerate(dates):
        close = 100.0 + index * 2.0
        split = "train" if index < 6 else "validation" if index < 9 else "test"
        rows.append(
            {
                "date": date,
                "open": close - 1.0,
                "high": close + 1.0,
                "low": close - 2.0,
                "close": close,
                "adjusted_close": close,
                "volume": 1_000_000 + index,
                "amount": close * (1_000_000 + index),
                "symbol": "NVDA",
                "return_1d": 0.01,
                "ma_5": close - 1.0,
                "ma_10": close - 1.5,
                "ma_20": close - 2.0,
                "volatility_20": 0.02 + index * 0.001,
                "rsi_14": 55.0,
                "bollinger_mid_20": close - 1.0,
                "bollinger_upper_20": close + 3.0,
                "bollinger_lower_20": close - 5.0,
                "macd": 0.5,
                "macd_signal": 0.3,
                "macd_hist": 0.2,
                "split": split,
            }
        )
    return pd.DataFrame(rows)


def prediction_frame(include_feature_date: bool = True) -> pd.DataFrame:
    processed = processed_frame()
    target_rows = processed.loc[processed["split"].isin(["validation", "test"])].reset_index(drop=True)
    offsets = {
        "arima": -2.0,
        "prophet": -1.0,
        "random_forest": -0.4,
        "xgboost": -0.2,
        "lstm": -0.8,
        "transformer": -1.2,
    }
    rows = []
    for _, target in target_rows.iterrows():
        target_date = pd.Timestamp(target["date"])
        previous = float(processed.loc[processed["date"] < target_date, "close"].iloc[-1])
        for model_name, offset in offsets.items():
            y_true = float(target["close"])
            y_pred = y_true + offset
            row = {
                "date": target_date,
                "symbol": "NVDA",
                "model_name": model_name,
                "split": target["split"],
                "y_true": y_true,
                "y_pred": y_pred,
                "previous_close": previous,
                "actual_return": y_true / previous - 1.0,
                "predicted_return": y_pred / previous - 1.0,
                "position": 1.0,
                "strategy_return": y_true / previous - 1.0,
            }
            if include_feature_date:
                row["feature_date"] = processed.loc[processed["date"] < target_date, "date"].iloc[-1]
            rows.append(row)
    return pd.DataFrame(rows)


def write_pipeline_inputs(output_dir: Path) -> None:
    processed = processed_frame()
    prediction = prediction_frame(include_feature_date=True)
    processed_root = output_dir / "data" / "processed"
    processed_root.mkdir(parents=True, exist_ok=True)
    processed.to_csv(processed_root / "NVDA_daily_features.csv", index=False)

    p2 = prediction.loc[prediction["model_name"].isin(["arima", "prophet"])].drop(columns=["feature_date"])
    p3 = prediction.loc[prediction["model_name"].isin(["random_forest", "xgboost"])]
    p4 = prediction.loc[prediction["model_name"].isin(["lstm", "transformer"])].copy()
    p4["sequence_start_date"] = p4["feature_date"]

    paths = {
        "phase_02_statistical_models": ("NVDA_statistical_predictions.csv", p2),
        "phase_03_machine_learning": ("NVDA_machine_learning_predictions.csv", p3),
        "phase_04_deep_learning": ("NVDA_deep_learning_predictions.csv", p4),
    }
    for phase, (filename, frame) in paths.items():
        root = output_dir / "predictions" / phase
        root.mkdir(parents=True, exist_ok=True)
        frame.to_csv(root / filename, index=False)
