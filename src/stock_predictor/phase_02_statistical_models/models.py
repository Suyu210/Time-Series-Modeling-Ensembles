"""Statistical model implementations for phase 2."""

from __future__ import annotations

import logging
import math
import time
import warnings
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class StatisticalForecastResult:
    """Forecast outputs and metadata for one statistical model."""

    model_name: str
    validation_forecast: np.ndarray
    test_forecast: np.ndarray
    metadata: dict[str, Any]
    training_seconds: float
    inference_seconds: float
    search_frame: pd.DataFrame | None = None
    component_frame: pd.DataFrame | None = None


def fit_arima_forecast(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    target_column: str = "close",
    max_p: int = 3,
    max_d: int = 1,
    max_q: int = 2,
) -> StatisticalForecastResult:
    """Select an ARIMA order on validation data and forecast validation/test."""

    from statsmodels.tsa.arima.model import ARIMA

    train_values = train[target_column].astype(float).to_numpy()
    validation_values = validation[target_column].astype(float).to_numpy()
    train_validation_values = pd.concat([train[target_column], validation[target_column]], ignore_index=True).astype(float).to_numpy()

    adf = calculate_adf_summary(train_values)

    rows: list[dict[str, Any]] = []
    best_order: tuple[int, int, int] | None = None
    best_mse = math.inf
    best_validation_forecast: np.ndarray | None = None

    training_start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for order in product(range(max_p + 1), range(max_d + 1), range(max_q + 1)):
            if order == (0, 0, 0):
                continue
            row: dict[str, Any] = {"p": order[0], "d": order[1], "q": order[2], "status": "failed"}
            try:
                fitted = ARIMA(
                    train_values,
                    order=order,
                    enforce_stationarity=False,
                    enforce_invertibility=False,
                ).fit()
                forecast = np.asarray(fitted.forecast(steps=len(validation_values)), dtype=float)
                mse = float(np.mean((validation_values - forecast) ** 2))
                row.update({"status": "ok", "validation_mse": mse, "aic": float(fitted.aic), "bic": float(fitted.bic)})
                if mse < best_mse:
                    best_mse = mse
                    best_order = tuple(int(part) for part in order)
                    best_validation_forecast = forecast
            except Exception as exc:  # pragma: no cover - depends on numeric optimizer path
                row.update({"error": f"{type(exc).__name__}: {exc}"})
            rows.append(row)

        if best_order is None or best_validation_forecast is None:
            best_order = (1, 1, 0)
            best_validation_forecast = np.repeat(train_values[-1], len(validation_values))
            final_test_forecast = np.repeat(train_validation_values[-1], len(test))
            search_frame = pd.DataFrame(rows)
            training_seconds = time.perf_counter() - training_start
            return StatisticalForecastResult(
                model_name="arima_fallback",
                validation_forecast=best_validation_forecast,
                test_forecast=final_test_forecast,
                metadata={
                    "selected_order": best_order,
                    "selection_metric": "fallback_last_value",
                    "adf": adf,
                    "implementation": "last_value_fallback",
                },
                training_seconds=training_seconds,
                inference_seconds=0.0,
                search_frame=search_frame,
            )

        final_model = ARIMA(
            train_validation_values,
            order=best_order,
            enforce_stationarity=False,
            enforce_invertibility=False,
        ).fit()

    training_seconds = time.perf_counter() - training_start
    inference_start = time.perf_counter()
    test_forecast = np.asarray(final_model.forecast(steps=len(test)), dtype=float)
    inference_seconds = time.perf_counter() - inference_start

    search_frame = pd.DataFrame(rows)
    return StatisticalForecastResult(
        model_name="arima",
        validation_forecast=best_validation_forecast,
        test_forecast=test_forecast,
        metadata={
            "selected_order": best_order,
            "selection_metric": "validation_mse",
            "validation_mse": best_mse,
            "adf": adf,
            "implementation": "statsmodels.tsa.arima.model.ARIMA",
        },
        training_seconds=training_seconds,
        inference_seconds=inference_seconds,
        search_frame=search_frame,
    )


def fit_prophet_forecast(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    target_column: str = "close",
    weekly_seasonality: bool = True,
    yearly_seasonality: bool = False,
    daily_seasonality: bool = False,
) -> StatisticalForecastResult:
    """Fit Prophet when available, otherwise use a deterministic additive fallback."""

    logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
    logging.getLogger("prophet").setLevel(logging.ERROR)

    try:
        from prophet import Prophet
    except Exception as exc:  # pragma: no cover - environment dependent
        return fit_additive_trend_forecast(
            train,
            validation,
            test,
            target_column=target_column,
            model_name="prophet_additive_fallback",
            fallback_reason=f"Prophet import failed: {type(exc).__name__}: {exc}",
        )

    training_start = time.perf_counter()
    try:
        train_input = _to_prophet_frame(train, target_column)
        train_validation_input = _to_prophet_frame(pd.concat([train, validation], ignore_index=True), target_column)

        model = Prophet(
            weekly_seasonality=weekly_seasonality,
            yearly_seasonality=yearly_seasonality,
            daily_seasonality=daily_seasonality,
            uncertainty_samples=0,
        )
        model.fit(train_input)
        final_model = Prophet(
            weekly_seasonality=weekly_seasonality,
            yearly_seasonality=yearly_seasonality,
            daily_seasonality=daily_seasonality,
            uncertainty_samples=0,
        )
        final_model.fit(train_validation_input)
    except Exception as exc:  # pragma: no cover - depends on external backend
        return fit_additive_trend_forecast(
            train,
            validation,
            test,
            target_column=target_column,
            model_name="prophet_additive_fallback",
            fallback_reason=f"Prophet fit failed: {type(exc).__name__}: {exc}",
        )

    training_seconds = time.perf_counter() - training_start

    inference_start = time.perf_counter()
    validation_forecast_frame = model.predict(_to_future_frame(validation))
    test_forecast_frame = final_model.predict(_to_future_frame(test))
    inference_seconds = time.perf_counter() - inference_start

    validation_forecast = validation_forecast_frame["yhat"].astype(float).to_numpy()
    test_forecast = test_forecast_frame["yhat"].astype(float).to_numpy()
    component_frame = _build_prophet_component_frame(validation, test, validation_forecast_frame, test_forecast_frame)

    return StatisticalForecastResult(
        model_name="prophet",
        validation_forecast=validation_forecast,
        test_forecast=test_forecast,
        metadata={
            "implementation": "prophet.Prophet",
            "weekly_seasonality": weekly_seasonality,
            "yearly_seasonality": yearly_seasonality,
            "daily_seasonality": daily_seasonality,
        },
        training_seconds=training_seconds,
        inference_seconds=inference_seconds,
        component_frame=component_frame,
    )


def fit_additive_trend_forecast(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    target_column: str = "close",
    model_name: str = "prophet_additive_fallback",
    fallback_reason: str = "Prophet backend unavailable",
) -> StatisticalForecastResult:
    """Small deterministic additive trend/weekly-seasonality fallback."""

    origin = pd.to_datetime(train["date"]).min()
    training_start = time.perf_counter()
    coefficients = _fit_additive_coefficients(train, target_column, origin)
    train_validation = pd.concat([train, validation], ignore_index=True)
    final_coefficients = _fit_additive_coefficients(train_validation, target_column, origin)
    training_seconds = time.perf_counter() - training_start

    inference_start = time.perf_counter()
    validation_forecast, validation_components = _predict_additive(validation, coefficients, origin)
    test_forecast, test_components = _predict_additive(test, final_coefficients, origin)
    inference_seconds = time.perf_counter() - inference_start
    component_frame = pd.concat([validation_components, test_components], ignore_index=True)

    return StatisticalForecastResult(
        model_name=model_name,
        validation_forecast=validation_forecast,
        test_forecast=test_forecast,
        metadata={"implementation": "numpy_least_squares_additive_trend", "fallback_reason": fallback_reason},
        training_seconds=training_seconds,
        inference_seconds=inference_seconds,
        component_frame=component_frame,
    )


def calculate_adf_summary(values: np.ndarray) -> dict[str, float | int | str]:
    """Run an Augmented Dickey-Fuller test when statsmodels supports it."""

    try:
        from statsmodels.tsa.stattools import adfuller

        statistic, pvalue, used_lag, nobs, *_ = adfuller(values, autolag="AIC")
        return {
            "statistic": float(statistic),
            "pvalue": float(pvalue),
            "used_lag": int(used_lag),
            "nobs": int(nobs),
            "interpretation": "likely_stationary" if pvalue < 0.05 else "likely_non_stationary",
        }
    except Exception as exc:  # pragma: no cover - defensive for degenerate data
        return {"error": f"{type(exc).__name__}: {exc}"}


def _to_prophet_frame(frame: pd.DataFrame, target_column: str) -> pd.DataFrame:
    return pd.DataFrame({"ds": pd.to_datetime(frame["date"]), "y": frame[target_column].astype(float)})


def _to_future_frame(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"ds": pd.to_datetime(frame["date"])})


def _build_prophet_component_frame(
    validation: pd.DataFrame,
    test: pd.DataFrame,
    validation_forecast: pd.DataFrame,
    test_forecast: pd.DataFrame,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for split_name, source_frame, forecast_frame in (
        ("validation", validation, validation_forecast),
        ("test", test, test_forecast),
    ):
        columns = ["ds", "yhat", "trend", "weekly", "yearly"]
        available = [column for column in columns if column in forecast_frame.columns]
        component = forecast_frame[available].copy()
        component = component.rename(columns={"ds": "date"})
        component["split"] = split_name
        component["symbol"] = source_frame["symbol"].astype(str).to_numpy()
        frames.append(component)
    return pd.concat(frames, ignore_index=True)


def _fit_additive_coefficients(frame: pd.DataFrame, target_column: str, origin: pd.Timestamp) -> np.ndarray:
    x = _additive_design_matrix(frame, origin)
    y = frame[target_column].astype(float).to_numpy()
    coefficients, *_ = np.linalg.lstsq(x, y, rcond=None)
    return coefficients


def _predict_additive(
    frame: pd.DataFrame,
    coefficients: np.ndarray,
    origin: pd.Timestamp,
) -> tuple[np.ndarray, pd.DataFrame]:
    x = _additive_design_matrix(frame, origin)
    yhat = x @ coefficients
    trend = coefficients[0] + coefficients[1] * x[:, 1]
    weekly = coefficients[2] * x[:, 2] + coefficients[3] * x[:, 3]
    components = pd.DataFrame(
        {
            "date": pd.to_datetime(frame["date"]),
            "yhat": yhat,
            "trend": trend,
            "weekly": weekly,
            "split": frame["split"].astype(str).to_numpy(),
            "symbol": frame["symbol"].astype(str).to_numpy(),
        }
    )
    return yhat.astype(float), components


def _additive_design_matrix(frame: pd.DataFrame, origin: pd.Timestamp) -> np.ndarray:
    dates = pd.to_datetime(frame["date"])
    day_index = (dates - origin).dt.days.astype(float).to_numpy()
    weekly_angle = 2.0 * np.pi * day_index / 7.0
    return np.column_stack(
        [
            np.ones(len(frame)),
            day_index,
            np.sin(weekly_angle),
            np.cos(weekly_angle),
        ]
    )
