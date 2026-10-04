"""Machine learning model implementations for phase 3."""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MachineLearningResult:
    """Forecast outputs and metadata for one machine learning model."""

    model_name: str
    validation_forecast: np.ndarray
    test_forecast: np.ndarray
    metadata: dict[str, Any]
    training_seconds: float
    inference_seconds: float
    search_frame: pd.DataFrame
    feature_importance: pd.DataFrame


def fit_random_forest_forecast(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    n_estimators_options: tuple[int, ...] = (100, 200),
    max_depth_options: tuple[int | None, ...] = (3, None),
    min_samples_leaf_options: tuple[int, ...] = (1, 3),
    random_state: int = 42,
) -> MachineLearningResult:
    """Fit a random forest using validation MSE for small-grid selection."""

    from sklearn.ensemble import RandomForestRegressor

    x_train, y_train = _xy(train, feature_columns)
    x_validation, y_validation = _xy(validation, feature_columns)
    x_train_validation, y_train_validation = _xy(pd.concat([train, validation], ignore_index=True), feature_columns)
    x_test = test[feature_columns].astype(float)

    rows: list[dict[str, Any]] = []
    best_model: Any | None = None
    best_params: dict[str, Any] | None = None
    best_mse = float("inf")
    best_validation_forecast: np.ndarray | None = None

    training_start = time.perf_counter()
    for n_estimators, max_depth, min_samples_leaf in product(
        n_estimators_options,
        max_depth_options,
        min_samples_leaf_options,
    ):
        params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "min_samples_leaf": min_samples_leaf,
        }
        model = RandomForestRegressor(
            **params,
            random_state=random_state,
            n_jobs=1,
        )
        model.fit(x_train, y_train)
        forecast = model.predict(x_validation)
        mse = float(np.mean((y_validation - forecast) ** 2))
        rows.append({"model_name": "random_forest", **params, "validation_mse": mse, "status": "ok"})
        if mse < best_mse:
            best_mse = mse
            best_model = model
            best_params = params
            best_validation_forecast = forecast.astype(float)

    assert best_params is not None and best_validation_forecast is not None
    final_model = RandomForestRegressor(**best_params, random_state=random_state, n_jobs=1)
    final_model.fit(x_train_validation, y_train_validation)
    training_seconds = time.perf_counter() - training_start

    inference_start = time.perf_counter()
    test_forecast = final_model.predict(x_test).astype(float)
    inference_seconds = time.perf_counter() - inference_start

    return MachineLearningResult(
        model_name="random_forest",
        validation_forecast=best_validation_forecast,
        test_forecast=test_forecast,
        metadata={"implementation": "sklearn.ensemble.RandomForestRegressor", "selected_params": best_params},
        training_seconds=training_seconds,
        inference_seconds=inference_seconds,
        search_frame=pd.DataFrame(rows),
        feature_importance=_feature_importance_frame("random_forest", feature_columns, final_model.feature_importances_),
    )


def fit_xgboost_forecast(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    n_estimators_options: tuple[int, ...] = (80, 160),
    max_depth_options: tuple[int, ...] = (2, 3),
    learning_rate_options: tuple[float, ...] = (0.03, 0.07),
    random_state: int = 42,
) -> MachineLearningResult:
    """Fit XGBoost using validation MSE, with an explicit sklearn fallback."""

    try:
        from xgboost import XGBRegressor

        return _fit_xgboost_native(
            train=train,
            validation=validation,
            test=test,
            feature_columns=feature_columns,
            n_estimators_options=n_estimators_options,
            max_depth_options=max_depth_options,
            learning_rate_options=learning_rate_options,
            random_state=random_state,
            estimator_cls=XGBRegressor,
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        return _fit_gradient_boosting_fallback(train, validation, test, feature_columns, random_state, exc)


def run_pca_diagnostics(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    random_state: int = 42,
) -> pd.DataFrame:
    """Fit PCA on training features and return explained variance diagnostics."""

    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    x_train = train[feature_columns].astype(float)
    n_components = min(len(feature_columns), len(x_train))
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    pca = PCA(n_components=n_components, random_state=random_state)
    pca.fit(x_train_scaled)

    cumulative = np.cumsum(pca.explained_variance_ratio_)
    return pd.DataFrame(
        {
            "component": [f"PC{i}" for i in range(1, n_components + 1)],
            "explained_variance_ratio": pca.explained_variance_ratio_.astype(float),
            "cumulative_explained_variance": cumulative.astype(float),
            "train_rows": len(train),
            "validation_rows": len(validation),
            "test_rows": len(test),
        }
    )


def _fit_xgboost_native(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    n_estimators_options: tuple[int, ...],
    max_depth_options: tuple[int, ...],
    learning_rate_options: tuple[float, ...],
    random_state: int,
    estimator_cls: Any,
) -> MachineLearningResult:
    x_train, y_train = _xy(train, feature_columns)
    x_validation, y_validation = _xy(validation, feature_columns)
    x_train_validation, y_train_validation = _xy(pd.concat([train, validation], ignore_index=True), feature_columns)
    x_test = test[feature_columns].astype(float)

    rows: list[dict[str, Any]] = []
    best_params: dict[str, Any] | None = None
    best_mse = float("inf")
    best_validation_forecast: np.ndarray | None = None

    training_start = time.perf_counter()
    for n_estimators, max_depth, learning_rate in product(
        n_estimators_options,
        max_depth_options,
        learning_rate_options,
    ):
        params = {
            "n_estimators": n_estimators,
            "max_depth": max_depth,
            "learning_rate": learning_rate,
        }
        model = estimator_cls(
            **params,
            objective="reg:squarederror",
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=random_state,
            n_jobs=1,
            verbosity=0,
        )
        model.fit(x_train, y_train)
        forecast = model.predict(x_validation)
        mse = float(np.mean((y_validation - forecast) ** 2))
        rows.append({"model_name": "xgboost", **params, "validation_mse": mse, "status": "ok"})
        if mse < best_mse:
            best_mse = mse
            best_params = params
            best_validation_forecast = np.asarray(forecast, dtype=float)

    assert best_params is not None and best_validation_forecast is not None
    final_model = estimator_cls(
        **best_params,
        objective="reg:squarederror",
        subsample=0.9,
        colsample_bytree=0.9,
        random_state=random_state,
        n_jobs=1,
        verbosity=0,
    )
    final_model.fit(x_train_validation, y_train_validation)
    training_seconds = time.perf_counter() - training_start

    inference_start = time.perf_counter()
    test_forecast = np.asarray(final_model.predict(x_test), dtype=float)
    inference_seconds = time.perf_counter() - inference_start

    return MachineLearningResult(
        model_name="xgboost",
        validation_forecast=best_validation_forecast,
        test_forecast=test_forecast,
        metadata={"implementation": "xgboost.XGBRegressor", "selected_params": best_params},
        training_seconds=training_seconds,
        inference_seconds=inference_seconds,
        search_frame=pd.DataFrame(rows),
        feature_importance=_feature_importance_frame("xgboost", feature_columns, final_model.feature_importances_),
    )


def _fit_gradient_boosting_fallback(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    feature_columns: list[str],
    random_state: int,
    cause: Exception,
) -> MachineLearningResult:
    from sklearn.ensemble import GradientBoostingRegressor

    x_train, y_train = _xy(train, feature_columns)
    x_validation, y_validation = _xy(validation, feature_columns)
    x_train_validation, y_train_validation = _xy(pd.concat([train, validation], ignore_index=True), feature_columns)
    x_test = test[feature_columns].astype(float)

    training_start = time.perf_counter()
    model = GradientBoostingRegressor(random_state=random_state)
    model.fit(x_train, y_train)
    validation_forecast = model.predict(x_validation).astype(float)
    final_model = GradientBoostingRegressor(random_state=random_state)
    final_model.fit(x_train_validation, y_train_validation)
    training_seconds = time.perf_counter() - training_start

    inference_start = time.perf_counter()
    test_forecast = final_model.predict(x_test).astype(float)
    inference_seconds = time.perf_counter() - inference_start

    return MachineLearningResult(
        model_name="xgboost_fallback",
        validation_forecast=validation_forecast,
        test_forecast=test_forecast,
        metadata={
            "implementation": "sklearn.ensemble.GradientBoostingRegressor",
            "fallback_reason": f"{type(cause).__name__}: {cause}",
        },
        training_seconds=training_seconds,
        inference_seconds=inference_seconds,
        search_frame=pd.DataFrame(
            [
                {
                    "model_name": "xgboost_fallback",
                    "validation_mse": float(np.mean((y_validation - validation_forecast) ** 2)),
                    "status": "fallback",
                }
            ]
        ),
        feature_importance=_feature_importance_frame("xgboost_fallback", feature_columns, final_model.feature_importances_),
    )


def _xy(frame: pd.DataFrame, feature_columns: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    return frame[feature_columns].astype(float), frame["target_close"].astype(float).to_numpy()


def _feature_importance_frame(model_name: str, feature_columns: list[str], importances: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"model_name": model_name, "feature": feature_columns, "importance": importances.astype(float)})
    frame = frame.sort_values("importance", ascending=False).reset_index(drop=True)
    frame["rank"] = frame.index + 1
    return frame[["model_name", "rank", "feature", "importance"]]
