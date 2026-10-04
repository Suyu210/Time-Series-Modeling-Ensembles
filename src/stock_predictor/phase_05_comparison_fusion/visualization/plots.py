"""Visualizations for phase 5 fusion outputs."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_phase_05_figures(
    wide_predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    scenario_features: pd.DataFrame,
    scenario_weights: pd.DataFrame,
    scenario_stability: pd.DataFrame,
    figure_dir: Path,
    symbol: str,
) -> dict[str, Path]:
    """Write phase 5 figures and return their paths."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "actual_vs_fusion": figure_dir / f"{symbol}_phase_05_actual_vs_fusion.png",
        "metric_comparison": figure_dir / f"{symbol}_phase_05_metric_comparison.png",
        "strategy_metric_comparison": figure_dir / f"{symbol}_phase_05_strategy_metric_comparison.png",
        "bias_underprediction": figure_dir / f"{symbol}_phase_05_bias_underprediction.png",
        "fusion_weights": figure_dir / f"{symbol}_phase_05_fusion_weights.png",
        "scenario_stability": figure_dir / f"{symbol}_phase_05_scenario_stability.png",
        "dispersion_error": figure_dir / f"{symbol}_phase_05_dispersion_vs_error.png",
    }

    _plot_actual_vs_fusion(wide_predictions, paths["actual_vs_fusion"], plt)
    _plot_metric_comparison(metrics, paths["metric_comparison"], plt)
    _plot_strategy_metric_comparison(metrics, paths["strategy_metric_comparison"], plt)
    _plot_bias_underprediction(metrics, paths["bias_underprediction"], plt)
    _plot_fusion_weights(scenario_weights, paths["fusion_weights"], plt)
    _plot_scenario_stability(scenario_stability, paths["scenario_stability"], plt)
    _plot_dispersion_error(wide_predictions, scenario_features, paths["dispersion_error"], plt)
    plt.close("all")
    return paths


def _test_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.loc[frame["split"] == "test"].copy()
    if result.empty:
        result = frame.copy()
    result["date"] = pd.to_datetime(result["date"])
    return result.sort_values("date")


def _plot_actual_vs_fusion(frame: pd.DataFrame, path: Path, plt: object) -> None:
    test = _test_frame(frame)
    plt.figure(figsize=(11, 5))
    plt.plot(test["date"], test["actual"], label="actual", linewidth=2.3, color="#1f2937")
    for column, color in (
        ("baseline_fusion", "#2563eb"),
        ("enhanced_fusion", "#ea580c"),
        ("prophet", "#16a34a"),
        ("lstm", "#7c3aed"),
        ("transformer", "#db2777"),
        ("xgboost", "#0891b2"),
    ):
        if column in test.columns:
            plt.plot(test["date"], test[column], label=column, linewidth=1.5, alpha=0.9, color=color)
    plt.title("Phase 5 actual vs fusion predictions")
    plt.xlabel("date")
    plt.ylabel("close price")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_metric_comparison(metrics: pd.DataFrame, path: Path, plt: object) -> None:
    test = _test_metrics(metrics)
    metric_specs = (
        ("mse", "MSE", "#0f766e", True),
        ("mae", "MAE", "#2563eb", True),
        ("rmse", "RMSE", "#ea580c", True),
        ("r2", "R2", "#7c3aed", False),
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for axis, (column, title, color, lower_is_better) in zip(axes.flatten(), metric_specs):
        ordered = test.sort_values(column, ascending=lower_is_better)
        axis.bar(ordered["model_name"], ordered[column], color=color, alpha=0.82)
        axis.set_title(f"{title} comparison")
        axis.tick_params(axis="x", rotation=30)
        axis.axhline(0, color="#374151", linewidth=0.8, alpha=0.5)
    fig.suptitle("Phase 5 test error and fit metrics")
    fig.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_strategy_metric_comparison(metrics: pd.DataFrame, path: Path, plt: object) -> None:
    test = _test_metrics(metrics)
    metric_specs = (
        ("direction_accuracy", "Direction accuracy", "#16a34a", False),
        ("backtest_return", "Backtest return", "#dc2626", False),
        ("sharpe_ratio", "Sharpe ratio", "#0891b2", False),
    )
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    for axis, (column, title, color, higher_is_better) in zip(axes.flatten(), metric_specs):
        ordered = test.sort_values(column, ascending=not higher_is_better)
        axis.bar(ordered["model_name"], ordered[column], color=color, alpha=0.82)
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=35)
        axis.axhline(0, color="#374151", linewidth=0.8, alpha=0.5)
    fig.suptitle("Phase 5 test direction and strategy metrics")
    fig.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_bias_underprediction(metrics: pd.DataFrame, path: Path, plt: object) -> None:
    test = _test_metrics(metrics)
    test = test.sort_values("model_name")
    fig, ax1 = plt.subplots(figsize=(11, 5))
    ax1.bar(test["model_name"], test["mean_error"], color="#dc2626", alpha=0.75, label="mean_error")
    ax1.set_ylabel("mean error (actual - predicted)")
    ax1.tick_params(axis="x", rotation=30)
    ax2 = ax1.twinx()
    ax2.plot(test["model_name"], test["under_prediction_share"], color="#2563eb", marker="o", label="under_prediction_share")
    ax2.set_ylabel("under prediction share")
    plt.title("Phase 5 bias and under-prediction")
    fig.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _test_metrics(metrics: pd.DataFrame) -> pd.DataFrame:
    test = metrics.loc[metrics["split"] == "test"].copy()
    if test.empty:
        test = metrics.copy()
    numeric_columns = [
        "mse",
        "mae",
        "rmse",
        "r2",
        "direction_accuracy",
        "backtest_return",
        "sharpe_ratio",
        "mean_error",
        "under_prediction_share",
    ]
    for column in numeric_columns:
        if column in test.columns:
            test[column] = pd.to_numeric(test[column], errors="coerce")
    return test


def _plot_fusion_weights(weights: pd.DataFrame, path: Path, plt: object) -> None:
    test = weights.loc[weights["split"] == "test"].copy()
    if test.empty:
        test = weights.copy()
    pivot = test.pivot_table(index="date", columns="model_name", values="scenario_weight", aggfunc="mean").sort_index()
    plt.figure(figsize=(11, 5))
    plt.stackplot(pd.to_datetime(pivot.index), [pivot[column].to_numpy() for column in pivot.columns], labels=list(pivot.columns))
    plt.ylim(0.0, 1.0)
    plt.title("Phase 5 scenario-aware fusion weights")
    plt.xlabel("date")
    plt.ylabel("weight")
    plt.legend(loc="upper left", fontsize=8, ncol=2)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_scenario_stability(stability: pd.DataFrame, path: Path, plt: object) -> None:
    test = stability.loc[
        (stability["split"] == "test") & (stability["model_name"].isin(["baseline_fusion", "enhanced_fusion"]))
    ].copy()
    if test.empty:
        test = stability.copy()
    pivot = test.pivot_table(index="primary_scenario", columns="model_name", values="mae", aggfunc="mean")
    ax = pivot.plot(kind="bar", figsize=(10, 5))
    ax.set_ylabel("MAE")
    ax.set_title("Phase 5 MAE by scenario")
    ax.tick_params(axis="x", rotation=25)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def _plot_dispersion_error(wide: pd.DataFrame, scenario_features: pd.DataFrame, path: Path, plt: object) -> None:
    test = _test_frame(wide)
    scenarios = scenario_features[["date", "split", "prediction_dispersion"]].copy()
    scenarios["date"] = pd.to_datetime(scenarios["date"])
    merged = test.merge(scenarios, on=["date", "split"], how="left")
    dispersion_column = "prediction_dispersion"
    if dispersion_column not in merged.columns:
        dispersion_column = "prediction_dispersion_x" if "prediction_dispersion_x" in merged.columns else "prediction_dispersion_y"
    if "enhanced_fusion" in merged.columns:
        error = (merged["actual"] - merged["enhanced_fusion"]).abs()
    else:
        error = pd.Series([0.0] * len(merged))
    plt.figure(figsize=(8, 5))
    plt.scatter(merged[dispersion_column], error, color="#7c2d12", alpha=0.8)
    plt.xlabel("prediction dispersion")
    plt.ylabel("enhanced fusion absolute error")
    plt.title("Phase 5 model dispersion vs fusion error")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
