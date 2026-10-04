"""Visualization outputs for phase 2 statistical models."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_phase_02_figures(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    arima_search: pd.DataFrame | None,
    prophet_components: pd.DataFrame | None,
    figure_dir: Path,
    symbol: str,
) -> dict[str, Path]:
    """Write standard phase 2 figures and return their paths."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    test_predictions = predictions.loc[predictions["split"] == "test"].copy()
    test_predictions["date"] = pd.to_datetime(test_predictions["date"])

    actual_vs_predicted = figure_dir / f"{symbol}_phase_02_actual_vs_predicted.png"
    plt.figure(figsize=(11, 5))
    actual = test_predictions.drop_duplicates("date").sort_values("date")
    plt.plot(actual["date"], actual["y_true"], label="actual close", linewidth=2.2, color="#1f2937")
    for model_name, group in test_predictions.groupby("model_name"):
        group = group.sort_values("date")
        plt.plot(group["date"], group["y_pred"], label=f"{model_name} prediction", linewidth=1.8)
    plt.title(f"{symbol} Phase 2 actual vs predicted close")
    plt.xlabel("date")
    plt.ylabel("close")
    plt.legend()
    plt.tight_layout()
    plt.savefig(actual_vs_predicted, dpi=150)
    plt.close()
    paths["actual_vs_predicted"] = actual_vs_predicted

    residuals_path = figure_dir / f"{symbol}_phase_02_residuals.png"
    plt.figure(figsize=(11, 5))
    for model_name, group in test_predictions.groupby("model_name"):
        group = group.sort_values("date").copy()
        residual = group["y_true"] - group["y_pred"]
        plt.plot(group["date"], residual, label=f"{model_name} residual", linewidth=1.6)
    plt.axhline(0.0, color="#6b7280", linewidth=1.0)
    plt.title(f"{symbol} Phase 2 residual structure")
    plt.xlabel("date")
    plt.ylabel("actual - predicted")
    plt.legend()
    plt.tight_layout()
    plt.savefig(residuals_path, dpi=150)
    plt.close()
    paths["residuals"] = residuals_path

    metrics_path = figure_dir / f"{symbol}_phase_02_metric_comparison.png"
    test_metrics = metrics.loc[metrics["split"] == "test"].copy()
    plt.figure(figsize=(11, 4.8))
    metric_names = ["mse", "mae", "r2"]
    for index, metric_name in enumerate(metric_names, start=1):
        axis = plt.subplot(1, 3, index)
        axis.bar(test_metrics["model_name"], test_metrics[metric_name], color=["#2563eb", "#059669", "#dc2626"])
        axis.set_title(metric_name.upper())
        axis.tick_params(axis="x", rotation=25)
    plt.suptitle(f"{symbol} Phase 2 test metric comparison")
    plt.tight_layout()
    plt.savefig(metrics_path, dpi=150)
    plt.close()
    paths["metric_comparison"] = metrics_path

    if arima_search is not None and not arima_search.empty and "validation_mse" in arima_search.columns:
        successful = arima_search.loc[arima_search["status"] == "ok"].copy()
        if not successful.empty:
            successful["order"] = successful.apply(lambda row: f"({int(row.p)},{int(row.d)},{int(row.q)})", axis=1)
            successful = successful.sort_values("validation_mse").head(15)
            arima_path = figure_dir / f"{symbol}_phase_02_arima_order_search.png"
            plt.figure(figsize=(11, 5))
            plt.bar(successful["order"], successful["validation_mse"], color="#7c3aed")
            plt.title(f"{symbol} ARIMA order search by validation MSE")
            plt.xlabel("ARIMA(p,d,q)")
            plt.ylabel("validation MSE")
            plt.xticks(rotation=45)
            plt.tight_layout()
            plt.savefig(arima_path, dpi=150)
            plt.close()
            paths["arima_order_search"] = arima_path

    if prophet_components is not None and not prophet_components.empty:
        component = prophet_components.loc[prophet_components["split"] == "test"].copy()
        if not component.empty:
            component["date"] = pd.to_datetime(component["date"])
            component_path = figure_dir / f"{symbol}_phase_02_prophet_components.png"
            plt.figure(figsize=(11, 5))
            for column in ("trend", "weekly", "yearly"):
                if column in component.columns:
                    plt.plot(component["date"], component[column], label=column, linewidth=1.7)
            plt.title(f"{symbol} Prophet component view")
            plt.xlabel("date")
            plt.ylabel("component value")
            plt.legend()
            plt.tight_layout()
            plt.savefig(component_path, dpi=150)
            plt.close()
            paths["prophet_components"] = component_path

    return paths
