"""Visualization outputs for phase 3 machine learning models."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_phase_03_figures(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    feature_importance: pd.DataFrame,
    pca_diagnostics: pd.DataFrame,
    figure_dir: Path,
    symbol: str,
) -> dict[str, Path]:
    """Write standard phase 3 figures and return their paths."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    test_predictions = predictions.loc[predictions["split"] == "test"].copy()
    test_predictions["date"] = pd.to_datetime(test_predictions["date"])

    actual_vs_predicted = figure_dir / f"{symbol}_phase_03_actual_vs_predicted.png"
    plt.figure(figsize=(11, 5))
    actual = test_predictions.drop_duplicates("date").sort_values("date")
    plt.plot(actual["date"], actual["y_true"], label="actual close", linewidth=2.2, color="#1f2937")
    for model_name, group in test_predictions.groupby("model_name"):
        group = group.sort_values("date")
        plt.plot(group["date"], group["y_pred"], label=f"{model_name} prediction", linewidth=1.8)
    plt.title(f"{symbol} Phase 3 actual vs predicted next-day close")
    plt.xlabel("target date")
    plt.ylabel("close")
    plt.legend()
    plt.tight_layout()
    plt.savefig(actual_vs_predicted, dpi=150)
    plt.close()
    paths["actual_vs_predicted"] = actual_vs_predicted

    residuals_path = figure_dir / f"{symbol}_phase_03_residuals.png"
    plt.figure(figsize=(11, 5))
    for model_name, group in test_predictions.groupby("model_name"):
        group = group.sort_values("date").copy()
        residual = group["y_true"] - group["y_pred"]
        plt.plot(group["date"], residual, label=f"{model_name} residual", linewidth=1.6)
    plt.axhline(0.0, color="#6b7280", linewidth=1.0)
    plt.title(f"{symbol} Phase 3 residual structure")
    plt.xlabel("target date")
    plt.ylabel("actual - predicted")
    plt.legend()
    plt.tight_layout()
    plt.savefig(residuals_path, dpi=150)
    plt.close()
    paths["residuals"] = residuals_path

    metrics_path = figure_dir / f"{symbol}_phase_03_metric_comparison.png"
    test_metrics = metrics.loc[metrics["split"] == "test"].copy()
    plt.figure(figsize=(11, 4.8))
    for index, metric_name in enumerate(["mse", "mae", "r2"], start=1):
        axis = plt.subplot(1, 3, index)
        axis.bar(test_metrics["model_name"], test_metrics[metric_name], color=["#2563eb", "#059669", "#dc2626"])
        axis.set_title(metric_name.upper())
        axis.tick_params(axis="x", rotation=25)
    plt.suptitle(f"{symbol} Phase 3 test metric comparison")
    plt.tight_layout()
    plt.savefig(metrics_path, dpi=150)
    plt.close()
    paths["metric_comparison"] = metrics_path

    importance_path = figure_dir / f"{symbol}_phase_03_feature_importance.png"
    top_features = (
        feature_importance.groupby("feature", as_index=False)["importance"]
        .mean()
        .sort_values("importance", ascending=False)
        .head(12)
    )
    plt.figure(figsize=(10, 6))
    plt.barh(top_features["feature"][::-1], top_features["importance"][::-1], color="#7c3aed")
    plt.title(f"{symbol} Phase 3 average feature importance")
    plt.xlabel("mean importance across models")
    plt.tight_layout()
    plt.savefig(importance_path, dpi=150)
    plt.close()
    paths["feature_importance"] = importance_path

    pca_path = figure_dir / f"{symbol}_phase_03_pca_explained_variance.png"
    pca_head = pca_diagnostics.head(15).copy()
    plt.figure(figsize=(10, 5))
    plt.bar(pca_head["component"], pca_head["explained_variance_ratio"], label="explained variance", color="#0f766e")
    plt.plot(
        pca_head["component"],
        pca_head["cumulative_explained_variance"],
        label="cumulative explained variance",
        color="#dc2626",
        marker="o",
    )
    plt.axhline(0.95, color="#6b7280", linewidth=1.0, linestyle="--")
    plt.title(f"{symbol} Phase 3 PCA explained variance")
    plt.xlabel("principal component")
    plt.ylabel("variance ratio")
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.savefig(pca_path, dpi=150)
    plt.close()
    paths["pca_explained_variance"] = pca_path

    return paths
