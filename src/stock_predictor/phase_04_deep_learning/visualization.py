"""Visualization outputs for phase 4 deep learning models."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_phase_04_figures(
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    training_history: pd.DataFrame,
    lag_sensitivity: pd.DataFrame,
    figure_dir: Path,
    symbol: str,
) -> dict[str, Path]:
    """Write standard phase 4 figures and return their paths."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    test_predictions = predictions.loc[predictions["split"] == "test"].copy()
    test_predictions["date"] = pd.to_datetime(test_predictions["date"])

    actual_vs_predicted = figure_dir / f"{symbol}_phase_04_actual_vs_predicted.png"
    plt.figure(figsize=(11, 5))
    actual = test_predictions.drop_duplicates("date").sort_values("date")
    plt.plot(actual["date"], actual["y_true"], label="actual close", linewidth=2.2, color="#1f2937")
    for model_name, group in test_predictions.groupby("model_name"):
        group = group.sort_values("date")
        plt.plot(group["date"], group["y_pred"], label=f"{model_name} prediction", linewidth=1.8)
    plt.title(f"{symbol} Phase 4 actual vs predicted next-day close")
    plt.xlabel("target date")
    plt.ylabel("close")
    plt.legend()
    plt.tight_layout()
    plt.savefig(actual_vs_predicted, dpi=150)
    plt.close()
    paths["actual_vs_predicted"] = actual_vs_predicted

    residuals_path = figure_dir / f"{symbol}_phase_04_residuals.png"
    plt.figure(figsize=(11, 5))
    for model_name, group in test_predictions.groupby("model_name"):
        group = group.sort_values("date").copy()
        residual = group["y_true"] - group["y_pred"]
        plt.plot(group["date"], residual, label=f"{model_name} residual", linewidth=1.6)
    plt.axhline(0.0, color="#6b7280", linewidth=1.0)
    plt.title(f"{symbol} Phase 4 residual structure")
    plt.xlabel("target date")
    plt.ylabel("actual - predicted")
    plt.legend()
    plt.tight_layout()
    plt.savefig(residuals_path, dpi=150)
    plt.close()
    paths["residuals"] = residuals_path

    metrics_path = figure_dir / f"{symbol}_phase_04_metric_comparison.png"
    test_metrics = metrics.loc[metrics["split"] == "test"].copy()
    plt.figure(figsize=(11, 4.8))
    palette = ["#2563eb", "#059669", "#dc2626", "#9333ea"]
    for index, metric_name in enumerate(["mse", "mae", "r2"], start=1):
        axis = plt.subplot(1, 3, index)
        axis.bar(test_metrics["model_name"], test_metrics[metric_name], color=palette[: len(test_metrics)])
        axis.set_title(metric_name.upper())
        axis.tick_params(axis="x", rotation=25)
    plt.suptitle(f"{symbol} Phase 4 test metric comparison")
    plt.tight_layout()
    plt.savefig(metrics_path, dpi=150)
    plt.close()
    paths["metric_comparison"] = metrics_path

    history_path = figure_dir / f"{symbol}_phase_04_training_curves.png"
    plt.figure(figsize=(11, 5))
    for model_name, group in training_history.groupby("model_name"):
        group = group.sort_values("epoch")
        plt.plot(group["epoch"], group["train_loss"], label=f"{model_name} train", linewidth=1.7)
        plt.plot(group["epoch"], group["validation_loss"], label=f"{model_name} validation", linestyle="--", linewidth=1.7)
    plt.title(f"{symbol} Phase 4 training curves")
    plt.xlabel("epoch")
    plt.ylabel("scaled MSE loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(history_path, dpi=150)
    plt.close()
    paths["training_curves"] = history_path

    sensitivity_path = figure_dir / f"{symbol}_phase_04_lag_sensitivity.png"
    plt.figure(figsize=(10, 5))
    for model_name, group in lag_sensitivity.groupby("model_name"):
        group = group.sort_values("lag_from_target")
        plt.plot(
            group["lag_from_target"],
            group["mean_abs_prediction_change"],
            marker="o",
            label=model_name,
            linewidth=1.8,
        )
    plt.title(f"{symbol} Phase 4 lag sensitivity")
    plt.xlabel("lag distance from target day")
    plt.ylabel("mean abs prediction change")
    plt.legend()
    plt.tight_layout()
    plt.savefig(sensitivity_path, dpi=150)
    plt.close()
    paths["lag_sensitivity"] = sensitivity_path

    return paths


def write_target_mode_comparison_figure(
    price_predictions: pd.DataFrame,
    log_return_predictions: pd.DataFrame,
    figure_path: Path,
    symbol: str,
) -> Path:
    """Compare direct close predictions with log-return predictions restored to close."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    price_test = price_predictions.loc[price_predictions["split"] == "test"].copy()
    return_test = log_return_predictions.loc[log_return_predictions["split"] == "test"].copy()
    model_names = sorted(set(price_test["model_name"]) & set(return_test["model_name"]))
    if not model_names:
        raise ValueError("Both prediction files must contain at least one common test model.")

    figure_path.parent.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(1, len(model_names), figsize=(6.2 * len(model_names), 4.8), sharey=True)
    if len(model_names) == 1:
        axes = [axes]

    for axis, model_name in zip(axes, model_names):
        direct = price_test.loc[price_test["model_name"] == model_name].copy().sort_values("date")
        restored = return_test.loc[return_test["model_name"] == model_name].copy().sort_values("date")
        direct["date"] = pd.to_datetime(direct["date"])
        restored["date"] = pd.to_datetime(restored["date"])
        direct_mae = (direct["y_true"] - direct["y_pred"]).abs().mean()
        restored_mae = (restored["y_true"] - restored["y_pred"]).abs().mean()

        axis.plot(direct["date"], direct["y_true"], color="#1f2937", linewidth=2.2, label="actual close")
        axis.plot(
            direct["date"],
            direct["y_pred"],
            color="#dc2626",
            linewidth=1.7,
            label=f"direct price (MAE {direct_mae:.2f})",
        )
        axis.plot(
            restored["date"],
            restored["y_pred"],
            color="#2563eb",
            linewidth=1.7,
            label=f"log return -> close (MAE {restored_mae:.2f})",
        )
        axis.set_title(model_name.upper())
        axis.set_xlabel("target date")
        axis.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, interval=2))
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d"))
        axis.tick_params(axis="x", rotation=0)
        axis.grid(alpha=0.22)
        axis.legend(fontsize=8)

    axes[0].set_ylabel("close")
    figure.suptitle(f"{symbol} Phase 4: direct price target vs log-return target restored to close")
    figure.tight_layout()
    figure.savefig(figure_path, dpi=150)
    plt.close(figure)
    return figure_path
