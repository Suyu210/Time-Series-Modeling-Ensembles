"""Visualization for the 1Y baseline vs 5Y enhanced sample comparison."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


DEFAULT_ENHANCED_PREDICTION_PATHS = {
    "P2": Path("outputs/predictions/phase_02_statistical_models/nvda_5y_enhanced/NVDA_statistical_predictions.csv"),
    "P3": Path("outputs/predictions/phase_03_machine_learning/nvda_5y_enhanced/NVDA_machine_learning_predictions.csv"),
    "P4": Path("outputs/predictions/phase_04_deep_learning/nvda_5y_enhanced/NVDA_deep_learning_predictions.csv"),
}


def write_sample_enhancement_figures(
    comparison_path: Path,
    figure_dir: Path,
    symbol: str = "NVDA",
) -> dict[str, Path]:
    """Write sample-enhancement comparison figures from the consolidated metrics CSV."""

    if not comparison_path.exists():
        raise FileNotFoundError(f"comparison metrics not found: {comparison_path}")

    comparison = pd.read_csv(comparison_path)
    _validate_comparison_frame(comparison)
    comparison = comparison.copy()
    comparison["model_label"] = comparison["phase"].astype(str) + " " + comparison["model_name"].astype(str)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    paths["absolute_error"] = _write_absolute_error_figure(comparison, figure_dir, symbol, plt)
    paths["error_change_pct"] = _write_error_change_figure(comparison, figure_dir, symbol, plt)
    paths["bias_underprediction"] = _write_bias_figure(comparison, figure_dir, symbol, plt)
    paths["runtime_cost"] = _write_runtime_figure(comparison, figure_dir, symbol, plt)
    return paths


def write_enhanced_prediction_figures(
    prediction_paths: dict[str, Path] | None,
    figure_dir: Path,
    symbol: str = "NVDA",
) -> dict[str, Path]:
    """Write cross-phase prediction figures for the 5Y enhanced sample."""

    prediction_frame = _load_enhanced_prediction_frame(prediction_paths or DEFAULT_ENHANCED_PREDICTION_PATHS)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir.mkdir(parents=True, exist_ok=True)
    return {
        "enhanced_predictions_all_models": _write_all_model_prediction_figure(
            prediction_frame,
            figure_dir,
            symbol,
            plt,
        ),
        "enhanced_predictions_by_phase": _write_phase_prediction_figure(
            prediction_frame,
            figure_dir,
            symbol,
            plt,
        ),
    }


def _load_enhanced_prediction_frame(prediction_paths: dict[str, Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for phase, path in prediction_paths.items():
        if not path.exists():
            raise FileNotFoundError(f"enhanced prediction file not found for {phase}: {path}")
        frame = pd.read_csv(path)
        _validate_prediction_frame(frame, path)
        test_frame = frame.loc[frame["split"].astype(str) == "test"].copy()
        test_frame["date"] = pd.to_datetime(test_frame["date"], errors="coerce")
        if test_frame["date"].isna().any():
            raise ValueError(f"prediction file contains invalid dates: {path}")
        test_frame["phase"] = phase
        test_frame["model_label"] = phase + " " + test_frame["model_name"].astype(str)
        frames.append(test_frame)
    if not frames:
        raise ValueError("no enhanced prediction frames were provided")
    combined = pd.concat(frames, ignore_index=True)
    if combined.empty:
        raise ValueError("enhanced prediction frames do not contain test rows")
    return combined.sort_values(["phase", "model_name", "date"]).reset_index(drop=True)


def _validate_prediction_frame(frame: pd.DataFrame, path: Path) -> None:
    required_columns = {"date", "model_name", "split", "y_true", "y_pred"}
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise ValueError(f"prediction file {path} missing columns: {', '.join(missing)}")


def _validate_comparison_frame(frame: pd.DataFrame) -> None:
    required_columns = {
        "phase",
        "model_name",
        "mse_1y",
        "mse_5y",
        "mse_change_pct",
        "mae_1y",
        "mae_5y",
        "mae_change_pct",
        "r2_1y",
        "r2_5y",
        "mean_error_1y",
        "mean_error_5y",
        "under_prediction_share_1y",
        "under_prediction_share_5y",
        "training_seconds_1y",
        "training_seconds_5y",
    }
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise ValueError(f"comparison metrics missing columns: {', '.join(missing)}")
    if frame.empty:
        raise ValueError("comparison metrics is empty")


def _write_absolute_error_figure(comparison: pd.DataFrame, figure_dir: Path, symbol: str, plt: object) -> Path:
    output_path = figure_dir / f"{symbol}_sample_enhancement_absolute_error.png"
    labels = comparison["model_label"]
    x_positions = range(len(comparison))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    for axis, metric, title in (
        (axes[0], "mse", "MSE"),
        (axes[1], "mae", "MAE"),
    ):
        left_positions = [x - width / 2 for x in x_positions]
        right_positions = [x + width / 2 for x in x_positions]
        axis.bar(left_positions, comparison[f"{metric}_1y"], width=width, label="1Y baseline", color="#2563eb")
        axis.bar(right_positions, comparison[f"{metric}_5y"], width=width, label="5Y enhanced", color="#059669")
        axis.set_title(f"Test {title}: 1Y vs 5Y")
        axis.set_xticks(list(x_positions))
        axis.set_xticklabels(labels, rotation=30, ha="right")
        axis.set_ylabel(title)
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    fig.suptitle(f"{symbol} sample enhancement absolute error comparison")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def _write_error_change_figure(comparison: pd.DataFrame, figure_dir: Path, symbol: str, plt: object) -> Path:
    output_path = figure_dir / f"{symbol}_sample_enhancement_error_change_pct.png"
    labels = comparison["model_label"]
    x_positions = range(len(comparison))
    width = 0.36

    fig, axis = plt.subplots(figsize=(13, 6))
    left_positions = [x - width / 2 for x in x_positions]
    right_positions = [x + width / 2 for x in x_positions]
    axis.bar(left_positions, comparison["mse_change_pct"] * 100.0, width=width, label="MSE change", color="#7c3aed")
    axis.bar(right_positions, comparison["mae_change_pct"] * 100.0, width=width, label="MAE change", color="#f97316")
    axis.axhline(0.0, color="#374151", linewidth=1.1)
    axis.set_title("Error change from 1Y baseline to 5Y enhanced")
    axis.set_ylabel("change percent; negative means improvement")
    axis.set_xticks(list(x_positions))
    axis.set_xticklabels(labels, rotation=30, ha="right")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def _write_bias_figure(comparison: pd.DataFrame, figure_dir: Path, symbol: str, plt: object) -> Path:
    output_path = figure_dir / f"{symbol}_sample_enhancement_bias_underprediction.png"
    labels = comparison["model_label"]
    x_positions = range(len(comparison))
    width = 0.36

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4))
    left_positions = [x - width / 2 for x in x_positions]
    right_positions = [x + width / 2 for x in x_positions]

    axes[0].bar(left_positions, comparison["mean_error_1y"], width=width, label="1Y baseline", color="#2563eb")
    axes[0].bar(right_positions, comparison["mean_error_5y"], width=width, label="5Y enhanced", color="#059669")
    axes[0].axhline(0.0, color="#374151", linewidth=1.0)
    axes[0].set_title("Mean bias: actual - predicted")
    axes[0].set_ylabel("positive means underprediction")

    axes[1].bar(left_positions, comparison["under_prediction_share_1y"], width=width, label="1Y baseline", color="#2563eb")
    axes[1].bar(right_positions, comparison["under_prediction_share_5y"], width=width, label="5Y enhanced", color="#059669")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Underprediction share")
    axes[1].set_ylabel("share of test days")

    for axis in axes:
        axis.set_xticks(list(x_positions))
        axis.set_xticklabels(labels, rotation=30, ha="right")
        axis.grid(axis="y", alpha=0.25)
        axis.legend()
    fig.suptitle(f"{symbol} sample enhancement bias comparison")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def _write_runtime_figure(comparison: pd.DataFrame, figure_dir: Path, symbol: str, plt: object) -> Path:
    output_path = figure_dir / f"{symbol}_sample_enhancement_runtime_cost.png"
    labels = comparison["model_label"]
    x_positions = range(len(comparison))
    width = 0.36

    fig, axis = plt.subplots(figsize=(13, 6))
    left_positions = [x - width / 2 for x in x_positions]
    right_positions = [x + width / 2 for x in x_positions]
    axis.bar(left_positions, comparison["training_seconds_1y"], width=width, label="1Y baseline", color="#2563eb")
    axis.bar(right_positions, comparison["training_seconds_5y"], width=width, label="5Y enhanced", color="#059669")
    axis.set_title("Training time cost: 1Y vs 5Y")
    axis.set_ylabel("training seconds")
    axis.set_xticks(list(x_positions))
    axis.set_xticklabels(labels, rotation=30, ha="right")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def _write_all_model_prediction_figure(predictions: pd.DataFrame, figure_dir: Path, symbol: str, plt: object) -> Path:
    output_path = figure_dir / f"{symbol}_5y_enhanced_all_models_predictions.png"
    actual = predictions.drop_duplicates("date").sort_values("date")

    fig, axis = plt.subplots(figsize=(14, 6.5))
    axis.plot(actual["date"], actual["y_true"], label="actual close", linewidth=2.8, color="#111827")
    for model_label, group in predictions.groupby("model_label", sort=True):
        group = group.sort_values("date")
        axis.plot(group["date"], group["y_pred"], label=model_label, linewidth=1.6, alpha=0.9)

    axis.set_title(f"{symbol} 5Y enhanced sample: cross-model predictions")
    axis.set_xlabel("test date")
    axis.set_ylabel("close")
    axis.grid(alpha=0.25)
    axis.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def _write_phase_prediction_figure(predictions: pd.DataFrame, figure_dir: Path, symbol: str, plt: object) -> Path:
    output_path = figure_dir / f"{symbol}_5y_enhanced_predictions_by_phase.png"
    phases = ["P2", "P3", "P4"]
    fig, axes = plt.subplots(len(phases), 1, figsize=(14, 10.5), sharex=True)

    for axis, phase in zip(axes, phases, strict=True):
        phase_frame = predictions.loc[predictions["phase"] == phase].copy()
        actual = phase_frame.drop_duplicates("date").sort_values("date")
        axis.plot(actual["date"], actual["y_true"], label="actual close", linewidth=2.4, color="#111827")
        for model_name, group in phase_frame.groupby("model_name", sort=True):
            group = group.sort_values("date")
            axis.plot(group["date"], group["y_pred"], label=model_name, linewidth=1.7, alpha=0.95)
        axis.set_title(f"{phase} enhanced-sample predictions")
        axis.set_ylabel("close")
        axis.grid(alpha=0.25)
        axis.legend(ncol=3)

    axes[-1].set_xlabel("test date")
    fig.suptitle(f"{symbol} 5Y enhanced sample predictions by phase")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize 1Y baseline vs 5Y enhanced sample performance.")
    parser.add_argument(
        "--comparison-metrics",
        default="outputs/metrics/sample_enhancement/NVDA_1y_vs_5y_model_comparison.csv",
    )
    parser.add_argument("--figure-dir", default="outputs/figures/sample_enhancement")
    parser.add_argument("--symbol", default="NVDA")
    parser.add_argument("--skip-metric-figures", action="store_true")
    parser.add_argument("--skip-prediction-figures", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths: dict[str, Path] = {}
    if not args.skip_metric_figures:
        paths.update(
            write_sample_enhancement_figures(
                comparison_path=Path(args.comparison_metrics),
                figure_dir=Path(args.figure_dir),
                symbol=args.symbol,
            )
        )
    if not args.skip_prediction_figures:
        paths.update(
            write_enhanced_prediction_figures(
                prediction_paths=None,
                figure_dir=Path(args.figure_dir),
                symbol=args.symbol,
            )
        )
    for name, path in paths.items():
        print(f"figure_{name}={path}")


if __name__ == "__main__":
    main()
