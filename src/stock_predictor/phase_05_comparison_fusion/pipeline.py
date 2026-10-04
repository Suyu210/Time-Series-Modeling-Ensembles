"""Phase 5 comparison and fusion pipeline."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from stock_predictor.phase_05_comparison_fusion.config import (
    PHASE,
    Phase05Config,
    normalized_version,
    report_path,
    versioned_output_root,
)
from stock_predictor.phase_05_comparison_fusion.data.loaders import load_phase_05_inputs
from stock_predictor.phase_05_comparison_fusion.evaluation.metrics import calculate_metrics_table
from stock_predictor.phase_05_comparison_fusion.evaluation.stability import calculate_scenario_stability
from stock_predictor.phase_05_comparison_fusion.fusion.scenario_features import build_scenario_features
from stock_predictor.phase_05_comparison_fusion.fusion.scenario_predictor import predict_scenarios
from stock_predictor.phase_05_comparison_fusion.fusion.scenario_router import (
    build_model_profiles,
    build_scenario_weights,
)
from stock_predictor.phase_05_comparison_fusion.fusion.trend_residual import build_trend_residual_predictions
from stock_predictor.phase_05_comparison_fusion.fusion.weighted_average import (
    build_weighted_average_predictions,
    calculate_validation_weights,
)
from stock_predictor.phase_05_comparison_fusion.reporting.report import build_phase_05_report
from stock_predictor.phase_05_comparison_fusion.visualization.plots import write_phase_05_figures


@dataclass(frozen=True)
class Phase05Artifacts:
    """Files produced by the phase 5 pipeline."""

    predictions_path: Path
    long_predictions_path: Path
    metrics_path: Path
    base_weights_path: Path
    scenario_features_path: Path
    scenario_weights_path: Path
    scenario_stability_path: Path
    model_profiles_path: Path
    report_path: Path
    figure_paths: dict[str, Path]


def run_phase_05(config: Phase05Config) -> Phase05Artifacts:
    """Run phase 5 comparison and fusion end to end."""

    if config.run_mode != "research_evaluation":
        raise ValueError("phase 5 currently implements run_mode='research_evaluation' only")
    if not config.use_existing_predictions:
        raise ValueError("phase 5 currently requires use_existing_predictions=True")
    if config.regenerate_missing:
        raise ValueError("phase 5 does not regenerate upstream artifacts in this implementation")

    if config.profile_mode not in {"validation_only", "retrospective_test_informed"}:
        raise ValueError("unknown profile_mode: " + config.profile_mode)

    inputs = load_phase_05_inputs(config)
    paths = _build_paths(config, inputs.symbol)
    for path in paths.values():
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)

    base_weights = calculate_validation_weights(inputs.predictions)
    baseline_predictions = build_weighted_average_predictions(inputs.predictions, base_weights, model_name="baseline_fusion")

    scenario_features = build_scenario_features(
        processed_features=inputs.processed_features,
        predictions=inputs.predictions,
        anchor_model=config.anchor_model,
    )
    scenario_predictions = predict_scenarios(
        scenario_features,
        growth_repricing_assumption=config.growth_repricing_assumption,
    )
    model_profiles = build_model_profiles(inputs.predictions, inputs.sample_enhancement, profile_mode=config.profile_mode)
    scenario_weights = build_scenario_weights(
        predictions=inputs.predictions,
        scenario_frame=scenario_predictions,
        base_weights=base_weights,
        model_profiles=model_profiles,
    )
    enhanced_predictions = build_trend_residual_predictions(
        predictions=inputs.predictions,
        scenario_weights=scenario_weights,
        anchor_model=config.anchor_model,
        model_name="enhanced_fusion",
    )

    all_predictions = pd.concat(
        [inputs.predictions, baseline_predictions, enhanced_predictions],
        ignore_index=True,
    ).sort_values(["date", "model_name"])
    dataset_version = normalized_version(config)
    all_predictions["dataset_version"] = dataset_version or "baseline_1y"
    metrics = calculate_metrics_table(all_predictions)
    metrics["dataset_version"] = dataset_version or "baseline_1y"
    scenario_stability = calculate_scenario_stability(all_predictions, scenario_predictions)
    scenario_stability["dataset_version"] = dataset_version or "baseline_1y"
    wide_predictions = _build_wide_predictions(all_predictions, scenario_predictions, dataset_version)

    all_predictions["model_information_protocol"] = all_predictions["model_information_protocol"].fillna("mixed_protocol_fusion")
    for frame in (all_predictions, wide_predictions, metrics, scenario_weights, model_profiles, scenario_stability):
        frame["profile_mode"] = config.profile_mode
        frame["test_informed"] = config.profile_mode == "retrospective_test_informed"
    metrics["comparison_protocol"] = "mixed_block_and_rolling"
    wide_predictions["comparison_protocol"] = "mixed_block_and_rolling"
    all_predictions.to_csv(paths["long_predictions"], index=False)
    wide_predictions.to_csv(paths["predictions"], index=False)
    metrics.to_csv(paths["metrics"], index=False)
    base_weights.to_csv(paths["base_weights"], index=False)
    scenario_predictions.to_csv(paths["scenario_features"], index=False)
    scenario_weights.to_csv(paths["scenario_weights"], index=False)
    scenario_stability.to_csv(paths["scenario_stability"], index=False)
    model_profiles.to_csv(paths["model_profiles"], index=False)

    figure_paths = write_phase_05_figures(
        wide_predictions=wide_predictions,
        metrics=metrics,
        scenario_features=scenario_predictions,
        scenario_weights=scenario_weights,
        scenario_stability=scenario_stability,
        figure_dir=paths["figures"],
        symbol=inputs.symbol,
    )
    report = build_phase_05_report(
        symbol=inputs.symbol,
        dataset_version=dataset_version,
        metrics=metrics,
        scenario_features=scenario_predictions,
        scenario_stability=scenario_stability,
        base_weights=base_weights,
        growth_repricing_assumption=config.growth_repricing_assumption,
        profile_mode=config.profile_mode,
        output_paths={key: value for key, value in paths.items() if key != "figures"},
        figure_paths=figure_paths,
    )
    paths["report"].write_text(report, encoding="utf-8")

    return Phase05Artifacts(
        predictions_path=paths["predictions"],
        long_predictions_path=paths["long_predictions"],
        metrics_path=paths["metrics"],
        base_weights_path=paths["base_weights"],
        scenario_features_path=paths["scenario_features"],
        scenario_weights_path=paths["scenario_weights"],
        scenario_stability_path=paths["scenario_stability"],
        model_profiles_path=paths["model_profiles"],
        report_path=paths["report"],
        figure_paths=figure_paths,
    )


def _build_paths(config: Phase05Config, symbol: str) -> dict[str, Path]:
    predictions_root = versioned_output_root(config, "predictions")
    metrics_root = versioned_output_root(config, "metrics")
    figures_root = versioned_output_root(config, "figures")
    return {
        "predictions": predictions_root / f"{symbol}_fusion_predictions.csv",
        "long_predictions": predictions_root / f"{symbol}_fusion_predictions_long.csv",
        "metrics": metrics_root / f"{symbol}_fusion_metrics.csv",
        "base_weights": metrics_root / f"{symbol}_fusion_base_weights.csv",
        "scenario_features": metrics_root / f"{symbol}_fusion_scenario_features.csv",
        "scenario_weights": metrics_root / f"{symbol}_fusion_weights.csv",
        "scenario_stability": metrics_root / f"{symbol}_fusion_scenario_stability.csv",
        "model_profiles": metrics_root / f"{symbol}_fusion_model_profiles.csv",
        "figures": figures_root,
        "report": report_path(config),
    }


def _build_wide_predictions(
    predictions: pd.DataFrame,
    scenario_frame: pd.DataFrame,
    dataset_version: str | None,
) -> pd.DataFrame:
    pivot = predictions.pivot_table(index=["date", "split", "symbol"], columns="model_name", values="y_pred", aggfunc="first")
    pivot = pivot.reset_index()
    actual = (
        predictions.groupby(["date", "split", "symbol"], as_index=False)
        .agg(
            actual=("y_true", "first"),
            previous_close=("previous_close", "first"),
            actual_return=("actual_return", "first"),
        )
    )
    wide = actual.merge(pivot, on=["date", "split", "symbol"], how="left")
    scenarios = scenario_frame[
        [
            "date",
            "split",
            "feature_date",
            "primary_scenario",
            "scenario_flags",
            "scenario_confidence",
            "growth_repricing_assumption",
            "growth_repricing_strength",
            "prediction_dispersion",
            "price_level",
            "trend_strength",
        ]
    ].copy()
    wide = wide.merge(scenarios, on=["date", "split"], how="left")
    wide["dataset_version"] = dataset_version or "baseline_1y"
    ordered = [
        "date",
        "feature_date",
        "symbol",
        "split",
        "dataset_version",
        "actual",
        "previous_close",
        "actual_return",
        "arima",
        "prophet",
        "random_forest",
        "xgboost",
        "lstm",
        "transformer",
        "baseline_fusion",
        "enhanced_fusion",
        "primary_scenario",
        "scenario_flags",
        "scenario_confidence",
        "growth_repricing_assumption",
        "growth_repricing_strength",
        "prediction_dispersion",
        "price_level",
        "trend_strength",
    ]
    columns = [column for column in ordered if column in wide.columns]
    return wide[columns].sort_values("date").reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run phase 5 comparison and fusion.")
    parser.add_argument("--symbol", default="NVDA")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--processed-data", default=None)
    parser.add_argument("--dataset-version", default=None)
    parser.add_argument("--anchor-model", default="prophet")
    parser.add_argument("--profile-mode", default="validation_only", choices=("validation_only", "retrospective_test_informed"), help="Historical test-informed mode is retrospective only.")
    parser.add_argument("--model-subset", default=None, help="Comma-separated model list. Defaults to all P2/P3/P4 models.")
    parser.add_argument(
        "--disable-growth-repricing-assumption",
        action="store_true",
        help="Disable the NVDA growth-repricing assumption overlay in P5 routing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_subset = None
    if args.model_subset:
        model_subset = tuple(item.strip().lower() for item in args.model_subset.split(",") if item.strip())
    config = Phase05Config(
        symbol=args.symbol,
        output_dir=Path(args.output_dir),
        processed_data_path=Path(args.processed_data) if args.processed_data else None,
        dataset_version=args.dataset_version,
        model_subset=model_subset or Phase05Config.model_subset,
        anchor_model=args.anchor_model,
        profile_mode=args.profile_mode,
        growth_repricing_assumption=not args.disable_growth_repricing_assumption,
    )
    artifacts = run_phase_05(config)
    print(f"predictions_path={artifacts.predictions_path}")
    print(f"long_predictions_path={artifacts.long_predictions_path}")
    print(f"metrics_path={artifacts.metrics_path}")
    print(f"base_weights_path={artifacts.base_weights_path}")
    print(f"scenario_features_path={artifacts.scenario_features_path}")
    print(f"scenario_weights_path={artifacts.scenario_weights_path}")
    print(f"scenario_stability_path={artifacts.scenario_stability_path}")
    print(f"model_profiles_path={artifacts.model_profiles_path}")
    print(f"report_path={artifacts.report_path}")
    for name, path in artifacts.figure_paths.items():
        print(f"figure_{name}={path}")


if __name__ == "__main__":
    main()
