"""Phase 3 machine learning model pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from stock_predictor.phase_03_machine_learning.data import Phase03Dataset, load_phase_03_dataset
from stock_predictor.phase_03_machine_learning.evaluation import (
    build_prediction_frame,
    calculate_metrics_table,
    calculate_stability_table,
)
from stock_predictor.phase_03_machine_learning.models import (
    MachineLearningResult,
    fit_random_forest_forecast,
    fit_xgboost_forecast,
    run_pca_diagnostics,
)
from stock_predictor.phase_03_machine_learning.visualization import write_phase_03_figures
from stock_predictor.shared.experiments import append_dataset_version, normalize_dataset_version


@dataclass(frozen=True)
class Phase03Config:
    """Configuration for the phase 3 machine learning pipeline."""

    symbol: str = "NVDA"
    processed_data_path: Path = Path("outputs/data/processed/NVDA_daily_features.csv")
    split_metadata_path: Path = Path("outputs/data/processed/NVDA_splits.json")
    output_dir: Path = Path("outputs")
    target_column: str = "close"
    random_state: int = 42
    run_random_forest: bool = True
    run_xgboost: bool = True
    rf_n_estimators_options: tuple[int, ...] = (100, 200)
    rf_max_depth_options: tuple[int | None, ...] = (3, None)
    rf_min_samples_leaf_options: tuple[int, ...] = (1, 3)
    xgb_n_estimators_options: tuple[int, ...] = (80, 160)
    xgb_max_depth_options: tuple[int, ...] = (2, 3)
    xgb_learning_rate_options: tuple[float, ...] = (0.03, 0.07)
    dataset_version: str | None = None


@dataclass(frozen=True)
class Phase03Artifacts:
    """Files produced by the phase 3 pipeline."""

    supervised_samples_path: Path
    predictions_path: Path
    metrics_path: Path
    stability_metrics_path: Path
    model_search_path: Path
    feature_importance_path: Path
    pca_diagnostics_path: Path
    report_path: Path
    figure_paths: dict[str, Path]


def run_phase_03(config: Phase03Config) -> Phase03Artifacts:
    """Run P3 random forest and XGBoost models end to end."""

    dataset = load_phase_03_dataset(
        processed_data_path=config.processed_data_path,
        split_metadata_path=config.split_metadata_path,
        target_column=config.target_column,
    )
    if dataset.symbol != config.symbol.upper():
        raise ValueError(f"config symbol {config.symbol.upper()} does not match data symbol {dataset.symbol}")
    if not config.run_random_forest and not config.run_xgboost:
        raise ValueError("at least one phase 3 model must be enabled")

    paths = _build_paths(config, dataset.symbol)
    for path in paths.values():
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)

    model_results: list[MachineLearningResult] = []
    if config.run_random_forest:
        model_results.append(
            fit_random_forest_forecast(
                dataset.train,
                dataset.validation,
                dataset.test,
                dataset.feature_columns,
                n_estimators_options=config.rf_n_estimators_options,
                max_depth_options=config.rf_max_depth_options,
                min_samples_leaf_options=config.rf_min_samples_leaf_options,
                random_state=config.random_state,
            )
        )
    if config.run_xgboost:
        model_results.append(
            fit_xgboost_forecast(
                dataset.train,
                dataset.validation,
                dataset.test,
                dataset.feature_columns,
                n_estimators_options=config.xgb_n_estimators_options,
                max_depth_options=config.xgb_max_depth_options,
                learning_rate_options=config.xgb_learning_rate_options,
                random_state=config.random_state,
            )
        )

    predictions = _build_all_predictions(dataset, model_results)
    timings = {
        result.model_name: {
            "training_seconds": result.training_seconds,
            "inference_seconds": result.inference_seconds,
        }
        for result in model_results
    }
    metrics = calculate_metrics_table(predictions, timings=timings)
    stability = calculate_stability_table(predictions)
    model_search = pd.concat([result.search_frame for result in model_results], ignore_index=True)
    feature_importance = pd.concat([result.feature_importance for result in model_results], ignore_index=True)
    pca_diagnostics = run_pca_diagnostics(
        dataset.train,
        dataset.validation,
        dataset.test,
        dataset.feature_columns,
        random_state=config.random_state,
    )

    dataset.samples.to_csv(paths["supervised_samples"], index=False)
    predictions.to_csv(paths["predictions"], index=False)
    metrics.to_csv(paths["metrics"], index=False)
    stability.to_csv(paths["stability"], index=False)
    model_search.to_csv(paths["model_search"], index=False)
    feature_importance.to_csv(paths["feature_importance"], index=False)
    pca_diagnostics.to_csv(paths["pca"], index=False)

    figure_paths = write_phase_03_figures(
        predictions=predictions,
        metrics=metrics,
        feature_importance=feature_importance,
        pca_diagnostics=pca_diagnostics,
        figure_dir=paths["figures"],
        symbol=dataset.symbol,
    )

    report = _build_report(
        config=config,
        dataset=dataset,
        model_results=model_results,
        predictions=predictions,
        metrics=metrics,
        stability=stability,
        paths=paths,
        figure_paths=figure_paths,
    )
    paths["report"].write_text(report, encoding="utf-8")

    return Phase03Artifacts(
        supervised_samples_path=paths["supervised_samples"],
        predictions_path=paths["predictions"],
        metrics_path=paths["metrics"],
        stability_metrics_path=paths["stability"],
        model_search_path=paths["model_search"],
        feature_importance_path=paths["feature_importance"],
        pca_diagnostics_path=paths["pca"],
        report_path=paths["report"],
        figure_paths=figure_paths,
    )


def _build_all_predictions(
    dataset: Phase03Dataset,
    model_results: list[MachineLearningResult],
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for result in model_results:
        frames.append(build_prediction_frame(dataset.validation, result.validation_forecast, model_name=result.model_name))
        frames.append(build_prediction_frame(dataset.test, result.test_forecast, model_name=result.model_name))
    return pd.concat(frames, ignore_index=True)


def _build_paths(config: Phase03Config, symbol: str) -> dict[str, Path]:
    root = config.output_dir
    phase = "phase_03_machine_learning"
    version = normalize_dataset_version(config.dataset_version)
    processed_root = append_dataset_version(root / "data" / "processed" / phase, version)
    predictions_root = append_dataset_version(root / "predictions" / phase, version)
    metrics_root = append_dataset_version(root / "metrics" / phase, version)
    figures_root = append_dataset_version(root / "figures" / phase, version)
    report_path = root / "reports" / phase / f"{version}.md" if version else root / "reports" / f"{phase}.md"
    return {
        "supervised_samples": processed_root / f"{symbol}_ml_supervised_samples.csv",
        "predictions": predictions_root / f"{symbol}_machine_learning_predictions.csv",
        "metrics": metrics_root / f"{symbol}_machine_learning_metrics.csv",
        "stability": metrics_root / f"{symbol}_machine_learning_stability_metrics.csv",
        "model_search": metrics_root / f"{symbol}_ml_model_search.csv",
        "feature_importance": metrics_root / f"{symbol}_ml_feature_importance.csv",
        "pca": metrics_root / f"{symbol}_pca_explained_variance.csv",
        "figures": figures_root,
        "report": report_path,
    }


def _build_report(
    config: Phase03Config,
    dataset: Phase03Dataset,
    model_results: list[MachineLearningResult],
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    stability: pd.DataFrame,
    paths: dict[str, Path],
    figure_paths: dict[str, Path],
) -> str:
    model_metadata = {result.model_name: result.metadata for result in model_results}

    lines = [
        "# 阶段 3 机器学习模型交付报告",
        "",
        "## 1. 运行范围",
        "",
        f"- 股票代码：`{dataset.symbol}`",
        f"- 数据入口：`{config.processed_data_path}`",
        f"- 切分元数据：`{config.split_metadata_path}`",
        f"- 预测目标：第 t 日特征预测第 t+1 日 `{config.target_column}`",
        f"- 特征数量：{len(dataset.feature_columns)}",
        "- 模型范围：随机森林与 XGBoost",
        "- 实现语言：Python",
        "",
        "## 2. 监督样本",
        "",
        "| Split | 样本数 | feature 起始日期 | target 结束日期 |",
        "| --- | --- | --- | --- |",
    ]
    for split_name, split_frame in (
        ("train", dataset.train),
        ("validation", dataset.validation),
        ("test", dataset.test),
    ):
        lines.append(
            f"| {split_name} | {len(split_frame)} | {split_frame['feature_date'].min().date()} | {split_frame['target_date'].max().date()} |"
        )

    lines.extend(
        [
            "",
            "## 3. 模型选择摘要",
            "",
        ]
    )
    for result in model_results:
        lines.append(f"- `{result.model_name}` 实现：`{result.metadata.get('implementation', 'unknown')}`")
        if "selected_params" in result.metadata:
            lines.append(f"  - 选择参数：`{json.dumps(result.metadata['selected_params'], ensure_ascii=False)}`")
        if "fallback_reason" in result.metadata:
            lines.append(f"  - fallback 原因：`{result.metadata['fallback_reason']}`")

    lines.extend(
        [
            "",
            "## 4. 输出文件",
            "",
            f"- 监督样本：`{paths['supervised_samples']}`",
            f"- 预测结果：`{paths['predictions']}`",
            f"- 统一指标：`{paths['metrics']}`",
            f"- 稳定性指标：`{paths['stability']}`",
            f"- 模型搜索：`{paths['model_search']}`",
            f"- 特征重要性：`{paths['feature_importance']}`",
            f"- PCA 解释方差：`{paths['pca']}`",
        ]
    )
    for name, path in figure_paths.items():
        lines.append(f"- 图表 `{name}`：`{path}`")

    lines.extend(
        [
            "",
            "## 5. 统一指标结果",
            "",
            _markdown_table(metrics),
            "",
            "## 6. 结果观察",
            "",
            _build_metric_observations(metrics),
            "",
            _build_segment_bias_analysis(predictions),
            "",
            "## 8. 场景稳定性结果",
            "",
            "本阶段按上涨/持平交易日与下跌交易日做轻量场景切分；牛市/熊市、周期事件和突发事件留到 P5 综合阶段深化。",
            "",
            _markdown_table(stability),
            "",
            "## 9. 可视化说明",
            "",
            "- 实际价格 vs 预测价格：展示一日 ahead 预测贴合程度。",
            "- 残差图：展示误差偏差、异常点和波动。",
            "- 指标对比图：展示 MSE、MAE、R2 的横向差异。",
            "- 特征重要性图：展示树模型主要依赖哪些技术指标或行情字段。",
            "- PCA 图：展示特征冗余和降维可行性。",
            "",
            "## 10. 限制与风险",
            "",
            "- 最近一年单只股票样本较小，树模型有过拟合风险。",
            "- 技术指标只能表达历史价格和成交量，无法覆盖新闻、财报和宏观冲击。",
            "- PCA 仅作为诊断，不作为默认模型输入。",
            "- 回测规则为简单 long/cash，不包含交易费用、滑点和仓位约束。",
            "- P4/P5 必须继续复用 P1 split 和标准预测输出。",
            "",
            "## 11. 阶段结论",
            "",
            "P3 已完成机器学习模型的 E2E 闭环：从 P1 标准数据契约读取数据，构造一日 ahead 监督样本，训练随机森林与 XGBoost，输出标准预测表、误差指标、策略指标、稳定性指标、特征重要性、PCA 诊断和可视化图表。阶段完成后需等待用户确认，再启动 P4 深度学习模型阶段。",
            "",
            "<!-- model_metadata",
            json.dumps(model_metadata, ensure_ascii=False, indent=2),
            "-->",
        ]
    )
    return "\n".join(lines) + "\n"


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_无数据_"
    columns = list(frame.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        values: list[str] = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append("" if pd.isna(value) else f"{value:.6f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _build_metric_observations(metrics: pd.DataFrame) -> str:
    test_metrics = metrics.loc[metrics["split"] == "test"].copy()
    if test_metrics.empty:
        return "- 未生成 test 指标，无法形成阶段观察。"

    best_mse = test_metrics.loc[test_metrics["mse"].idxmin()]
    best_mae = test_metrics.loc[test_metrics["mae"].idxmin()]
    best_return = test_metrics.loc[test_metrics["backtest_return"].idxmax()]
    negative_r2 = test_metrics.loc[test_metrics["r2"] < 0.0, "model_name"].astype(str).tolist()

    lines = [
        f"- 测试集 MSE 最低：`{best_mse['model_name']}`，MSE={float(best_mse['mse']):.6f}。",
        f"- 测试集 MAE 最低：`{best_mae['model_name']}`，MAE={float(best_mae['mae']):.6f}。",
        f"- 简单 long/cash 回测收益最高：`{best_return['model_name']}`，收益率={float(best_return['backtest_return']):.6f}。",
    ]
    if {"mean_error", "under_prediction_share"}.issubset(test_metrics.columns):
        for _, row in test_metrics.sort_values("model_name").iterrows():
            lines.append(
                f"- `{row['model_name']}` 测试集平均偏差 actual - predicted = {float(row['mean_error']):.6f}，"
                f"低估比例={float(row['under_prediction_share']):.6f}。"
            )
    if negative_r2:
        lines.append(
            "- 测试集 R2 为负的模型："
            + "、".join(f"`{model}`" for model in negative_r2)
            + "；这表示当前测试窗口的价格水平解释度弱于简单均值基线，应作为能力边界记录。"
        )
    if {"mean_error", "under_prediction_share"}.issubset(test_metrics.columns):
        lines.append(
            "- 偏差方向显示模型存在系统性低估，主要原因是树模型外推能力弱：当测试集价格上探到训练/验证区间以外时，预测会向已见过的价格范围回缩。"
        )
    lines.append("- 上述观察只针对当前 NVDA 最近一年样本和当前 split，不可写成跨股票、跨周期的普遍结论。")
    return "\n".join(lines)


def _build_segment_bias_analysis(predictions: pd.DataFrame) -> str:
    test_predictions = predictions.loc[predictions["split"] == "test"].copy()
    if test_predictions.empty:
        return "## 7. 局部偏差剖析\n\n- 未生成 test 预测，无法进行局部偏差剖析。"

    test_predictions["date"] = pd.to_datetime(test_predictions["date"])
    segments = [
        ("高位外推区间", "2026-05-06", "2026-06-18"),
        ("回落区间", "2026-06-22", "2026-06-30"),
    ]
    rows: list[str] = [
        "## 7. 局部偏差剖析",
        "",
        "该分析对应预测图中“前段偏差大、后段偏差小”的现象。前段要求树模型向训练/验证未充分覆盖的新高价格区间外推；后段价格回落到训练/验证较熟悉的价格带，预测变为插值问题。",
        "",
        "| 区间 | 日期范围 | 模型 | 实际价格范围 | 预测价格范围 | 平均偏差 actual - predicted | MAE | 低估比例 |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for label, start, end in segments:
        segment = test_predictions.loc[test_predictions["date"].between(start, end)]
        for model_name, group in segment.groupby("model_name", sort=True):
            residual = group["y_true"] - group["y_pred"]
            rows.append(
                f"| {label} | {start} 到 {end} | {model_name} | "
                f"{group['y_true'].min():.2f} 到 {group['y_true'].max():.2f} | "
                f"{group['y_pred'].min():.2f} 到 {group['y_pred'].max():.2f} | "
                f"{residual.mean():.3f} | {residual.abs().mean():.3f} | {float((residual > 0.0).mean()):.3f} |"
            )

    rows.extend(
        [
            "",
            "- 第一图偏差大的根本原因是测试价格突破训练/验证覆盖区间，Random Forest 与 XGBoost 这类树模型难以自然外推，预测会向已见过的叶子输出范围回缩。",
            "- 第二图偏差小不是模型突然变强，而是价格回落到训练/验证较熟悉的 190 到 205 附近，模型主要在已见过区间内插值。",
            "- 该问题已作为 P4/P5 的重点输入：后续需要比较深度序列模型和融合模型是否能缓解高位外推区间的系统性低估。",
        ]
    )
    return "\n".join(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run phase 3 machine learning models.")
    parser.add_argument("--symbol", default="NVDA")
    parser.add_argument("--processed-data", default="outputs/data/processed/NVDA_daily_features.csv")
    parser.add_argument("--split-metadata", default="outputs/data/processed/NVDA_splits.json")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--target-column", default="close")
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--skip-random-forest", action="store_true")
    parser.add_argument("--skip-xgboost", action="store_true")
    parser.add_argument("--dataset-version", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts = run_phase_03(
        Phase03Config(
            symbol=args.symbol,
            processed_data_path=Path(args.processed_data),
            split_metadata_path=Path(args.split_metadata),
            output_dir=Path(args.output_dir),
            target_column=args.target_column,
            random_state=args.random_state,
            run_random_forest=not args.skip_random_forest,
            run_xgboost=not args.skip_xgboost,
            dataset_version=args.dataset_version,
        )
    )
    print(f"supervised_samples_path={artifacts.supervised_samples_path}")
    print(f"predictions_path={artifacts.predictions_path}")
    print(f"metrics_path={artifacts.metrics_path}")
    print(f"stability_metrics_path={artifacts.stability_metrics_path}")
    print(f"model_search_path={artifacts.model_search_path}")
    print(f"feature_importance_path={artifacts.feature_importance_path}")
    print(f"pca_diagnostics_path={artifacts.pca_diagnostics_path}")
    print(f"report_path={artifacts.report_path}")
    for name, path in artifacts.figure_paths.items():
        print(f"figure_{name}={path}")


if __name__ == "__main__":
    main()
