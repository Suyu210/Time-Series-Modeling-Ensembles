"""Phase 2 traditional statistical model pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from stock_predictor.phase_02_statistical_models.data import Phase02Dataset, load_phase_02_dataset
from stock_predictor.phase_02_statistical_models.evaluation import (
    build_prediction_frame,
    calculate_metrics_table,
    calculate_stability_table,
)
from stock_predictor.phase_02_statistical_models.models import (
    StatisticalForecastResult,
    fit_arima_forecast,
    fit_prophet_forecast,
)
from stock_predictor.phase_02_statistical_models.visualization import write_phase_02_figures
from stock_predictor.shared.experiments import append_dataset_version, normalize_dataset_version


@dataclass(frozen=True)
class Phase02Config:
    """Configuration for the phase 2 statistical model pipeline."""

    symbol: str = "NVDA"
    processed_data_path: Path = Path("outputs/data/processed/NVDA_daily_features.csv")
    split_metadata_path: Path = Path("outputs/data/processed/NVDA_splits.json")
    output_dir: Path = Path("outputs")
    target_column: str = "close"
    arima_max_p: int = 3
    arima_max_d: int = 1
    arima_max_q: int = 2
    run_prophet: bool = True
    dataset_version: str | None = None


@dataclass(frozen=True)
class Phase02Artifacts:
    """Files produced by the phase 2 pipeline."""

    predictions_path: Path
    metrics_path: Path
    stability_metrics_path: Path
    arima_search_path: Path
    prophet_components_path: Path | None
    report_path: Path
    figure_paths: dict[str, Path]


def run_phase_02(config: Phase02Config) -> Phase02Artifacts:
    """Run P2 ARIMA and Prophet models end to end."""

    dataset = load_phase_02_dataset(
        processed_data_path=config.processed_data_path,
        split_metadata_path=config.split_metadata_path,
        target_column=config.target_column,
    )
    if dataset.symbol != config.symbol.upper():
        raise ValueError(f"config symbol {config.symbol.upper()} does not match data symbol {dataset.symbol}")

    paths = _build_paths(config, dataset.symbol)
    for path in paths.values():
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)

    model_results: list[StatisticalForecastResult] = [
        fit_arima_forecast(
            dataset.train,
            dataset.validation,
            dataset.test,
            target_column=config.target_column,
            max_p=config.arima_max_p,
            max_d=config.arima_max_d,
            max_q=config.arima_max_q,
        )
    ]
    if config.run_prophet:
        model_results.append(
            fit_prophet_forecast(
                dataset.train,
                dataset.validation,
                dataset.test,
                target_column=config.target_column,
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

    predictions.to_csv(paths["predictions"], index=False)
    metrics.to_csv(paths["metrics"], index=False)
    stability.to_csv(paths["stability"], index=False)

    arima_search = _first_non_empty_search(model_results)
    if arima_search is None:
        arima_search = pd.DataFrame()
    arima_search.to_csv(paths["arima_search"], index=False)

    prophet_components = _combine_component_frames(model_results)
    prophet_components_path: Path | None = None
    if prophet_components is not None and not prophet_components.empty:
        prophet_components_path = paths["prophet_components"]
        prophet_components.to_csv(prophet_components_path, index=False)

    figure_paths = write_phase_02_figures(
        predictions=predictions,
        metrics=metrics,
        arima_search=arima_search,
        prophet_components=prophet_components,
        figure_dir=paths["figures"],
        symbol=dataset.symbol,
    )

    report = _build_report(
        config=config,
        dataset=dataset,
        model_results=model_results,
        metrics=metrics,
        stability=stability,
        paths=paths,
        prophet_components_path=prophet_components_path,
        figure_paths=figure_paths,
    )
    paths["report"].write_text(report, encoding="utf-8")

    return Phase02Artifacts(
        predictions_path=paths["predictions"],
        metrics_path=paths["metrics"],
        stability_metrics_path=paths["stability"],
        arima_search_path=paths["arima_search"],
        prophet_components_path=prophet_components_path,
        report_path=paths["report"],
        figure_paths=figure_paths,
    )


def _build_all_predictions(
    dataset: Phase02Dataset,
    model_results: list[StatisticalForecastResult],
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for result in model_results:
        frames.append(
            build_prediction_frame(
                dataset.validation,
                result.validation_forecast,
                model_name=result.model_name,
                target_column=dataset.target_column,
            )
        )
        frames.append(
            build_prediction_frame(
                dataset.test,
                result.test_forecast,
                model_name=result.model_name,
                target_column=dataset.target_column,
            )
        )
    return pd.concat(frames, ignore_index=True)


def _first_non_empty_search(model_results: list[StatisticalForecastResult]) -> pd.DataFrame | None:
    for result in model_results:
        if result.search_frame is not None and not result.search_frame.empty:
            return result.search_frame
    return None


def _combine_component_frames(model_results: list[StatisticalForecastResult]) -> pd.DataFrame | None:
    frames = [result.component_frame for result in model_results if result.component_frame is not None]
    if not frames:
        return None
    return pd.concat(frames, ignore_index=True)


def _build_paths(config: Phase02Config, symbol: str) -> dict[str, Path]:
    root = config.output_dir
    phase = "phase_02_statistical_models"
    version = normalize_dataset_version(config.dataset_version)
    predictions_root = append_dataset_version(root / "predictions" / phase, version)
    metrics_root = append_dataset_version(root / "metrics" / phase, version)
    figures_root = append_dataset_version(root / "figures" / phase, version)
    report_path = root / "reports" / phase / f"{version}.md" if version else root / "reports" / f"{phase}.md"
    return {
        "predictions": predictions_root / f"{symbol}_statistical_predictions.csv",
        "metrics": metrics_root / f"{symbol}_statistical_metrics.csv",
        "stability": metrics_root / f"{symbol}_statistical_stability_metrics.csv",
        "arima_search": metrics_root / f"{symbol}_arima_order_search.csv",
        "prophet_components": predictions_root / f"{symbol}_prophet_components.csv",
        "figures": figures_root,
        "report": report_path,
    }


def _build_report(
    config: Phase02Config,
    dataset: Phase02Dataset,
    model_results: list[StatisticalForecastResult],
    metrics: pd.DataFrame,
    stability: pd.DataFrame,
    paths: dict[str, Path],
    prophet_components_path: Path | None,
    figure_paths: dict[str, Path],
) -> str:
    model_metadata = {result.model_name: result.metadata for result in model_results}
    arima_metadata = next((result.metadata for result in model_results if result.model_name.startswith("arima")), {})
    prophet_metadata = next((result.metadata for result in model_results if "prophet" in result.model_name), {})

    lines = [
        "# 阶段 2 传统统计模型交付报告",
        "",
        "## 1. 运行范围",
        "",
        f"- 股票代码：`{dataset.symbol}`",
        f"- 数据入口：`{config.processed_data_path}`",
        f"- 切分元数据：`{config.split_metadata_path}`",
        f"- 预测目标：`{config.target_column}`",
        "- 模型范围：ARIMA 与 Prophet",
        "- 实现语言：Python",
        "",
        "## 2. P1 输入复用情况",
        "",
        "| Split | 行数 | 起始日期 | 结束日期 |",
        "| --- | --- | --- | --- |",
    ]
    for split_name in ("train", "validation", "test"):
        item = dataset.split_metadata["splits"][split_name]
        lines.append(f"| {split_name} | {item['rows']} | {item['start_date']} | {item['end_date']} |")

    lines.extend(
        [
            "",
            "## 3. 模型选择与算法说明摘要",
            "",
            f"- ARIMA 实现：`{arima_metadata.get('implementation', 'unknown')}`",
            f"- ARIMA ADF 检验：`{json.dumps(arima_metadata.get('adf', {}), ensure_ascii=False)}`",
            f"- ARIMA 选择阶数：`{arima_metadata.get('selected_order', 'unknown')}`，选择准则：`{arima_metadata.get('selection_metric', 'unknown')}`",
            f"- Prophet 实现：`{prophet_metadata.get('implementation', 'unknown')}`",
            "- 本阶段只使用历史收盘价，不引入新闻、基本面或宏观外生变量。",
            "",
            "## 4. 输出文件",
            "",
            f"- 预测结果：`{paths['predictions']}`",
            f"- 统一指标：`{paths['metrics']}`",
            f"- 稳定性指标：`{paths['stability']}`",
            f"- ARIMA 阶数搜索：`{paths['arima_search']}`",
        ]
    )
    if prophet_components_path is not None:
        lines.append(f"- Prophet 组件：`{prophet_components_path}`")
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
            "## 7. 场景稳定性结果",
            "",
            "本阶段先按上涨/持平交易日与下跌交易日做轻量场景切分；牛市/熊市、周期事件和突发事件需要更长时间窗口或外部事件标注，保留到 P5 综合阶段深化。",
            "",
            _markdown_table(stability),
            "",
            "## 8. 可视化说明",
            "",
            "- 实际价格 vs 预测价格：展示测试集上的趋势跟随和贴合能力。",
            "- 残差图：展示误差偏差、波动和异常点。",
            "- 指标对比图：展示 MSE、MAE、R2 的横向差异。",
            "- ARIMA 阶数搜索图：展示统计模型的阶数选择过程。",
            "- Prophet 组件图：展示趋势与季节性组件，若 Prophet 后端不可用则展示可复现的加性趋势替代组件。",
            "",
            "## 9. 限制与风险",
            "",
            "- 仅使用最近一年 NVDA 日频价格数据，样本量有限，统计结论不能外推为投资建议。",
            "- ARIMA 对平稳性和线性自相关更敏感，遇到 regime shift 或突发事件可能快速失效。",
            "- Prophet 的节假日效应未接入真实美股节假日表，本阶段主要验证趋势和周内季节项。",
            "- 回测规则为简单 long/cash 方向规则，不包含交易费用、滑点、仓位约束和风险控制。",
            "- P3/P4/P5 必须继续复用本阶段的标准预测输出和 P1 split，才能保证横向比较公平。",
            "",
            "## 10. 阶段结论",
            "",
            "P2 已完成传统统计学习模型的 E2E 闭环：从 P1 标准数据契约读取数据，训练 ARIMA 与 Prophet，输出标准预测表、误差指标、策略指标、稳定性指标和可视化图表。阶段完成后需等待用户确认，再启动 P3 机器学习模型阶段。",
        ]
    )
    if model_metadata:
        lines.extend(["", "<!-- model_metadata", json.dumps(model_metadata, ensure_ascii=False, indent=2), "-->"])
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
    if negative_r2:
        lines.append(
            "- 测试集 R2 为负的模型："
            + "、".join(f"`{model}`" for model in negative_r2)
            + "；这表示在该测试窗口内，价格水平解释度弱于简单均值基线，应作为统计模型能力边界记录。"
        )
    lines.append("- 上述观察只针对当前 NVDA 最近一年样本和当前 split，不可写成跨股票、跨周期的普遍结论。")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run phase 2 statistical models.")
    parser.add_argument("--symbol", default="NVDA")
    parser.add_argument("--processed-data", default="outputs/data/processed/NVDA_daily_features.csv")
    parser.add_argument("--split-metadata", default="outputs/data/processed/NVDA_splits.json")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--target-column", default="close")
    parser.add_argument("--arima-max-p", type=int, default=3)
    parser.add_argument("--arima-max-d", type=int, default=1)
    parser.add_argument("--arima-max-q", type=int, default=2)
    parser.add_argument("--skip-prophet", action="store_true")
    parser.add_argument("--dataset-version", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts = run_phase_02(
        Phase02Config(
            symbol=args.symbol,
            processed_data_path=Path(args.processed_data),
            split_metadata_path=Path(args.split_metadata),
            output_dir=Path(args.output_dir),
            target_column=args.target_column,
            arima_max_p=args.arima_max_p,
            arima_max_d=args.arima_max_d,
            arima_max_q=args.arima_max_q,
            run_prophet=not args.skip_prophet,
            dataset_version=args.dataset_version,
        )
    )
    print(f"predictions_path={artifacts.predictions_path}")
    print(f"metrics_path={artifacts.metrics_path}")
    print(f"stability_metrics_path={artifacts.stability_metrics_path}")
    print(f"arima_search_path={artifacts.arima_search_path}")
    if artifacts.prophet_components_path:
        print(f"prophet_components_path={artifacts.prophet_components_path}")
    print(f"report_path={artifacts.report_path}")
    for name, path in artifacts.figure_paths.items():
        print(f"figure_{name}={path}")


if __name__ == "__main__":
    main()
