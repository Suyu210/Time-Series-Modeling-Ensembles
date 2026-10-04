"""Phase 4 deep learning model pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from stock_predictor.phase_04_deep_learning.data import Phase04Dataset, load_phase_04_dataset
from stock_predictor.phase_04_deep_learning.evaluation import (
    build_prediction_frame,
    calculate_metrics_table,
    calculate_stability_table,
)
from stock_predictor.phase_04_deep_learning.models import (
    DeepLearningResult,
    fit_lstm_forecast,
    fit_transformer_forecast,
)
from stock_predictor.phase_04_deep_learning.visualization import write_phase_04_figures
from stock_predictor.shared.experiments import append_dataset_version, normalize_dataset_version


@dataclass(frozen=True)
class Phase04Config:
    """Configuration for the phase 4 deep learning pipeline."""

    symbol: str = "NVDA"
    processed_data_path: Path = Path("outputs/data/processed/NVDA_daily_features.csv")
    split_metadata_path: Path = Path("outputs/data/processed/NVDA_splits.json")
    output_dir: Path = Path("outputs")
    target_column: str = "close"
    target_mode: str = "price"
    sequence_length: int = 20
    random_state: int = 42
    device: str = "auto"
    epochs: int = 120
    batch_size: int = 16
    patience: int = 20
    learning_rate: float = 0.001
    run_lstm: bool = True
    run_transformer: bool = True
    lstm_hidden_size: int = 32
    lstm_num_layers: int = 1
    lstm_dropout: float = 0.0
    transformer_d_model: int = 32
    transformer_nhead: int = 4
    transformer_num_layers: int = 1
    transformer_dim_feedforward: int = 64
    transformer_dropout: float = 0.1
    dataset_version: str | None = None


@dataclass(frozen=True)
class Phase04Artifacts:
    """Files produced by the phase 4 pipeline."""

    sequence_samples_path: Path
    predictions_path: Path
    metrics_path: Path
    stability_metrics_path: Path
    training_history_path: Path
    lag_sensitivity_path: Path
    model_summary_path: Path
    report_path: Path
    figure_paths: dict[str, Path]


def run_phase_04(config: Phase04Config) -> Phase04Artifacts:
    """Run P4 LSTM and Transformer models end to end."""

    dataset = load_phase_04_dataset(
        processed_data_path=config.processed_data_path,
        split_metadata_path=config.split_metadata_path,
        target_column=config.target_column,
        target_mode=config.target_mode,
        sequence_length=config.sequence_length,
    )
    if dataset.symbol != config.symbol.upper():
        raise ValueError(f"config symbol {config.symbol.upper()} does not match data symbol {dataset.symbol}")
    if not config.run_lstm and not config.run_transformer:
        raise ValueError("at least one phase 4 model must be enabled")

    paths = _build_paths(config, dataset.symbol)
    for path in paths.values():
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)

    model_results: list[DeepLearningResult] = []
    if config.run_lstm:
        model_results.append(
            fit_lstm_forecast(
                dataset=dataset,
                hidden_size=config.lstm_hidden_size,
                num_layers=config.lstm_num_layers,
                dropout=config.lstm_dropout,
                learning_rate=config.learning_rate,
                epochs=config.epochs,
                batch_size=config.batch_size,
                patience=config.patience,
                random_state=config.random_state,
                device=config.device,
            )
        )
    if config.run_transformer:
        model_results.append(
            fit_transformer_forecast(
                dataset=dataset,
                d_model=config.transformer_d_model,
                nhead=config.transformer_nhead,
                num_layers=config.transformer_num_layers,
                dim_feedforward=config.transformer_dim_feedforward,
                dropout=config.transformer_dropout,
                learning_rate=config.learning_rate,
                epochs=config.epochs,
                batch_size=config.batch_size,
                patience=config.patience,
                random_state=config.random_state,
                device=config.device,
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
    training_history = pd.concat([result.training_history for result in model_results], ignore_index=True)
    lag_sensitivity = pd.concat([result.lag_sensitivity for result in model_results], ignore_index=True)
    model_summary = _build_model_summary(model_results)

    dataset.samples.to_csv(paths["sequence_samples"], index=False)
    predictions.to_csv(paths["predictions"], index=False)
    metrics.to_csv(paths["metrics"], index=False)
    stability.to_csv(paths["stability"], index=False)
    training_history.to_csv(paths["training_history"], index=False)
    lag_sensitivity.to_csv(paths["lag_sensitivity"], index=False)
    model_summary.to_csv(paths["model_summary"], index=False)

    figure_paths = write_phase_04_figures(
        predictions=predictions,
        metrics=metrics,
        training_history=training_history,
        lag_sensitivity=lag_sensitivity,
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

    return Phase04Artifacts(
        sequence_samples_path=paths["sequence_samples"],
        predictions_path=paths["predictions"],
        metrics_path=paths["metrics"],
        stability_metrics_path=paths["stability"],
        training_history_path=paths["training_history"],
        lag_sensitivity_path=paths["lag_sensitivity"],
        model_summary_path=paths["model_summary"],
        report_path=paths["report"],
        figure_paths=figure_paths,
    )


def _build_all_predictions(
    dataset: Phase04Dataset,
    model_results: list[DeepLearningResult],
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for result in model_results:
        frames.append(build_prediction_frame(dataset.validation.metadata, result.validation_forecast, model_name=result.model_name))
        frames.append(build_prediction_frame(dataset.test.metadata, result.test_forecast, model_name=result.model_name))
    return pd.concat(frames, ignore_index=True)


def _build_model_summary(model_results: list[DeepLearningResult]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for result in model_results:
        rows.append(
            {
                "model_name": result.model_name,
                "implementation": result.metadata.get("implementation"),
                "device": result.metadata.get("device"),
                "cuda_available": result.metadata.get("cuda_available"),
                "best_epoch": result.metadata.get("best_epoch"),
                "stopped_epoch": result.metadata.get("stopped_epoch"),
                "best_validation_loss_scaled": result.metadata.get("best_validation_loss_scaled"),
                "sequence_length": result.metadata.get("sequence_length"),
                "feature_count": result.metadata.get("feature_count"),
                "target_mode": result.metadata.get("target_mode"),
                "selected_params_json": json.dumps(result.metadata.get("selected_params", {}), ensure_ascii=False, sort_keys=True),
                "training_seconds": result.training_seconds,
                "inference_seconds": result.inference_seconds,
            }
        )
    return pd.DataFrame(rows)


def _build_paths(config: Phase04Config, symbol: str) -> dict[str, Path]:
    root = config.output_dir
    phase = "phase_04_deep_learning"
    version = normalize_dataset_version(config.dataset_version)
    processed_root = append_dataset_version(root / "data" / "processed" / phase, version)
    predictions_root = append_dataset_version(root / "predictions" / phase, version)
    metrics_root = append_dataset_version(root / "metrics" / phase, version)
    figures_root = append_dataset_version(root / "figures" / phase, version)
    report_path = root / "reports" / phase / f"{version}.md" if version else root / "reports" / f"{phase}.md"
    return {
        "sequence_samples": processed_root / f"{symbol}_deep_sequence_samples.csv",
        "predictions": predictions_root / f"{symbol}_deep_learning_predictions.csv",
        "metrics": metrics_root / f"{symbol}_deep_learning_metrics.csv",
        "stability": metrics_root / f"{symbol}_deep_learning_stability_metrics.csv",
        "training_history": metrics_root / f"{symbol}_deep_learning_training_history.csv",
        "lag_sensitivity": metrics_root / f"{symbol}_deep_learning_lag_sensitivity.csv",
        "model_summary": metrics_root / f"{symbol}_deep_learning_model_summary.csv",
        "figures": figures_root,
        "report": report_path,
    }


def _build_report(
    config: Phase04Config,
    dataset: Phase04Dataset,
    model_results: list[DeepLearningResult],
    predictions: pd.DataFrame,
    metrics: pd.DataFrame,
    stability: pd.DataFrame,
    paths: dict[str, Path],
    figure_paths: dict[str, Path],
) -> str:
    model_metadata = {result.model_name: result.metadata for result in model_results}

    lines = [
        "# 阶段 4 深度学习模型交付报告",
        "",
        "## 1. 运行范围",
        "",
        f"- 股票代码：`{dataset.symbol}`",
        f"- 数据入口：`{config.processed_data_path}`",
        f"- 切分元数据：`{config.split_metadata_path}`",
        f"- 训练目标：`{dataset.target_mode}`",
        f"- 预测目标：{_target_description(config, dataset)}",
        f"- 特征数量：`{len(dataset.feature_columns)}`",
        "- 模型范围：LSTM 与 Transformer Encoder",
        "- 实现语言：Python",
        "",
        "## 2. 序列样本",
        "",
        "| Split | 样本数 | 序列起始日期 | 目标结束日期 |",
        "| --- | --- | --- | --- |",
    ]
    for split_name, split in (
        ("train", dataset.train),
        ("validation", dataset.validation),
        ("test", dataset.test),
    ):
        lines.append(
            f"| {split_name} | {len(split.metadata)} | "
            f"{split.metadata['sequence_start_date'].min().date()} | "
            f"{split.metadata['target_date'].max().date()} |"
        )

    lines.extend(
        [
            "",
            "## 3. 模型训练摘要",
            "",
        ]
    )
    for result in model_results:
        lines.append(f"- `{result.model_name}` 实现：`{result.metadata.get('implementation', 'unknown')}`")
        lines.append(f"  - 运行设备：`{result.metadata.get('device')}`，CUDA 可用：`{result.metadata.get('cuda_available')}`")
        lines.append(f"  - 最优 epoch：`{result.metadata.get('best_epoch')}`，停止 epoch：`{result.metadata.get('stopped_epoch')}`")
        lines.append(f"  - 参数：`{json.dumps(result.metadata.get('selected_params', {}), ensure_ascii=False)}`")

    lines.extend(
        [
            "",
            "## 4. 输出文件",
            "",
            f"- 序列样本：`{paths['sequence_samples']}`",
            f"- 预测结果：`{paths['predictions']}`",
            f"- 统一指标：`{paths['metrics']}`",
            f"- 稳定性指标：`{paths['stability']}`",
            f"- 训练曲线数据：`{paths['training_history']}`",
            f"- 滞后敏感性：`{paths['lag_sensitivity']}`",
            f"- 模型摘要：`{paths['model_summary']}`",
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
            "本阶段按上涨/持平交易日与下跌交易日做轻量场景切分；周期事件、突发事件和跨市场 regime shift 留到 P5 综合比较阶段深化。",
            "",
            _markdown_table(stability),
            "",
            "## 9. 可视化说明",
            "",
            "- 实际价格 vs 预测价格：展示深度序列模型的一日 ahead 贴合程度。",
            "- 残差图：展示是否仍存在系统性高估或低估。",
            "- 指标对比图：展示 LSTM 与 Transformer 在 MSE、MAE、R2 上的差异。",
            "- 训练曲线：展示拟合过程、验证损失和过拟合风险。",
            "- 滞后敏感性图：展示模型对序列窗口不同历史位置的依赖强度，是 P4 区别于 P3 树模型的重要算法特性图。",
            "",
            "## 10. 限制与风险",
            "",
            "- 单只股票日频样本量仍有限，深度模型存在高方差和过拟合风险。",
            "- 序列窗口只包含 P1 价格、成交量和技术指标，不包含新闻、财报、宏观冲击或行业因子。",
            "- Transformer 在小样本场景中表达力较强但数据不足，指标可能不稳定。",
            "- `log_return` 目标可以缓解价格中枢漂移，但也可能放大收益率噪声，不能替代独立测试验证。",
            "- 回测规则仍为简单 long/cash，不包含交易费用、滑点和仓位约束。",
            "- P5 需要把 P2/P3/P4 的误差、回测、稳定性和资源开销放入统一比较框架。",
            "",
            "## 11. 阶段结论",
            "",
            "P4 已完成深度学习模型的 E2E 闭环：从 P1 标准数据契约读取数据，构造固定长度序列窗口，训练 LSTM 与 Transformer，输出标准预测表、误差指标、策略指标、稳定性指标、训练曲线、滞后敏感性和可视化图表。当前增强版本支持 `price` 与 `log_return` 两种训练目标，输出给 P5 的接口仍保持标准价格预测。",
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


def _target_description(config: Phase04Config, dataset: Phase04Dataset) -> str:
    base = f"历史 `{config.sequence_length}` 个交易日窗口"
    if dataset.target_mode == "log_return":
        return f"{base}预测下一交易日 `log_return`，再用 `previous_close * exp(pred_log_return)` 还原 `{config.target_column}`"
    return f"{base}预测下一交易日 `{config.target_column}`"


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
    lines.append(
        "- 由于 P4 使用序列窗口，预测能力主要来自窗口内价格路径、成交量和技术指标的组合记忆；若市场出现训练窗口未覆盖的新高或突发 regime shift，模型仍可能低估或滞后。"
    )
    lines.append("- 上述观察只针对当前 NVDA 样本、当前目标模式和当前 split，不可写成跨股票、跨周期的普遍结论。")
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
        "该分析延续 P3 中“前段偏差大、后段偏差小”的观察，检查深度序列模型是否在高位外推区间仍存在系统性低估。",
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
            "- 若高位外推区间仍显著低估，说明显式序列记忆不能自动解决价格创新高问题，后续需要融合趋势外推、收益率建模或跨模型校准。",
            "- 若回落区间误差缩小，说明模型更多是在已见价格带附近插值，而不是形成稳定的突发行情预测能力。",
            "- 该剖析将作为 P5 综合比较与融合模型阶段的重要输入。",
        ]
    )
    return "\n".join(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run phase 4 deep learning models.")
    parser.add_argument("--symbol", default="NVDA")
    parser.add_argument("--processed-data", default="outputs/data/processed/NVDA_daily_features.csv")
    parser.add_argument("--split-metadata", default="outputs/data/processed/NVDA_splits.json")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--target-column", default="close")
    parser.add_argument("--target-mode", default="price", choices=("price", "log_return"))
    parser.add_argument("--sequence-length", type=int, default=20)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--skip-lstm", action="store_true")
    parser.add_argument("--skip-transformer", action="store_true")
    parser.add_argument("--dataset-version", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts = run_phase_04(
        Phase04Config(
            symbol=args.symbol,
            processed_data_path=Path(args.processed_data),
            split_metadata_path=Path(args.split_metadata),
            output_dir=Path(args.output_dir),
            target_column=args.target_column,
            target_mode=args.target_mode,
            sequence_length=args.sequence_length,
            random_state=args.random_state,
            device=args.device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            patience=args.patience,
            learning_rate=args.learning_rate,
            run_lstm=not args.skip_lstm,
            run_transformer=not args.skip_transformer,
            dataset_version=args.dataset_version,
        )
    )
    print(f"sequence_samples_path={artifacts.sequence_samples_path}")
    print(f"predictions_path={artifacts.predictions_path}")
    print(f"metrics_path={artifacts.metrics_path}")
    print(f"stability_metrics_path={artifacts.stability_metrics_path}")
    print(f"training_history_path={artifacts.training_history_path}")
    print(f"lag_sensitivity_path={artifacts.lag_sensitivity_path}")
    print(f"model_summary_path={artifacts.model_summary_path}")
    print(f"report_path={artifacts.report_path}")
    for name, path in artifacts.figure_paths.items():
        print(f"figure_{name}={path}")


if __name__ == "__main__":
    main()
