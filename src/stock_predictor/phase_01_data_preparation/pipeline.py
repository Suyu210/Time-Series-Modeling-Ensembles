"""Phase 1 data preparation and preprocessing pipeline."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from stock_predictor.phase_01_data_preparation.data.cleaning import clean_price_frame, summarize_quality
from stock_predictor.phase_01_data_preparation.data.schema import (
    PRICE_FIELD_SPECS,
    TECHNICAL_FEATURE_SPECS,
    validate_price_schema,
    validate_processed_data_contract,
)
from stock_predictor.phase_01_data_preparation.data.splitting import (
    SplitMetadata,
    assign_splits_from_metadata,
    assign_time_splits,
)
from stock_predictor.phase_01_data_preparation.data.yahoo import YahooFinanceClient
from stock_predictor.phase_01_data_preparation.features.indicators import add_technical_indicators
from stock_predictor.shared.experiments import append_dataset_version, normalize_dataset_version


@dataclass(frozen=True)
class Phase01Config:
    """Configuration for the phase 1 pipeline."""

    symbol: str = "NVDA"
    source: str = "yahoo"
    start_date: date | None = None
    end_date: date = date.today()
    lookback_days: int = 365
    output_dir: Path = Path("outputs")
    train_ratio: float = 0.7
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    refresh_cache: bool = False
    dataset_version: str | None = None
    split_template_path: Path | None = None

    @property
    def resolved_start_date(self) -> date:
        if self.start_date is not None:
            return self.start_date
        return self.end_date - timedelta(days=self.lookback_days)

    @property
    def normalized_symbol(self) -> str:
        return self.symbol.upper()

    @property
    def normalized_dataset_version(self) -> str | None:
        return normalize_dataset_version(self.dataset_version)


@dataclass(frozen=True)
class Phase01Artifacts:
    """Files produced by the phase 1 pipeline."""

    raw_data_path: Path
    processed_data_path: Path
    split_metadata_path: Path
    report_path: Path
    split_metadata: SplitMetadata


def run_phase_01(config: Phase01Config, source_frame: pd.DataFrame | None = None) -> Phase01Artifacts:
    """Run phase 1 and write raw, processed, split, and report artifacts."""

    if config.source.lower() not in {"yahoo", "synthetic"}:
        raise ValueError("phase 1 supports yahoo or injected synthetic data")
    if config.source.lower() == "synthetic" and source_frame is None:
        raise ValueError("synthetic source requires source_frame; no network source is used")

    paths = _build_paths(config)
    for path in paths.values():
        path.parent.mkdir(parents=True, exist_ok=True)

    raw_source = "cache"
    if source_frame is not None:
        raw_frame = source_frame.copy()
        raw_source = "injected"
        raw_frame.to_csv(paths["raw"], index=False)
    elif paths["raw"].exists() and not config.refresh_cache:
        raw_frame = pd.read_csv(paths["raw"])
    else:
        client = YahooFinanceClient()
        raw_frame = client.fetch_daily(
            config.normalized_symbol,
            config.resolved_start_date,
            config.end_date,
        )
        raw_source = "network"
        raw_frame.to_csv(paths["raw"], index=False)

    cleaned = clean_price_frame(raw_frame, symbol=config.normalized_symbol)
    schema_result = validate_price_schema(cleaned)
    if not schema_result.ok:
        raise ValueError("cleaned data failed schema validation: " + "; ".join(schema_result.errors))

    featured = add_technical_indicators(cleaned)
    split_method = "ratio"
    if config.split_template_path is not None:
        if not config.split_template_path.exists():
            raise FileNotFoundError(f"split template not found: {config.split_template_path}")
        split_template = json.loads(config.split_template_path.read_text(encoding="utf-8"))
        split_frame, split_metadata = assign_splits_from_metadata(featured, split_template)
        split_method = "metadata_template"
    else:
        split_frame, split_metadata = assign_time_splits(
            featured,
            train_ratio=config.train_ratio,
            validation_ratio=config.validation_ratio,
            test_ratio=config.test_ratio,
        )
    processed_result = validate_processed_data_contract(split_frame)
    if not processed_result.ok:
        raise ValueError("processed data failed contract validation: " + "; ".join(processed_result.errors))

    split_frame.to_csv(paths["processed"], index=False)

    split_payload = {
        "symbol": config.normalized_symbol,
        "source": config.source.lower(),
        "raw_source": raw_source,
        "dataset_version": config.normalized_dataset_version or "default",
        "start_date": str(config.resolved_start_date),
        "end_date": str(config.end_date),
        "split_method": split_method,
        "split_template_path": str(config.split_template_path) if config.split_template_path else None,
        "split_ratios": {
            "train": config.train_ratio,
            "validation": config.validation_ratio,
            "test": config.test_ratio,
        },
        "splits": split_metadata.to_dict(),
    }
    paths["splits"].write_text(json.dumps(split_payload, indent=2), encoding="utf-8")

    report = _build_quality_report(
        config=config,
        raw_source=raw_source,
        cleaned=cleaned,
        featured=split_frame,
        schema_errors=schema_result.errors,
        processed_errors=processed_result.errors,
        split_metadata=split_metadata,
        paths=paths,
    )
    paths["report"].write_text(report, encoding="utf-8")

    return Phase01Artifacts(
        raw_data_path=paths["raw"],
        processed_data_path=paths["processed"],
        split_metadata_path=paths["splits"],
        report_path=paths["report"],
        split_metadata=split_metadata,
    )


def _build_paths(config: Phase01Config) -> dict[str, Path]:
    start = config.resolved_start_date.isoformat()
    end = config.end_date.isoformat()
    symbol = config.normalized_symbol
    source = config.source.lower()
    root = config.output_dir
    version = config.normalized_dataset_version
    raw_root = append_dataset_version(root / "data" / "raw", version)
    processed_root = append_dataset_version(root / "data" / "processed", version)
    report_path = (
        root / "reports" / "phase_01_data_preparation" / f"{version}.md"
        if version
        else root / "reports" / "phase_01_data_quality.md"
    )
    return {
        "raw": raw_root / f"{source}_{symbol}_{start}_{end}.csv",
        "processed": processed_root / f"{symbol}_daily_features.csv",
        "splits": processed_root / f"{symbol}_splits.json",
        "report": report_path,
    }


def _build_quality_report(
    config: Phase01Config,
    raw_source: str,
    cleaned: pd.DataFrame,
    featured: pd.DataFrame,
    schema_errors: list[str],
    processed_errors: list[str],
    split_metadata: SplitMetadata,
    paths: dict[str, Path],
) -> str:
    price_summary = summarize_quality(cleaned, schema_errors=schema_errors)
    feature_missing = {column: int(featured[column].isna().sum()) for column in featured.columns}
    split_rows = split_metadata.to_dict()
    indicator_columns = [
        column
        for column in featured.columns
        if column
        not in {
            "date",
            "open",
            "high",
            "low",
            "close",
            "adjusted_close",
            "volume",
            "amount",
            "symbol",
            "split",
        }
    ]

    lines = [
        "# 阶段 1 数据质量报告",
        "",
        "## 1. 运行参数",
        "",
        f"- 数据源：{'Synthetic generated data' if config.source.lower() == 'synthetic' else 'Yahoo Finance'}",
        f"- 股票代码：{config.normalized_symbol}",
        f"- 时间范围：{config.resolved_start_date} 到 {config.end_date}",
        f"- 最近一年口径：以结束日期向前回看 {config.lookback_days} 天",
        f"- 原始数据来源：{raw_source}",
        f"- 实现语言：Python",
        "",
        "## 2. 输出文件",
        "",
        f"- 原始数据：`{paths['raw']}`",
        f"- 处理后特征数据：`{paths['processed']}`",
        f"- 切分元数据：`{paths['splits']}`",
        "",
        "## 3. 数据契约总览",
        "",
        "本阶段把两个设计要素显性化：标准字段与技术特征、下游模型使用接口。字段和特征契约来自 Python 代码中的 `PRICE_FIELD_SPECS` 与 `TECHNICAL_FEATURE_SPECS`，模型阶段必须消费 `NVDA_daily_features.csv` 和 `NVDA_splits.json`，不得直接绕过数据层调用 Yahoo Finance。",
        "",
        "### 3.1 标准字段",
        "",
        "| 字段 | 类型 | 角色 | 允许缺失 | 说明 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for spec in PRICE_FIELD_SPECS:
        lines.append(f"| {spec.name} | {spec.dtype} | {spec.role} | {'是' if spec.nullable else '否'} | {spec.description} |")

    lines.extend(
        [
            "",
            "### 3.2 技术特征",
            "",
            "| 特征 | 来源字段 | 回看窗口 | 用途 | 防泄漏规则 |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for spec in TECHNICAL_FEATURE_SPECS:
        lookback = "" if spec.lookback_window is None else str(spec.lookback_window)
        lines.append(
            f"| {spec.name} | {', '.join(spec.source_columns)} | {lookback} | {spec.purpose} | {spec.leakage_rule} |"
        )

    lines.extend(
        [
            "",
            "### 3.3 数据使用接口",
            "",
            "| 接口 | 生产者 | 消费者 | 契约 |",
            "| --- | --- | --- | --- |",
            "| `run_phase_01(config)` | `stock_predictor.phase_01_data_preparation.pipeline` | 阶段命令和测试 | 返回 `Phase01Artifacts`，并写出 raw、processed、splits、report |",
            "| `outputs/data/processed/NVDA_daily_features.csv` | P1 数据流水线 | P2 之后所有模型 | 必须包含标准字段、技术特征和 `split` |",
            "| `outputs/data/processed/NVDA_splits.json` | P1 数据流水线 | 训练、验证、测试流程 | 记录 split 比例、日期范围和行数 |",
            "| `validate_processed_data_contract(frame)` | 数据 schema 模块 | P1 流水线和后续模型入口 | 阻止缺字段、错误 split 或非数值特征进入模型阶段 |",
            "",
            "## 4. 标准行情质量",
        "",
        f"- 行数：{price_summary.row_count}",
        f"- 实际起始日期：{price_summary.start_date}",
        f"- 实际结束日期：{price_summary.end_date}",
        f"- 重复日期数：{price_summary.duplicate_dates}",
        f"- Schema 错误：{price_summary.schema_errors or '无'}",
        f"- Processed contract 错误：{processed_errors or '无'}",
        "",
        "| 字段 | 缺失值数量 |",
        "| --- | --- |",
        ]
    )
    for column, missing in price_summary.missing_by_column.items():
        lines.append(f"| {column} | {missing} |")

    lines.extend(
        [
            "",
            "## 5. 技术指标",
            "",
            "本阶段生成的技术指标全部为向后看的滚动指标，不使用未来数据。",
            "",
            "| 指标字段 | 缺失值数量 |",
            "| --- | --- |",
        ]
    )
    for column in indicator_columns:
        lines.append(f"| {column} | {feature_missing[column]} |")

    lines.extend(
        [
            "",
            "## 6. 时间切分",
            "",
            "| Split | 行数 | 起始日期 | 结束日期 |",
            "| --- | --- | --- | --- |",
        ]
    )
    for name in ("train", "validation", "test"):
        item = split_rows[name]
        lines.append(f"| {name} | {item['rows']} | {item['start_date']} | {item['end_date']} |")

    lines.extend(
        [
            "",
            "## 7. 说明与限制",
            "",
            "- `amount` is approximated by close * volume; injected synthetic rows are not market observations.",
            "- Yahoo Finance chart 接口提供 `adjusted_close`；若未来某个数据源缺失该字段，清洗层会回退为 `close` 并由质量报告暴露。",
            "- 初始滚动窗口会自然产生缺失值，例如 MA20、RSI14、MACD signal；后续建模阶段需要按模型需求处理。",
            "- 当前阶段只完成数据准备和预处理，不训练任何预测模型。",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run phase 1 data preparation.")
    parser.add_argument("--symbol", default="NVDA")
    parser.add_argument("--source", default="yahoo", choices=["yahoo"])
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument("--lookback-days", type=int, default=365)
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--refresh-cache", action="store_true")
    parser.add_argument("--dataset-version", default=None)
    parser.add_argument("--split-template", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    end_date = date.fromisoformat(args.end_date) if args.end_date else date.today()
    start_date = date.fromisoformat(args.start_date) if args.start_date else None
    config = Phase01Config(
        symbol=args.symbol,
        source=args.source,
        start_date=start_date,
        end_date=end_date,
        lookback_days=args.lookback_days,
        output_dir=Path(args.output_dir),
        refresh_cache=args.refresh_cache,
        dataset_version=args.dataset_version,
        split_template_path=Path(args.split_template) if args.split_template else None,
    )
    artifacts = run_phase_01(config)
    print(f"raw_data_path={artifacts.raw_data_path}")
    print(f"processed_data_path={artifacts.processed_data_path}")
    print(f"split_metadata_path={artifacts.split_metadata_path}")
    print(f"report_path={artifacts.report_path}")


if __name__ == "__main__":
    main()
