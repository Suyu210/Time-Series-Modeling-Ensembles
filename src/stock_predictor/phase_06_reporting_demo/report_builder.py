"""Build portable reports from observed metrics without fixed result claims."""
from __future__ import annotations

from html import escape
import os
from pathlib import Path

import pandas as pd

from stock_predictor.phase_06_reporting_demo.asset_catalog import ArtifactRecord
from stock_predictor.phase_06_reporting_demo.collectors import Phase06Evidence


def _scope(evidence: Phase06Evidence) -> str:
    modes = evidence.fusion_metrics.get("profile_mode", pd.Series(["unrecorded_historical"]))
    mode = ", ".join(sorted(modes.dropna().astype(str).unique()))
    source = "Synthetic offline functional check" if evidence.config.symbol.upper() == "SYNTH" else "Archived or supplied time-series experiment"
    return (
        f"{source}; symbol `{evidence.config.symbol}`, dataset `{evidence.config.dataset_version}`. "
        f"Fusion profile mode: `{mode}`. "
        "Historical or unrecorded test-informed routing is retrospective evidence, not independent holdout validation. "
        "The validation-only mode excludes test-derived comparison profiles, while the routing heuristics still need prospective validation. Validation rows calibrate the ensemble; their scores are not independent holdout estimates."
    )


def build_final_research_report(evidence: Phase06Evidence) -> str:
    """Report observations, information constraints, and traceable artifacts."""
    metrics = _test_metrics(evidence.fusion_metrics)
    columns = [c for c in ["model_name", "rows", "mse", "mae", "rmse", "r2", "direction_accuracy", "mean_error", "under_prediction_share", "sharpe_ratio", "backtest_return", "profile_mode", "test_informed"] if c in metrics]
    return "\n".join([
        "# Time-Series Modeling and Ensembles: generated evidence report", "", _scope(evidence), "",
        "## Question and methods", "",
        "How do statistical block forecasts, supervised one-step forecasts, sequence targets, and expert mixtures behave on the recorded time windows? The implemented families are ARIMA, Prophet, Random Forest, XGBoost, LSTM, and Transformer, plus inverse-validation-error and scenario-aware ensembles.", "",
        "## Information and evaluation constraints", "",
        "All phases consume the same processed CSV and split JSON. P2 forecasts each split as a block; P3 and P4 use the preceding observed history for each target day. Matching target dates does not make their information sets equivalent. P5 mixes these protocols and cannot establish an equal-information model ranking.", "",
        "P4 supports price and log_return targets. Reconstructed prices use previous_close * exp(predicted_log_return). Target changes and sample-history changes must be separated before attributing an improvement to either. A price persistence baseline and multiple prospective windows are required for stronger predictive claims.", "",
        "## Recorded test metrics", "", "MSE and MAE measure price errors; R2 measures fit against the test mean. Sharpe and backtest_return summarize a frictionless long/cash diagnostic, not implementable investment performance.", "", _format_table(metrics[columns]), "",
        "## Sample-history comparison", "", _sample_summary(evidence.sample_enhancement), "",
        "The comparison table is descriptive. The legacy 1y/5y column names describe input history; inspect the execution manifest for exact row counts, dates and target modes. It must not be reused for independent test-set model selection.", "",
        "## Artifact evidence", "", _figure_bullets(evidence.artifacts), "",
        "## Limits", "",
        "These observations apply only to the supplied data, seed, parameters and windows. Synthetic runs demonstrate executable data/model/report contracts, not market performance. No transaction costs, slippage, execution delay or risk constraints are modeled. This is not investment advice. Missing artifacts in the index remain missing; report generation does not certify their contents.", "",
    ])


def build_demo_script(evidence: Phase06Evidence) -> str:
    return "\n".join([
        "# Evidence presentation guide", "", _scope(evidence), "",
        "1. Explain the forecasting target and what was observable at the forecast origin.",
        "2. Show the same processed CSV and split JSON, then distinguish block forecasts from rolling one-step predictions.",
        "3. Explain price versus log_return (return prediction); use the target comparison only when data and windows match.",
        "4. Read the observed metric table. Discuss errors, signed bias, scenario counts and resource cost separately.",
        "5. Show validation weights and routing assumptions. Check the test_informed marker before interpreting fusion outcomes.",
        "6. Finish with information-protocol confounds, single-window limitations and the difference between synthetic functionality and predictive evidence.", "",
    ])


def build_reproducibility_guide(evidence: Phase06Evidence) -> str:
    return "\n".join([
        "# Reproducibility guide", "", "Run from the repository root in an environment installed from pyproject.toml:", "",
        "```text", 'python -m pip install -e ".[all]"',
        "python experiments/reproduce.py --profile tiny", "python -m pytest -q", "```", "",
        "The offline driver uses deterministic synthetic data and calls P1-P6 without network access. Every run creates a fresh output directory. See experiments/README.md for profiles, exact parameters, expected artifacts and historical reproduction limits.", "",
        "To rebuild this report from existing artifacts:", "", "```text",
        f'python -m stock_predictor.phase_06_reporting_demo.pipeline --symbol {evidence.config.symbol} --dataset-version {evidence.config.dataset_version} --output-dir "{evidence.config.output_dir.as_posix()}"', "```", "",
        _scope(evidence), "",
    ])


def build_artifact_index(evidence: Phase06Evidence) -> str:
    rows = [{"category": a.category, "label": a.label, "path": os.path.relpath(a.path, evidence.config.output_dir).replace("\\", "/"), "exists": a.exists, "size_bytes": a.size_bytes} for a in evidence.artifacts]
    return "# Generated artifact index\n\n" + _format_table(pd.DataFrame(rows)) + "\n"


def build_demo_html(evidence: Phase06Evidence) -> str:
    figures = [a for a in evidence.artifacts if a.category == "figure" and a.exists]
    panels = "\n".join(f'<section><h2>{escape(a.label)}</h2><img src="{escape(os.path.relpath(a.path, evidence.config.demo_dir).replace(chr(92), chr(47)))}" alt="{escape(a.label)}"></section>' for a in figures)
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>TSME evidence explorer</title>
<style>body{{font-family:Arial,sans-serif;max-width:1100px;margin:32px auto;padding:0 20px;line-height:1.6;color:#142c3d}}img{{max-width:100%}}.note{{padding:16px;background:#edf4f7}}table{{border-collapse:collapse;display:block;overflow-x:auto}}td,th{{padding:8px;border:1px solid #ccd5df}}</style></head>
<body><h1>Time-Series Modeling and Ensembles</h1><p class="note">{escape(_scope(evidence))}</p>
<p>P2 block forecasts and P3/P4 rolling observed-history forecasts use different information sets. Metrics are descriptive; no model superiority or tradable advantage is certified. Synthetic runs test functionality only. This is not investment advice.</p>
<h2>Observed test metrics</h2>{_test_metrics(evidence.fusion_metrics).to_html(index=False, border=0)}{panels}</body></html>'''


def _test_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.loc[frame["split"] == "test"].copy() if "split" in frame else frame.copy()
    return result.sort_values("mae") if "mae" in result else result


def _sample_summary(frame: pd.DataFrame) -> str:
    columns = [c for c in ["phase", "model_name", "mae_change_pct", "mse_change_pct", "under_prediction_share_5y", "comparison_split", "target_mode_1y", "target_mode_5y"] if c in frame]
    return _format_table(frame[columns]) if columns else "_No comparison data._"


def _figure_bullets(artifacts: list[ArtifactRecord]) -> str:
    return "\n".join(f"- {a.label}: `{a.path}` ({'present' if a.exists else 'missing'})" for a in artifacts if a.category == "figure")


def _format_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No data._"
    lines = ["| " + " | ".join(frame.columns) + " |", "| " + " | ".join(["---"] * len(frame.columns)) + " |"]
    for _, row in frame.iterrows():
        lines.append("| " + " | ".join("" if pd.isna(v) else f"{v:.6f}" if isinstance(v, float) else str(v) for v in row) + " |")
    return "\n".join(lines)
