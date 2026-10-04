"""Markdown report generation for phase 5."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def build_phase_05_report(
    symbol: str,
    dataset_version: str | None,
    metrics: pd.DataFrame,
    scenario_features: pd.DataFrame,
    scenario_stability: pd.DataFrame,
    base_weights: pd.DataFrame,
    growth_repricing_assumption: bool,
    profile_mode: str,
    output_paths: dict[str, Path],
    figure_paths: dict[str, Path],
) -> str:
    """Build a concise phase 5 E2E delivery report."""

    test_metrics = metrics.loc[metrics["split"] == "test"].copy()
    best_mae = _best_row(test_metrics, "mae", ascending=True)
    best_bias = _best_abs_row(test_metrics, "mean_error")
    enhanced = _metric_row(test_metrics, "enhanced_fusion")
    baseline = _metric_row(test_metrics, "baseline_fusion")
    lines = [
        "# Phase 5 Model Fusion E2E Delivery Report",
        "",
        "## 1. Run Scope",
        "",
        f"- Symbol: `{symbol}`",
        f"- Dataset version: `{dataset_version or 'baseline_1y'}`",
        "- Run mode: `research_evaluation`",
        f"- Model profile mode: `{profile_mode}`; test-informed: `{profile_mode == 'retrospective_test_informed'}`.",
        "- Information protocol: P2 split-block forecasts mixed with P3/P4 rolling observed-history one-step predictions. Shared dates alone do not establish equal-information comparison.",
        "- Historical test-informed profiles cannot provide independent holdout evaluation. Validation-only profiles remove that input but do not independently validate previously developed routing heuristics.",
        f"- Growth repricing assumption: `{growth_repricing_assumption}`",
        "- Input mode: read existing P2/P3/P4 prediction matrices; no retraining.",
        "- Fusion scope: ARIMA, Prophet, Random Forest, XGBoost, LSTM, Transformer.",
        "",
        "## 2. Fusion Logic Implemented",
        "",
        "- Baseline fusion: inverse-validation-MAE weighted average.",
        "- Enhanced fusion: scenario-aware expert mixture; the trend-residual formula is implemented as normalized expert residual correction around the configured anchor.",
        "- Scenario prediction: rule-based market-state scoring using `feature_date` and target-day model predictions only.",
        "- Growth-repricing overlay: treat NVDA as a growth-repricing research object and route toward experts that empirically reduce high-level underestimation and target drift.",
        "- Router principle: use P2/P3/P4 error complementarity to reduce high-level underestimation, target drift, and small-sample overfitting risk.",
        "",
        "- Validation rows calibrate model profiles and weights; their fusion scores are not holdout estimates. Only test rows apply the frozen validation profiles.",
        "",
        "## 3. Key Test Metrics",
        "",
        _markdown_table(test_metrics),
        "",
        "## 4. Observations",
        "",
    ]
    if best_mae is not None:
        lines.append(f"- Lowest test MAE: `{best_mae['model_name']}` with MAE={float(best_mae['mae']):.6f}.")
    if best_bias is not None:
        lines.append(
            f"- Smallest absolute mean bias: `{best_bias['model_name']}` with mean_error={float(best_bias['mean_error']):.6f}."
        )
    if enhanced is not None and baseline is not None:
        mae_delta = float(enhanced["mae"]) - float(baseline["mae"])
        bias_delta = abs(float(enhanced["mean_error"])) - abs(float(baseline["mean_error"]))
        lines.append(f"- Enhanced vs baseline MAE delta: {mae_delta:.6f} (negative means improved).")
        lines.append(f"- Enhanced vs baseline absolute-bias delta: {bias_delta:.6f} (negative means improved).")
    lines.extend(
        [
            "- If a fusion metric does not beat the best single model, this is reported as a model-boundary finding rather than hidden.",
            "- Fusion value comes from error complementarity, but that complementarity must be identified and controlled by scenario recognition and routing strength.",
            "- Routing strength is the key control knob: too weak degenerates into averaging, while too strong amplifies scenario-recognition errors.",
            "",
            "## 5. Scenario Distribution",
            "",
            _markdown_table(_scenario_summary(scenario_features)),
            "",
            "## 6. Base Weights",
            "",
            _markdown_table(base_weights),
            "",
            "## 7. Scenario Stability",
            "",
            _markdown_table(scenario_stability.loc[scenario_stability["model_name"].isin(["baseline_fusion", "enhanced_fusion"])]),
            "",
            "## 8. Output Files",
            "",
        ]
    )
    for name, path in output_paths.items():
        lines.append(f"- `{name}`: `{path}`")
    for name, path in figure_paths.items():
        lines.append(f"- figure `{name}`: `{path}`")
    lines.extend(
        [
            "",
            "## 9. Acceptance Notes",
            "",
            "- P5 keeps P1/P2/P3/P4 as upstream dependencies and does not mutate their code or outputs.",
            "- P5 outputs predictions, metrics, scenario features, scenario weights, stability analysis, figures, and this report.",
            "- Scenario features avoid direct use of `y_true`, target-day actual return, and test residuals.",
        ]
    )
    return "\n".join(lines) + "\n"


def _scenario_summary(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    result = (
        frame.groupby(["split", "primary_scenario"], sort=True)
        .agg(rows=("date", "count"), avg_confidence=("scenario_confidence", "mean"))
        .reset_index()
    )
    return result


def _best_row(frame: pd.DataFrame, column: str, ascending: bool) -> pd.Series | None:
    if frame.empty or column not in frame.columns:
        return None
    ordered = frame.sort_values(column, ascending=ascending)
    return ordered.iloc[0] if not ordered.empty else None


def _best_abs_row(frame: pd.DataFrame, column: str) -> pd.Series | None:
    if frame.empty or column not in frame.columns:
        return None
    ordered = frame.assign(_abs=frame[column].abs()).sort_values("_abs")
    return ordered.iloc[0] if not ordered.empty else None


def _metric_row(frame: pd.DataFrame, model_name: str) -> pd.Series | None:
    rows = frame.loc[frame["model_name"] == model_name]
    return rows.iloc[0] if not rows.empty else None


def _markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_No data._"
    display = frame.copy()
    columns = list(display.columns)
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in display.iterrows():
        values: list[str] = []
        for column in columns:
            value = row[column]
            if isinstance(value, float):
                values.append("" if pd.isna(value) else f"{value:.6f}")
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)
