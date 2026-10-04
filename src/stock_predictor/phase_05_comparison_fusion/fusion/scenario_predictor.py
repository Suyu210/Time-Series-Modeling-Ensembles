"""Rule-based scenario prediction for phase 5 fusion."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from stock_predictor.phase_05_comparison_fusion.fusion.scenario_features import SCENARIO_FEATURE_COLUMNS


SCENARIOS = (
    "high_price_trend",
    "short_momentum",
    "pullback_or_rebound",
    "high_volatility",
    "model_disagreement",
    "stable_consensus",
)


def predict_scenarios(
    scenario_features: pd.DataFrame,
    reference_split: str = "validation",
    threshold: float = 0.5,
    max_active_flags: int = 3,
    growth_repricing_assumption: bool = False,
) -> pd.DataFrame:
    """Predict market/fusion scenarios without using target outcomes."""

    frame = scenario_features.copy()
    feature_columns = [column for column in SCENARIO_FEATURE_COLUMNS if column in frame.columns]
    z_frame = _robust_z_scores(frame, feature_columns, reference_split=reference_split)

    rows: list[dict[str, object]] = []
    for idx, row in z_frame.iterrows():
        scores = _score_scenarios(row)
        ordered = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        primary = ordered[0][0]
        second = ordered[1][1] if len(ordered) > 1 else ordered[0][1]
        confidence = 1.0 / (1.0 + math.exp(-(ordered[0][1] - second)))
        flags = [name for name, value in ordered if value >= threshold]
        if primary not in flags:
            flags.insert(0, primary)
        flags = flags[:max_active_flags]

        rows.append(
            {
                "primary_scenario": primary,
                "scenario_flags": ",".join(_add_growth_repricing_flag(flags, growth_repricing_assumption)),
                "scenario_confidence": confidence,
                "growth_repricing_assumption": bool(growth_repricing_assumption),
                "growth_repricing_strength": 1.0 if growth_repricing_assumption else 0.0,
                "scenario_scores": json.dumps(scores, sort_keys=True),
            }
        )

    scored = pd.concat([frame.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    for scenario in SCENARIOS:
        scored[f"score_{scenario}"] = [
            json.loads(value)[scenario] for value in scored["scenario_scores"].astype(str)
        ]
    return scored


def _add_growth_repricing_flag(flags: list[str], enabled: bool) -> list[str]:
    if not enabled or "growth_repricing" in flags:
        return flags
    return ["growth_repricing", *flags]


def _robust_z_scores(frame: pd.DataFrame, feature_columns: list[str], reference_split: str) -> pd.DataFrame:
    result = frame.copy()
    reference = result.loc[result["split"].astype(str) == reference_split, feature_columns]
    if reference.empty:
        reference = result[feature_columns]
    for column in feature_columns:
        values = pd.to_numeric(result[column], errors="coerce")
        ref_values = pd.to_numeric(reference[column], errors="coerce").dropna()
        if ref_values.empty:
            median = 0.0
            iqr = 1.0
        else:
            median = float(ref_values.median())
            q25 = float(ref_values.quantile(0.25))
            q75 = float(ref_values.quantile(0.75))
            iqr = q75 - q25
            if not np.isfinite(iqr) or abs(iqr) < 1e-12:
                std = float(ref_values.std(ddof=0))
                iqr = std if std > 1e-12 else 1.0
        z = ((values.fillna(median) - median) / iqr).clip(-3.0, 3.0)
        result[f"z_{column}"] = z.astype(float)
    return result


def _score_scenarios(row: pd.Series) -> dict[str, float]:
    z = lambda name: float(row.get(f"z_{name}", 0.0))
    raw = lambda name: float(row.get(name, 0.0))
    scores = {
        "high_price_trend": 0.8 * z("price_level") + 0.6 * z("trend_strength") - 0.2 * z("volatility_level"),
        "short_momentum": 0.7 * z("trend_strength") + 0.7 * z("momentum_score") - 0.3 * z("volatility_level"),
        "pullback_or_rebound": -0.7 * z("drawdown_state") - 0.6 * z("band_position") + 0.3 * z("trend_anchor_gap"),
        "high_volatility": 1.0 * z("volatility_level") + 0.4 * z("bollinger_width"),
        "model_disagreement": 1.0 * z("prediction_dispersion") + 0.5 * z("max_model_deviation"),
        "stable_consensus": -0.6 * z("volatility_level") - 0.6 * z("prediction_dispersion"),
    }
    if raw("price_level") >= 0.85 and raw("trend_strength") > 0.0:
        scores["high_price_trend"] += 0.35
    if raw("band_position") <= 0.25 or raw("drawdown_state") <= -0.04:
        scores["pullback_or_rebound"] += 0.35
    if raw("prediction_dispersion") >= 0.04:
        scores["model_disagreement"] += 0.25
    if raw("volatility_level") <= 0.02 and raw("prediction_dispersion") <= 0.02:
        scores["stable_consensus"] += 0.25
    return {name: float(value) for name, value in scores.items()}
