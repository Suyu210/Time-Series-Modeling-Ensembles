"""Scenario-aware expert routing for phase 5 fusion."""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd


SCENARIO_BONUSES: dict[str, dict[str, float]] = {
    "high_price_trend": {
        "prophet": 0.16,
        "xgboost": 0.10,
        "lstm": 0.05,
        "transformer": 0.02,
        "random_forest": -0.05,
        "arima": -0.03,
    },
    "short_momentum": {
        "lstm": 0.16,
        "xgboost": 0.10,
        "transformer": 0.04,
        "prophet": -0.02,
    },
    "pullback_or_rebound": {
        "random_forest": 0.12,
        "xgboost": 0.10,
        "prophet": -0.04,
    },
    "high_volatility": {},
    "model_disagreement": {},
    "stable_consensus": {},
    "growth_repricing": {
        "prophet": 0.08,
        "xgboost": 0.10,
        "lstm": 0.12,
        "transformer": 0.12,
        "random_forest": -0.10,
        "arima": -0.07,
    },
}


def build_model_profiles(
    predictions: pd.DataFrame,
    sample_enhancement: pd.DataFrame | None = None,
    profile_mode: str = "validation_only",
) -> pd.DataFrame:
    """Build profiles without test outcomes unless explicitly replaying history.

    The archived sample comparison contains test-derived errors. Its use is
    retained only in retrospective_test_informed mode, never as holdout evidence.
    """
    if profile_mode not in {"validation_only", "retrospective_test_informed"}:
        raise ValueError("unknown profile_mode: " + profile_mode)

    validation = predictions.loc[predictions["split"] == "validation"].copy()
    rows: list[dict[str, object]] = []
    for model_name, group in validation.groupby("model_name", sort=True):
        residual = group["y_true"].astype(float) - group["y_pred"].astype(float)
        rows.append(
            {
                "model_name": str(model_name),
                "validation_mae": float(np.mean(np.abs(residual))),
                "validation_mean_error": float(np.mean(residual)),
                "validation_under_prediction_share": float(np.mean(residual > 0.0)),
            }
        )
    profiles = pd.DataFrame(rows)
    if profile_mode == "retrospective_test_informed" and sample_enhancement is not None and not sample_enhancement.empty:
        sample = sample_enhancement.copy()
        sample["model_name"] = sample["model_name"].astype(str).str.lower()
        columns = [
            "model_name",
            "mse_change_pct",
            "mae_change_pct",
            "mean_error_delta",
            "under_prediction_share_delta",
            "mean_error_5y",
            "under_prediction_share_5y",
        ]
        available = [column for column in columns if column in sample.columns]
        profiles = profiles.merge(sample[available], on="model_name", how="left")
    return profiles


def build_scenario_weights(
    predictions: pd.DataFrame,
    scenario_frame: pd.DataFrame,
    base_weights: pd.DataFrame,
    model_profiles: pd.DataFrame,
) -> pd.DataFrame:
    """Generate date-level, scenario-aware model weights."""

    base = base_weights.set_index("model_name")["base_weight"].astype(float).to_dict()
    profiles = model_profiles.set_index("model_name").to_dict(orient="index")
    prediction_lookup = {
        (pd.Timestamp(date), str(split)): group.set_index("model_name")["y_pred"].astype(float)
        for (date, split), group in predictions.groupby(["date", "split"])
    }

    rows: list[dict[str, object]] = []
    for _, scenario in scenario_frame.iterrows():
        date = pd.Timestamp(scenario["date"])
        split = str(scenario["split"])
        primary = str(scenario["primary_scenario"])
        flags = _split_flags(scenario.get("scenario_flags", ""))
        confidence = float(scenario.get("scenario_confidence", 0.5))
        scale = max(0.0, min(1.0, (confidence - 0.5) * 2.0))
        growth_strength = float(scenario.get("growth_repricing_strength", 0.0) or 0.0)
        model_predictions = prediction_lookup[(date, split)]
        raw_scores = _apply_routing_rules(
            base=base,
            profiles=profiles,
            model_predictions=model_predictions,
            primary=primary,
            flags=flags,
            scale=scale,
            growth_strength=growth_strength,
        )
        weights = _normalize_and_cap(raw_scores, cap=_cap_for_flags(flags))
        for model_name, weight in weights.items():
            rows.append(
                {
                    "date": date,
                    "split": split,
                    "symbol": str(scenario["symbol"]).upper(),
                    "primary_scenario": primary,
                    "scenario_flags": ",".join(flags),
                    "scenario_confidence": confidence,
                    "growth_repricing_assumption": bool(scenario.get("growth_repricing_assumption", False)),
                    "growth_repricing_strength": growth_strength,
                    "model_name": model_name,
                    "base_weight": float(base[model_name]),
                    "scenario_weight": float(weight),
                    "weight_reason": _weight_reason(model_name, primary, flags, scale),
                }
            )
    return pd.DataFrame(rows).sort_values(["date", "model_name"]).reset_index(drop=True)


def _apply_routing_rules(
    base: dict[str, float],
    profiles: dict[str, dict[str, object]],
    model_predictions: pd.Series,
    primary: str,
    flags: list[str],
    scale: float,
    growth_strength: float = 0.0,
) -> dict[str, float]:
    raw_scores = {model: max(weight, 1e-8) for model, weight in base.items()}
    active_scenarios = [primary] + [flag for flag in flags if flag != primary]
    for scenario in active_scenarios:
        scenario_scale = _scenario_scale(scenario, scale=scale, growth_strength=growth_strength)
        for model_name, bonus in SCENARIO_BONUSES.get(scenario, {}).items():
            if model_name in raw_scores:
                raw_scores[model_name] += bonus * scenario_scale

    median_prediction = float(model_predictions.median())
    spread = float(model_predictions.std(ddof=0)) or 1.0
    for model_name in list(raw_scores):
        profile = profiles.get(model_name, {})
        under_share = float(profile.get("validation_under_prediction_share", 0.5) or 0.5)
        mse_change_pct = float(profile.get("mse_change_pct", 0.0) or 0.0)
        mae_change_pct = float(profile.get("mae_change_pct", 0.0) or 0.0)
        mean_error_5y = float(profile.get("mean_error_5y", profile.get("validation_mean_error", 0.0)) or 0.0)
        sample_under_share = float(profile.get("under_prediction_share_5y", under_share) or under_share)
        if primary == "high_price_trend" and under_share >= 0.9:
            raw_scores[model_name] -= 0.05 * scale
        if model_name == "random_forest" and mse_change_pct > 0.0:
            raw_scores[model_name] -= 0.04 * scale
        if model_name == "transformer" and primary not in {"model_disagreement", "high_volatility"} and under_share >= 0.95:
            raw_scores[model_name] -= 0.03 * scale
        if mse_change_pct < -0.25 or mae_change_pct < -0.20:
            raw_scores[model_name] += 0.03 * scale
        if "growth_repricing" in flags:
            growth_scale = max(scale, min(1.0, growth_strength))
            if sample_under_share >= 0.9:
                raw_scores[model_name] -= 0.14 * growth_scale
            if sample_under_share >= 0.8 and mean_error_5y > 5.0:
                raw_scores[model_name] -= 0.10 * growth_scale
            if mae_change_pct <= -0.50 and sample_under_share <= 0.65:
                raw_scores[model_name] += 0.16 * growth_scale
            if abs(mean_error_5y) <= 2.0 and sample_under_share <= 0.65:
                raw_scores[model_name] += 0.06 * growth_scale
            if model_name == "random_forest" and mse_change_pct > 0.0:
                raw_scores[model_name] -= 0.08 * growth_scale
            if model_name in {"prophet", "xgboost"} and sample_under_share <= 0.7:
                raw_scores[model_name] += 0.04 * growth_scale
        if "model_disagreement" in flags:
            deviation = abs(float(model_predictions.get(model_name, median_prediction)) - median_prediction)
            raw_scores[model_name] -= min(0.12, 0.06 * deviation / spread) * scale
        raw_scores[model_name] = max(raw_scores[model_name], 1e-6)
    return raw_scores


def _scenario_scale(scenario: str, scale: float, growth_strength: float) -> float:
    if scenario == "growth_repricing":
        return max(scale, min(1.0, growth_strength))
    return scale


def _normalize_and_cap(raw_scores: dict[str, float], cap: float | None) -> dict[str, float]:
    total = sum(raw_scores.values())
    weights = {model: value / total for model, value in raw_scores.items()}
    if cap is None:
        return weights
    capped: dict[str, float] = {}
    overflow = 0.0
    uncapped: list[str] = []
    for model, weight in weights.items():
        if weight > cap:
            capped[model] = cap
            overflow += weight - cap
        else:
            capped[model] = weight
            uncapped.append(model)
    if overflow > 0.0 and uncapped:
        available = sum(capped[model] for model in uncapped)
        for model in uncapped:
            capped[model] += overflow * capped[model] / available if available > 0 else overflow / len(uncapped)
    total = sum(capped.values())
    return {model: weight / total for model, weight in capped.items()}


def _cap_for_flags(flags: list[str]) -> float | None:
    if "model_disagreement" in flags:
        return 0.45 if "growth_repricing" in flags else 0.32
    if "growth_repricing" in flags:
        return 0.55
    if "high_volatility" in flags:
        return 0.35
    return None


def _split_flags(value: object) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, list):
        return [str(item) for item in value]
    text = str(value)
    if text.startswith("["):
        try:
            return [str(item) for item in json.loads(text)]
        except json.JSONDecodeError:
            pass
    return [item.strip() for item in text.split(",") if item.strip()]


def _weight_reason(model_name: str, primary: str, flags: list[str], scale: float) -> str:
    bonus = SCENARIO_BONUSES.get(primary, {}).get(model_name, 0.0)
    parts = [f"primary={primary}", f"confidence_scale={scale:.3f}"]
    if "growth_repricing" in flags:
        parts.append("growth_repricing_overlay=on")
    if bonus > 0.0:
        parts.append("scenario_bonus=positive")
    elif bonus < 0.0:
        parts.append("scenario_bonus=negative")
    if "model_disagreement" in flags:
        parts.append("dispersion_cap=on")
    return ";".join(parts)
