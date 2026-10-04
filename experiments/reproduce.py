"""Offline functional reproduction of the existing P1-P6 pipeline.

Synthetic outputs are functional evidence only, never a market benchmark.
Run from the repository root; no private inputs or network downloads are used.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
from unittest.mock import patch

# This also permits running the checked-out source without an editable install.
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch

from stock_predictor.phase_01_data_preparation.pipeline import Phase01Config, run_phase_01
from stock_predictor.phase_02_statistical_models.pipeline import Phase02Config, run_phase_02
from stock_predictor.phase_03_machine_learning.pipeline import Phase03Config, run_phase_03
from stock_predictor.phase_04_deep_learning.pipeline import Phase04Config, run_phase_04
from stock_predictor.phase_04_deep_learning.visualization import write_target_mode_comparison_figure
from stock_predictor.phase_05_comparison_fusion.config import Phase05Config
from stock_predictor.phase_05_comparison_fusion.pipeline import run_phase_05
from stock_predictor.phase_05_comparison_fusion.evaluation.metrics import calculate_metrics_table
from stock_predictor.phase_06_reporting_demo.config import Phase06Config
from stock_predictor.phase_06_reporting_demo.pipeline import run_phase_06
from stock_predictor.shared.sample_enhancement_visualization import write_sample_enhancement_figures, write_enhanced_prediction_figures


def synthetic_prices(seed: int = 20261004) -> pd.DataFrame:
    """1260 business-day observations with drift, oscillation and random shocks."""
    rng = np.random.default_rng(seed)
    n = 1260
    increments = 0.0003 + 0.001 * np.sin(np.arange(n) / 35.0) + rng.normal(0, 0.008, n)
    close = 100.0 * np.exp(np.cumsum(increments))
    open_price = close * np.exp(rng.normal(0, 0.002, n))
    return pd.DataFrame({
        "date": pd.bdate_range(end="2026-06-30", periods=n),
        "open": open_price, "high": np.maximum(open_price, close) * 1.005,
        "low": np.minimum(open_price, close) * 0.995,
        "close": close, "adjusted_close": close,
        "volume": rng.integers(100000, 1000000, n), "symbol": "SYNTH",
    })


def _comparison(baseline: dict, enhanced: dict) -> pd.DataFrame:
    frames = []
    for phase in ("P2", "P3", "P4"):
        def metric_frame(artifacts):
            unified = calculate_metrics_table(pd.read_csv(artifacts.predictions_path))
            timing = pd.read_csv(artifacts.metrics_path)[["model_name", "split", "training_seconds", "inference_seconds"]]
            return unified.merge(timing, on=["model_name", "split"]).query("split == 'test'")
        left = metric_frame(baseline[phase])
        right = metric_frame(enhanced[phase])
        table = left.merge(right, on="model_name", suffixes=("_1y", "_5y"))
        for metric in ("mse", "mae"):
            table[f"{metric}_change_pct"] = table[f"{metric}_5y"] / table[f"{metric}_1y"] - 1.0
        for metric in ("mean_error", "under_prediction_share"):
            table[f"{metric}_delta"] = table[f"{metric}_5y"] - table[f"{metric}_1y"]
        table["phase"] = phase
        table["comparison_split"] = "test_descriptive_only"
        table["target_mode_1y"] = table["target_mode_5y"] = "log_return" if phase == "P4" else "price"
        frames.append(table)
    return pd.concat(frames, ignore_index=True)


def run(profile: str, run_id: str, seed: int) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("run-id must contain only letters, digits, underscores and hyphens")
    if Path.cwd().resolve() != ROOT:
        raise ValueError("Run the reproduction command from the repository root")
    output = Path("outputs") / f"public_smoke_{run_id}"
    output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    start = time.perf_counter()
    manifest = {
        "status": "running", "evidence_status": "SYNTHETIC_FUNCTIONAL_ONLY",
        "profile": profile, "seed": seed, "run_id": run_id,
        "command": f"python experiments/reproduce.py --profile {profile} --run-id {run_id} --seed {seed}",
        "python": platform.python_version(), "platform": platform.platform(), "logical_cpus": os.cpu_count(),
        "device": "cpu", "torch_threads": 1,
        "dependencies": {name: version(name) for name in ("numpy", "pandas", "scipy", "matplotlib", "statsmodels", "prophet", "scikit-learn", "xgboost", "torch", "pytest")},
        "data": {"kind": "synthetic", "generator": "experiments/reproduce.py:synthetic_prices", "baseline_rows": 252, "enhanced_rows": 1260, "calendar": "business_days_without_exchange_holidays"},
        "comparison_protocol": "mixed_block_and_rolling", "profile_mode": "validation_only",
        "growth_repricing_assumption": False, "configurations": {}, "timings_seconds": {},
    }
    manifest_path = output / "run_manifest.json"

    def save():
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")

    def execute(label, function, config, **kwargs):
        print(f"Running {label}", flush=True)
        manifest["configurations"][label] = asdict(config)
        tick = time.perf_counter()
        result = function(config, **kwargs)
        manifest["timings_seconds"][label] = round(time.perf_counter() - tick, 4)
        save()
        return result

    save()
    try:
        raw = synthetic_prices(seed)
        manifest["data"].update({"start": str(raw.date.min().date()), "end": str(raw.date.max().date())})
        suites = {}
        baseline_split = None
        for label, frame in (("baseline_1y", raw.tail(252)), ("enhanced_5y", raw)):
            p1_config = Phase01Config(symbol="SYNTH", source="synthetic", start_date=frame.date.min().date(), end_date=frame.date.max().date(), output_dir=output, dataset_version=label, split_template_path=baseline_split)
            with patch("stock_predictor.phase_01_data_preparation.data.yahoo.YahooFinanceClient.fetch_daily", side_effect=AssertionError("Network source is disabled for offline reproduction")):
                p1 = execute(label + "/P1", run_phase_01, p1_config, source_frame=frame)
            if baseline_split is None:
                baseline_split = p1.split_metadata_path
            common = dict(symbol="SYNTH", processed_data_path=p1.processed_data_path, split_metadata_path=p1.split_metadata_path, output_dir=output, dataset_version=label)
            p2_options = dict(arima_max_p=1, arima_max_d=1, arima_max_q=0) if profile == "tiny" else {}
            p3_options = dict(rf_n_estimators_options=(12,), rf_max_depth_options=(3,), rf_min_samples_leaf_options=(2,), xgb_n_estimators_options=(12,), xgb_max_depth_options=(2,), xgb_learning_rate_options=(0.07,)) if profile == "tiny" else {}
            p4_options = dict(epochs=2, patience=2, sequence_length=12, batch_size=64, lstm_hidden_size=8, transformer_d_model=8, transformer_nhead=2, transformer_dim_feedforward=16) if profile == "tiny" else dict(epochs=30, patience=8)
            p2 = execute(label + "/P2", run_phase_02, Phase02Config(**common, **p2_options))
            p3 = execute(label + "/P3", run_phase_03, Phase03Config(**common, **p3_options))
            p4 = execute(label + "/P4_log_return", run_phase_04, Phase04Config(**common, target_mode="log_return", device="cpu", **p4_options))
            if set(pd.read_csv(p2.predictions_path).model_name) != {"arima", "prophet"}:
                raise RuntimeError("P2 fallback occurred: this run cannot certify all six native families")
            if "sklearn.ensemble.GradientBoostingRegressor" in p3.report_path.read_text(encoding="utf-8"):
                raise RuntimeError("XGBoost fallback occurred: inspect the P3 report")
            suites[label] = {"P1": p1, "P2": p2, "P3": p3, "P4": p4}
        price_common = {**common, "dataset_version": "enhanced_5y_price"}
        price_p4 = execute("enhanced_5y/P4_price", run_phase_04, Phase04Config(**price_common, target_mode="price", device="cpu", **p4_options))
        write_target_mode_comparison_figure(pd.read_csv(price_p4.predictions_path), pd.read_csv(p4.predictions_path), output / "figures" / "phase_04_deep_learning" / "enhanced_5y" / "SYNTH_phase_04_target_mode_comparison.png", symbol="SYNTH")
        comparison = _comparison(suites["baseline_1y"], suites["enhanced_5y"])
        comparison_path = output / "metrics" / "sample_enhancement" / "SYNTH_1y_vs_5y_model_comparison.csv"
        comparison_path.parent.mkdir(parents=True)
        comparison.to_csv(comparison_path, index=False)
        write_sample_enhancement_figures(comparison_path, output / "figures" / "sample_enhancement", symbol="SYNTH")
        write_enhanced_prediction_figures({key: value.predictions_path for key, value in suites["enhanced_5y"].items() if key != "P1"}, output / "figures" / "sample_enhancement", symbol="SYNTH")
        p5 = execute("enhanced_5y/P5", run_phase_05, Phase05Config(symbol="SYNTH", output_dir=output, dataset_version="enhanced_5y", growth_repricing_assumption=False))
        p6 = execute("enhanced_5y/P6", run_phase_06, Phase06Config(symbol="SYNTH", output_dir=output, dataset_version="enhanced_5y"))
        predictions = pd.read_csv(p5.long_predictions_path)
        assert set(predictions.model_name) == {"arima", "prophet", "random_forest", "xgboost", "lstm", "transformer", "baseline_fusion", "enhanced_fusion"}
        assert np.isfinite(predictions[["y_true", "y_pred"]].to_numpy()).all()
        assert (pd.to_datetime(predictions.feature_date) < pd.to_datetime(predictions.date)).all()
        weights = pd.read_csv(p5.scenario_weights_path)
        assert np.allclose(weights.groupby(["date", "split"]).scenario_weight.sum(), 1.0)
        baseline = predictions.drop_duplicates(["date", "split"]).copy()
        baseline["model_name"] = "naive_persistence"
        baseline["y_pred"] = baseline.previous_close
        baseline["predicted_return"] = baseline["position"] = baseline["strategy_return"] = 0.0
        naive_metrics = calculate_metrics_table(baseline)
        naive_metrics.to_csv(output / "metrics" / "synthetic_persistence_reference.csv", index=False)
        metrics = pd.read_csv(p5.metrics_path)
        pd.concat([metrics, naive_metrics], ignore_index=True).to_csv(output / "metrics" / "synthetic_summary.csv", index=False)
        manifest["evaluation_windows"] = predictions.groupby("split").agg(start=("date", "min"), end=("date", "max"), dates=("date", "nunique")).to_dict(orient="index")
        manifest["status"] = "passed"
        manifest["verified_models"] = sorted(predictions.model_name.unique())
        manifest["figures_generated"] = len(list(output.rglob("*.png")))
        manifest["total_elapsed_seconds"] = round(time.perf_counter() - start, 4)
        save()
        print(f"PASS {manifest_path.as_posix()} ({manifest['total_elapsed_seconds']:.2f}s)", flush=True)
        return output
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        manifest["total_elapsed_seconds"] = round(time.perf_counter() - start, 4)
        save()
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=("tiny", "full"), default="tiny")
    parser.add_argument("--run-id", default=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    parser.add_argument("--seed", type=int, default=20261004)
    arguments = parser.parse_args()
    run(arguments.profile, arguments.run_id, arguments.seed)
