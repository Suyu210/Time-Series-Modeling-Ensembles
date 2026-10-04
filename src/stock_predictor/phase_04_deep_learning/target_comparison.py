"""Create a reproducible Phase 4 target-mode comparison figure."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from stock_predictor.phase_04_deep_learning.visualization import write_target_mode_comparison_figure


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare direct-price and log-return Phase 4 predictions.")
    parser.add_argument(
        "--price-predictions",
        default="outputs/predictions/phase_04_deep_learning/nvda_5y_price_target/NVDA_deep_learning_predictions.csv",
    )
    parser.add_argument(
        "--log-return-predictions",
        default="outputs/predictions/phase_04_deep_learning/nvda_5y_enhanced/NVDA_deep_learning_predictions.csv",
    )
    parser.add_argument(
        "--figure-path",
        default="outputs/figures/phase_04_deep_learning/nvda_5y_enhanced/NVDA_phase_04_target_mode_comparison.png",
    )
    parser.add_argument("--symbol", default="NVDA")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    figure_path = write_target_mode_comparison_figure(
        price_predictions=pd.read_csv(args.price_predictions),
        log_return_predictions=pd.read_csv(args.log_return_predictions),
        figure_path=Path(args.figure_path),
        symbol=args.symbol,
    )
    print(f"target_mode_comparison_figure={figure_path}")


if __name__ == "__main__":
    main()
