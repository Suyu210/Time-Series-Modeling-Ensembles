"""Redraw the target comparison from public aggregate tables, without market data."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/report_figures/target_and_naive_comparison.png"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    target = pd.read_csv(root / "reports/tables/target_comparison.csv")
    baseline = pd.read_csv(root / "reports/tables/naive_baseline.csv")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(10, 5.4))
    fig.subplots_adjust(left=.11, right=.98, bottom=.16, top=.76)
    x = np.arange(2)
    for i, (mode, label, color) in enumerate([
        ("price", "Direct price target", "#9eaaba"),
        ("log_return", "Log-return target", "#276d91"),
    ]):
        vals = target[target.target_mode == mode].set_index("model_name").loc[["lstm", "transformer"], "mae"]
        bars = ax.bar(x + (i - .5) * .32, vals, .32, label=label, color=color)
        ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.axhline(baseline.mae.iloc[0], ls="--", color="#bb5e2a",
               label=f"Unchanged price: {baseline.mae.iloc[0]:.2f}")
    ax.set_xticks(x, ["LSTM", "Transformer"])
    ax.set_ylabel("Mean absolute price error (USD)")
    ax.set_ylim(0, 21)
    fig.text(.11, .94, "Target choice reduces level error", fontsize=17, weight="bold")
    fig.text(.11, .885, "The remaining gain over unchanged-price prediction is small.", fontsize=12)
    fig.text(.11, .83, "NVDA historical snapshot | 39 targets | 5 May–30 June 2026", fontsize=10, color="#555")
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(.54, 1.04))
    fig.text(.11, .055, "Same five-year input snapshot; archived configurations, not a causal ablation.", fontsize=9, color="#555")
    fig.text(.11, .025, "Single window and seed; no significance or generalization claim.", fontsize=9, color="#555")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(args.output)


if __name__ == "__main__":
    main()
