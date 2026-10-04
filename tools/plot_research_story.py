"""Plot the target and extrapolation findings from archived aggregate tables."""
from pathlib import Path
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
INK = "#183245"
TEAL = "#147d80"
ORANGE = "#c46535"
GRAY = "#aab9c4"


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 11,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK,
        "ytick.color": INK, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": "#ccd4da", "figure.facecolor": "white",
    })


def target_story(output):
    table = pd.read_csv(ROOT / "reports/tables/target_comparison.csv")
    baseline = pd.read_csv(ROOT / "reports/tables/naive_baseline.csv").iloc[0]
    names = ["lstm", "transformer"]
    direct = table[table.target_mode == "price"].set_index("model_name").loc[names]
    returns = table[table.target_mode == "log_return"].set_index("model_name").loc[names]
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5.4), gridspec_kw={"width_ratios": [1.4, 1]})
    fig.subplots_adjust(left=.11, right=.97, bottom=.25, top=.68, wspace=.40)
    fig.text(.045, .94, "Learning the level is not the same as predicting the change", fontsize=18, weight="bold")
    fig.text(.045, .88, "NVDA · Five-year input snapshot · 39 test targets · 5 May–30 June 2026", fontsize=11, color="#526774")
    y = np.arange(2)
    for offset, values, color, label in [(-.18, direct.mae, GRAY, "Price target"), (.18, returns.mae, TEAL, "Return target")]:
        bars = left.barh(y + offset, values, .29, color=color, label=label, zorder=3)
        left.bar_label(bars, fmt="%.2f", padding=5, fontsize=11)
    left.axvline(baseline.mae, color=ORANGE, linestyle="--", linewidth=1.8, zorder=2)
    left.set(yticks=y, yticklabels=["LSTM", "Transformer"], xlim=(0, 20), xlabel="Price MAE (USD)")
    left.invert_yaxis()
    left.set_title("1  Change the training target", loc="left", pad=24, fontsize=13, weight="bold")
    left.grid(axis="x", color="#edf0f2", zorder=0)
    left.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(-.02, -.25), fontsize=10)
    fig.text(.11, .075, f"Dashed line: unchanged price, MAE {baseline.mae:.2f}", fontsize=10, color=ORANGE)
    for offset, metric, color in [(-.15, "mae", TEAL), (.15, "mse", ORANGE)]:
        improvement = 100 * (1 - returns[metric] / baseline[metric])
        right.scatter(improvement, y + offset, color=color, s=75, label=metric.upper(), zorder=3)
        for xx, yy in zip(improvement, y + offset):
            right.annotate(f"{xx:+.2f}%", (xx, yy), xytext=(0, -19 if offset > 0 else 10), textcoords="offset points", ha="center", fontsize=10, color=color)
    right.axvline(0, color=GRAY, linewidth=1.5)
    right.set(yticks=y, yticklabels=["LSTM", "Transformer"], xlim=(-1.5, 3.1), ylim=(1.55, -.55), xlabel="Error reduction relative to persistence (%)")
    right.set_title("2  Compare with zero predicted return", loc="left", pad=24, fontsize=13, weight="bold")
    right.grid(axis="x", color="#edf0f2")
    right.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(-.02, -.25), fontsize=10)
    fig.text(.045, .025, "Return models approach persistence. The remaining differences are small and depend on the error metric.", fontsize=11)
    fig.savefig(output / "forecasting_story.png", dpi=170)
    plt.close(fig)


def tree_story(output):
    support = pd.read_csv(ROOT / "reports/tables/tree_target_support.csv")
    intervals = pd.read_csv(ROOT / "reports/tables/tree_posthoc_intervals.csv")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5.1), gridspec_kw={"width_ratios": [1, 1.1]})
    fig.subplots_adjust(left=.105, right=.97, bottom=.23, top=.67, wspace=.42)
    fig.text(.045, .94, "Errors concentrate where price moves beyond familiar levels", fontsize=18, weight="bold")
    fig.text(.045, .88, "NVDA · One-year snapshot · Historical training support and selected test intervals", fontsize=11, color="#526774")
    for y, row in support.iterrows():
        lo, hi = row.target_close_min_rounded, row.target_close_max_rounded
        color = ORANGE if row.split == "test" else GRAY
        left.plot([lo, hi], [y, y], color=color, linewidth=6, solid_capstyle="round")
        left.text(lo, y - .18, f"{lo:.2f}", ha="center", fontsize=10)
        left.text(hi, y - .18, f"{hi:.2f}", ha="center", fontsize=10)
    fit_max = support.loc[support.split.isin(["train", "validation"]), "target_close_max_rounded"].max()
    left.axvline(fit_max, color=TEAL, linestyle="--", linewidth=1.5)
    left.set(yticks=[0, 1, 2], yticklabels=["Train", "Validation", "Test"], ylim=(2.5, -.65), xlim=(155, 246), xlabel="Observed target price range (USD)")
    left.set_title(f"Train + validation maximum: {fit_max:.2f} USD", loc="left", pad=20, fontsize=12, weight="bold")
    x = np.arange(2)
    for offset, name, label, color in [(-.18, "random_forest", "Random Forest", TEAL), (.18, "xgboost", "XGBoost", GRAY)]:
        vals = intervals[intervals.model_name == name].set_index("interval").loc[["high_price", "pullback"], "mae"]
        bars = right.bar(x + offset, vals, .30, label=label, color=color, zorder=3)
        right.bar_label(bars, fmt="%.2f", padding=4, fontsize=10)
    right.set(xticks=x, xticklabels=["High-price interval\n31 targets", "Pullback\n7 targets"], ylim=(0, 17), ylabel="Price MAE (USD)")
    right.set_title("Errors shrink during the pullback", loc="left", pad=20, fontsize=13, weight="bold")
    right.grid(axis="y", color="#edf0f2", zorder=0)
    right.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(.5, -.25), fontsize=10)
    fig.text(.045, .085, "High-price interval: 6 May–18 June 2026. Pullback: 22–30 June 2026. First test target excluded.", fontsize=10)
    fig.text(.045, .035, "Posthoc diagnostics; the convex-hull restriction applies to Random Forest averaging, not additive XGBoost.", fontsize=10, color="#526774")
    fig.savefig(output / "tree_extrapolation.png", dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/research_story")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    style()
    target_story(args.output_dir)
    tree_story(args.output_dir)
    print(args.output_dir)


if __name__ == "__main__":
    main()
