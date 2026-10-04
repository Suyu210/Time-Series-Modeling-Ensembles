# Time-Series Modeling and Ensemble Methods for Stock Price Forecasting

**TSME — Time-Series Modeling and Ensembles**

How much of a stock-price forecast comes from knowing today's price, and how much comes from predicting tomorrow's change? This project compares statistical models, tree ensembles, sequence networks, and rule-based combinations on historical NVDA daily data. The central questions are target representation, training-history length, and the information used to choose an ensemble.

The implementation covers data cleaning and causal features; ARIMA and Prophet; Random Forest and XGBoost; LSTM and Transformer; inverse-error weighting and scenario routing; and error, bias, direction, runtime, and frictionless strategy diagnostics. It is an applied modeling study using established methods, with an explicit audit of what the experiments can support.

![Price-target, return-target, and unchanged-price comparison](reports/figures/target_and_naive_comparison.png)

On the archived five-year snapshot, changing the deep-learning target from price to log return reduced LSTM MAE from **13.21 to 4.51 USD** and Transformer MAE from **16.79 to 4.48 USD**. The unchanged-price baseline achieved **4.58 USD** on those same 39 target dates. Large improvement over direct price regression therefore coexists with a small gain over price persistence. These are observations from one short window, without a significance claim.

## Read the study

| Question | Entry point |
|---|---|
| What decision and information constraints define the problem? | [Problem](docs/01_problem.md) |
| What are the estimand, loss, representation, and ensemble risk? | [Mathematical formulation](docs/02_formulation.md) |
| Why these models, and what does each actually implement? | [Methods](docs/03_methods.md) |
| Which comparisons are valid, and what confounds remain? | [Evaluation](docs/04_evaluation.md) |
| What was observed across every archived experiment family? | [Results and evidence](reports/README.md) |
| How do I run the complete workflow? | [Experiments](experiments/README.md) |
| Where do the inputs come from? | [Data contract and availability](data/README.md) |

## Evidence boundaries

- **Historical experiments:** 45 derived result tables and 55 diagnostic figures retain the one-year baseline, five-year expansion, price/return target comparison, and fusion variants. The archive's 60 model/split MAE–MSE pairs were recalculated from retained local prediction records; this is an arithmetic check, not retraining. [Complete evidence index](reports/historical_tables.md).
- **Different prediction protocols:** ARIMA/Prophet forecast a held-out block; tree and neural models use observed daily history for next-day targets. Shared dates alone do not make their scores an isolated comparison of model families.
- **Retrospective fusion:** the original enhanced router consumed test-derived comparison summaries. Its archived scores are development results, not independent held-out evidence. The public implementation defaults to validation-only profiles and retains an explicitly marked retrospective option.
- **Self-contained execution:** an offline synthetic example exercises the full pipeline without original market files. Its results establish executable behavior, not financial accuracy. [Validation record](reports/validation.md).

The historical sample-expansion comparison also changes the deep-model target and contains a final-day price discrepancy between snapshots. [Results](reports/README.md) explain these limits beside the numbers.

## Run locally

From the repository root, using a Python environment with the dependencies in [pyproject.toml](pyproject.toml):

```text
python -m pip install -e ".[all]"
python experiments/reproduce.py --profile tiny
python -m pytest -q
```

Each demonstration writes to a fresh directory beneath `outputs/`. The six model families and report generation remain in the original `stock_predictor.phase_*` module layout; reader-facing documents follow the scientific argument. See [experiment settings and alternatives](experiments/README.md) before using larger runs or optional Yahoo retrieval.

## Scope and attribution

This repository presents the modeling and implementation work of an internship study. Standard algorithms and mathematical interpretations are distinguished from project-specific integration and empirical observations in the research documents. It does not claim a new statistical theorem, calibrated financial risk optimizer, profitable trading system, or production deployment.

Original work records, personal/company documents, raw market snapshots, and original Git history are not part of this edition. Method references appear in the documentation. A distribution license and complete contribution attribution have not yet been finalized; this local edition is prepared for review.
