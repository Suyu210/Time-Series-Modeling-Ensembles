# Time-Series Modeling and Ensembles

**What does a forecasting model learn beyond today's price?**

TSME studies daily NVDA price forecasting through statistical models, tree ensembles, sequence networks, and combinations of their predictions. The experiment began with direct price regression. Its most revealing result came from separating the price already observed from the change still unknown.

On the same five-year input snapshot, predicting log returns reduced LSTM price MAE from **13.21 to 4.51 USD**, and Transformer MAE from **16.79 to 4.48 USD**. Yet simply carrying today's price forward scored **4.58 USD**. That gap between a large modeling improvement and a small gain over persistence is the central finding of this study.

![Price-target errors fall sharply, but gains over persistence remain small](reports/figures/forecasting_story.png)

*Historical NVDA experiment, 39 test targets, 5 May–30 June 2026. Left: changing the neural-network target. Right: the remaining gain over unchanged-price prediction; negative values mean worse error. [Numbers and experiment conditions](reports/README.md).*

## When the price leaves the training range

The one-year tree-model experiment exposed a concrete failure: forecasts stayed near familiar price levels while the observed series moved higher. Effective training targets topped out at **207.04 USD**. Refitting with validation observations raised the available maximum to **216.61 USD**, still below the test maximum of **235.74 USD**. During the selected high-price interval, Random Forest underpredicted on **30 of 31 days**. Its MAE fell from **12.56 USD** in that interval to **2.89 USD** during the later pullback.

There is a structural reason to inspect this behavior. An ordinary regression forest averages the training targets in its leaves, then averages those trees:

```math
\widehat P(x)=\sum_{j=1}^{n}a_j(x)P_j,
\qquad a_j(x)\geq 0,\qquad\sum_{j=1}^{n}a_j(x)=1.
```

Its output therefore stays inside the range of the fitted targets. More trees cannot remove that constraint. This argument applies to leaf-average Random Forest regression; additive XGBoost does not share the same convex-hull bound.

![Training-target support and errors during the high-price and pullback intervals](reports/figures/tree_extrapolation.png)

*The intervals were selected after examining the errors and omit the first test day. They explain where error accumulated; they are not independently defined market regimes. [Support and interval tables](reports/README.md#where-tree-model-bias-was-concentrated).*

Expanding the history from one year to five helped some models: Prophet MAE changed from **13.24 to 10.21**, and XGBoost from **11.93 to 9.78**. Random Forest changed from **10.53 to 10.63**. More observations bring different price levels and market conditions, so sample size alone does not explain the mixed outcome. The snapshots also disagree on the final close; the [history comparison](reports/README.md#training-history-comparison) records that discrepancy.

## Separate the known level from the unknown change

For a forecast made after day $t$, the closing price $P_t$ is known. The next log return is not:

```math
r_{t+1}=\log\frac{P_{t+1}}{P_t},
\qquad \widehat r_{t+1}=f_\theta(X_t),
\qquad \widehat P_{t+1}=P_t\exp(\widehat r_{t+1}).
```

Restoring a predicted return to the observed price anchors the forecast at the current level. Setting the predicted return to zero gives the natural reference, $\widehat P_{t+1}=P_t$. The model must earn its improvement by estimating the next change.

The five-year price and return runs make this comparison visible:

| Target / reference | LSTM MAE | Transformer MAE | What it tests |
|---|---:|---:|---|
| Direct price | 13.2134 | 16.7931 | Predict the next level from the input sequence |
| Log return, restored to price | 4.5057 | 4.4754 | Predict the change and retain the observed level |
| Unchanged price | 4.5767 | 4.5767 | Predict zero change |

Relative to persistence, LSTM improves MAE by **1.55%** while worsening MSE by **0.82%**. Transformer improves MAE by **2.21%** and MSE by **0.16%**. These are small differences on one window, without repeated-seed or uncertainty analysis. Changing the target also changes the training loss; the experiment does not isolate stationarity as the cause.

Direction tells another part of the story. The return-target Transformer predicted no positive daily returns in this window. Its price errors were low, but its long/cash rule stayed entirely in cash. Price fit, direction, and trading outcomes answer different questions.

The [formulation](docs/02_formulation.md) develops the conditional prediction problem, loss-dependent estimands, target scaling, and temporal information constraints. The [methods](docs/03_methods.md) connect these choices to the implemented models.

## Combining forecasts: whose errors are different?

An ensemble benefits when its members make complementary errors. For a fixed normalized weight vector $w$, let $e$ collect the experts' price errors. Its squared-error risk is

```math
\mathbb E[(w^\top e)^2]=w^\top M w,
\qquad M=\mathbb E[ee^\top]
=\Sigma_e+b b^\top,\qquad b=\mathbb E[e].
```

Here, Σₑ is the error covariance matrix, assuming finite second moments. Individual accuracy alone does not determine this quantity: error covariance and shared bias matter. TSME implements an inverse-validation-MAE baseline and a scenario router using trend, volatility, price position, model bias, and disagreement. These are heuristic weighting rules, not a fitted solution to the quadratic risk problem.

| Five-year historical ensemble | Test MAE (USD) | Correct direction |
|---|---:|---:|
| Inverse-validation-MAE weights | 6.2487 | 21 / 39 |
| Scenario router | 4.9411 | 25 / 39 |

The router improved these archived scores, but its model profiles also used test-period summaries. The result is retrospective development evidence. A later validation-only path excludes those summaries and is covered by regression tests and the offline example; no new held-out market result is claimed for it. [Routing logic, daily weights, bias, and scenario results](reports/README.md#fusion-results-and-weight-selection).

## What the study contains

The work connects data preparation, model fitting, controlled comparisons, diagnostics, and a runnable report. The six model families provide different assumptions to examine rather than a single leaderboard: ARIMA and Prophet forecast a held-out block, while the trees and neural networks use newly observed daily history for one-step targets.

| Part of the problem | Implementation and retained results |
|---|---|
| What is observable at forecast time? | OHLCV contract, chronological splits, causal indicators, training-only scaling, data-quality and warm-up checks |
| How much do trend and dependence explain? | ARIMA order search and ADF diagnostics; Prophet trend/weekly components; residual and bias plots |
| Can nonlinear features handle new levels? | Random Forest and XGBoost searches, feature importance, PCA diagnostics, target-support and interval analysis |
| Does sequence modeling benefit from a different target? | LSTM and Transformer, price/return controls, learning curves, lag perturbations, model/device summaries |
| When should experts be combined? | Static and scenario weights, daily routing explanations, dispersion, bias, regime and frictionless strategy diagnostics |
| Can another reader inspect and run it? | Complete historical table/figure galleries, synthetic execution, command-line modules, generated report and HTML demonstration |

The archive includes **45 original result tables and 55 figures**, supplemented by report-only diagnostics and the persistence comparison. The [scope appendix](docs/appendix/coverage.md) also records the original requirements that remain partial or unimplemented. Mathematical extensions such as conditional-risk optimization and event-conditioned models are separated in [open directions](docs/appendix/interpretive_extensions.md).

## Explore and reproduce

| Start here | Then follow |
|---|---|
| [Problem and research questions](docs/01_problem.md) | [Mathematical formulation](docs/02_formulation.md) → [Methods](docs/03_methods.md) → [Evaluation](docs/04_evaluation.md) |
| [Results with numerical context](reports/README.md) | [Tables](reports/historical_tables.md) · [Figure gallery](reports/historical_figures.md) · [Data](data/README.md) |
| [Run the experiments](experiments/README.md) | [Recorded environment and checks](reports/validation.md) · [Source](src/stock_predictor) · [Tests](tests) |

From a Python environment at the repository root:

```text
python -m pip install -e ".[all]"
python experiments/reproduce.py --profile tiny
python -m pytest -q
```

The offline example runs all six model families and both ensembles, writes a fresh directory under `outputs/`, and produces metrics, figures, and an HTML report. It uses synthetic data to check the complete workflow. The archived market tables are a separate experiment record; raw market snapshots are not distributed here.

This applied study uses established algorithms. Its contribution is the connected implementation and the investigation of how extrapolation, target representation, forecast information, and ensemble selection change the interpretation of a result.
