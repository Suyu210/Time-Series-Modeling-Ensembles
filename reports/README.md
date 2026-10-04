# Results and evidence

The most useful result is a distinction: reducing error caused by the price level is easier than demonstrating predictive information about the next change. Ensemble scores also depend on how the weights were selected. The archived experiments expose both issues.

## Experimental conditions

| Snapshot | Training dates / rows | Validation dates / rows | Test dates / rows | Deep target |
|---|---|---|---|---|
| One-year baseline | 2025-06-30–2026-03-11 / 176 | 2026-03-12–2026-05-04 / 37 | 2026-05-05–2026-06-30 / 39 | Price |
| Five-year price control | 2021-07-01–2026-03-11 / 1178 | Same dates / 37 | Same dates / 39 | Price |
| Five-year enhanced | 2021-07-01–2026-03-11 / 1178 | Same dates / 37 | Same dates / 39 | Log return, restored to price |

These are processed-row counts, before feature warm-up and sequence construction. Target rows are assigned by their target date. Models use the common processed contract, but P2 makes block forecasts whereas P3/P4 update their observed input history daily. Dataset versions and original phase names remain in the evidence paths.

The one-year and five-year input snapshots disagree on the final close: **197.47999572753906 versus 200.08999633789062 USD on 2026-06-30**. That difference was verified against the archived inputs; its cause was not established. The two recorded values are retained, so the history comparison is not a frozen-data ablation.

## Target representation and price persistence

![Target and persistence comparison](figures/target_and_naive_comparison.png)

| Method on the five-year snapshot | Test MAE (USD) | Test MSE (USD²) |
|---|---:|---:|
| LSTM, direct price target | 13.213399 | 212.466447 |
| Transformer, direct price target | 16.793097 | 323.918376 |
| Unchanged-price forecast | 4.576667 | 32.605417 |
| LSTM, log-return target | 4.505694 | 32.873232 |
| Transformer, log-return target | 4.475374 | 32.552676 |

[Target-control table](tables/target_comparison.csv); [persistence calculation](tables/naive_baseline.csv). Prices restored as `previous_close * exp(predicted_log_return)` directly preserve the observed level. Relative to persistence, LSTM improves MAE by about 1.55% but has higher MSE; Transformer improves MAE by about 2.21% and MSE by about 0.16%. No repeated seeds, new windows, or uncertainty interval establish a stable advantage. The transformation changes both representation and training loss, so this is not an isolated causal test of stationarity.

The archived Transformer issued no positive-return signal on these 39 targets. Its long/cash simulation stayed in cash, producing zero return and the code's zero-volatility Sharpe convention. A good price-level fit does not imply useful directional decisions.

## Training-history comparison

| Model | One-year test MAE | Five-year test MAE | Interpretation |
|---|---:|---:|---|
| ARIMA | 13.807183 | 13.085313 | Slightly lower block-forecast error |
| Prophet | 13.240411 | 10.210125 | Lower block-forecast error with the configured trend/weekly model |
| Random Forest | 10.534017 | 10.625170 | More history did not improve MAE |
| XGBoost | 11.932786 | 9.777655 | Lower error for this selected configuration |
| LSTM | 23.609999 | 4.505694 | History **and target** changed |
| Transformer | 19.638889 | 4.475374 | History **and target** changed |

The [complete comparison](tables/historical/sample_enhancement/NVDA_1y_vs_5y_model_comparison.csv) also preserves MSE, R², direction, bias, underprediction, simulated strategy return, and runtime. In its `*_change_pct` fields, values are fractions: `-0.80` means about an 80% reduction. The final-day snapshot discrepancy affects every one-year/five-year score comparison. Distribution shift is a plausible explanation of mixed effects, not a measured causal decomposition.

For Prophet, expanding the history shifted its test forecast range from approximately **195.6–208.0 USD** to **205.7–215.7 USD** and reduced average underprediction from **9.91 to 0.93 USD**. Directional accuracy nevertheless fell from **23/39 to 19/39**. Better level alignment did not produce better signs of daily change.

## Where tree-model bias was concentrated

The original one-year diagnostic split the test window after observing the errors. Its [interval table](tables/tree_posthoc_intervals.csv) has been recalculated from the retained predictions:

| Posthoc interval | Targets | Model | MAE (USD) | Mean actual minus predicted | Underprediction share |
|---|---:|---|---:|---:|---:|
| High-price period, 2026-05-06–2026-06-18 | 31 | Random Forest | 12.561 | 12.447 | 0.968 |
| Same period | 31 | XGBoost | 14.282 | 14.282 | 1.000 |
| Pullback, 2026-06-22–2026-06-30 | 7 | Random Forest | 2.890 | 1.349 | 0.429 |
| Same period | 7 | XGBoost | 3.039 | 3.039 | 1.000 |

The [archived target-support summary](tables/tree_target_support.csv) records 142 effective training rows with target close between 167.02 and 207.04 USD; validation ranges from 165.17 to 216.61; test from 192.53 to 235.74. The test maximum lies outside both earlier ranges. This is consistent with the limited extrapolation of leaf-average price regression and the observed concentration of errors at high levels. The convex-hull argument applies to ordinary Random Forest averaging; it does not give the same bound for additive boosted trees. These selected intervals exclude the first test target and are explanatory diagnostics, not prespecified regime tests or a causal identification of why the market changed.

## Fusion results and weight selection

The archived five-year [full score table](tables/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_fusion_metrics.csv) contains all six experts and both ensembles, for validation and test. Its two ensemble test rows are:

| Historical combination | MAE | Direction correct | Frictionless cumulative return | Annualized Sharpe |
|---|---:|---:|---:|---:|
| Validation inverse-MAE weights | 6.248734 | 21/39 | 0.070625 | 2.464238 |
| Enhanced scenario router | 4.941126 | 25/39 | 0.162732 | 4.588770 |

**The enhanced row is retrospective development evidence.** Test-period error changes and underprediction summaries entered its model profiles and influenced routing. The input features being lagged does not cure that indirect label dependence. The return figures omit fees, slippage, executable order timing, capital constraints, and risk controls; a 39-day retrospective sample does not establish investment performance.

The implementation's trend-residual aggregate simplifies to a weighted average when weights sum to one. The trend anchor still affects scenario features, but no separate residual forecasting model was fitted. Scenario confidence measures heuristic score separation; it is not a calibrated success probability. The original growth-repricing overlay was active on every prediction date with strength 1. This is an explicit modeling assumption, not a detected event.

The default calibration path excludes test-derived profile inputs. Its synthetic run and regression checks are documented in [validation](validation.md); the historical scores still describe the earlier routing procedure, and no new market-window advantage has been established.

## Diagnostics recorded in the experiment reports

The statistical reports also record the ADF test on training closes:

| Input history | Training rows | ADF statistic | p-value | ADF lags | Selected ARIMA order |
|---|---:|---:|---:|---:|---|
| One year | 176 | -3.543458 | 0.006939 | 0 | (0, 1, 0) |
| Five years | 1178 | 0.104827 | 0.966389 | 22 | (3, 0, 2) |

The [complete ADF table](tables/historical_adf_diagnostics.csv) includes effective test observations and the selected validation MSE. The one-year test rejects its unit-root null at 5%; the five-year test does not. Those outcomes depend on the window and test specification. Model order was chosen by validation MSE, not by an ADF decision rule; neither test establishes a permanent property of the price process.

The neural models used training-only target standardization. The mean/scale pairs were **185.1641 / 6.7228** for one-year price, **80.1524 / 60.7848** for five-year price, and **0.001884 / 0.033274** for five-year log return. Both networks shared those statistics within a configuration. The [target-scaler table](tables/historical_target_scalers.csv) preserves full precision, model identity, sequence length, and feature count.

Both snapshots passed the recorded processed-data contract with zero duplicate dates and zero missing values in the nine base fields. Feature warm-up remained explicit: for example, the 20-day rolling volatility has 20 initial missing values and the MACD signal/histogram have 33. These are history requirements, not missing source records. See [snapshot quality](tables/historical_data_quality.csv) and [all 24 feature warm-up counts](tables/historical_feature_warmup.csv).

## Diagnostic and resource evidence retained

- ARIMA: the searched orders, validation errors, AIC/BIC, residuals and selected forecasts; Prophet: fitted trend and weekly components. ACF/PACF and automatic order search were not implemented.
- Tree methods: the complete model search, per-model importance, PCA explained variance, bias and residuals. PCA is a train-fitted diagnostic and does not replace the models' input features.
- Sequence methods: model/device/parameter summaries, training histories, lag perturbation sensitivity, target comparison, regime scores and residuals. Lag sensitivity is a model response to zeroing standardized inputs, not a causal interpretation.
- Ensembles: static weights, daily routing weights and reasons, model profiles, scenario scores, confidence, dispersion and per-scenario stability. Small or empty scenario groups limit interpretation: the five-year test router assigned 36 targets to high volatility and only 3 to pullback/rebound.
- All families: validation/test error and simplified strategy metrics, plus original training/inference timings where recorded. Bull/bear proxies based on daily return signs are not independently identified market regimes.

For example, archived five-year return-target training took 7.45 seconds for LSTM and 13.37 seconds for Transformer, both recorded on CUDA. The same metrics tables record about 5.81 seconds for ARIMA, 0.70 for Prophet, 9.20 for Random Forest and 2.56 for XGBoost. These are the original timed code sections, with different search/training work; hardware specifications and full execution conditions are not sufficiently controlled for a CPU/GPU speedup claim. See the exact [deep model summaries](tables/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_deep_learning_model_summary.csv) and [all archived tables](historical_tables.md).

## Evidence catalogue

- [All 45 historical tables](historical_tables.md), including every baseline and enhanced variant.
- [All 55 historical figures](historical_figures.md), with snapshot context and interpretive captions.
- [Artifact manifest](tables/artifact_manifest.csv): source and public SHA-256 values; numeric data preserved; one phase-label column translated; image metadata removed without changing visible pixels.
- [Archive arithmetic check](tables/archive_error_checks.csv): all 60 model/split rows, actual date windows and sample counts; maximum MAE difference `1.07e-14`, maximum MSE difference `2.28e-13`.
- [Current code and synthetic E2E verification](validation.md).

The arithmetic check used archived predictions; row-level prediction exports and raw market snapshots are not distributed. Aggregate tables and displayed diagnostics provide the experiment record. Re-downloading Yahoo data cannot promise byte-identical reconstruction of those snapshots. The complete pipeline can also be exercised with the independent synthetic fixture described in [experiments](../experiments/README.md).

## What remains open

The next scientific comparison would freeze a common input snapshot, equalize forecast origin/horizon and tuning budgets, retain persistence, and lock ensemble rules before testing unseen future windows. Multiple seeds and a time-dependence-aware uncertainty analysis are also absent. Relative input representations, regularized conditional-risk optimization, externally timestamped event/text information, and efficient expert execution remain open design questions.
