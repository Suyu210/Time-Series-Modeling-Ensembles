# Research scope and experiment catalogue

The study starts with six forecasting methods, then follows three sources of variation: how much history they see, what they predict, and how their predictions are combined. Reading only the final ranking would miss the direct-price failures, the small gain over persistence, and the different behavior of the ensemble on price error and direction. This catalogue connects the full set of experiments and diagnostics to those questions.

## From daily observations to a model comparison

| Part of the study | Where to read or run it | What is included |
|---|---|---|
| Daily-data access | [Data](../../data/README.md); P1 Yahoo client | Yahoo daily records; AKShare, Tushare, and baostock are not implemented sources |
| Cached source and processed data | [Data](../../data/README.md); P1 pipeline | Local input cache and versioned processed data; a refreshed source response is a new snapshot |
| Cleaning and quality checks | [Data contract](../../data/README.md); P1 cleaning/schema | Dates, duplicates, required numeric fields, quality summaries |
| Historical technical features | [Methods](../03_methods.md); P1 indicators | Return, MA, volatility, RSI, Bollinger, MACD; no future filling |
| Chronological split and extended history | [Evaluation](../04_evaluation.md); P1 splitting | One-year and five-year variants with common evaluation dates, including the recorded truth mismatch |
| ARIMA and order selection | [Methods](../03_methods.md); P2 models | ADF, finite grid, validation-MSE selection, order-search diagnostics |
| Prophet | [Methods](../03_methods.md); P2 models | Trend/weekly components and a separately labeled additive fallback |
| XGBoost and Random Forest | [Methods](../03_methods.md); P3 models | Parameter searches, feature importance, metrics and failure analysis |
| PCA feature-space diagnostic | [Methods](../03_methods.md); P3 models | Training-only scaling and explained variance; not default model input |
| LSTM and Transformer encoder | [Methods](../03_methods.md); P4 data/models | Windowed regression, loss histories, validation checkpoint selection, lag perturbation |
| Target change | [Formulation](../02_formulation.md); P4 target comparison | One-year price, five-year price control, and five-year log-return variants retained |
| Common metrics | [Evaluation](../04_evaluation.md); P2–P5 evaluation | MSE, MAE, RMSE where available, R², bias, direction, long/cash and Sharpe; forecast protocols differ by family |
| Stability analysis | [Evaluation](../04_evaluation.md); stage stability tables | Up-or-flat/down days, selected price intervals, and rule-defined scenarios; no external bull/bear labels |
| Static and scenario fusion | [Methods](../03_methods.md); P5 fusion | Both variants, including historical test-informed profiles and the validation-only default |
| Figures and display | [Results and figure index](../../reports/README.md); P2–P6 visualization/reporting | Prediction, error, search, components, importance, PCA, learning, sensitivity, weights, stability, runtime |
| Explanations and reproducibility | [Problem](../01_problem.md), [formulation](../02_formulation.md), [methods](../03_methods.md), [evaluation](../04_evaluation.md), [experiments](../../experiments/README.md) | Mathematical assumptions, source code, recorded outputs, run commands, and limits of interpretation |

The executable dependencies follow the same order. P1 constructs the data and chronological splits; P2–P4 produce expert predictions; P5 aligns and combines them. P6 reads those saved outputs to generate the research report, presentation notes, reproduction guide, result index, and HTML overview. It reports the preceding calculations without retraining the models.

## The experiments, including the unsuccessful variants

The [table catalogue](../../reports/historical_tables.md) and [figure catalogue](../../reports/historical_figures.md) list the individual results, with interpretation in [results](../../reports/README.md). Paths below are relative to [reports/tables/historical](../../reports/tables/historical/). Each family also has figures showing its predictions and diagnostics.

| Family | Table directory | Substantive evidence retained |
|---|---|---|
| Statistical models, one year | `phase_02_statistical_models/` | Errors/strategy metrics, up/down stability, all ARIMA order candidates; prediction, residual, and Prophet-component figures |
| Statistical models, five years | `phase_02_statistical_models/nvda_5y_enhanced/` | Same output types for extended history |
| Tree models, one year | `phase_03_machine_learning/` | RF/XGBoost metrics and stability, search, importance, PCA explained variance |
| Tree models, five years | `phase_03_machine_learning/nvda_5y_enhanced/` | Same output types, including RF's slight deterioration |
| Deep models, one-year price | `phase_04_deep_learning/` | Poor high-price predictions, training curves, model/device summaries, lag diagnostics and stability |
| Deep models, five-year price | `phase_04_deep_learning/nvda_5y_price_target/` | Direct-target control and its complete diagnostics |
| Deep models, five-year log return | `phase_04_deep_learning/nvda_5y_enhanced/` | Return-target predictions, comparison figure, training/model/lag/stability outputs |
| Fusion, one year | `phase_05_comparison_fusion/` | Initial static/enhanced variants and their limitations, aggregate metrics and routing/stability summaries |
| Fusion, five years | `phase_05_comparison_fusion/nvda_5y_enhanced/` | Final retrospective comparison, calibration weights/profiles, scenario and bias evidence |
| Sample expansion | `sample_enhancement/` | Split counts, six-model error/bias/runtime comparison; P4 target confounding retained |
| Daily no-change reference | [Results](../../reports/README.md) | Same-final-window MAE 4.5767 and MSE 32.6054, versus deep return-target models |

The experiment inputs also have [data-quality counts](../../reports/tables/historical_data_quality.csv), [indicator warm-up counts](../../reports/tables/historical_feature_warmup.csv), [ADF statistics](../../reports/tables/historical_adf_diagnostics.csv), and [target-scaler values](../../reports/tables/historical_target_scalers.csv). Together they connect the model scores to the data checks, stationarity diagnostic, and target normalization used in those runs.

The P3 bias analysis also distinguishes a post hoc high-price interval, 2026-05-06–2026-06-18, from a pullback interval, 2026-06-22–2026-06-30, and compares training/evaluation price support. This is descriptive failure analysis, not an independently defined regime test. The final P5 rule assigns 36 of 39 test days to high volatility and 3 to pullback/rebound; such small, imbalanced subgroups do not establish broad regime stability.

The one-year deep price model MAEs (LSTM 23.6100, Transformer 19.6389) and one-year fusion MAEs (static 14.6261, enhanced 12.1584) show where the comparison started. Later configurations reduce those errors, but also change the questions needed to interpret them. These scores belong to the recorded data and configurations; refreshed data or changed dependencies may produce different values.

## Questions the current experiments leave open

| Direction | What remains to be tested or implemented |
|---|---|
| ACF/PACF-guided ARIMA and `auto_arima` | Replaced by ADF plus a bounded validation grid. No ACF/PACF analysis or automatic-order package is implemented. |
| Real holiday/earnings effects in Prophet | No holiday/event table is provided. Weekly seasonality does not satisfy this capability. |
| Multi-layer LSTM | Layer count is configurable, but the recorded baseline is one layer. Availability of a parameter is not a multilayer experiment. |
| Multi-day forecasting or a classification head | The neural/tree task is next-day regression. Direction is derived from its price output; no separate direction classifier or multi-horizon neural study is present. P2 block forecasts do not provide an equal-protocol multi-horizon comparison across all models. |
| L2/dropout regularization study | Transformer dropout 0.1 is used; the default one-layer LSTM has dropout 0. Adam uses no explicit L2/weight-decay setting. There is no systematic regularization sweep. |
| PCA/KPCA as reduced forecasting input | PCA diagnostics are implemented; neither PCA nor KPCA is evaluated as the default feature transformation for a forecasting model. |
| LLM-based forecasting/explanation | No independent LLM predictor or live LLM analysis component is implemented. The numerical Transformer encoder and deterministic report generator do not fill that role. |
| External bull/bear regimes, calendar events, shocks | No external labels or event study. Current up/down and heuristic scenario partitions are narrower proxies. |
| Stacking, learned gating, clustering/HMM regimes, time-series foundation models | [Alternatives considered](../03_methods.md#alternatives-considered-for-fusion), with sources and design tradeoffs. The rule-based router keeps calibration inspectable on a small sample; these alternatives have no reported implementation comparison. |
| Sparse/Top-K expert inference and serving | P5 reads a complete saved prediction matrix and can choose a model subset. It does not schedule only the needed models before inference, run an online service, guarantee an SLA, or measure a production caching architecture. |
| Conditional covariance optimization and shrinkage routing | Mathematical proposals only; see [interpretive extensions](interpretive_extensions.md). |
| Multi-stock, multi-window, multi-seed confirmation | Not completed. A single historical stock/window and fixed reported seed do not establish generality. |

## Reproduction, resources, and operating limits

Common data and prediction schemas allow the stages to run independently and the fusion to consume saved forecasts. One dependency declaration and executable entry points support reproduction; schema and alignment tests check that a new component respects the same inputs. The offline route stores data and results locally and requires no online account. Metrics and figures expose errors, model behavior, and runtime alongside the forecasts. [Validation](../../reports/validation.md) records the checks and end-to-end run that have actually been performed.

Training/inference times and deep-model device/epoch/configuration records are available. Structural complexity and the potential roles of CPU/CUDA are discussed in [methods](../03_methods.md). There is no matched CPU/GPU benchmark, measured memory bound, production reliability study, live-data availability guarantee, latency target, security certification, or financial operating-cost estimate.

The generated-data workflow can be run independently. Market-data experiments require a separately acquired input snapshot with its own dates and version, as described in [data](../../data/README.md). This separation makes it possible to test the computation without confusing generated observations with the historical NVDA results.

## Could event information explain the remaining errors?

Daily prices omit potentially relevant events. A proposed extension would first add timestamped structured earnings and macroeconomic events, then extract event features from text, test them in the existing scenario-routing interface, and finally examine a limited set of other stocks. This remains a research direction: none of those experiments has been run.

An eventual test would need information available by the forecast origin, explicit publication timestamps and revision handling, and a price-only control. A language model's extracted interpretation would be a noisy feature requiring evaluation, not verified market fact. More modalities can raise estimation cost and add no useful signal; the ideal information comparison in [the mathematical appendix](interpretive_extensions.md) does not guarantee an implemented model will improve.
