# Scope and evidence map

This map preserves the substantive scope of the original applied study, including partial implementations, unsuccessful variants, diagnostics, and unimplemented proposals. “Implemented” describes available code; “historical” describes archived observations. Current public execution evidence is maintained in [experiments](../../experiments/README.md) and [results](../../reports/README.md), rather than inferred from old completion labels.

## Implemented capabilities

| Original capability | Public explanation and implementation | Evidence and qualification |
|---|---|---|
| Public daily-data access (FR-01) | [Data](../../data/README.md); P1 Yahoo client | One actual source, Yahoo; no AKShare/Tushare/baostock implementation |
| Cached source and processed data (FR-02) | [Data](../../data/README.md); P1 pipeline | Runtime cache stays local; archive does not fix future source responses |
| Cleaning and quality checks (FR-03) | [Data contract](../../data/README.md); P1 cleaning/schema | Dates, duplicates, required numeric fields, quality summaries |
| Historical technical features (FR-04) | [Methods](../03_methods.md); P1 indicators | Return, MA, volatility, RSI, Bollinger, MACD; no future filling |
| Chronological split and extended history (FR-05) | [Evaluation](../04_evaluation.md); P1 splitting | One-year and five-year variants with common evaluation dates; truth mismatch disclosed |
| ARIMA and order selection (FR-06) | [Methods](../03_methods.md); P2 models | ADF, finite grid, validation-MSE selection, order-search diagnostics |
| Prophet (FR-07) | [Methods](../03_methods.md); P2 models | Trend/weekly components and explicitly named additive fallback |
| XGBoost and Random Forest (FR-08/09) | [Methods](../03_methods.md); P3 models | Parameter searches, feature importance, metrics and failure analysis |
| PCA feature-space diagnostic | [Methods](../03_methods.md); P3 models | Training-only scaling and explained variance; not default model input |
| LSTM and Transformer encoder (FR-10/11) | [Methods](../03_methods.md); P4 data/models | Windowed regression, loss histories, validation checkpoint selection, lag perturbation |
| Target change | [Formulation](../02_formulation.md); P4 target comparison | One-year price, five-year price control, and five-year log-return variants retained |
| Common metrics (FR-12) | [Evaluation](../04_evaluation.md); P2–P5 evaluation | MSE, MAE, RMSE where available, R², bias, direction, long/cash and Sharpe; mixed forecast protocols |
| Stability analysis (FR-13) | [Evaluation](../04_evaluation.md); stage stability tables | Up-or-flat/down days, selected price intervals, and rule-defined scenarios; no external bull/bear truth |
| Static and scenario fusion (FR-14) | [Methods](../03_methods.md); P5 fusion | Both variants retained; historical test-informed profiles separated from public validation-only default |
| Figures and display (FR-15/18) | [Results and figure index](../../reports/README.md); P2–P6 visualization/reporting | Prediction, error, search, components, importance, PCA, learning, sensitivity, weights, stability, runtime |
| Explanations and reproducibility (FR-16/17) | [Problem](../01_problem.md), [formulation](../02_formulation.md), [methods](../03_methods.md), [evaluation](../04_evaluation.md), [experiments](../../experiments/README.md) | Mathematical assumptions, code paths, actual outputs, and limitations |

P0 establishes the problem and evaluation scope. P1 establishes the data contract; P2–P4 produce expert predictions; P5 aligns and combines them; P6 reads artifacts to generate reports and an HTML overview. P6 adds no forecasting algorithm and does not retrain earlier stages. The public exposition follows the mathematical dependencies while retaining the phase module names for executable compatibility.

## Complete historical experiment families

Detailed inventories are available in the [table catalogue](../../reports/historical_tables.md) and [figure catalogue](../../reports/historical_figures.md), with interpretation in [results](../../reports/README.md). The historical table root is [reports/tables/historical](../../reports/tables/historical/); paths below are relative to it. The corresponding figure families preserve the recorded variants rather than replacing them with only the best run.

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

The P3 bias analysis also distinguishes a post hoc high-price interval, 2026-05-06–2026-06-18, from a pullback interval, 2026-06-22–2026-06-30, and compares training/evaluation price support. This is descriptive failure analysis, not an independently defined regime test. The final P5 rule assigns 36 of 39 test days to high volatility and 3 to pullback/rebound; such small, imbalanced subgroups do not establish broad regime stability.

The one-year deep price model MAEs (LSTM 23.6100, Transformer 19.6389) and one-year fusion MAEs (static 14.6261, enhanced 12.1584) remain part of the study even though later configurations improve them. Historical scoring does not guarantee that the current default, dependencies, or refreshed market data reproduce these old values bit for bit.

## Original scope that is partial or unimplemented

| Requested or considered direction | Actual status and reason for distinction |
|---|---|
| ACF/PACF-guided ARIMA and `auto_arima` | Replaced by ADF plus a bounded validation grid. No ACF/PACF analysis or automatic-order package is implemented. |
| Real holiday/earnings effects in Prophet | No holiday/event table is provided. Weekly seasonality does not satisfy this capability. |
| Multi-layer LSTM | Layer count is configurable, but the recorded baseline is one layer. Availability of a parameter is not a multilayer experiment. |
| Multi-day forecasting or a classification head | The neural/tree task is next-day regression. Direction is derived from its price output; no separate direction classifier or multi-horizon neural study is present. P2 block forecasts do not provide an equal-protocol multi-horizon comparison across all models. |
| L2/dropout regularization study | Transformer dropout 0.1 is used; the default one-layer LSTM has dropout 0. Adam uses no explicit L2/weight-decay setting. There is no systematic regularization sweep. |
| PCA/KPCA as reduced forecasting input | PCA diagnostics are implemented; neither PCA nor KPCA is evaluated as the default feature transformation for a forecasting model. |
| LLM-based forecasting/explanation | No independent LLM predictor or live LLM analysis component is implemented. The numerical Transformer encoder and deterministic report generator do not fill that role. |
| External bull/bear regimes, calendar events, shocks | No external labels or event study. Current up/down and heuristic scenario partitions are narrower proxies. |
| Stacking, learned gating, clustering/HMM regimes, time-series foundation models | Considered alternatives. The implemented rule-based router keeps calibration inspectable on a small sample; these alternatives have no reported implementation comparison. |
| Sparse/Top-K expert inference and serving | P5 reads a complete saved prediction matrix and can choose a model subset. It does not schedule only the needed models before inference, run an online service, guarantee an SLA, or measure a production caching architecture. |
| Conditional covariance optimization and shrinkage routing | Mathematical proposals only; see [interpretive extensions](interpretive_extensions.md). |
| Multi-stock, multi-window, multi-seed confirmation | Not completed. A single historical stock/window and fixed reported seed do not establish generality. |

## Resource and engineering evidence

The original nonfunctional goals concerned repeatability, extension through common schemas, tests, explanation, local privacy boundaries, complete metrics, and meaningful figures. The public package preserves these responsibilities through one dependency declaration, executable phase entry points, a generated-data route, schema tests, labeled evidence, and linked documentation. Observed verification, rather than a capability checklist, determines which current claims are supported.

Training/inference times and deep-model device/epoch/configuration records are available. Structural complexity and the potential roles of CPU/CUDA are discussed in [methods](../03_methods.md). There is no matched CPU/GPU benchmark, measured memory bound, production reliability study, live-data availability guarantee, latency target, security certification, or financial operating-cost estimate.

Raw downloaded observations, company/personal work records, earlier repository history, and duplicate delivery packages are not public inputs. Public readers can run the synthetic workflow independently and may acquire their own permitted market input. Aggregate historical evidence remains distinguishable from regenerated data. Attribution and licensing cannot be inferred from which files happened to be present in the original workspace.

## Multimodal proposal retained as design only

The original future-work concept follows an information gap: daily prices omit potentially relevant events. Its proposed sequence is to add timestamped structured earnings/macroeconomic events, extract event features from text, test those features in the existing scenario-routing interface, and only then assess a limited set of other stocks. No stage in this sequence is implemented or empirically validated here.

An eventual test would need information available by the forecast origin, explicit publication timestamps and revision handling, and a price-only control. A language model's extracted interpretation would be a noisy feature requiring evaluation, not verified market fact. More modalities can raise estimation cost and add no useful signal; the ideal information comparison in [the mathematical appendix](interpretive_extensions.md) does not guarantee an implemented model will improve.
