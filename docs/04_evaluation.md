# What the experiments can establish

Three comparisons carry the main argument: more history, a different target, and a different way to combine forecasts. Each comparison needs a clear account of what changed and what stayed fixed. The historical NVDA experiments provide the numerical results; a separate generated-data run checks the full calculation from input to report without network access. The generated series tests the software and does not reproduce the market experiment. Run details are in [experiments](../experiments/README.md), with the observed findings in [results](../reports/README.md).

## Data versions and chronological roles

| Historical snapshot | Training dates and processed rows | Validation | Test |
|---|---|---|---|
| One-year baseline | 2025-06-30–2026-03-11; 176 rows | 2026-03-12–2026-05-04; 37 rows | 2026-05-05–2026-06-30; 39 rows |
| `nvda_5y_enhanced` | 2021-07-01–2026-03-11; 1,178 rows | Same 37 dates | Same 39 dates |

The one-year split uses approximately 70/15/15% of chronologically ordered processed rows. The five-year run reuses the baseline validation/test date windows and extends training backward. Processed-row counts are not effective training-sample counts: technical-indicator warm-up and the 20-day window reduce the usable tabular/sequence rows.

The intent was a fixed evaluation window, but fixed dates did not ensure identical snapshots. At 2026-06-30, the recorded close is 197.48 in the one-year snapshot and 200.09 in the five-year snapshot. The archive does not establish the reason for this difference. Consequently, the one-year/five-year score changes are not a pure sample-size experiment. A fresh download cannot be assumed to restore either frozen snapshot. See [data provenance](../data/README.md).

## Forecast origin matters as much as target date

| Model family | Validation rule | Test rule | Information-protocol label |
|---|---|---|---|
| ARIMA | Train on the training block; forecast the full validation block | Refit train+validation; forecast the full test block with no daily observation update | `split_block_forecast` |
| Prophet | Same two block fits | Same block forecast structure | `split_block_forecast` |
| Random Forest / XGBoost | Select by validation MSE using daily prior-day features | Refit train+validation; predict each next day using observed history through the prior day | `rolling_observed_history_one_step` |
| LSTM / Transformer | Train on training windows; select checkpoint by validation loss | Use selected checkpoint and daily observed-history windows; no train+validation refit | `rolling_observed_history_one_step` |
| Static / enhanced fusion | Calibrate from validation expert outputs | Combine block and daily forecasts with common target dates | `mixed_block_and_rolling` |

In particular, the `previous_close` used to score a statistical prediction is not proof that the statistical model consumed that observation. It is an evaluation reference. A common 39-row test table supports a comparison of the *implemented forecasting procedures*, not a controlled ranking of model families with equal information. Rolling forecasting origins are described in [Hyndman and Athanasopoulos, *Time series cross-validation*](https://otexts.com/fpp3/tscv.html).

## Questions, controls, and archived answers

| Question | Available comparison | What it can identify | Remaining confounding |
|---|---|---|---|
| Does longer history help? | One-year versus five-year tables for all six models | How the recorded procedures changed | Snapshot mismatch; P4 target also changes in the headline sample comparison |
| Does changing the deep target help? | Five-year price-target control versus five-year return-target run | Effect of target/reconstruction choice in these configurations | One split and one reported seed; target scale, loss, and anchoring change together |
| Is there value beyond keeping today's price? | Daily no-change versus reconstructed LSTM/Transformer on the final 39 dates | Size of observed incremental error difference | No uncertainty estimate or independent future confirmation |
| Does routing improve static combination? | Inverse-MAE baseline versus archived enhanced rule | Historical development behavior and tradeoffs | Enhanced profiles use summaries of the same test labels |
| Does one model family outperform another? | Six-model aggregate and subgroup tables | Ranking of configurations/protocols on this archive | Unequal forecast information, selection budgets, and refitting procedures |

The sample-enhancement headline combines one-year **price-target** P4 results with five-year **log-return-target** P4 results. Its approximately 81%/77% LSTM/Transformer MAE changes must not be attributed solely to more training history. A separate five-year direct-price control is retained in the [historical target table](../reports/tables/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_deep_learning_metrics.csv).

On that five-year control, LSTM MAE is 13.2134 and Transformer MAE is 16.7931. On the final five-year return-target run they are 4.5057 and 4.4754. These large reductions coexist with much smaller increments over daily no-change: the no-change MAE is 4.5767 and MSE is 32.6054. LSTM's MAE is about 1.55% lower but its MSE is slightly higher; Transformer's MAE is about 2.21% lower and MSE about 0.16% lower. These differences have not been shown statistically significant or stable across future windows.

## Calibration integrity

The static fusion weights use validation labels. The archived enhanced model additionally reads one-year/five-year comparison fields including test error change, five-year mean error, and five-year underprediction share. Those fields affect routing on the same test interval. This is indirect test-label leakage even if every day-level scenario feature has a valid prior timestamp.

The final historical enhanced-fusion table is therefore **retrospective development evidence**, including its 25/39 correct directions, 16.27% simplified long/cash return, and 4.5888 annualized sample Sharpe. These figures are not independent out-of-sample estimates. Full archived values remain in the [fusion metric table](../reports/tables/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_fusion_metrics.csv).

The default excludes these test-derived summaries. The retrospective path requires `--profile-mode retrospective_test_informed` and labels its outputs accordingly. The historical tables still describe the test-informed procedure, and the thresholds were developed during that study. A prospective test must fix both calibration inputs and rule design before the evaluation period.

Both static weights and scenario normalization/profile statistics consume the complete validation block. Their validation output scores are calibration diagnostics, not untouched validation forecasts for the ensemble. Claims about the final selection procedure require a subsequent evaluation window that did not influence model choice or routing design.

## Metrics and conventions

For $n$ scored dates, let residual $e_t=P_t-\hat P_t$, last observed close $P_{t-1}$, actual simple return $R_t=P_t/P_{t-1}-1$, and predicted simple return $\hat R_t=\hat P_t/P_{t-1}-1$.

| Metric | Definition and interpretation |
|---|---|
| MAE | $n^{-1}\sum_t\lvert e_t\rvert$, in price units |
| MSE / RMSE | $n^{-1}\sum_te_t^2$ and its square root; sensitive to large errors |
| $R^2$ | $1-\sum_te_t^2/\sum_t(P_t-\bar P)^2$; the denominator uses the evaluation-window mean, not a feasible prior-information forecast |
| Mean / median error | Mean/median of $e_t$; positive means underprediction |
| Underprediction share | Fraction with $e_t\gt 0$ |
| Direction accuracy | Fraction where $(\hat R_t\gt 0)$ equals $(R_t\gt 0)$; zero is grouped with non-up, not treated as a third class |
| Long/cash return | Position $a_t=\mathbf1\{\hat R_t\gt 0\}$, strategy return $s_t=a_tR_t$, cumulative return $\prod_t(1+s_t)-1$ |
| Reported Sharpe | $\sqrt{252}\,\bar s/\mathrm{sd}(s)$, sample standard deviation (`ddof=1`), implicit zero risk-free rate; returns 0 if the standard deviation is exactly zero |

The position rule assumes exposure for the close-to-close interval based on information through the earlier close. It does not simulate order timing, fills, slippage, commissions, financing, position limits, or operational availability. The reported annualization over a 39-day sample is a convention, not evidence of a year of performance. An all-cash result can have nontrivial direction accuracy: the archived Transformer has no positive-return signal and correctly classifies the 21 non-up days, yielding 21/39 without market exposure.

P2–P4 record up-or-flat/down subgroup metrics, using $R_t\ge0$ versus $R_t\lt 0$; this is distinct from the strict-positive direction-scoring convention above. P5 records metrics by its rule-defined primary scenario. Group sizes must accompany these numbers. Neither partition is an independently defined macroeconomic bull/bear cycle, and no labeled earnings/news-event study has been run. Small groups, serial dependence, and common selection data prevent treating their differences as general regime-robustness evidence.

Runtime fields report the time actually measured by the stage, including differing combinations of search, refit, validation inference, and test inference. They are not matched per-prediction latency measurements. [Methods](03_methods.md) gives structural complexity and CPU/GPU limitations.

## Reproducibility and the next experiment

The tests cover schema and chronological splits, backward-looking indicators, next-day sample alignment, training-only scalers, price reconstruction from prior close, metrics, fusion normalization, profile mode, and report production. One regression test changes test-derived comparison statistics and checks that validation-only model profiles, routing weights, and fused predictions stay unchanged. The end-to-end run checks the resulting files, counts, dates, labels, figures, and report links. These checks establish how the software behaves; forecasting comparisons depend on the experiment above.

The historical analyses report a fixed seed for stochastic learners. They leave uncertainty across seeds, dependent-data confidence intervals, matched rolling origins for all six models, and performance on untouched market periods unresolved.

A stronger next experiment would freeze one data snapshot, unify forecast origins/horizons, include naive baselines from the start, and choose all rules using earlier rolling-origin predictions. It would separately vary history length and target representation, then lock the procedure before scoring several subsequent windows with an uncertainty method appropriate for temporal dependence. That experiment is a research proposal and is not included in the completed archive.
