# Historical figure gallery

The 55 figures below follow the experiments from single models to target changes and ensemble diagnostics. All NVDA test curves cover **5 May–30 June 2026 (39 targets)**; validation covers **12 March–4 May 2026 (37 targets)**. [Results](README.md) provide numerical comparisons and [tables](historical_tables.md) provide exact values.

The one-year snapshot has 176/37/39 processed train/validation/test rows; the five-year snapshot has 1178/37/39. These counts precede feature warm-up. Both snapshots use the same split dates, but disagree on the final close. Statistical models forecast a held-out block; trees and sequence models observe daily input history. Those protocol differences remain part of every cross-family comparison.

- [Trend and temporal dependence](#trend-and-temporal-dependence)
- [Nonlinear features and extrapolation](#nonlinear-features-and-extrapolation)
- [Sequence models and target representation](#sequence-models-and-target-representation)
- [Combining expert forecasts](#combining-expert-forecasts)
- [Extending the training history](#extending-the-training-history)

## Trend and temporal dependence

### Observed prices and forecasts — One-year history

Closing price and model predictions in USD. Persistent gaps reveal level bias that an aggregate error score can hide.

![Observed prices and forecasts, One-year history](figures/historical/phase_02_statistical_models/NVDA_phase_02_actual_vs_predicted.png)

### Choosing the ARIMA order — One-year history

Validation errors across the bounded order grid. Order selection uses validation MSE; the ADF result is a separate training diagnostic.

![Choosing the ARIMA order, One-year history](figures/historical/phase_02_statistical_models/NVDA_phase_02_arima_order_search.png)

### Error, fit, and direction — One-year history

Metrics summarize different properties of the same predictions. A low price error need not imply correct daily direction.

![Error, fit, and direction, One-year history](figures/historical/phase_02_statistical_models/NVDA_phase_02_metric_comparison.png)

### Prophet trend and weekly pattern — One-year history

Fitted additive components. The model includes weekly seasonality, with no independently supplied holiday or event effects.

![Prophet trend and weekly pattern, One-year history](figures/historical/phase_02_statistical_models/NVDA_phase_02_prophet_components.png)

### When forecasts miss — One-year history

Residual size and sign show when forecasts lag the observed level; a sustained sign indicates systematic bias.

![When forecasts miss, One-year history](figures/historical/phase_02_statistical_models/NVDA_phase_02_residuals.png)

### Observed prices and forecasts — Five-year history

Closing price and model predictions in USD. Persistent gaps reveal level bias that an aggregate error score can hide.

![Observed prices and forecasts, Five-year history](figures/historical/phase_02_statistical_models/nvda_5y_enhanced/NVDA_phase_02_actual_vs_predicted.png)

### Choosing the ARIMA order — Five-year history

Validation errors across the bounded order grid. Order selection uses validation MSE; the ADF result is a separate training diagnostic.

![Choosing the ARIMA order, Five-year history](figures/historical/phase_02_statistical_models/nvda_5y_enhanced/NVDA_phase_02_arima_order_search.png)

### Error, fit, and direction — Five-year history

Metrics summarize different properties of the same predictions. A low price error need not imply correct daily direction.

![Error, fit, and direction, Five-year history](figures/historical/phase_02_statistical_models/nvda_5y_enhanced/NVDA_phase_02_metric_comparison.png)

### Prophet trend and weekly pattern — Five-year history

Fitted additive components. The model includes weekly seasonality, with no independently supplied holiday or event effects.

![Prophet trend and weekly pattern, Five-year history](figures/historical/phase_02_statistical_models/nvda_5y_enhanced/NVDA_phase_02_prophet_components.png)

### When forecasts miss — Five-year history

Residual size and sign show when forecasts lag the observed level; a sustained sign indicates systematic bias.

![When forecasts miss, Five-year history](figures/historical/phase_02_statistical_models/nvda_5y_enhanced/NVDA_phase_02_residuals.png)

## Nonlinear features and extrapolation

### Observed prices and forecasts — One-year history

Closing price and model predictions in USD. Persistent gaps reveal level bias that an aggregate error score can hide.

![Observed prices and forecasts, One-year history](figures/historical/phase_03_machine_learning/NVDA_phase_03_actual_vs_predicted.png)

### Which inputs the trees use — One-year history

Model-specific importance scores for the supplied features. Correlated price indicators can share importance; the scores are not causal effects.

![Which inputs the trees use, One-year history](figures/historical/phase_03_machine_learning/NVDA_phase_03_feature_importance.png)

### Error, fit, and direction — One-year history

Metrics summarize different properties of the same predictions. A low price error need not imply correct daily direction.

![Error, fit, and direction, One-year history](figures/historical/phase_03_machine_learning/NVDA_phase_03_metric_comparison.png)

### Redundancy in the input features — One-year history

Cumulative variance explained by principal components fitted on training inputs. PCA is diagnostic here; these components were not fed into the forecasting models.

![Redundancy in the input features, One-year history](figures/historical/phase_03_machine_learning/NVDA_phase_03_pca_explained_variance.png)

### When forecasts miss — One-year history

Residual size and sign show when forecasts lag the observed level; a sustained sign indicates systematic bias.

![When forecasts miss, One-year history](figures/historical/phase_03_machine_learning/NVDA_phase_03_residuals.png)

### Observed prices and forecasts — Five-year history

Closing price and model predictions in USD. Persistent gaps reveal level bias that an aggregate error score can hide.

![Observed prices and forecasts, Five-year history](figures/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_phase_03_actual_vs_predicted.png)

### Which inputs the trees use — Five-year history

Model-specific importance scores for the supplied features. Correlated price indicators can share importance; the scores are not causal effects.

![Which inputs the trees use, Five-year history](figures/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_phase_03_feature_importance.png)

### Error, fit, and direction — Five-year history

Metrics summarize different properties of the same predictions. A low price error need not imply correct daily direction.

![Error, fit, and direction, Five-year history](figures/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_phase_03_metric_comparison.png)

### Redundancy in the input features — Five-year history

Cumulative variance explained by principal components fitted on training inputs. PCA is diagnostic here; these components were not fed into the forecasting models.

![Redundancy in the input features, Five-year history](figures/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_phase_03_pca_explained_variance.png)

### When forecasts miss — Five-year history

Residual size and sign show when forecasts lag the observed level; a sustained sign indicates systematic bias.

![When forecasts miss, Five-year history](figures/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_phase_03_residuals.png)

## Sequence models and target representation

### Observed prices and forecasts — One-year history · price target

Closing price and model predictions in USD. Persistent gaps reveal level bias that an aggregate error score can hide.

![Observed prices and forecasts, One-year history · price target](figures/historical/phase_04_deep_learning/NVDA_phase_04_actual_vs_predicted.png)

### Sensitivity to past observations — One-year history · price target

Mean change in predictions after zeroing one standardized time position. This measures response to a perturbation, not causal influence or calibrated uncertainty.

![Sensitivity to past observations, One-year history · price target](figures/historical/phase_04_deep_learning/NVDA_phase_04_lag_sensitivity.png)

### Error, fit, and direction — One-year history · price target

Metrics summarize different properties of the same predictions. A low price error need not imply correct daily direction.

![Error, fit, and direction, One-year history · price target](figures/historical/phase_04_deep_learning/NVDA_phase_04_metric_comparison.png)

### When forecasts miss — One-year history · price target

Residual size and sign show when forecasts lag the observed level; a sustained sign indicates systematic bias.

![When forecasts miss, One-year history · price target](figures/historical/phase_04_deep_learning/NVDA_phase_04_residuals.png)

### Learning and validation loss — One-year history · price target

Loss by epoch for each network. Compare optimization and validation behavior within the recorded target mode; transformed losses are not directly comparable across targets.

![Learning and validation loss, One-year history · price target](figures/historical/phase_04_deep_learning/NVDA_phase_04_training_curves.png)

### Observed prices and forecasts — Five-year history · return target

Closing price and model predictions in USD. Persistent gaps reveal level bias that an aggregate error score can hide.

![Observed prices and forecasts, Five-year history · return target](figures/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_phase_04_actual_vs_predicted.png)

### Sensitivity to past observations — Five-year history · return target

Mean change in predictions after zeroing one standardized time position. This measures response to a perturbation, not causal influence or calibrated uncertainty.

![Sensitivity to past observations, Five-year history · return target](figures/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_phase_04_lag_sensitivity.png)

### Error, fit, and direction — Five-year history · return target

Metrics summarize different properties of the same predictions. A low price error need not imply correct daily direction.

![Error, fit, and direction, Five-year history · return target](figures/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_phase_04_metric_comparison.png)

### When forecasts miss — Five-year history · return target

Residual size and sign show when forecasts lag the observed level; a sustained sign indicates systematic bias.

![When forecasts miss, Five-year history · return target](figures/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_phase_04_residuals.png)

### Price targets versus return targets — Five-year history · return target

Five-year price and log-return configurations share the input snapshot. Restored price error measures the effect of changing representation and training loss together.

![Price targets versus return targets, Five-year history · return target](figures/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_phase_04_target_mode_comparison.png)

### Learning and validation loss — Five-year history · return target

Loss by epoch for each network. Compare optimization and validation behavior within the recorded target mode; transformed losses are not directly comparable across targets.

![Learning and validation loss, Five-year history · return target](figures/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_phase_04_training_curves.png)

### Observed prices and forecasts — Five-year price target

Closing price and model predictions in USD. Persistent gaps reveal level bias that an aggregate error score can hide.

![Observed prices and forecasts, Five-year price target](figures/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_phase_04_actual_vs_predicted.png)

### Sensitivity to past observations — Five-year price target

Mean change in predictions after zeroing one standardized time position. This measures response to a perturbation, not causal influence or calibrated uncertainty.

![Sensitivity to past observations, Five-year price target](figures/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_phase_04_lag_sensitivity.png)

### Error, fit, and direction — Five-year price target

Metrics summarize different properties of the same predictions. A low price error need not imply correct daily direction.

![Error, fit, and direction, Five-year price target](figures/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_phase_04_metric_comparison.png)

### When forecasts miss — Five-year price target

Residual size and sign show when forecasts lag the observed level; a sustained sign indicates systematic bias.

![When forecasts miss, Five-year price target](figures/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_phase_04_residuals.png)

### Learning and validation loss — Five-year price target

Loss by epoch for each network. Compare optimization and validation behavior within the recorded target mode; transformed losses are not directly comparable across targets.

![Learning and validation loss, Five-year price target](figures/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_phase_04_training_curves.png)

## Combining expert forecasts

### Expert combinations against observed price — One-year history

Static and scenario-weighted price predictions. The historical enhanced router used test-derived model summaries, so its score is retrospective.

![Expert combinations against observed price, One-year history](figures/historical/phase_05_comparison_fusion/NVDA_phase_05_actual_vs_fusion.png)

### Bias and underprediction — One-year history

Signed error and the fraction of forecasts below the observed price distinguish systematic low forecasts from balanced errors.

![Bias and underprediction, One-year history](figures/historical/phase_05_comparison_fusion/NVDA_phase_05_bias_underprediction.png)

### Does disagreement track error? — One-year history

Expert disagreement alongside ensemble error. Dispersion is a diagnostic spread, not a calibrated predictive interval.

![Does disagreement track error?, One-year history](figures/historical/phase_05_comparison_fusion/NVDA_phase_05_dispersion_vs_error.png)

### How responsibility moves between experts — One-year history

Static and daily scenario weights describe which forecasts drive the aggregate. Nonzero or sparse weights do not imply that unused models were skipped computationally.

![How responsibility moves between experts, One-year history](figures/historical/phase_05_comparison_fusion/NVDA_phase_05_fusion_weights.png)

### Error, fit, and direction — One-year history

Metrics summarize different properties of the same predictions. A low price error need not imply correct daily direction.

![Error, fit, and direction, One-year history](figures/historical/phase_05_comparison_fusion/NVDA_phase_05_metric_comparison.png)

### Performance within routed scenarios — One-year history

Error by assigned scenario. Labels are heuristic, and sparse or empty groups do not support a general regime-performance claim.

![Performance within routed scenarios, One-year history](figures/historical/phase_05_comparison_fusion/NVDA_phase_05_scenario_stability.png)

### Expert combinations against observed price — Five-year history

Static and scenario-weighted price predictions. The historical enhanced router used test-derived model summaries, so its score is retrospective.

![Expert combinations against observed price, Five-year history](figures/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_phase_05_actual_vs_fusion.png)

### Bias and underprediction — Five-year history

Signed error and the fraction of forecasts below the observed price distinguish systematic low forecasts from balanced errors.

![Bias and underprediction, Five-year history](figures/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_phase_05_bias_underprediction.png)

### Does disagreement track error? — Five-year history

Expert disagreement alongside ensemble error. Dispersion is a diagnostic spread, not a calibrated predictive interval.

![Does disagreement track error?, Five-year history](figures/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_phase_05_dispersion_vs_error.png)

### How responsibility moves between experts — Five-year history

Static and daily scenario weights describe which forecasts drive the aggregate. Nonzero or sparse weights do not imply that unused models were skipped computationally.

![How responsibility moves between experts, Five-year history](figures/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_phase_05_fusion_weights.png)

### Error, fit, and direction — Five-year history

Metrics summarize different properties of the same predictions. A low price error need not imply correct daily direction.

![Error, fit, and direction, Five-year history](figures/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_phase_05_metric_comparison.png)

### Performance within routed scenarios — Five-year history

Error by assigned scenario. Labels are heuristic, and sparse or empty groups do not support a general regime-performance claim.

![Performance within routed scenarios, Five-year history](figures/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_phase_05_scenario_stability.png)

### Frictionless long/cash diagnostics — Five-year history

Direction-based strategy returns and Sharpe ratios omit fees, slippage, and execution constraints. The enhanced router also used test-period summaries.

![Frictionless long/cash diagnostics, Five-year history](figures/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_phase_05_strategy_metric_comparison.png)

## Extending the training history

### All five-year forecasts on one timeline — Five-year history

Statistical block forecasts and rolling one-step forecasts share plotted dates but use different observed information. The deep models use return targets.

![All five-year forecasts on one timeline, Five-year history](figures/historical/sample_enhancement/NVDA_5y_enhanced_all_models_predictions.png)

### Five-year forecasts by model family — Five-year history

Separate panels expose each family's level tracking and lag. The panels retain the original internal phase identifiers.

![Five-year forecasts by model family, Five-year history](figures/historical/sample_enhancement/NVDA_5y_enhanced_predictions_by_phase.png)

### Absolute errors after extending history — History comparison

One-year and five-year scores. The deep-model comparison also changes from price to log return; the two snapshots disagree on their final close.

![Absolute errors after extending history, History comparison](figures/historical/sample_enhancement/NVDA_sample_enhancement_absolute_error.png)

### How bias changes with history — History comparison

Mean signed errors and underprediction frequencies across history variants. Improvements in average level alignment need not improve daily direction.

![How bias changes with history, History comparison](figures/historical/sample_enhancement/NVDA_sample_enhancement_bias_underprediction.png)

### Relative error changes — History comparison

Changes relative to the one-year result. These comparisons combine history, snapshot, and—for the neural models—target changes; they do not isolate sample size.

![Relative error changes, History comparison](figures/historical/sample_enhancement/NVDA_sample_enhancement_error_change_pct.png)

### Recorded computational cost — History comparison

Training and inference timings for the archived configurations. Search budgets, device use, and timed sections differ; this is not a controlled hardware benchmark.

![Recorded computational cost, History comparison](figures/historical/sample_enhancement/NVDA_sample_enhancement_runtime_cost.png)

