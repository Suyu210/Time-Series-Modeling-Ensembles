# Historical figure catalogue

These 55 figures retain the complete diagnostic families of the archived experiments. They are historical observations, not new training results. Figure text retains the original phase identifiers to match the code. See [interpretation and limitations](README.md) before comparing scores.

All NVDA test curves cover **2026-05-05–2026-06-30 (39 target dates)**. Validation summaries cover **2026-03-12–2026-05-04 (37 targets)**. Training curves use the corresponding training/validation windows below. Dates are snapshot metadata, not a claim of current market conditions.

- One-year snapshot: 176/37/39 train/validation/test rows.
- Five-year snapshot: 1178/37/39 rows, with the same split dates but a different final-day close.
- `nvda_5y_price_target`: five-year deep price-target control.
- `nvda_5y_enhanced`: five-year history; deep networks use log-return targets.
- P2 forecasts a block; P3/P4 consume observed daily history. P5 mixes these experts.
- P5 enhanced fusion is retrospective: test-derived summaries influenced routing. Its strategy plots are not independent investment-performance evidence.
- Sample-expansion P4 plots also change the target; they do not isolate training-history length.

## Figure index

### phase 02 statistical models/nvda 5y enhanced/NVDA phase 02 actual vs predicted.png

**Dataset:** `nvda_5y_enhanced`. Observed and predicted close (USD); inspect level bias and lag, subject to the protocol caveats above.

![NVDA phase 02 actual vs predicted](figures/historical/phase_02_statistical_models/nvda_5y_enhanced/NVDA_phase_02_actual_vs_predicted.png)

### phase 02 statistical models/nvda 5y enhanced/NVDA phase 02 arima order search.png

**Dataset:** `nvda_5y_enhanced`. Archived diagnostic result; interpret with its named axes and the split/protocol conditions above.

![NVDA phase 02 arima order search](figures/historical/phase_02_statistical_models/nvda_5y_enhanced/NVDA_phase_02_arima_order_search.png)

### phase 02 statistical models/nvda 5y enhanced/NVDA phase 02 metric comparison.png

**Dataset:** `nvda_5y_enhanced`. Error/fit or directional metrics for the indicated snapshot; metric winners need not agree.

![NVDA phase 02 metric comparison](figures/historical/phase_02_statistical_models/nvda_5y_enhanced/NVDA_phase_02_metric_comparison.png)

### phase 02 statistical models/nvda 5y enhanced/NVDA phase 02 prophet components.png

**Dataset:** `nvda_5y_enhanced`. Additive Prophet trend/weekly components; no independently supplied holiday or event effects.

![NVDA phase 02 prophet components](figures/historical/phase_02_statistical_models/nvda_5y_enhanced/NVDA_phase_02_prophet_components.png)

### phase 02 statistical models/nvda 5y enhanced/NVDA phase 02 residuals.png

**Dataset:** `nvda_5y_enhanced`. Prediction errors (USD); inspect systematic underprediction rather than only average fit.

![NVDA phase 02 residuals](figures/historical/phase_02_statistical_models/nvda_5y_enhanced/NVDA_phase_02_residuals.png)

### phase 02 statistical models/NVDA phase 02 actual vs predicted.png

**Dataset:** `nvda_1y_baseline`. Observed and predicted close (USD); inspect level bias and lag, subject to the protocol caveats above.

![NVDA phase 02 actual vs predicted](figures/historical/phase_02_statistical_models/NVDA_phase_02_actual_vs_predicted.png)

### phase 02 statistical models/NVDA phase 02 arima order search.png

**Dataset:** `nvda_1y_baseline`. Archived diagnostic result; interpret with its named axes and the split/protocol conditions above.

![NVDA phase 02 arima order search](figures/historical/phase_02_statistical_models/NVDA_phase_02_arima_order_search.png)

### phase 02 statistical models/NVDA phase 02 metric comparison.png

**Dataset:** `nvda_1y_baseline`. Error/fit or directional metrics for the indicated snapshot; metric winners need not agree.

![NVDA phase 02 metric comparison](figures/historical/phase_02_statistical_models/NVDA_phase_02_metric_comparison.png)

### phase 02 statistical models/NVDA phase 02 prophet components.png

**Dataset:** `nvda_1y_baseline`. Additive Prophet trend/weekly components; no independently supplied holiday or event effects.

![NVDA phase 02 prophet components](figures/historical/phase_02_statistical_models/NVDA_phase_02_prophet_components.png)

### phase 02 statistical models/NVDA phase 02 residuals.png

**Dataset:** `nvda_1y_baseline`. Prediction errors (USD); inspect systematic underprediction rather than only average fit.

![NVDA phase 02 residuals](figures/historical/phase_02_statistical_models/NVDA_phase_02_residuals.png)

### phase 03 machine learning/nvda 5y enhanced/NVDA phase 03 actual vs predicted.png

**Dataset:** `nvda_5y_enhanced`. Observed and predicted close (USD); inspect level bias and lag, subject to the protocol caveats above.

![NVDA phase 03 actual vs predicted](figures/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_phase_03_actual_vs_predicted.png)

### phase 03 machine learning/nvda 5y enhanced/NVDA phase 03 feature importance.png

**Dataset:** `nvda_5y_enhanced`. Model feature-importance diagnostic; association and model use do not establish causality.

![NVDA phase 03 feature importance](figures/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_phase_03_feature_importance.png)

### phase 03 machine learning/nvda 5y enhanced/NVDA phase 03 metric comparison.png

**Dataset:** `nvda_5y_enhanced`. Error/fit or directional metrics for the indicated snapshot; metric winners need not agree.

![NVDA phase 03 metric comparison](figures/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_phase_03_metric_comparison.png)

### phase 03 machine learning/nvda 5y enhanced/NVDA phase 03 pca explained variance.png

**Dataset:** `nvda_5y_enhanced`. Train-fitted PCA variance diagnostic; the tree models still use the original standardized features.

![NVDA phase 03 pca explained variance](figures/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_phase_03_pca_explained_variance.png)

### phase 03 machine learning/nvda 5y enhanced/NVDA phase 03 residuals.png

**Dataset:** `nvda_5y_enhanced`. Prediction errors (USD); inspect systematic underprediction rather than only average fit.

![NVDA phase 03 residuals](figures/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_phase_03_residuals.png)

### phase 03 machine learning/NVDA phase 03 actual vs predicted.png

**Dataset:** `nvda_1y_baseline`. Observed and predicted close (USD); inspect level bias and lag, subject to the protocol caveats above.

![NVDA phase 03 actual vs predicted](figures/historical/phase_03_machine_learning/NVDA_phase_03_actual_vs_predicted.png)

### phase 03 machine learning/NVDA phase 03 feature importance.png

**Dataset:** `nvda_1y_baseline`. Model feature-importance diagnostic; association and model use do not establish causality.

![NVDA phase 03 feature importance](figures/historical/phase_03_machine_learning/NVDA_phase_03_feature_importance.png)

### phase 03 machine learning/NVDA phase 03 metric comparison.png

**Dataset:** `nvda_1y_baseline`. Error/fit or directional metrics for the indicated snapshot; metric winners need not agree.

![NVDA phase 03 metric comparison](figures/historical/phase_03_machine_learning/NVDA_phase_03_metric_comparison.png)

### phase 03 machine learning/NVDA phase 03 pca explained variance.png

**Dataset:** `nvda_1y_baseline`. Train-fitted PCA variance diagnostic; the tree models still use the original standardized features.

![NVDA phase 03 pca explained variance](figures/historical/phase_03_machine_learning/NVDA_phase_03_pca_explained_variance.png)

### phase 03 machine learning/NVDA phase 03 residuals.png

**Dataset:** `nvda_1y_baseline`. Prediction errors (USD); inspect systematic underprediction rather than only average fit.

![NVDA phase 03 residuals](figures/historical/phase_03_machine_learning/NVDA_phase_03_residuals.png)

### phase 04 deep learning/nvda 5y enhanced/NVDA phase 04 actual vs predicted.png

**Dataset:** `nvda_5y_enhanced`. Observed and predicted close (USD); inspect level bias and lag, subject to the protocol caveats above.

![NVDA phase 04 actual vs predicted](figures/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_phase_04_actual_vs_predicted.png)

### phase 04 deep learning/nvda 5y enhanced/NVDA phase 04 lag sensitivity.png

**Dataset:** `nvda_5y_enhanced`. Zeroing one standardized sequence step measures prediction sensitivity; not a causal effect or attention attribution.

![NVDA phase 04 lag sensitivity](figures/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_phase_04_lag_sensitivity.png)

### phase 04 deep learning/nvda 5y enhanced/NVDA phase 04 metric comparison.png

**Dataset:** `nvda_5y_enhanced`. Error/fit or directional metrics for the indicated snapshot; metric winners need not agree.

![NVDA phase 04 metric comparison](figures/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_phase_04_metric_comparison.png)

### phase 04 deep learning/nvda 5y enhanced/NVDA phase 04 residuals.png

**Dataset:** `nvda_5y_enhanced`. Prediction errors (USD); inspect systematic underprediction rather than only average fit.

![NVDA phase 04 residuals](figures/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_phase_04_residuals.png)

### phase 04 deep learning/nvda 5y enhanced/NVDA phase 04 target mode comparison.png

**Dataset:** `nvda_5y_enhanced`. Five-year price vs log-return targets; inspect representation changes under the same historical snapshot.

![NVDA phase 04 target mode comparison](figures/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_phase_04_target_mode_comparison.png)

### phase 04 deep learning/nvda 5y enhanced/NVDA phase 04 training curves.png

**Dataset:** `nvda_5y_enhanced`. Training and validation loss by epoch; inspect optimization and early stopping, with target-specific loss scales.

![NVDA phase 04 training curves](figures/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_phase_04_training_curves.png)

### phase 04 deep learning/nvda 5y price target/NVDA phase 04 actual vs predicted.png

**Dataset:** `nvda_5y_price_target`. Observed and predicted close (USD); inspect level bias and lag, subject to the protocol caveats above.

![NVDA phase 04 actual vs predicted](figures/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_phase_04_actual_vs_predicted.png)

### phase 04 deep learning/nvda 5y price target/NVDA phase 04 lag sensitivity.png

**Dataset:** `nvda_5y_price_target`. Zeroing one standardized sequence step measures prediction sensitivity; not a causal effect or attention attribution.

![NVDA phase 04 lag sensitivity](figures/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_phase_04_lag_sensitivity.png)

### phase 04 deep learning/nvda 5y price target/NVDA phase 04 metric comparison.png

**Dataset:** `nvda_5y_price_target`. Error/fit or directional metrics for the indicated snapshot; metric winners need not agree.

![NVDA phase 04 metric comparison](figures/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_phase_04_metric_comparison.png)

### phase 04 deep learning/nvda 5y price target/NVDA phase 04 residuals.png

**Dataset:** `nvda_5y_price_target`. Prediction errors (USD); inspect systematic underprediction rather than only average fit.

![NVDA phase 04 residuals](figures/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_phase_04_residuals.png)

### phase 04 deep learning/nvda 5y price target/NVDA phase 04 training curves.png

**Dataset:** `nvda_5y_price_target`. Training and validation loss by epoch; inspect optimization and early stopping, with target-specific loss scales.

![NVDA phase 04 training curves](figures/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_phase_04_training_curves.png)

### phase 04 deep learning/NVDA phase 04 actual vs predicted.png

**Dataset:** `nvda_1y_baseline`. Observed and predicted close (USD); inspect level bias and lag, subject to the protocol caveats above.

![NVDA phase 04 actual vs predicted](figures/historical/phase_04_deep_learning/NVDA_phase_04_actual_vs_predicted.png)

### phase 04 deep learning/NVDA phase 04 lag sensitivity.png

**Dataset:** `nvda_1y_baseline`. Zeroing one standardized sequence step measures prediction sensitivity; not a causal effect or attention attribution.

![NVDA phase 04 lag sensitivity](figures/historical/phase_04_deep_learning/NVDA_phase_04_lag_sensitivity.png)

### phase 04 deep learning/NVDA phase 04 metric comparison.png

**Dataset:** `nvda_1y_baseline`. Error/fit or directional metrics for the indicated snapshot; metric winners need not agree.

![NVDA phase 04 metric comparison](figures/historical/phase_04_deep_learning/NVDA_phase_04_metric_comparison.png)

### phase 04 deep learning/NVDA phase 04 residuals.png

**Dataset:** `nvda_1y_baseline`. Prediction errors (USD); inspect systematic underprediction rather than only average fit.

![NVDA phase 04 residuals](figures/historical/phase_04_deep_learning/NVDA_phase_04_residuals.png)

### phase 04 deep learning/NVDA phase 04 training curves.png

**Dataset:** `nvda_1y_baseline`. Training and validation loss by epoch; inspect optimization and early stopping, with target-specific loss scales.

![NVDA phase 04 training curves](figures/historical/phase_04_deep_learning/NVDA_phase_04_training_curves.png)

### phase 05 comparison fusion/nvda 5y enhanced/NVDA phase 05 actual vs fusion.png

**Dataset:** `nvda_5y_enhanced`. Observed and predicted close (USD); inspect level bias and lag, subject to the protocol caveats above.

![NVDA phase 05 actual vs fusion](figures/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_phase_05_actual_vs_fusion.png)

### phase 05 comparison fusion/nvda 5y enhanced/NVDA phase 05 bias underprediction.png

**Dataset:** `nvda_5y_enhanced`. Signed-error and underprediction diagnostics; positive mean error denotes actual minus predicted.

![NVDA phase 05 bias underprediction](figures/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_phase_05_bias_underprediction.png)

### phase 05 comparison fusion/nvda 5y enhanced/NVDA phase 05 dispersion vs error.png

**Dataset:** `nvda_5y_enhanced`. Archived diagnostic result; interpret with its named axes and the split/protocol conditions above.

![NVDA phase 05 dispersion vs error](figures/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_phase_05_dispersion_vs_error.png)

### phase 05 comparison fusion/nvda 5y enhanced/NVDA phase 05 fusion weights.png

**Dataset:** `nvda_5y_enhanced`. Retrospective expert allocation; weights sum to one but are not calibrated probabilities of correctness.

![NVDA phase 05 fusion weights](figures/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_phase_05_fusion_weights.png)

### phase 05 comparison fusion/nvda 5y enhanced/NVDA phase 05 metric comparison.png

**Dataset:** `nvda_5y_enhanced`. Error/fit or directional metrics for the indicated snapshot; metric winners need not agree.

![NVDA phase 05 metric comparison](figures/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_phase_05_metric_comparison.png)

### phase 05 comparison fusion/nvda 5y enhanced/NVDA phase 05 scenario stability.png

**Dataset:** `nvda_5y_enhanced`. Heuristic scenario scores or membership; confidence is not a calibrated probability.

![NVDA phase 05 scenario stability](figures/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_phase_05_scenario_stability.png)

### phase 05 comparison fusion/nvda 5y enhanced/NVDA phase 05 strategy metric comparison.png

**Dataset:** `nvda_5y_enhanced`. Frictionless close-to-close long/cash simulation; excludes costs, executable order timing, and risk controls.

![NVDA phase 05 strategy metric comparison](figures/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_phase_05_strategy_metric_comparison.png)

### phase 05 comparison fusion/NVDA phase 05 actual vs fusion.png

**Dataset:** `nvda_1y_baseline`. Observed and predicted close (USD); inspect level bias and lag, subject to the protocol caveats above.

![NVDA phase 05 actual vs fusion](figures/historical/phase_05_comparison_fusion/NVDA_phase_05_actual_vs_fusion.png)

### phase 05 comparison fusion/NVDA phase 05 bias underprediction.png

**Dataset:** `nvda_1y_baseline`. Signed-error and underprediction diagnostics; positive mean error denotes actual minus predicted.

![NVDA phase 05 bias underprediction](figures/historical/phase_05_comparison_fusion/NVDA_phase_05_bias_underprediction.png)

### phase 05 comparison fusion/NVDA phase 05 dispersion vs error.png

**Dataset:** `nvda_1y_baseline`. Archived diagnostic result; interpret with its named axes and the split/protocol conditions above.

![NVDA phase 05 dispersion vs error](figures/historical/phase_05_comparison_fusion/NVDA_phase_05_dispersion_vs_error.png)

### phase 05 comparison fusion/NVDA phase 05 fusion weights.png

**Dataset:** `nvda_1y_baseline`. Retrospective expert allocation; weights sum to one but are not calibrated probabilities of correctness.

![NVDA phase 05 fusion weights](figures/historical/phase_05_comparison_fusion/NVDA_phase_05_fusion_weights.png)

### phase 05 comparison fusion/NVDA phase 05 metric comparison.png

**Dataset:** `nvda_1y_baseline`. Error/fit or directional metrics for the indicated snapshot; metric winners need not agree.

![NVDA phase 05 metric comparison](figures/historical/phase_05_comparison_fusion/NVDA_phase_05_metric_comparison.png)

### phase 05 comparison fusion/NVDA phase 05 scenario stability.png

**Dataset:** `nvda_1y_baseline`. Heuristic scenario scores or membership; confidence is not a calibrated probability.

![NVDA phase 05 scenario stability](figures/historical/phase_05_comparison_fusion/NVDA_phase_05_scenario_stability.png)

### sample enhancement/NVDA 5y enhanced all models predictions.png

**Dataset:** `nvda_5y_enhanced`. Archived diagnostic result; interpret with its named axes and the split/protocol conditions above.

![NVDA 5y enhanced all models predictions](figures/historical/sample_enhancement/NVDA_5y_enhanced_all_models_predictions.png)

### sample enhancement/NVDA 5y enhanced predictions by phase.png

**Dataset:** `nvda_5y_enhanced`. Archived diagnostic result; interpret with its named axes and the split/protocol conditions above.

![NVDA 5y enhanced predictions by phase](figures/historical/sample_enhancement/NVDA_5y_enhanced_predictions_by_phase.png)

### sample enhancement/NVDA sample enhancement absolute error.png

**Dataset:** `cross_snapshot_1y_vs_5y`. Archived diagnostic result; interpret with its named axes and the split/protocol conditions above.

![NVDA sample enhancement absolute error](figures/historical/sample_enhancement/NVDA_sample_enhancement_absolute_error.png)

### sample enhancement/NVDA sample enhancement bias underprediction.png

**Dataset:** `cross_snapshot_1y_vs_5y`. Signed-error and underprediction diagnostics; positive mean error denotes actual minus predicted.

![NVDA sample enhancement bias underprediction](figures/historical/sample_enhancement/NVDA_sample_enhancement_bias_underprediction.png)

### sample enhancement/NVDA sample enhancement error change pct.png

**Dataset:** `cross_snapshot_1y_vs_5y`. Relative error change (5y minus 1y divided by 1y); snapshot and deep-target differences confound attribution.

![NVDA sample enhancement error change pct](figures/historical/sample_enhancement/NVDA_sample_enhancement_error_change_pct.png)

### sample enhancement/NVDA sample enhancement runtime cost.png

**Dataset:** `cross_snapshot_1y_vs_5y`. Recorded runtime for the archived environment; not a controlled hardware benchmark.

![NVDA sample enhancement runtime cost](figures/historical/sample_enhancement/NVDA_sample_enhancement_runtime_cost.png)
