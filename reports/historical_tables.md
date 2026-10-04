# Historical table catalogue

All tables below are derived archived outputs; none are newly trained market results. Numeric values are preserved. Fields ending in `_change_pct` store fractional changes. Missing grid-search values can represent failed or inapplicable candidates; they are not silently imputed. Routing tables with test-derived profiles are retained as retrospective diagnostic evidence. See [results and limitations](README.md).

Validation targets: 2026-03-12–2026-05-04 (37); test targets: 2026-05-05–2026-06-30 (39). Training row counts are before warm-up: one-year 176, five-year 1178. Training histories have epoch rows, not target-date rows.

| Dataset | Table | Rows |
|---|---|---:|
| `nvda_5y_enhanced` | [NVDA_arima_order_search.csv](tables/historical/phase_02_statistical_models/nvda_5y_enhanced/NVDA_arima_order_search.csv) | 23 |
| `nvda_5y_enhanced` | [NVDA_statistical_metrics.csv](tables/historical/phase_02_statistical_models/nvda_5y_enhanced/NVDA_statistical_metrics.csv) | 4 |
| `nvda_5y_enhanced` | [NVDA_statistical_stability_metrics.csv](tables/historical/phase_02_statistical_models/nvda_5y_enhanced/NVDA_statistical_stability_metrics.csv) | 8 |
| `nvda_1y_baseline` | [NVDA_arima_order_search.csv](tables/historical/phase_02_statistical_models/NVDA_arima_order_search.csv) | 23 |
| `nvda_1y_baseline` | [NVDA_statistical_metrics.csv](tables/historical/phase_02_statistical_models/NVDA_statistical_metrics.csv) | 4 |
| `nvda_1y_baseline` | [NVDA_statistical_stability_metrics.csv](tables/historical/phase_02_statistical_models/NVDA_statistical_stability_metrics.csv) | 8 |
| `nvda_5y_enhanced` | [NVDA_machine_learning_metrics.csv](tables/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_machine_learning_metrics.csv) | 4 |
| `nvda_5y_enhanced` | [NVDA_machine_learning_stability_metrics.csv](tables/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_machine_learning_stability_metrics.csv) | 8 |
| `nvda_5y_enhanced` | [NVDA_ml_feature_importance.csv](tables/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_ml_feature_importance.csv) | 40 |
| `nvda_5y_enhanced` | [NVDA_ml_model_search.csv](tables/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_ml_model_search.csv) | 16 |
| `nvda_5y_enhanced` | [NVDA_pca_explained_variance.csv](tables/historical/phase_03_machine_learning/nvda_5y_enhanced/NVDA_pca_explained_variance.csv) | 20 |
| `nvda_1y_baseline` | [NVDA_machine_learning_metrics.csv](tables/historical/phase_03_machine_learning/NVDA_machine_learning_metrics.csv) | 4 |
| `nvda_1y_baseline` | [NVDA_machine_learning_stability_metrics.csv](tables/historical/phase_03_machine_learning/NVDA_machine_learning_stability_metrics.csv) | 8 |
| `nvda_1y_baseline` | [NVDA_ml_feature_importance.csv](tables/historical/phase_03_machine_learning/NVDA_ml_feature_importance.csv) | 40 |
| `nvda_1y_baseline` | [NVDA_ml_model_search.csv](tables/historical/phase_03_machine_learning/NVDA_ml_model_search.csv) | 16 |
| `nvda_1y_baseline` | [NVDA_pca_explained_variance.csv](tables/historical/phase_03_machine_learning/NVDA_pca_explained_variance.csv) | 20 |
| `nvda_5y_enhanced` | [NVDA_deep_learning_lag_sensitivity.csv](tables/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_deep_learning_lag_sensitivity.csv) | 40 |
| `nvda_5y_enhanced` | [NVDA_deep_learning_metrics.csv](tables/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_deep_learning_metrics.csv) | 4 |
| `nvda_5y_enhanced` | [NVDA_deep_learning_model_summary.csv](tables/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_deep_learning_model_summary.csv) | 2 |
| `nvda_5y_enhanced` | [NVDA_deep_learning_stability_metrics.csv](tables/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_deep_learning_stability_metrics.csv) | 8 |
| `nvda_5y_enhanced` | [NVDA_deep_learning_training_history.csv](tables/historical/phase_04_deep_learning/nvda_5y_enhanced/NVDA_deep_learning_training_history.csv) | 44 |
| `nvda_5y_price_target` | [NVDA_deep_learning_lag_sensitivity.csv](tables/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_deep_learning_lag_sensitivity.csv) | 40 |
| `nvda_5y_price_target` | [NVDA_deep_learning_metrics.csv](tables/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_deep_learning_metrics.csv) | 4 |
| `nvda_5y_price_target` | [NVDA_deep_learning_model_summary.csv](tables/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_deep_learning_model_summary.csv) | 2 |
| `nvda_5y_price_target` | [NVDA_deep_learning_stability_metrics.csv](tables/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_deep_learning_stability_metrics.csv) | 8 |
| `nvda_5y_price_target` | [NVDA_deep_learning_training_history.csv](tables/historical/phase_04_deep_learning/nvda_5y_price_target/NVDA_deep_learning_training_history.csv) | 104 |
| `nvda_1y_baseline` | [NVDA_deep_learning_lag_sensitivity.csv](tables/historical/phase_04_deep_learning/NVDA_deep_learning_lag_sensitivity.csv) | 40 |
| `nvda_1y_baseline` | [NVDA_deep_learning_metrics.csv](tables/historical/phase_04_deep_learning/NVDA_deep_learning_metrics.csv) | 4 |
| `nvda_1y_baseline` | [NVDA_deep_learning_model_summary.csv](tables/historical/phase_04_deep_learning/NVDA_deep_learning_model_summary.csv) | 2 |
| `nvda_1y_baseline` | [NVDA_deep_learning_stability_metrics.csv](tables/historical/phase_04_deep_learning/NVDA_deep_learning_stability_metrics.csv) | 8 |
| `nvda_1y_baseline` | [NVDA_deep_learning_training_history.csv](tables/historical/phase_04_deep_learning/NVDA_deep_learning_training_history.csv) | 55 |
| `nvda_5y_enhanced` | [NVDA_fusion_base_weights.csv](tables/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_fusion_base_weights.csv) | 6 |
| `nvda_5y_enhanced` | [NVDA_fusion_metrics.csv](tables/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_fusion_metrics.csv) | 16 |
| `nvda_5y_enhanced` | [NVDA_fusion_model_profiles.csv](tables/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_fusion_model_profiles.csv) | 6 |
| `nvda_5y_enhanced` | [NVDA_fusion_scenario_features.csv](tables/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_fusion_scenario_features.csv) | 76 |
| `nvda_5y_enhanced` | [NVDA_fusion_scenario_stability.csv](tables/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_fusion_scenario_stability.csv) | 48 |
| `nvda_5y_enhanced` | [NVDA_fusion_weights.csv](tables/historical/phase_05_comparison_fusion/nvda_5y_enhanced/NVDA_fusion_weights.csv) | 456 |
| `nvda_1y_baseline` | [NVDA_fusion_base_weights.csv](tables/historical/phase_05_comparison_fusion/NVDA_fusion_base_weights.csv) | 6 |
| `nvda_1y_baseline` | [NVDA_fusion_metrics.csv](tables/historical/phase_05_comparison_fusion/NVDA_fusion_metrics.csv) | 16 |
| `nvda_1y_baseline` | [NVDA_fusion_model_profiles.csv](tables/historical/phase_05_comparison_fusion/NVDA_fusion_model_profiles.csv) | 6 |
| `nvda_1y_baseline` | [NVDA_fusion_scenario_features.csv](tables/historical/phase_05_comparison_fusion/NVDA_fusion_scenario_features.csv) | 76 |
| `nvda_1y_baseline` | [NVDA_fusion_scenario_stability.csv](tables/historical/phase_05_comparison_fusion/NVDA_fusion_scenario_stability.csv) | 80 |
| `nvda_1y_baseline` | [NVDA_fusion_weights.csv](tables/historical/phase_05_comparison_fusion/NVDA_fusion_weights.csv) | 456 |
| `cross_snapshot_1y_vs_5y` | [NVDA_1y_vs_5y_model_comparison.csv](tables/historical/sample_enhancement/NVDA_1y_vs_5y_model_comparison.csv) | 6 |
| `cross_snapshot_1y_vs_5y` | [NVDA_1y_vs_5y_split_comparison.csv](tables/historical/sample_enhancement/NVDA_1y_vs_5y_split_comparison.csv) | 6 |

## Diagnostics from the experiment reports

These four supplements retain numerical observations originally embedded in report text. They use the same historical snapshots as the tables above.

| Diagnostic | Records | Contents |
|---|---:|---|
| [ADF tests](tables/historical_adf_diagnostics.csv) | 2 | Training window, statistic, p-value, lag count, selected order and validation MSE |
| [Target standardization](tables/historical_target_scalers.csv) | 6 | Per-model mean/scale, target representation and sequence configuration |
| [Snapshot quality](tables/historical_data_quality.csv) | 2 | Base-field missingness, duplicates and contract errors |
| [Feature warm-up](tables/historical_feature_warmup.csv) | 24 | Initial missing rows for each indicator in both snapshots |

Additional comparisons: [price versus return](tables/target_comparison.csv), [persistence](tables/naive_baseline.csv), [tree target support](tables/tree_target_support.csv), and [posthoc tree intervals](tables/tree_posthoc_intervals.csv).
