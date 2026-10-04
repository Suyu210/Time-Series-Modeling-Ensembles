# Reproducibility record

Recorded on **2026-10-04**, package version **0.1.0**, Windows 11, Python 3.14.3. Historical NVDA results and the synthetic execution below are separate experiments.

## Executed checks

| Check | Result | Coverage |
|---|---|---|
| Editable package installation | Passed | Import and run from the repository environment |
| Focused data/fusion/report regression | 28 passed in 3.62 s | Data contracts, calibration inputs, and reporting |
| Complete regression | **44 passed in 17.81 s** | Data preparation, all model families, fusion, and reports |
| Offline six-stage run, `tiny` profile | **22.7613 s** | Native ARIMA, Prophet, Random Forest, XGBoost, LSTM, Transformer, and two ensembles; no fallback |
| Generated output checks | 49 PNGs; nine HTML image references resolve | Data, predictions, metrics, reports, and HTML demonstration |
| Historical arithmetic | 60 model/split MAE–MSE pairs agree within `2.28e-13` | Recalculation from archived predictions; no market retraining |
| Historical archive | 45 result tables and 55 figures | Both history lengths, price/return targets, and fusion variants |

The regression and synthetic run used:

```text
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe experiments/reproduce.py --profile tiny --run-id 20261004_tiny_04
```

The environment reused installed scientific packages through `python -m venv --system-site-packages .venv`, followed by `.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .`. For a new environment, install the full dependency group with `python -m pip install -e ".[all]"`.

The [run manifest](tables/public_smoke_manifest.json) records effective parameters, exact package versions, model identities, phase wall times, and date windows. The [source manifest](tables/tested_source_manifest.csv) identifies the tested code, tests, and configuration.

## Synthetic experiment

The generated symbol is **SYNTH**. The seed is `20261004`; the recorded source is synthetic with an injected input frame. The generator provides 1,260 business-day observations, and the last 252 form the short-history input. It does not model exchange holidays.

| Input | Training rows and dates | Validation | Test |
|---|---|---|---|
| Short history | 176; 2025-07-14–2026-03-16 | 37; 2026-03-17–2026-05-06 | 39; 2026-05-07–2026-06-30 |
| Extended history | 1,184; 2021-09-01–2026-03-16 | Same dates and rows | Same dates and rows |

Both histories run all six model families, with log-return targets for the neural networks. A third neural-model run uses a price target on the same extended input. The tiny profile uses two epochs, small grids and networks, CPU execution, and one PyTorch intra/inter-op thread. Fusion uses validation-only model profiles with the growth overlay disabled. Network retrieval is disabled in the driver.

| Extended synthetic test | MAE |
|---|---:|
| Unchanged price | 0.826644 |
| LSTM | 0.883784 |
| Transformer | 0.902176 |
| Static fusion | 0.890387 |
| Scenario fusion | 0.916196 |

The undertrained configurations do not beat persistence here. This run checks the workflow; it is not evidence of financial forecasting accuracy. [Complete synthetic scores](tables/public_smoke_metrics.csv) and [persistence calculation](tables/public_smoke_persistence.csv).

## What the regression protects

- Synthetic input requires an injected frame and cannot fall back to network retrieval.
- Predictions must be finite, feature dates must precede target dates, and ensemble weights must sum to one.
- Changing test-derived sample-comparison fields leaves validation-only profiles, weights, and predictions unchanged. The retrospective mode remains explicitly labeled `test_informed`.
- Scenario percentile calibration requires training rows; it cannot silently estimate those percentiles from the full sample.
- Generated reports use the supplied metrics and identify the forecast protocol and calibration mode.

These checks cover specific implementation behavior. Hand-written routing heuristics still need independent evaluation on future market windows.

## Reading and redrawing the historical evidence

All 55 historical figures were visually reviewed, alongside the target/persistence summary and representative generated plots. The [figure gallery](historical_figures.md) supplies the snapshot and protocol context; the [table catalogue](historical_tables.md) links the numerical records. The [artifact manifest](tables/artifact_manifest.csv) records file hashes. Historical PNG metadata was removed without changing visible pixels.

Four supplementary tables transcribe diagnostics that originally appeared in experiment reports: [ADF](tables/historical_adf_diagnostics.csv), [target scaling](tables/historical_target_scalers.csv), [data quality](tables/historical_data_quality.csv), and [feature warm-up](tables/historical_feature_warmup.csv). They describe the historical snapshots and are not new data checks or fitted results.

The README's two summary figures can be regenerated entirely from the aggregate tables:

```text
python tools/plot_research_story.py --output-dir outputs/research_story
```

The earlier target-comparison figure can be regenerated with `python tools/plot_report.py`. Both scripts write beneath `outputs/` by default.

## Remaining validation

The larger `full` profile, live-market retraining, matched rolling-origin comparisons, repeated seeds, future-window generalization, trading execution, and controlled GPU speed comparisons have not been run. The optional Plotly import warning during Prophet execution did not prevent the required static figures or HTML report. [Evaluation](../docs/04_evaluation.md) explains what the historical comparisons can support.
