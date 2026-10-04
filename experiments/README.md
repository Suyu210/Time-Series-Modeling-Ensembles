# Reproducing the experiments

Install the package and research dependencies in an isolated Python environment from the repository root:

```text
python -m pip install -e ".[all]"
python -m pytest -q
python experiments/reproduce.py --profile tiny
```

The Python package is `stock_predictor`; phase names in its internal layout preserve the existing interfaces. The offline driver calls those same P1-P6 implementations. It creates `outputs/public_smoke_<UTC timestamp>/` by default. An explicit `--run-id example` creates `outputs/public_smoke_example/`; existing directories are rejected, preserving previous results. `--seed` defaults to 20261004.

## Offline functional run

The driver creates 1,260 synthetic business-day observations ending 2026-06-30. Log-price increments have drift 0.0003, sinusoidal component `0.001 sin(t/35)`, and independent normal shocks with standard deviation 0.008. OHLC bounds and volume are synthetic. The last 252 rows form the short-history input. P1 splits these chronologically at ratios 0.70/0.15/0.15; the long-history input inherits the identical validation/test dates and extends training backward. These are approximate trading-year counts, not a stock-exchange calendar.

Both history variants run all six families: ARIMA, native Prophet, Random Forest, native XGBoost, LSTM and Transformer. A fallback prevents the run being marked successful. Both history variants use `log_return` for P4, so this new sample-history comparison holds that target fixed. A separate long-history P4 run uses `price` on exactly the same data for the target comparison. The historical sample comparison did not isolate these changes in all runs; see [evaluation](../docs/04_evaluation.md).

| Setting | `tiny` | `full` |
|---|---|---|
| Data and split | 252 / 1,260 rows; matched validation/test dates | same |
| ARIMA grid maxima `(p,d,q)` | `(1,1,0)`, excluding `(0,0,0)` | `(3,1,2)`, excluding `(0,0,0)` |
| Random Forest | 12 trees, depth 3, leaf minimum 2 | 100/200 trees, depth 3/None, leaf minimum 1/3 |
| XGBoost | 12 trees, depth 2, learning rate .07 | 80/160 trees, depth 2/3, learning rate .03/.07 |
| P4 epochs / patience | 2 / 2 | 30 / 8 |
| Sequence length / batch | 12 / 64 | 20 / 16 |
| LSTM hidden size | 8 | 32 |
| Transformer width / heads / feedforward | 8 / 2 / 16 | 32 / 4 / 64 |
| Device | CPU; PyTorch intra/inter-op threads 1 | same |
| P5 profiles | validation_only | validation_only |
| P5 growth overlay | disabled | disabled |

Prophet uses the existing weekly additive model (yearly/daily seasonality disabled). Other unspecified options keep their phase defaults and are recorded in full in `run_manifest.json`. `tiny` tests integration with deliberately undertrained networks. `full` provides a larger compute profile; its name does not certify statistical adequacy or reproduce archived market results. Use `python experiments/reproduce.py --profile full` to request it.

The driver validates native model identities, finite predictions, feature dates preceding target dates, and normalized routing weights. It writes a manifest with package versions, effective parameters, phase wall times, dates and model identities; consolidated synthetic metrics; diagnostic persistence metrics; sample-history and target comparison figures; and the P6 English report, index and static HTML page. P1-P4 retain legacy generated report text, while the research documentation and P6 summary are English. The source-injection path is enforced by disabling the Yahoo fetch method during the run; no external input files or network data are needed.

These outputs establish functional reproducibility only. P2 block forecasts and P3/P4 rolling one-step forecasts use different information sets. Validation-only P5 excludes test-derived profiles, but the existing hand-written routing heuristics have not been independently validated. Synthetic persistence metrics are a diagnostic reference, not a new market experiment.

## Existing-data and retrospective runs

The phase CLIs remain available, for example:

```text
python -m stock_predictor.phase_05_comparison_fusion.pipeline --symbol SYNTH --output-dir outputs/public_smoke_example --dataset-version enhanced_5y --disable-growth-repricing-assumption
python -m stock_predictor.phase_06_reporting_demo.pipeline --symbol SYNTH --output-dir outputs/public_smoke_example --dataset-version enhanced_5y
```

Use a new output tree when running changed configurations. Phase CLIs retain their original overwrite behavior within the supplied directory. For P1-P4, inspect each module's `--help` and pass explicit processed-data, split-metadata and output paths. Live Yahoo ingestion remains optional and is separate from the offline verification. Yahoo retrieval uses the standard-library HTTP client; the legacy optional `data` dependency group is retained for compatibility.

P5 defaults to `--profile-mode validation_only`. Historical behavior is available only through explicit `--profile-mode retrospective_test_informed`, which allows the sample comparison table to influence routing. Its predictions and metrics are labeled `test_informed=True`; they cannot be interpreted as independent test performance. The original CLI growth overlay remains enabled by default for compatibility, and the offline driver disables it explicitly. P6 marks older tables without profile metadata as `unrecorded_historical` rather than assuming validity.

## Execution evidence

See [verification record](../reports/validation.md) for the recorded synthetic run and observed resource measurements. Archived data results are cataloged separately in [reports](../reports/README.md); they are not generated by the synthetic command. Raw historical market snapshots are not distributed; the synthetic fixture is self-contained.
