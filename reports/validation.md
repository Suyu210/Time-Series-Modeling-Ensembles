# Public-edition verification

Verified on **2026-10-04**, package version **0.1.0**, Windows 11, Python 3.14.3. This record separates current executable checks from historical experiment evidence.

## Executed checks

| Check | Observed result | Meaning |
|---|---|---|
| Editable installation in a repository-local virtual environment | Passed | Package imports independently of the original work directory |
| Focused data/fusion/report regression | 28 passed in 3.62 s | Changed contracts and behavior tested |
| Complete regression | **44 passed in 17.81 s** | All original method test files retained; public-layout and new calibration/provenance checks included |
| Offline P1–P6 run, `tiny` profile | **Passed in 22.7613 s** | Native ARIMA, Prophet, Random Forest, XGBoost, LSTM, Transformer, and two ensembles executed; no model fallback |
| Output and report checks | 49 PNGs; nine HTML image references resolve | Data, predictions, metrics, reports, and static demo generated |
| Historical arithmetic | 60 model/split MAE–MSE pairs agree within `2.28e-13` | Archived values are internally consistent with retained local predictions; no market model retraining |
| Historical asset coverage | 45 tables + 55 figures; 100 manifest hashes match | All canonical result families retained, including failed/less successful configurations |

The focused/full test commands were run through the local environment with pytest. The full regression and final smoke commands were:

```text
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe experiments/reproduce.py --profile tiny --run-id 20261004_tiny_04
```

The environment reused available research packages via `python -m venv --system-site-packages .venv`, then installed this repository with `.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation -e .`. On another machine, install the complete dependency group with `python -m pip install -e ".[all]"` in an isolated environment. The [captured run manifest](tables/public_smoke_manifest.json) records effective parameters, exact package versions, model identities, per-phase wall times, and execution windows. The [tested source hashes](tables/tested_source_manifest.csv) identify code/test/configuration contents for this record.

## What the synthetic run covers

The generated symbol is **SYNTH**. The seed is `20261004`; P1 records `source=synthetic` and `raw_source=injected`. The generator provides 1,260 business-day observations; its last 252 observations form the short-history input. It does not model stock-exchange holidays.

| Input version | Training rows and dates | Validation | Test |
|---|---|---|---|
| Short history | 176; 2025-07-14–2026-03-16 | 37; 2026-03-17–2026-05-06 | 39; 2026-05-07–2026-06-30 |
| Extended history | 1,184; 2021-09-01–2026-03-16 | Identical to short history | Identical to short history |

Both history variants run all six families; both deep-history arms use log-return targets. A third P4 run uses a price target on the same extended input. The tiny profile uses two epochs, small model/grid settings, CPU execution, and one PyTorch intra/inter-op thread. P5 uses `validation_only` profiles with the growth overlay disabled. The driver rejects fallback model identities and checks finite predictions, target/feature time alignment, and normalized weights. Network retrieval is disabled inside the driver.

The [synthetic metrics](tables/public_smoke_metrics.csv) and [persistence reference](tables/public_smoke_persistence.csv) are deliberately separate from the NVDA archive. On the extended synthetic test window, persistence MAE was **0.826644**, LSTM **0.883784**, Transformer **0.902176**, static fusion **0.890387**, and enhanced fusion **0.916196**. These undertrained configurations do not beat persistence on this metric. The run demonstrates functional integration only.

## Corrections made during preparation

- Removed test-derived sample-comparison fields from the default P5 calibration path. A regression changes those fields and verifies unchanged safe profiles, routing weights, and predictions. Historical routing remains explicit and marked `test_informed`.
- Removed the scenario-feature fallback that calibrated price percentiles on all available rows when training rows were absent. Such input now fails clearly.
- Added explicit synthetic-source metadata, requiring an injected frame in synthetic mode. It cannot silently fall back to a network request.
- Replaced private absolute reproduction instructions and fixed-result P6 claims with portable commands, actual generated metrics, and explicit protocol/calibration labels.
- Reconciled the P2 metric schema in the reproduction driver by recomputing common bias/error columns from generated predictions and retaining original timing fields.
- Adapted layout checks to the public research documents while preserving the internal phase modules and substantive tests.

An initial smoke attempt failed at the metric-schema mismatch; subsequent trial runs were superseded during the provenance correction. The final evidence above is from `20261004_tiny_04`; earlier run directories and logs remain local under ignored `outputs/` and were not substituted for the final result. Optional Plotly import produced a warning in Prophet; the required static figures and HTML output succeeded.

## Artifact review and limits

All 55 historical figures were opened in review sheets; the new target-versus-persistence chart and key generated synthetic plots were also opened. Labels, axes, legends, data-version captions, and claim boundaries were checked. The original phase figure designs are retained; the gallery adds context about the mixed prediction protocols, target changes, and retrospective routing. Image metadata was removed from curated historical PNGs without changing their visible pixels.

The public-file review checks relative links, UTF-8 replacement characters, private absolute paths, common credential patterns, and unintended work-document formats. Raw market/prediction exports, personal/company work records, old delivery packages, local audit records, and original Git objects are excluded. This is a scoped publication review, not a security certification or a grant of rights.

**Not executed:** the larger `full` profile, a new live-market download/retraining, a matched rolling-origin market benchmark, repeated seeds, future-window generalization, trading deployment, or GPU speed comparison. The source archive's historical claims remain subject to the limitations in [evaluation](../docs/04_evaluation.md). Local preparation does not complete licensing or personal/team attribution decisions.
