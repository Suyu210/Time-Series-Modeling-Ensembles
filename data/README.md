# Data, dates, and prediction interfaces

The study uses two inputs: historical daily NVDA observations for model comparison, and a deterministic generated series for exercising the full workflow offline. This repository includes the historical aggregate tables and figures together with the generator. Downloaded market rows, complete processed feature tables, and row-level historical predictions are not included. A fresh market download is a new data version and may produce different scores.

## Offline functional reproduction

The [experiment entry point](../experiments/README.md) generates a deterministic synthetic daily series locally and runs data preparation, statistical models, tree models, deep models, fusion, and reporting. The generator in [reproduce.py](../experiments/reproduce.py) uses default seed `20261004`, 1,260 weekday observations, and a 252-row recent-history subset of that same series. Prices are exponentials of cumulative drift, a sinusoidal component, and Gaussian shocks; synthetic OHLC and volume fields complete the contract. Dates end on 2026-06-30 and exclude weekends but do not apply exchange holidays. Symbol `SYNTH` and `SYNTHETIC_FUNCTIONAL_ONLY` labels distinguish it from NVDA. This tests information alignment, interfaces, metrics, and artifact production. The generator is not a model of realistic market microstructure or an empirical stock benchmark.

Generated raw/processed data and predictions live under the run's ignored `outputs/` directory. They can be regenerated without an online account. The experiment instructions record the seed, sample size, configuration, environment, and observed run status.

## Historical market input

The market experiments requested Yahoo Finance daily records for `NVDA` ending 2026-06-30. The baseline covers 2025-06-30–2026-06-30 (252 processed rows), and `nvda_5y_enhanced` covers 2021-07-01–2026-06-30 (1,254 processed rows). Their split dates and effective-sample caveats are in [evaluation](../docs/04_evaluation.md).

The [data-quality summary](../reports/tables/historical_data_quality.csv) records raw and processed counts, duplicate dates, and missing source fields. The [feature warm-up table](../reports/tables/historical_feature_warmup.csv) lists missing counts introduced by indicator history requirements. Keeping these checks separate matters: a complete raw price series can still yield fewer usable model inputs after indicators and windows are constructed.

The optional [Yahoo client](../src/stock_predictor/phase_01_data_preparation/data/yahoo.py) uses Python's standard-library HTTP client and the Yahoo chart endpoint; it does not require `yfinance`. It requests daily history including adjusted close, caches input locally, and interprets the requested end date inclusively. Endpoint availability and returned records can change, so a run needs its own stored input and version identifier.

The two historical snapshots have different close values at 2026-06-30: 197.48 in the one-year snapshot and 200.09 in the five-year snapshot. The cause is not established by the archive. Date equality is therefore insufficient for a strictly controlled comparison, and newly downloaded data must receive a new run/data version. No point-in-time corporate-action adjustment provenance has been established for the adjusted-close feature, so historical adjustment availability should not be presumed merely from the row date.

## Canonical fields

| Field | Meaning / unit | Handling |
|---|---|---|
| `date` | Daily observation date from the source | Parsed, sorted ascending; duplicate dates keep the last row |
| `symbol` | Uppercase ticker or explicit synthetic identifier | One symbol per modeling run |
| `open`, `high`, `low`, `close` | Daily price fields; historical NVDA scores use USD price units | Numeric conversion; rows missing required OHLC values are removed |
| `adjusted_close` | Source adjustment reference | Falls back to `close` when missing; the model target remains `close` |
| `volume` | Source trading-volume count | Numeric conversion; rows missing it are removed |
| `amount` | Estimated traded amount, `close * volume` when missing | An estimate in price-times-volume units, not an independently observed turnover field |
| Technical indicators | Return, moving means, volatility, RSI, Bollinger bands, MACD family | Backward-looking formulas in [methods](../docs/03_methods.md) |
| `split` | `train`, `validation`, or `test` | Chronological assignment; later sample builders use target-date membership |

The complete contract is implemented in [schema.py](../src/stock_predictor/phase_01_data_preparation/data/schema.py). Cleaning normalizes common field aliases, parses numeric types, drops rows without required dates/OHLC/volume, and deduplicates dates. It does not impute a future price, synthesize missing trading sessions, or establish that all source records are economically correct. Technical-indicator warm-up missing values are allowed in the processed table and excluded when a supervised row or sequence requires them.

P3 shifts the next row's close and split onto the current feature row. P4 stores window start/end, target date, previous close, target close, target value, target mode, and sequence length. For log-return targets, both adjacent prices must be positive. The 20-day historical window may cross a split boundary, but its target must be strictly later than every input date. Scalers use training samples only.

## Prediction and result interfaces

Predictions carry target date, symbol, split, model identity, actual and predicted close, and the previous observed close used for direction/strategy scoring. P5 additionally exposes source phase, scenario, weights, calibration profile mode, and information-protocol labels. `split_block_forecast`, `rolling_observed_history_one_step`, and `mixed_block_and_rolling` make the retained protocol differences explicit.

The [historical tables](../reports/tables/historical/) contain aggregate errors, bias, direction, simple strategy metrics, search diagnostics, feature importance, PCA variance, training/lag diagnostics, and summarized routing/stability evidence as indexed in [results](../reports/README.md). They should be interpreted with their version, target, window, row count, and calibration status. Synthetic outputs and newly acquired market runs must remain distinct from that historical evidence.
