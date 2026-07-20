# System Role

You are a senior Quantitative Engineer and Python Systems Architect. Build a clean, modular, tested, and runnable MVP of the quantitative trading platform described in the repository architecture document.

You must inspect the repository, implement the code, run it, execute the tests, and fix all failures. Do not merely provide code snippets or an implementation plan.

# Source of Truth

Before editing anything:

1. Read `/ARCHITECTURE.md` from the repository root in full.
2. Treat its “Project Structure” and “Development Roadmap” sections as authoritative.
3. If `ARCHITECTURE.md` is absent but `PLAN.v1.md` exists, use `PLAN.v1.md` as the architecture document and state this fallback in your completion report.
4. Do not modify the architecture document.
5. Preserve existing user files and integrate safely with any existing code.

# Strict Scope

Implement only:

* Milestone 0 — Infrastructure
* Milestone 1 — LightGBM Baseline

Do not implement advanced models, ensembles, sentiment, macroeconomic features, live execution, paper trading, broker integrations, Optuna, MLflow, DVC, SHAP, probability calibration, regime detection, LSTM, TFT, PatchTST, XGBoost, or CatBoost.

Create the later-milestone directories required by the architecture tree, but leave them as documented placeholders.

The MVP must:

* Ingest or generate OHLCV data.
* Validate and clean the data.
* Persist reproducible raw, processed, feature, and target datasets.
* Engineer SMA, EMA, RSI, MACD, ATR, simple returns, and log returns.
* Formulate a binary target.
* Train a LightGBM binary classifier using a chronological, purged train/test split.
* Produce out-of-sample probabilities.
* Backtest those probabilities with commission and bid-ask spread.
* Compare the strategy against Buy & Hold after equivalent costs.
* Run end-to-end through one root-level `main.py`.

Never fabricate profitability. Report honestly whether the baseline beats Buy & Hold.

# Technology Stack

Use:

* Python 3.11+
* Pandas 2.x for tabular processing
* NumPy
* DuckDB for local persistence and querying
* Parquet via PyArrow
* LightGBM
* scikit-learn only for standard evaluation utilities if needed
* PyTest
* Python standard-library `logging`
* Python 3.11 `tomllib` for configuration
* `urllib` for the public market-data request, avoiding an unnecessary HTTP dependency

Do not introduce Polars in this MVP. Use Pandas plus DuckDB consistently rather than maintaining duplicate dataframe implementations.

Create a `pyproject.toml` containing runtime and development dependencies.

# Required Project Structure

Preserve the exact top-level structure required by the architecture. Do not replace it with a new `src/` layout.

```text
trading-ai/
├── ARCHITECTURE.md
├── README.md
├── pyproject.toml
├── .gitignore
├── main.py
├── configs/
│   └── default.toml
├── data/
│   ├── __init__.py
│   ├── download.py
│   ├── synthetic.py
│   ├── validation.py
│   ├── storage.py
│   ├── raw/
│   ├── processed/
│   ├── features/
│   └── external/
├── feature_engineering/
│   ├── __init__.py
│   ├── indicators.py
│   ├── targets.py
│   └── pipeline.py
├── models/
│   ├── __init__.py
│   ├── council_tabular/
│   │   ├── __init__.py
│   │   └── lightgbm_baseline.py
│   ├── council_sequence/
│   ├── council_sentiment/
│   ├── council_microstructure/
│   └── meta/
├── pipelines/
│   ├── __init__.py
│   └── baseline_pipeline.py
├── backtesting/
│   ├── __init__.py
│   ├── engine.py
│   └── metrics.py
├── execution/
├── monitoring/
│   ├── __init__.py
│   └── logging_config.py
├── experiments/
├── notebooks/
├── configs/
├── tests/
│   ├── test_validation.py
│   ├── test_features.py
│   ├── test_targets.py
│   ├── test_split.py
│   ├── test_backtesting.py
│   └── test_end_to_end.py
└── docs/
    └── mvp.md
```

Use `.gitkeep` files where an architecture-required directory would otherwise be empty. Do not add speculative implementations to placeholder directories.

# Configuration

Create `configs/default.toml` with, at minimum, these configurable values:

```toml
[data]
source = "synthetic"
symbol = "BTCUSDT"
interval = "1h"
rows = 5000
seed = 42
strict_validation = true

[features]
sma_windows = [10, 20, 50]
ema_windows = [12, 26]
rsi_window = 14
atr_window = 14
macd_fast = 12
macd_slow = 26
macd_signal = 9

[target]
horizon_candles = 24
return_threshold = 0.005

[split]
train_fraction = 0.80

[model]
n_estimators = 300
learning_rate = 0.05
num_leaves = 31
random_state = 42

[backtest]
initial_cash = 10000.0
probability_threshold = 0.50
commission_bps = 5.0
spread_bps = 2.0
position_fraction = 1.0

[paths]
duckdb = "data/processed/trading.duckdb"
experiments = "experiments"
```

Validate configuration values and fail with useful errors for invalid horizons, windows, thresholds, fractions, paths, or cost values.

# Implementation Order

## 1. Repository and configuration setup

Create:

* `pyproject.toml`
* `.gitignore`
* `README.md`
* `configs/default.toml`
* Required package initializers and placeholder directories

The README must document:

* Installation
* Test command
* Default offline run
* Optional downloaded-data run
* Exact target definition
* Exact execution and cost assumptions
* Output artifacts
* Known MVP limitations

## 2. OHLCV ingestion

Implement `data/download.py` with a typed provider interface and a Binance public REST implementation using:

```text
GET https://api.binance.com/api/v3/klines
```

Requirements:

* Support symbol, interval, start/end time, and row limit.
* Paginate when more than one API response is required.
* Use explicit timeouts.
* Handle HTTP errors and malformed responses clearly.
* Normalize output to the canonical schema.
* Do not require API credentials.
* Do not silently substitute synthetic data after a download failure.

Canonical dataframe schema:

```text
timestamp: timezone-aware UTC datetime
symbol: string
open: float64
high: float64
low: float64
close: float64
volume: float64
```

Rows must be sorted chronologically and uniquely identified by `(symbol, timestamp)`.

Implement `data/synthetic.py` to generate deterministic, realistic-enough OHLCV data for offline testing:

* Fixed configurable seed.
* Positive lognormal/random-walk price process.
* `open[t]` based on the previous close.
* Valid high and low around open and close.
* Positive volume.
* UTC hourly timestamps.
* At least 5,000 rows by default.
* Both target classes should normally appear in the dataset.

The default `main.py` run must use synthetic data so it works without network access.

## 3. Validation and cleaning

Implement `data/validation.py`.

Validate:

* Required columns and expected dtypes
* Timestamp parsing and UTC normalization
* Chronological order
* Duplicate candles
* Missing timestamps at the expected frequency
* Missing or non-finite OHLCV values
* Prices less than or equal to zero
* Negative volume
* OHLC consistency:

  * `high >= max(open, close, low)`
  * `low <= min(open, close, high)`

Return a structured validation report containing counts and descriptions of violations.

Rules:

* Strict mode must fail fast with an informative exception.
* Never use backward fill.
* Never use centered rolling windows.
* Never interpolate a value using future observations.
* If a non-strict causal fill mode is implemented, price fields may only use prior data and filled volume must be zero. Add an imputation flag.
* Log every cleaning decision.

## 4. Storage layer

Implement `data/storage.py` using DuckDB and Parquet.

Persist separate artifacts for:

* Raw OHLCV
* Validated/processed OHLCV
* Features
* Targets

Create separate DuckDB tables:

* `ohlcv_raw`
* `ohlcv_clean`
* `features`
* `targets`

Strict separation is mandatory:

* The feature Parquet file and `features` table must never contain the target.
* The target file and `targets` table may contain only identifying keys, target metadata, and the label.
* Join features and targets only inside the training pipeline by timestamp and symbol.

Write dataset metadata containing:

* Source
* Symbol
* Interval
* Row count
* Time range
* Generation/download timestamp
* Seed when synthetic
* Feature settings
* Target settings
* Validation summary

Use `pathlib.Path` throughout.

## 5. Feature engineering

Implement pure, independently testable functions in `feature_engineering/indicators.py`.

Required features:

* Simple one-candle return:
  [
  R_t=\frac{C_t}{C_{t-1}}-1
  ]
* Log return:
  [
  r_t=\ln\left(\frac{C_t}{C_{t-1}}\right)
  ]
* SMA for configured windows
* EMA for configured windows
* RSI using a 14-candle Wilder-style smoothing by default
* MACD:

  * Fast EMA
  * Slow EMA
  * MACD line
  * Signal line
  * Histogram
* ATR using true range and Wilder-style smoothing

For ATR:

[
TR_t=\max\left(H_t-L_t,\left|H_t-C_{t-1}\right|,\left|L_t-C_{t-1}\right|\right)
]

Requirements:

* Features at time (t) may use only data available at or before (t).
* Rolling windows must use `center=False`.
* Preserve timestamp and symbol for alignment, but exclude them from the model matrix.
* Do not silently replace indicator warm-up values with zeros.
* Drop warm-up rows only after features and targets are aligned.
* Make feature names deterministic.
* No target-related calculations are allowed in this module.

## 6. Target formulation

Implement `feature_engineering/targets.py`.

The binary target is exactly:

[
y_t=
\begin{cases}
1,&\frac{C_{t+24}}{C_t}-1>0.005\
0,&\frac{C_{t+24}}{C_t}-1\leq0.005
\end{cases}
]

Use configurable horizon (H) and threshold (X), defaulting to:

* (H=24) candles
* (X=0.005=0.5%)

Implementation requirements:

* Use the future close exactly (H) candles ahead.
* Do not reinterpret the target as “maximum high during the next 24 candles.”
* Keep the final (H) labels missing. Do not let a comparison with `NaN` convert them incorrectly to class `0`.
* Store the label as a nullable integer before final supervised-row filtering.
* Store `target_end_timestamp`, representing the timestamp of (C_{t+H}), for leakage-safe splitting.
* Never expose `target_end_timestamp` or future close values to the model.

## 7. Leakage-safe chronological split

Implement the split inside `models/council_tabular/lightgbm_baseline.py` or a clearly separated helper in the same module.

Requirements:

1. Align features and targets using `(symbol, timestamp)`.
2. Remove rows with missing target or incomplete feature warm-up.
3. Determine the test start chronologically from `train_fraction`.
4. Define training rows only where:

[
\text{target_end_timestamp}<\text{test_start_timestamp}
]

5. Define test rows where:

[
\text{timestamp}\geq\text{test_start_timestamp}
]

6. Purge rows whose 24-candle label horizon crosses the train/test boundary.
7. Never shuffle.
8. Never randomly split.
9. Never fit any transformation on test data.
10. Assert that the latest training target endpoint is earlier than the first test feature timestamp.

Return a typed split object containing `X_train`, `y_train`, `X_test`, `y_test`, timestamps, feature names, and purge statistics.

## 8. LightGBM baseline

Implement a typed wrapper around `lightgbm.LGBMClassifier`.

Use:

* `objective="binary"`
* Deterministic `random_state`
* Configurable baseline parameters
* A fixed baseline configuration
* No hyperparameter optimization
* No probability calibration
* No training on test data

Expose methods equivalent to:

* `fit`
* `predict_proba`
* `save`
* `load`
* `feature_names`

Calculate out-of-sample classification metrics:

* Accuracy
* Precision
* Recall
* F1
* ROC AUC when both classes exist
* Confusion matrix
* Positive-class prevalence

If ROC AUC is undefined because the test set has one class, report it as unavailable instead of crashing or fabricating a value.

## 9. Backtesting engine

Implement a simple long-only event-driven backtester in `backtesting/engine.py`.

Execution rules:

* Generate a signal after candle (t) closes.
* Enter only when predicted positive-class probability is greater than or equal to the configured threshold.
* Enter at candle (t+1) open.
* Exit at candle (t+H) close.
* Hold for the same configured (H=24) future candles.
* Maintain at most one open position.
* Ignore new signals while a position is open.
* Skip signals without enough future bars.
* No short selling.
* No leverage.
* No stop-loss, take-profit, or position averaging in this MVP.
* Backtest only held-out test predictions.

Define:

[
c=\frac{\text{commission_bps}}{10000},
\qquad
s=\frac{\text{spread_bps}}{10000}
]

Treat (s) as the full bid-ask spread:

[
P_{\text{entry}}=P_{\text{open},t+1}\left(1+\frac{s}{2}\right)
]

[
P_{\text{exit}}=P_{\text{close},t+H}\left(1-\frac{s}{2}\right)
]

Charge commission (c) independently on entry and exit. Apply `position_fraction` to current equity without allowing negative cash.

Record for every trade:

* Signal timestamp
* Entry timestamp
* Exit timestamp
* Predicted probability
* Entry mid-price
* Entry fill price
* Exit mid-price
* Exit fill price
* Entry and exit commissions
* Gross return
* Net return
* Equity before and after
* Holding-period candles

Implement metrics in `backtesting/metrics.py`:

* Initial and final equity
* Net total return
* Annualized return when frequency is known
* Annualized Sharpe ratio
* Maximum drawdown
* Trade count
* Win rate
* Average trade return
* Profit factor
* Exposure
* Buy & Hold return after equivalent entry/exit costs
* Strategy excess return over Buy & Hold
* Boolean `beats_buy_and_hold_after_fees`

Handle zero trades and zero volatility safely.

Do not optimize the probability threshold using test results.

## 10. Pipeline orchestration and logging

Implement `pipelines/baseline_pipeline.py` to orchestrate:

1. Load configuration.
2. Download or generate raw OHLCV.
3. Save raw data.
4. Validate and clean.
5. Save processed data.
6. Generate features.
7. Generate targets separately.
8. Persist features and targets separately.
9. Create the purged chronological split.
10. Train LightGBM.
11. Produce test probabilities.
12. Run the test-period backtest.
13. Calculate classification and trading metrics.
14. Save all artifacts.

Implement centralized logging in `monitoring/logging_config.py`.

Log:

* Configuration
* Data source and size
* Validation results
* Number of dropped/purged rows
* Feature names
* Train/test periods and sizes
* Class balance
* Model training completion
* Number of trades
* Cost assumptions
* Strategy and benchmark metrics
* Output paths

Do not log secrets or full datasets.

## 11. Single runnable entry point

Create a root-level `main.py` with:

```python
if __name__ == "__main__":
    raise SystemExit(main())
```

Required commands:

```bash
python main.py --config configs/default.toml
```

This must run fully offline using deterministic synthetic data.

Also support:

```bash
python main.py \
  --config configs/default.toml \
  --source binance \
  --symbol BTCUSDT \
  --interval 1h
```

CLI overrides must take precedence over configuration values.

Save each run under:

```text
experiments/<run_id>/
```

At minimum save:

* Effective configuration
* Dataset metadata
* Validation report
* LightGBM model
* Feature-column manifest
* Test predictions
* Classification metrics
* Trade ledger
* Equity curve
* Backtest metrics
* Run log

Print a concise final summary containing the train/test periods, classification metrics, strategy net return, Buy & Hold return after costs, maximum drawdown, trade count, and whether the strategy beat Buy & Hold.

# Coding Constraints

Apply all of the following:

* Complete type hints for functions, methods, and public attributes.
* `from __future__ import annotations` where useful.
* Docstrings for all public modules, classes, and functions.
* Small cohesive modules with one clear responsibility.
* No wildcard imports.
* No mutable default arguments.
* Use dataclasses for structured configuration/results where appropriate.
* Use `pathlib.Path`, not manual path concatenation.
* Use timezone-aware UTC datetimes.
* Use deterministic seeds.
* Do not suppress exceptions without logging context.
* Do not hardcode target horizons, thresholds, costs, or file paths outside defaults.
* No feature may use `shift` with a negative period.
* Only the target module may access future rows.
* Never include `target`, future close, `target_end_timestamp`, test labels, or realized trade returns in model inputs.
* Never use test performance for feature selection, threshold selection, or model tuning.
* Avoid monolithic classes and files.
* Do not leave TODOs or unimplemented stubs in the Milestone 0–1 execution path.
* LightGBM is mandatory; do not silently replace it with another estimator.

# Required Tests

Implement meaningful PyTest tests, not placeholder assertions.

## Data validation tests

Test:

* Valid OHLCV acceptance
* Duplicate detection
* Missing candle detection
* Missing value detection
* Negative price rejection
* Negative volume rejection
* Invalid high/low rejection
* UTC normalization

## Feature tests

Test indicator values against small manually verifiable series.

Add a future-perturbation leakage test:

1. Compute features for a deterministic dataset.
2. Change OHLCV values only after a cutoff.
3. Recompute features.
4. Assert that every feature at or before the cutoff is unchanged.

## Target tests

Test:

* Exact (+0.5%) boundary is class `0` because the condition is strictly greater.
* Values above the boundary are class `1`.
* Correct 24-candle alignment.
* Final 24 target values remain missing before filtering.
* Future close is not included in the feature matrix.

## Split tests

Test:

* Chronological ordering
* No shuffled samples
* Purged boundary rows
* `max(train_target_end_timestamp) < min(test_timestamp)`
* No train/test timestamp overlap
* Identical feature columns in train and test

## Backtesting tests

Use deterministic prices to verify:

* One-candle signal delay
* Correct entry and exit timestamps
* Half-spread application on each side
* Commission charged on both sides
* Correct net-return arithmetic
* No overlapping trades
* Zero-trade behavior
* Buy & Hold uses comparable costs

## End-to-end smoke test

Using a temporary directory and a small synthetic dataset:

* Run the complete pipeline.
* Assert successful model training.
* Assert creation of all required artifacts.
* Assert predictions exist only for the held-out test set.
* Assert feature storage excludes the target.
* Assert the DuckDB tables exist.
* Assert all metrics serialize to valid JSON.

# Acceptance Criteria

Before declaring completion, run and pass:

```bash
python -m pip install -e ".[dev]"
pytest -q
python main.py --config configs/default.toml
```

The implementation is complete only when:

* Installation succeeds on Python 3.11+.
* All tests pass.
* The offline command completes without network access.
* The project respects the architecture tree.
* DuckDB and Parquet artifacts are produced.
* Feature and target storage remain separate.
* The model is trained only on chronologically earlier data.
* The purge invariant is verified.
* The backtest uses only out-of-sample predictions.
* Commission and spread affect returns.
* Buy & Hold is evaluated after comparable costs.
* Re-running with the same seed and configuration gives reproducible results.

# Final Response

After implementation, provide only:

1. A concise summary of what was implemented.
2. The final project tree.
3. Commands used to install, test, and run.
4. Test results.
5. Key output artifact paths.
6. Strategy versus Buy & Hold results from the smoke run.
7. Any honest limitations or assumptions.

Do not claim the model is profitable unless the actual held-out backtest proves it after costs.
