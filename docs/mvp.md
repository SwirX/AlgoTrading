# MVP Documentation — Milestone 0 & 1

## Overview

This MVP implements the infrastructure (Milestone 0) and LightGBM baseline
(Milestone 1) as specified in the architecture document.

## Components Implemented

### Data Layer (`data/`)
- **synthetic.py** — Deterministic OHLCV generation via geometric random walk
- **download.py** — Binance public REST provider with pagination
- **validation.py** — Full OHLCV validation suite (13 checks)
- **storage.py** — DuckDB + Parquet with strict feature/target separation

### Feature Engineering (`feature_engineering/`)
- **indicators.py** — Pure causal indicator functions (SMA, EMA, RSI, MACD, ATR, returns)
- **targets.py** — Binary target with configurable horizon and threshold
- **pipeline.py** — Orchestrates indicator computation from TOML config

### Model (`models/council_tabular/`)
- **lightgbm_baseline.py** — LGBMClassifier wrapper + purged chronological split

### Backtesting (`backtesting/`)
- **engine.py** — Long-only event-driven backtester with cost model
- **metrics.py** — Performance metrics with Buy & Hold comparison

### Pipeline (`pipelines/`)
- **baseline_pipeline.py** — 14-step orchestration from config to artifacts

### Entry Point
- **main.py** — CLI with --config, --source, --symbol, --interval

## Design Decisions

1. **Purged split**: Training rows whose label horizon crosses into the test
   period are excluded to prevent information leakage.

2. **Strict feature/target separation**: The features Parquet file and DuckDB
   table never contain the target. They are joined only inside the training
   pipeline.

3. **Wilder-style smoothing**: RSI and ATR use `ewm(alpha=1/window)` matching
   Welles Wilder's original formulation.

4. **Nullable integer targets**: The final H target rows use pandas `Int8` to
   keep NaN distinct from class 0, avoiding silent misclassification.

5. **Honest reporting**: The system never fabricates profitability. Results
   are reported as-is from the held-out backtest.
