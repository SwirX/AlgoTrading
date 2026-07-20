# Trading AI — LightGBM Baseline MVP

Quantitative trading platform implementing a LightGBM binary classifier for
crypto (BTCUSDT) with a complete data pipeline, backtesting engine, and
reproducible experiment tracking.

> **Architecture fallback:** This MVP uses `PLAN.v1.md` as the architecture
> document (no `ARCHITECTURE.md` found in repository root).

## Installation

```bash
# Clone and enter the project
cd trading-ai

# Create virtual environment (recommended)
python -m venv .venv
.venv\Scripts\activate   # Windows
# source .venv/bin/activate  # Linux/macOS

# Install with development dependencies
python -m pip install -e ".[dev]"
```

Requires **Python 3.11+**.

## Running Tests

```bash
pytest -q
```

## Default Offline Run (Synthetic Data)

```bash
python main.py --config configs/default.toml
```

This generates 5,000 deterministic synthetic OHLCV candles and runs the full
pipeline **without any network access**.

## Downloaded Data Run (Binance)

```bash
python main.py --config configs/default.toml --source binance --symbol BTCUSDT --interval 1h
```

Fetches real OHLCV data from Binance's public REST API. No API key required.

## Target Definition

The binary classification target is:

```
y_t = 1  if  C_{t+24} / C_t - 1 > 0.005   (strictly greater)
y_t = 0  otherwise
```

Where:
- **H = 24 candles** (configurable `target.horizon_candles`)
- **X = 0.5%** (configurable `target.return_threshold`)
- Exactly 0.5% maps to class **0** (the condition is strictly greater than)

## Execution & Cost Assumptions

| Parameter | Default | Description |
|-----------|---------|-------------|
| `commission_bps` | 5.0 | Commission per side in basis points |
| `spread_bps` | 2.0 | Full bid-ask spread in basis points |
| `position_fraction` | 1.0 | Fraction of equity deployed per trade |
| `probability_threshold` | 0.50 | Minimum P(class=1) to enter |

**Execution model:**
- Signal generated after candle *t* closes
- Entry at candle *t+1* open (with half-spread)
- Exit at candle *t+24* close (with half-spread)
- Commission charged on both entry and exit
- At most one open position at a time
- Long-only, no leverage, no stop-loss/take-profit

## Output Artifacts

Each run saves to `experiments/<run_id>/`:

| File | Description |
|------|-------------|
| `config.json` | Effective configuration |
| `dataset_metadata.json` | Source, time range, seed, settings |
| `validation_report.json` | Data quality report |
| `model.txt` | Trained LightGBM model |
| `model.features.json` | Feature column manifest |
| `feature_columns.json` | Feature names list |
| `test_predictions.csv` | Test-set probabilities and labels |
| `classification_metrics.json` | Accuracy, precision, recall, F1, ROC AUC |
| `backtest_metrics.json` | Returns, Sharpe, drawdown, trade count, B&H comparison |
| `trade_ledger.json` | Detailed per-trade log |
| `equity_curve.json` | Equity over time |
| `split_summary.json` | Train/test periods, purge stats |
| `run.log` | Full execution log |

## Known MVP Limitations

- **Single model**: LightGBM only — no ensemble, no advanced models
- **No hyperparameter optimization**: Fixed baseline configuration
- **No probability calibration**: Raw LightGBM probabilities
- **No feature selection**: All configured indicators used
- **No regime detection**: Single model for all market conditions
- **No live/paper trading**: Backtest only
- **Long-only**: No short positions
- **Single asset**: No portfolio management
- **No stop-loss/take-profit**: Fixed H-candle holding period
- **Synthetic data default**: Real profitability requires real data evaluation
