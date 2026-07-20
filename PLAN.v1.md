# Objective

The objective is **not** to predict the exact future price.

Instead, the system predicts whether executing a trade at time `t`
will produce a positive expected return after accounting for
transaction costs, spread, and slippage.

## Prediction Target

Possible formulations:

### Classification

Classes:

- Strong Buy
- Buy
- Hold
- Sell
- Strong Sell

or

Binary

Will the asset increase by more than X% during the next H candles?

where

X = 0.5%

H = 24h

### Regression

Predict

Expected Log Return

$$
r_t=\ln\left(\frac{P_{t+H}}{P_t}\right)
$$

### Probability Model

Estimate

$$
P(\text{Take Profit before Stop Loss})
$$

which is directly usable by the execution engine.

Initially use binary classification.

Regression can be added later.

# Data Pipeline

## Raw Data

↓

Download

↓

Validation

↓

Cleaning

↓

Resampling

↓

Feature Engineering

↓

Feature Store

↓

Model Training

↓

Prediction

↓

Execution

↓

Trade Logs

↓

Evaluation

## Data Validation

Before entering the pipeline every dataset is checked for

- Missing timestamps

- Duplicate candles

- Negative prices

- Missing volume

- Timezone normalization

- Market holidays

- Outliers

Invalid samples are removed or interpolated.

## Feature Store

All engineered features are stored independently from raw data.

This guarantees reproducibility.

Suggested format

Parquet

DuckDB

or PostgreSQL.

# Feature Engineering

## Price Features

OHLCV

Returns

Log Returns

Rolling Returns

High-Low Range

Open-Close Range

Gap %

## Trend Indicators

EMA

SMA

MACD

ADX

Ichimoku

## Momentum

RSI

ROC

CCI

Williams %R

## Volatility

ATR

Historical Volatility

Rolling Std

Parkinson Volatility

## Volume

OBV

VWAP

Money Flow Index

Accumulation Distribution

Volume Delta

## Time Features

Hour

Day

Week

Month

Quarter

Market Session

Holiday Flag

## Cross Asset Features

BTC

ETH

NASDAQ

S&P500

Gold

Dollar Index

Treasury Yield

Correlation Matrix

Rolling Beta

## News Features

Sentiment

Confidence

Importance

Named Entities

Company

Ticker

Headline Embedding

Recency

Decay Score

## Macroeconomic Features

Interest Rate

CPI

GDP

NFP

PMI

Unemployment

Surprise Score

Expected Value

Historical Mean

Historical Std

# Training Pipeline

Pipeline

Raw Data

↓

Feature Engineering

↓

Feature Selection

↓

Normalization

↓

Council Models

↓

Stacking

↓

Calibration

↓

Evaluation

## Feature Selection

Methods

Mutual Information

SHAP

Recursive Feature Elimination

Permutation Importance

Highly correlated features (>0.95) should be removed.

## Hyperparameter Optimization

Framework

Optuna

Optimization Metrics

Sharpe Ratio

Profit Factor

Calmar Ratio

Maximum Drawdown

Early stopping enabled whenever supported.

## Probability Calibration

Tree models often produce poorly calibrated probabilities.

Apply

Platt Scaling

or

Isotonic Regression

before execution.

This allows confidence thresholds to become meaningful.

# Confidence Engine

Each council outputs

Prediction

Confidence

The meta learner produces

Final Prediction

Final Confidence

Trades are executed only if

Confidence

>

Threshold

Example

BUY

Confidence = 0.91

↓

Execute

BUY

Confidence = 0.58

↓

Ignore

Threshold should be optimized during walk-forward testing.

Confidence calibration is mandatory.

# Risk Management

Maximum Portfolio Risk

1%

per trade

Maximum Daily Loss

3%

Maximum Weekly Drawdown

8%

After reaching limits

↓

Stop Trading

## Stop Loss

ATR Based

Example

Stop Loss

=

2 × ATR

## Take Profit

Risk Reward

2:1

or

3:1

Trailing Stop optional.

## Position Sizing

Methods

Fixed Fractional

ATR Position Sizing

Volatility Targeting

Kelly Criterion

Initially

Fixed Fractional

Risk

1%

per trade

No averaging down.

No Martingale.

No doubling positions.

Maximum simultaneous positions

5

# Execution Engine

Prediction

↓

Risk Manager

↓

Position Size

↓

Broker API

↓

Order Confirmation

↓

Trade Logger

↓

Portfolio Update

Supported Order Types

Market

Limit

Stop

Stop Limit

Execution checks

Market Open

Enough Liquidity

Spread Threshold

Slippage Threshold

API Health

Latency

Retry Logic

Every executed order receives

UUID

Timestamp

Prediction

Confidence

Model Version

Feature Version

Execution Price

Broker Response

# Transaction Cost Model

Backtests must simulate

Commission

Exchange Fees

Bid Ask Spread

Slippage

Funding Fees

Borrow Fees

Latency

Models are rejected if profitability disappears after realistic costs.

# Experiment Tracking

Framework

MLflow

Every experiment stores

Dataset Version

Feature Version

Model Version

Git Commit

Hyperparameters

Training Date

Metrics

Backtest Results

Feature Importance

SHAP Values

Confusion Matrix

Equity Curve

This guarantees reproducibility.

# Monitoring

Real Time Metrics

Portfolio Value

PnL

Open Positions

Sharpe

Drawdown

Win Rate

Latency

Prediction Confidence

Feature Drift

Data Drift

Concept Drift

Alerts

API Failure

Missing Data

Large Drawdown

Confidence Collapse

Abnormal Feature Drift

Slack / Discord notifications recommended.

# Data Versioning

Every training dataset receives a unique version.

Each version stores

- Raw data sources
- Download timestamps
- Feature generation version
- Feature list
- Time range
- Missing value handling strategy
- Normalization parameters

Suggested tools

- DVC
- LakeFS
- Git LFS (small projects)

This guarantees every experiment can be reproduced exactly.

# Features Registry

feature_name
description
source
frequency
window
dependencies
version

# Model Registry

Model
Version
Training Data
Training Date
Features
Metrics
Deployment Status
Current Production
Rollback Version

# Regime Detection

Inputs

Volatility

Volume

Returns

Macro

Sentiment

Output

Bull

Bear

Sideways

High Volatility

Crash

Recovery

The active regime determines

Council weights

Confidence threshold

Risk allocation

Retraining urgency

# Explainability

Every prediction should expose

- SHAP Values
- Top Contributing Features
- Confidence
- Active Market Regime

This helps

- Debugging
- Trust
- Strategy refinement

# Project Structure

trading-ai/

│

├── data/
│   ├── raw/
│   ├── processed/
│   ├── features/
│   └── external/
│

├── models/
│   ├── council_tabular/
│   ├── council_sequence/
│   ├── council_sentiment/
│   ├── council_microstructure/
│   └── meta/
│

├── feature_engineering/
│

├── pipelines/
│

├── backtesting/
│

├── execution/
│

├── monitoring/
│

├── experiments/

├── notebooks/

├── configs/

├── tests/

└── docs/

# Development Roadmap

Milestone 0 — Infrastructure
────────────────────────────
✓ Data ingestion
✓ Database
✓ Feature pipeline
✓ Logging
✓ Backtesting framework

Deliverable:
Clean reproducible dataset.

────────────────────────────

Milestone 1 — Baseline

Model

LightGBM

Features

Technical Indicators

Goal

Beat Buy & Hold after fees.

Deliverable

First profitable backtest.

────────────────────────────

Milestone 2 — Advanced Models

Add

XGBoost

CatBoost

LSTM

PatchTST

TFT

Compare against baseline.

────────────────────────────

Milestone 3 — Ensemble

Create

Council architecture

Stacking

Confidence model

Regime detector

Deliverable

Final ensemble.

────────────────────────────

Milestone 4 — Sentiment

Integrate

FinBERT

News

Macro Events

Entity extraction

────────────────────────────

Milestone 5 — Paper Trading

Real-time prediction

Real-time execution

Paper account

Collect

100–500 trades.

────────────────────────────

Milestone 6 — Live Trading

Initial Capital

Small

($100–500)

Increase only after

3–6 months

of profitable paper trading and statistically significant performance.

