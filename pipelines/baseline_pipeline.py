"""Baseline pipeline — orchestrates the full MVP workflow.

Steps:
1. Load configuration
2. Download or generate raw OHLCV
3. Save raw data
4. Validate and clean
5. Save processed data
6. Generate features
7. Generate targets (separately)
8. Persist features and targets (separately)
9. Create the purged chronological split
10. Train LightGBM
11. Produce test probabilities
12. Run the test-period backtest
13. Calculate classification and trading metrics
14. Save all artifacts
"""
from __future__ import annotations

import json
import logging
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from backtesting.engine import run_backtest
from backtesting.metrics import compute_backtest_metrics
from data.download import get_provider
from data.storage import StorageManager
from data.synthetic import generate_synthetic_ohlcv
from data.validation import validate_and_clean
from feature_engineering.pipeline import build_features
from feature_engineering.targets import compute_targets
from models.council_tabular.lightgbm_baseline import (
    LightGBMBaseline,
    compute_classification_metrics,
    create_purged_split,
)
from monitoring.logging_config import setup_logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    """Validated pipeline configuration from TOML."""

    # data
    source: str = "synthetic"
    symbol: str = "BTCUSDT"
    interval: str = "1h"
    rows: int = 5000
    seed: int = 42
    strict_validation: bool = True

    # features
    sma_windows: list[int] = field(default_factory=lambda: [10, 20, 50])
    ema_windows: list[int] = field(default_factory=lambda: [12, 26])
    rsi_window: int = 14
    atr_window: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9

    # target
    horizon_candles: int = 24
    return_threshold: float = 0.005

    # split
    train_fraction: float = 0.80

    # model
    n_estimators: int = 300
    learning_rate: float = 0.05
    num_leaves: int = 31
    random_state: int = 42

    # backtest
    initial_cash: float = 10_000.0
    probability_threshold: float = 0.50
    commission_bps: float = 5.0
    spread_bps: float = 2.0
    position_fraction: float = 1.0

    # paths
    duckdb_path: str = "data/processed/trading.duckdb"
    experiments_path: str = "experiments"

    def feature_config(self) -> dict[str, Any]:
        """Return feature settings as a dictionary."""
        return {
            "sma_windows": self.sma_windows,
            "ema_windows": self.ema_windows,
            "rsi_window": self.rsi_window,
            "atr_window": self.atr_window,
            "macd_fast": self.macd_fast,
            "macd_slow": self.macd_slow,
            "macd_signal": self.macd_signal,
        }

    def target_config(self) -> dict[str, Any]:
        """Return target settings as a dictionary."""
        return {
            "horizon_candles": self.horizon_candles,
            "return_threshold": self.return_threshold,
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the full config for persistence."""
        return {
            "data": {
                "source": self.source,
                "symbol": self.symbol,
                "interval": self.interval,
                "rows": self.rows,
                "seed": self.seed,
                "strict_validation": self.strict_validation,
            },
            "features": self.feature_config(),
            "target": self.target_config(),
            "split": {"train_fraction": self.train_fraction},
            "model": {
                "n_estimators": self.n_estimators,
                "learning_rate": self.learning_rate,
                "num_leaves": self.num_leaves,
                "random_state": self.random_state,
            },
            "backtest": {
                "initial_cash": self.initial_cash,
                "probability_threshold": self.probability_threshold,
                "commission_bps": self.commission_bps,
                "spread_bps": self.spread_bps,
                "position_fraction": self.position_fraction,
            },
            "paths": {
                "duckdb": self.duckdb_path,
                "experiments": self.experiments_path,
            },
        }


def load_config(
    config_path: Path,
    overrides: dict[str, Any] | None = None,
) -> PipelineConfig:
    """Load and validate configuration from a TOML file.

    Parameters
    ----------
    config_path:
        Path to the TOML config file.
    overrides:
        CLI overrides that take precedence over file values.

    Returns
    -------
    PipelineConfig

    Raises
    ------
    ValueError
        On invalid configuration values.
    FileNotFoundError
        If the config file does not exist.
    """
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "rb") as f:
        raw = tomllib.load(f)

    cfg = PipelineConfig()

    # Data section
    data = raw.get("data", {})
    cfg.source = data.get("source", cfg.source)
    cfg.symbol = data.get("symbol", cfg.symbol)
    cfg.interval = data.get("interval", cfg.interval)
    cfg.rows = data.get("rows", cfg.rows)
    cfg.seed = data.get("seed", cfg.seed)
    cfg.strict_validation = data.get("strict_validation", cfg.strict_validation)

    # Features section
    feat = raw.get("features", {})
    cfg.sma_windows = feat.get("sma_windows", cfg.sma_windows)
    cfg.ema_windows = feat.get("ema_windows", cfg.ema_windows)
    cfg.rsi_window = feat.get("rsi_window", cfg.rsi_window)
    cfg.atr_window = feat.get("atr_window", cfg.atr_window)
    cfg.macd_fast = feat.get("macd_fast", cfg.macd_fast)
    cfg.macd_slow = feat.get("macd_slow", cfg.macd_slow)
    cfg.macd_signal = feat.get("macd_signal", cfg.macd_signal)

    # Target section
    target = raw.get("target", {})
    cfg.horizon_candles = target.get("horizon_candles", cfg.horizon_candles)
    cfg.return_threshold = target.get("return_threshold", cfg.return_threshold)

    # Split section
    split = raw.get("split", {})
    cfg.train_fraction = split.get("train_fraction", cfg.train_fraction)

    # Model section
    model = raw.get("model", {})
    cfg.n_estimators = model.get("n_estimators", cfg.n_estimators)
    cfg.learning_rate = model.get("learning_rate", cfg.learning_rate)
    cfg.num_leaves = model.get("num_leaves", cfg.num_leaves)
    cfg.random_state = model.get("random_state", cfg.random_state)

    # Backtest section
    bt = raw.get("backtest", {})
    cfg.initial_cash = bt.get("initial_cash", cfg.initial_cash)
    cfg.probability_threshold = bt.get("probability_threshold", cfg.probability_threshold)
    cfg.commission_bps = bt.get("commission_bps", cfg.commission_bps)
    cfg.spread_bps = bt.get("spread_bps", cfg.spread_bps)
    cfg.position_fraction = bt.get("position_fraction", cfg.position_fraction)

    # Paths section
    paths = raw.get("paths", {})
    cfg.duckdb_path = paths.get("duckdb", cfg.duckdb_path)
    cfg.experiments_path = paths.get("experiments", cfg.experiments_path)

    # Apply CLI overrides
    if overrides:
        if "source" in overrides and overrides["source"] is not None:
            cfg.source = overrides["source"]
        if "symbol" in overrides and overrides["symbol"] is not None:
            cfg.symbol = overrides["symbol"]
        if "interval" in overrides and overrides["interval"] is not None:
            cfg.interval = overrides["interval"]

    # Validate
    _validate_config(cfg)

    return cfg


def _validate_config(cfg: PipelineConfig) -> None:
    """Validate configuration values and raise on errors."""
    if cfg.rows < 100:
        raise ValueError(f"data.rows must be >= 100, got {cfg.rows}")
    if cfg.horizon_candles < 1:
        raise ValueError(f"target.horizon_candles must be >= 1, got {cfg.horizon_candles}")
    if cfg.return_threshold < 0:
        raise ValueError(f"target.return_threshold must be >= 0, got {cfg.return_threshold}")
    if not 0 < cfg.train_fraction < 1:
        raise ValueError(f"split.train_fraction must be in (0,1), got {cfg.train_fraction}")
    if cfg.initial_cash <= 0:
        raise ValueError(f"backtest.initial_cash must be > 0, got {cfg.initial_cash}")
    if cfg.commission_bps < 0:
        raise ValueError(f"backtest.commission_bps must be >= 0, got {cfg.commission_bps}")
    if cfg.spread_bps < 0:
        raise ValueError(f"backtest.spread_bps must be >= 0, got {cfg.spread_bps}")
    if not 0 < cfg.position_fraction <= 1:
        raise ValueError(f"backtest.position_fraction must be in (0,1], got {cfg.position_fraction}")
    for w in cfg.sma_windows:
        if w < 1:
            raise ValueError(f"features.sma_windows values must be >= 1, got {w}")
    for w in cfg.ema_windows:
        if w < 1:
            raise ValueError(f"features.ema_windows values must be >= 1, got {w}")
    if cfg.macd_fast >= cfg.macd_slow:
        raise ValueError(
            f"features.macd_fast ({cfg.macd_fast}) must be < macd_slow ({cfg.macd_slow})"
        )


# ---------------------------------------------------------------------------
# Pipeline execution
# ---------------------------------------------------------------------------

def run_pipeline(cfg: PipelineConfig, run_dir: Path) -> dict[str, Any]:
    """Execute the complete baseline pipeline.

    Parameters
    ----------
    cfg:
        Validated pipeline configuration.
    run_dir:
        Directory under ``experiments/`` for this run's artifacts.

    Returns
    -------
    dict[str, Any]
        Combined results dictionary for the final summary.
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    project_root = Path.cwd()

    # Save effective config
    config_path = run_dir / "config.json"
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(cfg.to_dict(), f, indent=2)
    logger.info("Configuration: %s", json.dumps(cfg.to_dict(), indent=2))

    # ---- Step 1–2: Data ingestion ----
    logger.info("=" * 60)
    logger.info("STEP 1-2: Data Ingestion (source=%s)", cfg.source)
    logger.info("=" * 60)

    if cfg.source == "synthetic":
        raw_df = generate_synthetic_ohlcv(
            symbol=cfg.symbol,
            rows=cfg.rows,
            seed=cfg.seed,
        )
    else:
        provider = get_provider(cfg.source)
        raw_df = provider.fetch(
            symbol=cfg.symbol,
            interval=cfg.interval,
            limit=cfg.rows,
        )

    logger.info("Raw data: %d rows, %s to %s",
                len(raw_df), raw_df["timestamp"].min(), raw_df["timestamp"].max())

    # ---- Step 3: Save raw data ----
    storage = StorageManager(project_root / cfg.duckdb_path)
    try:
        storage.save_raw(raw_df, project_root / "data" / "raw")

        # ---- Step 4: Validate and clean ----
        logger.info("=" * 60)
        logger.info("STEP 3-4: Validation and Cleaning")
        logger.info("=" * 60)

        clean_df, validation_report = validate_and_clean(
            raw_df,
            strict=cfg.strict_validation,
            expected_freq=cfg.interval,
        )
        logger.info("Validation: %s", validation_report.to_dict())

        # ---- Step 5: Save processed data ----
        storage.save_clean(clean_df, project_root / "data" / "processed")

        # Save validation report
        val_path = run_dir / "validation_report.json"
        with open(val_path, "w", encoding="utf-8") as f:
            json.dump(validation_report.to_dict(), f, indent=2)

        # ---- Step 6: Generate features ----
        logger.info("=" * 60)
        logger.info("STEP 5-6: Feature Engineering")
        logger.info("=" * 60)

        features_df = build_features(clean_df, cfg.feature_config())

        # ---- Step 7: Generate targets ----
        targets_df = compute_targets(
            clean_df,
            horizon=cfg.horizon_candles,
            threshold=cfg.return_threshold,
        )

        # ---- Step 8: Persist features and targets separately ----
        storage.save_features(features_df, project_root / "data" / "features")
        storage.save_targets(targets_df, project_root / "data" / "features")

        # Save dataset metadata
        meta = StorageManager.build_metadata(
            source=cfg.source,
            symbol=cfg.symbol,
            interval=cfg.interval,
            row_count=len(clean_df),
            time_range=(
                str(clean_df["timestamp"].min()),
                str(clean_df["timestamp"].max()),
            ),
            seed=cfg.seed if cfg.source == "synthetic" else None,
            feature_settings=cfg.feature_config(),
            target_settings=cfg.target_config(),
            validation_summary=validation_report.to_dict(),
        )
        StorageManager.save_metadata(meta, run_dir / "dataset_metadata.json")

        # ---- Step 9: Purged chronological split ----
        logger.info("=" * 60)
        logger.info("STEP 7-9: Split, Train, Predict")
        logger.info("=" * 60)

        split = create_purged_split(
            features_df, targets_df, train_fraction=cfg.train_fraction
        )

        # Log class balance
        train_pos = int(split.y_train.sum())
        train_neg = int(len(split.y_train) - train_pos)
        test_pos = int(split.y_test.sum())
        test_neg = int(len(split.y_test) - test_pos)
        logger.info("Train class balance: 0=%d, 1=%d (%.1f%% positive)",
                     train_neg, train_pos,
                     100 * train_pos / len(split.y_train) if len(split.y_train) > 0 else 0)
        logger.info("Test class balance:  0=%d, 1=%d (%.1f%% positive)",
                     test_neg, test_pos,
                     100 * test_pos / len(split.y_test) if len(split.y_test) > 0 else 0)

        # Save feature column manifest
        manifest_path = run_dir / "feature_columns.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(split.feature_names, f, indent=2)

        # ---- Step 10: Train LightGBM ----
        model = LightGBMBaseline(
            n_estimators=cfg.n_estimators,
            learning_rate=cfg.learning_rate,
            num_leaves=cfg.num_leaves,
            random_state=cfg.random_state,
        )
        model.fit(split.X_train, split.y_train)

        # ---- Step 11: Produce test probabilities ----
        y_pred_proba = model.predict_proba(split.X_test)

        # Save test predictions
        predictions_df = pd.DataFrame({
            "timestamp": split.test_timestamps.values,
            "probability": y_pred_proba[:, 1],
            "predicted_class": (y_pred_proba[:, 1] >= cfg.probability_threshold).astype(int),
            "actual_class": split.y_test,
        })
        predictions_df.to_csv(run_dir / "test_predictions.csv", index=False)

        # ---- Step 12: Classification metrics ----
        logger.info("=" * 60)
        logger.info("STEP 10-12: Backtest and Metrics")
        logger.info("=" * 60)

        class_metrics = compute_classification_metrics(
            split.y_test, y_pred_proba, threshold=cfg.probability_threshold
        )
        logger.info("Classification metrics: %s", class_metrics)

        with open(run_dir / "classification_metrics.json", "w", encoding="utf-8") as f:
            json.dump(class_metrics, f, indent=2)

        # ---- Step 13: Backtest ----
        bt_predictions = pd.DataFrame({
            "timestamp": split.test_timestamps.values,
            "probability": y_pred_proba[:, 1],
        })

        bt_result = run_backtest(
            ohlcv_df=clean_df,
            predictions_df=bt_predictions,
            horizon=cfg.horizon_candles,
            initial_cash=cfg.initial_cash,
            probability_threshold=cfg.probability_threshold,
            commission_bps=cfg.commission_bps,
            spread_bps=cfg.spread_bps,
            position_fraction=cfg.position_fraction,
        )

        bt_metrics = compute_backtest_metrics(
            bt_result,
            ohlcv_df=clean_df,
            test_start=split.test_start,
            test_end=split.test_end,
        )

        # ---- Step 14: Save all artifacts ----
        model.save(run_dir / "model.txt")

        with open(run_dir / "backtest_metrics.json", "w", encoding="utf-8") as f:
            json.dump(bt_metrics, f, indent=2)

        with open(run_dir / "trade_ledger.json", "w", encoding="utf-8") as f:
            json.dump(bt_result.trade_ledger(), f, indent=2)

        with open(run_dir / "equity_curve.json", "w", encoding="utf-8") as f:
            json.dump(bt_result.equity_curve, f, indent=2)

        # Split summary
        with open(run_dir / "split_summary.json", "w", encoding="utf-8") as f:
            json.dump(split.summary(), f, indent=2, default=str)

    finally:
        storage.close()

    # ---- Build combined results ----
    results = {
        "run_dir": str(run_dir),
        "split": split.summary(),
        "classification_metrics": class_metrics,
        "backtest_metrics": bt_metrics,
        "trade_count": len(bt_result.trades),
    }

    return results


def print_summary(results: dict[str, Any]) -> None:
    """Print a concise final summary to stdout."""
    split = results["split"]
    cm = results["classification_metrics"]
    bm = results["backtest_metrics"]

    print("\n" + "=" * 60)
    print("  TRADING AI MVP — RUN SUMMARY")
    print("=" * 60)

    print(f"\n  Train period: {split['train_period']}")
    print(f"  Test period:  {split['test_period']}")
    print(f"  Train size:   {split['train_size']}  |  Test size: {split['test_size']}")
    print(f"  Purged rows:  {split['rows_purged']}")

    print(f"\n  --- Classification Metrics ---")
    print(f"  Accuracy:   {cm['accuracy']:.4f}")
    print(f"  Precision:  {cm['precision']:.4f}")
    print(f"  Recall:     {cm['recall']:.4f}")
    print(f"  F1 Score:   {cm['f1']:.4f}")
    roc = cm['roc_auc']
    if isinstance(roc, float):
        print(f"  ROC AUC:    {roc:.4f}")
    else:
        print(f"  ROC AUC:    {roc}")

    print(f"\n  --- Backtest Metrics ---")
    print(f"  Strategy net return:   {bm['net_total_return']:+.4f} ({bm['net_total_return']*100:+.2f}%)")
    print(f"  Buy & Hold return:     {bm['buy_and_hold_return_after_costs']:+.4f} ({bm['buy_and_hold_return_after_costs']*100:+.2f}%)")
    print(f"  Excess return:         {bm['strategy_excess_return']:+.4f}")
    print(f"  Max drawdown:          {bm['max_drawdown']:.4f} ({bm['max_drawdown']*100:.2f}%)")
    print(f"  Sharpe ratio:          {bm['annualized_sharpe']:.2f}")
    print(f"  Trade count:           {bm['trade_count']}")
    print(f"  Win rate:              {bm['win_rate']:.2f}")
    beats = bm['beats_buy_and_hold_after_fees']
    verdict = "YES" if beats else "NO"
    print(f"\n  Beats Buy & Hold after fees? {verdict}")

    print(f"\n  Artifacts saved to: {results['run_dir']}")
    print("=" * 60 + "\n")
