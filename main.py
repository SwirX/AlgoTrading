"""Root entry point for the trading AI platform.

Usage:
    # Backtesting mode
    python main.py --config configs/default.toml
    python main.py --config configs/default.toml --source binance --symbol BTCUSDT --interval 1h

    # Paper trading mode (continuous)
    python main.py --paper --config configs/paper_trading.toml --symbol AAPL

    # Retrain model
    python main.py --retrain --config configs/paper_trading.toml

    # Prediction stats
    python main.py --stats
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from monitoring.logging_config import setup_logging
from pipelines.baseline_pipeline import load_config, print_summary, run_pipeline

logger = logging.getLogger(__name__)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Trading AI — Backtest, Paper Trade, or Retrain",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to TOML configuration file",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Data source override: 'synthetic', 'binance', 'alpaca'",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=None,
        help="Trading symbol override (e.g. BTCUSDT, AAPL)",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default=None,
        help="Candle interval override (e.g. 1h, 1d)",
    )
    parser.add_argument(
        "--paper",
        action="store_true",
        help="Run in continuous paper trading mode",
    )
    parser.add_argument(
        "--retrain",
        action="store_true",
        help="Force retrain the model and exit",
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show prediction statistics and exit",
    )
    parser.add_argument(
        "--initial-capital",
        type=float,
        default=None,
        help="Paper trading initial capital override",
    )

    args = parser.parse_args()

    # --- Prediction stats mode ---
    if args.stats:
        from data.prediction_tracker import PredictionTracker
        tracker = PredictionTracker()
        stats = tracker.get_prediction_stats()
        print("\n=== PREDICTION STATS ===")
        print(f"Total predictions: {stats['total_predictions']}")
        print(f"Resolved:          {stats['resolved']}")
        print(f"Accuracy:          {stats['accuracy']}%")
        print(f"Avg actual return: {stats['avg_actual_return']}%")
        print("========================\n")
        tracker.close()
        return 0

    # --- Paper trading mode ---
    if args.paper:
        config_path = Path(args.config) if args.config else Path("configs/paper_trading.toml")
        if not config_path.exists():
            print(f"Config not found: {config_path}", file=sys.stderr)
            return 1

        import tomllib
        with open(config_path, "rb") as f:
            config = tomllib.load(f)

        if args.source:
            config.setdefault("data", {})["source"] = args.source
        if args.symbol:
            config.setdefault("data", {})["symbol"] = args.symbol
        if args.interval:
            config.setdefault("data", {})["interval"] = args.interval
        if args.initial_capital is not None:
            config.setdefault("paper_trading", {})["initial_capital"] = args.initial_capital

        setup_logging(run_dir=Path("logs"))

        from execution.paper_runner import PaperRunner
        runner = PaperRunner(config)
        runner.run()
        return 0

    # --- Retrain mode ---
    if args.retrain:
        config_path = Path(args.config) if args.config else Path("configs/paper_trading.toml")
        if not config_path.exists():
            print(f"Config not found: {config_path}", file=sys.stderr)
            return 1

        import tomllib
        with open(config_path, "rb") as f:
            config = tomllib.load(f)

        setup_logging(run_dir=Path("logs"))
        from pipelines.auto_trainer import AutoTrainer
        trainer = AutoTrainer(
            db_path=config.get("paths", {}).get("duckdb", "data/processed/trading.duckdb"),
            config=config,
        )
        result = trainer.retrain(force=True)
        print("\n=== RETRAIN RESULT ===")
        if result.get("success"):
            print(f"Deployed:   {result.get('deployed', False)}")
            print(f"Sharpe:     {result.get('sharpe', 0):.4f}")
            print(f"Win Rate:   {result.get('win_rate', 0):.2f}")
            print(f"Trades:     {result.get('trade_count', 0)}")
            print(f"Max DD:     {result.get('max_drawdown', 0):.2%}")
            print(f"Accuracy:   {result.get('accuracy', 0):.2%}")
        else:
            print(f"Failed: {result.get('reason', 'unknown')}")
        print("=======================\n")
        return 0

    # --- Backtesting mode (default) ---
    config_path = Path(args.config) if args.config else Path("configs/default.toml")
    if not config_path.exists():
        print(f"Config not found: {config_path}", file=sys.stderr)
        return 1

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    try:
        cfg = load_config(
            config_path,
            overrides={
                "source": args.source,
                "symbol": args.symbol,
                "interval": args.interval,
            },
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    run_dir = Path(cfg.experiments_path) / run_id
    setup_logging(run_dir=run_dir)

    logger.info("Starting backtest run: %s", run_id)

    try:
        results = run_pipeline(cfg, run_dir)
        print_summary(results)
        return 0
    except Exception:
        logger.exception("Pipeline failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
