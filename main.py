"""Root entry point for the trading AI platform MVP.

Usage:
    python main.py --config configs/default.toml
    python main.py --config configs/default.toml --source binance --symbol BTCUSDT --interval 1h
"""
from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

from monitoring.logging_config import setup_logging
from pipelines.baseline_pipeline import load_config, print_summary, run_pipeline


def main() -> int:
    """Run the baseline trading pipeline.

    Returns
    -------
    int
        Exit code (0 on success, 1 on failure).
    """
    parser = argparse.ArgumentParser(
        description="Trading AI MVP — LightGBM Baseline Pipeline",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.toml",
        help="Path to TOML configuration file (default: configs/default.toml)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=None,
        help="Data source override: 'synthetic' or 'binance'",
    )
    parser.add_argument(
        "--symbol",
        type=str,
        default=None,
        help="Trading pair symbol override (e.g. BTCUSDT)",
    )
    parser.add_argument(
        "--interval",
        type=str,
        default=None,
        help="Candle interval override (e.g. 1h)",
    )

    args = parser.parse_args()

    # Create run directory
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    config_path = Path(args.config)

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

    logger = logging.getLogger(__name__)
    logger.info("Starting pipeline run: %s", run_id)
    logger.info("Architecture document fallback: PLAN.v1.md (no ARCHITECTURE.md found)")

    try:
        results = run_pipeline(cfg, run_dir)
        print_summary(results)
        return 0
    except Exception:
        logger.exception("Pipeline failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
