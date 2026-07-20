"""Long-only event-driven backtesting engine.

Execution rules:
- Signal generated after candle *t* closes.
- Enter at candle *t+1* open.
- Exit at candle *t+H* close.
- At most one open position at a time.
- Half-spread on each side; commission on both entry and exit.
- No short selling, no leverage, no stop-loss/take-profit in this MVP.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Trade:
    """Record of a single backtest trade."""

    signal_timestamp: pd.Timestamp
    entry_timestamp: pd.Timestamp
    exit_timestamp: pd.Timestamp
    predicted_probability: float
    entry_mid_price: float
    entry_fill_price: float
    exit_mid_price: float
    exit_fill_price: float
    entry_commission: float
    exit_commission: float
    gross_return: float
    net_return: float
    equity_before: float
    equity_after: float
    holding_period_candles: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "signal_timestamp": str(self.signal_timestamp),
            "entry_timestamp": str(self.entry_timestamp),
            "exit_timestamp": str(self.exit_timestamp),
            "predicted_probability": self.predicted_probability,
            "entry_mid_price": self.entry_mid_price,
            "entry_fill_price": self.entry_fill_price,
            "exit_mid_price": self.exit_mid_price,
            "exit_fill_price": self.exit_fill_price,
            "entry_commission": self.entry_commission,
            "exit_commission": self.exit_commission,
            "gross_return": self.gross_return,
            "net_return": self.net_return,
            "equity_before": self.equity_before,
            "equity_after": self.equity_after,
            "holding_period_candles": self.holding_period_candles,
        }


@dataclass
class BacktestResult:
    """Container for full backtest output."""

    trades: list[Trade] = field(default_factory=list)
    equity_curve: list[dict[str, Any]] = field(default_factory=list)
    initial_cash: float = 0.0
    final_equity: float = 0.0
    config: dict[str, Any] = field(default_factory=dict)

    def trade_ledger(self) -> list[dict[str, Any]]:
        """Return all trades as a list of dictionaries."""
        return [t.to_dict() for t in self.trades]


def run_backtest(
    ohlcv_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
    horizon: int = 24,
    initial_cash: float = 10_000.0,
    probability_threshold: float = 0.50,
    commission_bps: float = 5.0,
    spread_bps: float = 2.0,
    position_fraction: float = 1.0,
) -> BacktestResult:
    """Run a long-only event-driven backtest on held-out test predictions.

    Parameters
    ----------
    ohlcv_df:
        Full OHLCV DataFrame (must cover the test period plus H extra bars).
    predictions_df:
        DataFrame with ``timestamp`` and ``probability`` columns
        (positive-class probability for each test-set candle).
    horizon:
        Holding period in candles (H).
    initial_cash:
        Starting cash.
    probability_threshold:
        Minimum predicted probability to enter a trade.
    commission_bps:
        Commission in basis points (charged on each side).
    spread_bps:
        Full bid-ask spread in basis points.
    position_fraction:
        Fraction of current equity to deploy per trade.

    Returns
    -------
    BacktestResult
    """
    c = commission_bps / 10_000.0
    s = spread_bps / 10_000.0

    # Build a timestamp -> row-index map for fast lookups
    ohlcv = ohlcv_df.sort_values("timestamp").reset_index(drop=True)
    # Normalize timestamps to pd.Timestamp for reliable matching
    ohlcv_timestamps = pd.to_datetime(ohlcv["timestamp"], utc=True)
    ts_to_idx: dict[pd.Timestamp, int] = {
        ts: i for i, ts in enumerate(ohlcv_timestamps)
    }

    preds = predictions_df.sort_values("timestamp").reset_index(drop=True)
    preds["timestamp"] = pd.to_datetime(preds["timestamp"], utc=True)

    cash = initial_cash
    trades: list[Trade] = []
    equity_curve: list[dict[str, Any]] = [
        {"timestamp": str(preds["timestamp"].iloc[0]), "equity": cash}
    ]

    position_exit_idx: int = -1  # index in ohlcv where current position exits

    for _, row in preds.iterrows():
        signal_ts = row["timestamp"]
        prob = float(row["probability"])

        # Skip if probability below threshold
        if prob < probability_threshold:
            continue

        # Find signal bar index in OHLCV
        signal_idx = ts_to_idx.get(signal_ts)
        if signal_idx is None:
            continue

        # Entry at t+1 open
        entry_idx = signal_idx + 1
        # Exit at t+H close
        exit_idx = signal_idx + horizon

        if entry_idx >= len(ohlcv) or exit_idx >= len(ohlcv):
            continue  # Not enough future bars

        # Skip if a position is currently open
        if entry_idx <= position_exit_idx:
            continue

        entry_mid = float(ohlcv.at[entry_idx, "open"])
        exit_mid = float(ohlcv.at[exit_idx, "close"])

        # Apply half-spread
        entry_fill = entry_mid * (1.0 + s / 2.0)
        exit_fill = exit_mid * (1.0 - s / 2.0)

        # Position sizing
        deploy = cash * position_fraction
        if deploy <= 0:
            continue

        # Entry commission
        entry_comm = deploy * c
        invested = deploy - entry_comm

        # Number of units
        units = invested / entry_fill

        # Exit value
        gross_exit_value = units * exit_fill
        exit_comm = gross_exit_value * c
        net_exit_value = gross_exit_value - exit_comm

        # Returns
        gross_ret = exit_fill / entry_fill - 1.0
        net_ret = net_exit_value / deploy - 1.0

        equity_before = cash
        cash = cash - deploy + net_exit_value
        equity_after = cash

        position_exit_idx = exit_idx

        trade = Trade(
            signal_timestamp=signal_ts,
            entry_timestamp=ohlcv.at[entry_idx, "timestamp"],
            exit_timestamp=ohlcv.at[exit_idx, "timestamp"],
            predicted_probability=prob,
            entry_mid_price=entry_mid,
            entry_fill_price=entry_fill,
            exit_mid_price=exit_mid,
            exit_fill_price=exit_fill,
            entry_commission=entry_comm,
            exit_commission=exit_comm,
            gross_return=gross_ret,
            net_return=net_ret,
            equity_before=equity_before,
            equity_after=equity_after,
            holding_period_candles=horizon,
        )
        trades.append(trade)
        equity_curve.append(
            {"timestamp": str(trade.exit_timestamp), "equity": equity_after}
        )

    result = BacktestResult(
        trades=trades,
        equity_curve=equity_curve,
        initial_cash=initial_cash,
        final_equity=cash,
        config={
            "horizon": horizon,
            "initial_cash": initial_cash,
            "probability_threshold": probability_threshold,
            "commission_bps": commission_bps,
            "spread_bps": spread_bps,
            "position_fraction": position_fraction,
        },
    )

    logger.info(
        "Backtest complete: %d trades, initial=%.2f, final=%.2f",
        len(trades),
        initial_cash,
        cash,
    )
    return result
