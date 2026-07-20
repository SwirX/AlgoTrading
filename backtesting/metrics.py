"""Backtesting performance metrics with Buy & Hold comparison.

Handles zero-trade and zero-volatility edge cases safely.
"""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from backtesting.engine import BacktestResult

logger = logging.getLogger(__name__)


def compute_backtest_metrics(
    result: BacktestResult,
    ohlcv_df: pd.DataFrame,
    test_start: pd.Timestamp,
    test_end: pd.Timestamp,
    candles_per_year: float = 8760.0,
) -> dict[str, Any]:
    """Compute comprehensive backtest metrics and Buy & Hold comparison.

    Parameters
    ----------
    result:
        Output from :func:`backtesting.engine.run_backtest`.
    ohlcv_df:
        Full OHLCV DataFrame (for Buy & Hold calculation).
    test_start:
        First timestamp in the test period.
    test_end:
        Last timestamp in the test period.
    candles_per_year:
        Number of candles per year (8760 for 1-hour candles).

    Returns
    -------
    dict[str, Any]
        All required performance metrics.
    """
    initial = result.initial_cash
    final = result.final_equity
    trades = result.trades
    n_trades = len(trades)

    # --- Basic metrics ---
    net_total_return = (final / initial - 1.0) if initial > 0 else 0.0

    # Test period length in candles
    test_ohlcv = ohlcv_df[
        (ohlcv_df["timestamp"] >= test_start)
        & (ohlcv_df["timestamp"] <= test_end)
    ].sort_values("timestamp")
    n_test_candles = len(test_ohlcv)

    # Annualized return
    years = n_test_candles / candles_per_year if candles_per_year > 0 else 1.0
    if years > 0 and final > 0 and initial > 0:
        annualized_return = (final / initial) ** (1.0 / years) - 1.0
    else:
        annualized_return = 0.0

    # --- Trade-level metrics ---
    if n_trades > 0:
        returns = np.array([t.net_return for t in trades])
        win_rate = float(np.mean(returns > 0))
        avg_return = float(np.mean(returns))

        # Profit factor
        gross_profits = float(np.sum(returns[returns > 0]))
        gross_losses = float(np.abs(np.sum(returns[returns < 0])))
        profit_factor = (
            gross_profits / gross_losses if gross_losses > 0 else float("inf")
        )

        # Annualized Sharpe ratio
        if len(returns) > 1 and np.std(returns) > 0:
            trades_per_year = candles_per_year / result.config.get("horizon", 24)
            sharpe = float(
                np.mean(returns) / np.std(returns) * np.sqrt(trades_per_year)
            )
        else:
            sharpe = 0.0

        # Maximum drawdown from equity curve
        equities = [initial] + [t.equity_after for t in trades]
        peak = equities[0]
        max_dd = 0.0
        for eq in equities:
            if eq > peak:
                peak = eq
            dd = (peak - eq) / peak if peak > 0 else 0.0
            if dd > max_dd:
                max_dd = dd

        # Exposure: fraction of test period spent in a position
        total_holding = sum(t.holding_period_candles for t in trades)
        exposure = total_holding / n_test_candles if n_test_candles > 0 else 0.0
    else:
        win_rate = 0.0
        avg_return = 0.0
        profit_factor = 0.0
        sharpe = 0.0
        max_dd = 0.0
        exposure = 0.0

    # --- Buy & Hold comparison with equivalent costs ---
    c = result.config.get("commission_bps", 5.0) / 10_000.0
    s = result.config.get("spread_bps", 2.0) / 10_000.0

    if len(test_ohlcv) >= 2:
        bh_entry_mid = float(test_ohlcv["open"].iloc[0])
        bh_exit_mid = float(test_ohlcv["close"].iloc[-1])

        bh_entry_fill = bh_entry_mid * (1.0 + s / 2.0)
        bh_exit_fill = bh_exit_mid * (1.0 - s / 2.0)

        # Commission on both sides
        bh_deploy = initial
        bh_entry_comm = bh_deploy * c
        bh_invested = bh_deploy - bh_entry_comm
        bh_units = bh_invested / bh_entry_fill
        bh_gross_exit = bh_units * bh_exit_fill
        bh_exit_comm = bh_gross_exit * c
        bh_net_exit = bh_gross_exit - bh_exit_comm

        bh_return = bh_net_exit / bh_deploy - 1.0
    else:
        bh_return = 0.0

    excess_return = net_total_return - bh_return
    beats_bh = net_total_return > bh_return

    metrics: dict[str, Any] = {
        "initial_equity": initial,
        "final_equity": final,
        "net_total_return": net_total_return,
        "annualized_return": annualized_return,
        "annualized_sharpe": sharpe,
        "max_drawdown": max_dd,
        "trade_count": n_trades,
        "win_rate": win_rate,
        "avg_trade_return": avg_return,
        "profit_factor": profit_factor,
        "exposure": exposure,
        "buy_and_hold_return_after_costs": bh_return,
        "strategy_excess_return": excess_return,
        "beats_buy_and_hold_after_fees": beats_bh,
        "test_period": f"{test_start} to {test_end}",
        "test_candles": n_test_candles,
        "cost_assumptions": {
            "commission_bps": result.config.get("commission_bps", 5.0),
            "spread_bps": result.config.get("spread_bps", 2.0),
        },
    }

    logger.info(
        "Strategy return=%.4f, B&H return=%.4f, excess=%.4f, beats_bh=%s, "
        "trades=%d, sharpe=%.2f, max_dd=%.4f",
        net_total_return,
        bh_return,
        excess_return,
        beats_bh,
        n_trades,
        sharpe,
        max_dd,
    )

    return metrics
