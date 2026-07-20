"""Tests for the backtesting engine and metrics."""
from __future__ import annotations

from datetime import timezone

import numpy as np
import pandas as pd
import pytest

from backtesting.engine import Trade, run_backtest
from backtesting.metrics import compute_backtest_metrics


def _make_deterministic_ohlcv(n: int = 100) -> pd.DataFrame:
    """Create deterministic OHLCV data where prices are predictable."""
    timestamps = pd.date_range("2024-01-01", periods=n, freq="1h", tz=timezone.utc)
    # Linear price increase: close = 100 + i * 0.1
    close = 100.0 + np.arange(n, dtype=float) * 0.1
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + 0.05
    low = np.minimum(open_, close) - 0.05
    volume = np.full(n, 50.0)

    return pd.DataFrame({
        "timestamp": timestamps,
        "symbol": "TEST",
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


class TestSignalDelay:
    """Test that entry happens one candle after the signal."""

    def test_one_candle_delay(self) -> None:
        ohlcv = _make_deterministic_ohlcv(100)
        # Signal at row 10
        preds = pd.DataFrame({
            "timestamp": [ohlcv["timestamp"].iloc[10]],
            "probability": [0.9],
        })
        result = run_backtest(
            ohlcv, preds, horizon=24,
            initial_cash=10000, probability_threshold=0.5,
            commission_bps=0, spread_bps=0,
        )
        assert len(result.trades) == 1
        trade = result.trades[0]
        # Entry at row 11 open
        assert trade.entry_timestamp == ohlcv["timestamp"].iloc[11]


class TestEntryExitTimestamps:
    """Test correct entry and exit timestamps."""

    def test_exit_at_signal_plus_horizon(self) -> None:
        ohlcv = _make_deterministic_ohlcv(100)
        preds = pd.DataFrame({
            "timestamp": [ohlcv["timestamp"].iloc[10]],
            "probability": [0.9],
        })
        result = run_backtest(
            ohlcv, preds, horizon=24,
            initial_cash=10000, probability_threshold=0.5,
            commission_bps=0, spread_bps=0,
        )
        trade = result.trades[0]
        # Exit at row 10+24=34 close
        assert trade.exit_timestamp == ohlcv["timestamp"].iloc[34]


class TestHalfSpread:
    """Test that half-spread is applied on each side."""

    def test_spread_application(self) -> None:
        ohlcv = _make_deterministic_ohlcv(100)
        spread_bps = 10.0  # 10 bps total
        s = spread_bps / 10_000

        preds = pd.DataFrame({
            "timestamp": [ohlcv["timestamp"].iloc[10]],
            "probability": [0.9],
        })

        result = run_backtest(
            ohlcv, preds, horizon=24,
            initial_cash=10000, probability_threshold=0.5,
            commission_bps=0, spread_bps=spread_bps,
        )
        trade = result.trades[0]

        entry_mid = float(ohlcv.at[11, "open"])
        exit_mid = float(ohlcv.at[34, "close"])

        expected_entry_fill = entry_mid * (1 + s / 2)
        expected_exit_fill = exit_mid * (1 - s / 2)

        np.testing.assert_almost_equal(trade.entry_fill_price, expected_entry_fill, decimal=6)
        np.testing.assert_almost_equal(trade.exit_fill_price, expected_exit_fill, decimal=6)


class TestCommission:
    """Test that commission is charged on both sides."""

    def test_commission_both_sides(self) -> None:
        ohlcv = _make_deterministic_ohlcv(100)
        commission_bps = 5.0
        c = commission_bps / 10_000
        initial = 10_000.0

        preds = pd.DataFrame({
            "timestamp": [ohlcv["timestamp"].iloc[10]],
            "probability": [0.9],
        })

        result = run_backtest(
            ohlcv, preds, horizon=24,
            initial_cash=initial, probability_threshold=0.5,
            commission_bps=commission_bps, spread_bps=0,
        )
        trade = result.trades[0]

        # Entry commission on deployed amount
        expected_entry_comm = initial * c
        np.testing.assert_almost_equal(trade.entry_commission, expected_entry_comm, decimal=2)

        # Exit commission on gross exit value
        assert trade.exit_commission > 0


class TestNetReturn:
    """Test correct net return arithmetic."""

    def test_net_return_with_costs(self) -> None:
        ohlcv = _make_deterministic_ohlcv(100)
        result = run_backtest(
            ohlcv, 
            pd.DataFrame({
                "timestamp": [ohlcv["timestamp"].iloc[10]],
                "probability": [0.9],
            }),
            horizon=24, initial_cash=10000, probability_threshold=0.5,
            commission_bps=5, spread_bps=2,
        )
        trade = result.trades[0]

        # Net return should be less than gross return (costs eat into it)
        # With rising prices, gross should be positive
        assert trade.gross_return > 0  # Prices are rising
        assert trade.net_return < trade.gross_return  # Costs reduce return


class TestNoOverlappingTrades:
    """Test that no two trades overlap in time."""

    def test_overlapping_signals_skipped(self) -> None:
        ohlcv = _make_deterministic_ohlcv(200)
        # Signals every 5 candles — many will overlap with horizon=24
        timestamps = [ohlcv["timestamp"].iloc[i] for i in range(10, 100, 5)]
        preds = pd.DataFrame({
            "timestamp": timestamps,
            "probability": [0.9] * len(timestamps),
        })

        result = run_backtest(
            ohlcv, preds, horizon=24,
            initial_cash=10000, probability_threshold=0.5,
            commission_bps=0, spread_bps=0,
        )

        # Check no overlaps
        for i in range(len(result.trades) - 1):
            current_exit = result.trades[i].exit_timestamp
            next_entry = result.trades[i + 1].entry_timestamp
            assert next_entry > current_exit, (
                f"Trade {i+1} entry ({next_entry}) overlaps with "
                f"trade {i} exit ({current_exit})"
            )


class TestZeroTrades:
    """Test behavior when no trades are generated."""

    def test_no_signals_above_threshold(self) -> None:
        ohlcv = _make_deterministic_ohlcv(100)
        preds = pd.DataFrame({
            "timestamp": [ohlcv["timestamp"].iloc[10]],
            "probability": [0.1],  # Below default threshold of 0.5
        })

        result = run_backtest(
            ohlcv, preds, horizon=24,
            initial_cash=10000, probability_threshold=0.5,
        )
        assert len(result.trades) == 0
        assert result.final_equity == 10000.0

    def test_zero_trade_metrics(self) -> None:
        ohlcv = _make_deterministic_ohlcv(100)
        preds = pd.DataFrame({
            "timestamp": [ohlcv["timestamp"].iloc[10]],
            "probability": [0.1],
        })

        result = run_backtest(
            ohlcv, preds, horizon=24,
            initial_cash=10000, probability_threshold=0.5,
        )

        metrics = compute_backtest_metrics(
            result, ohlcv,
            test_start=ohlcv["timestamp"].iloc[10],
            test_end=ohlcv["timestamp"].iloc[-1],
        )
        assert metrics["trade_count"] == 0
        assert metrics["win_rate"] == 0.0
        assert metrics["net_total_return"] == 0.0


class TestBuyAndHoldCosts:
    """Test that Buy & Hold uses comparable costs."""

    def test_bh_includes_spread_and_commission(self) -> None:
        ohlcv = _make_deterministic_ohlcv(100)
        preds = pd.DataFrame({
            "timestamp": [ohlcv["timestamp"].iloc[10]],
            "probability": [0.9],
        })

        # Run with costs
        result = run_backtest(
            ohlcv, preds, horizon=24,
            initial_cash=10000, probability_threshold=0.5,
            commission_bps=5, spread_bps=2,
        )

        metrics = compute_backtest_metrics(
            result, ohlcv,
            test_start=ohlcv["timestamp"].iloc[10],
            test_end=ohlcv["timestamp"].iloc[-1],
        )

        # B&H return should be less than raw price change (due to costs)
        raw_entry = float(ohlcv["open"].iloc[10])
        raw_exit = float(ohlcv["close"].iloc[-1])
        raw_return = raw_exit / raw_entry - 1.0

        assert metrics["buy_and_hold_return_after_costs"] < raw_return
