"""Tests for binary target formulation."""
from __future__ import annotations

from datetime import timezone

import numpy as np
import pandas as pd
import pytest

from feature_engineering.targets import compute_targets


def _make_close_series(n: int = 50) -> pd.DataFrame:
    """Create a minimal OHLCV-like DataFrame for target computation."""
    timestamps = pd.date_range("2024-01-01", periods=n, freq="1h", tz=timezone.utc)
    close = pd.Series(100.0 + np.arange(n, dtype=float) * 0.1)
    return pd.DataFrame({
        "timestamp": timestamps,
        "symbol": "TEST",
        "close": close,
    })


class TestExactBoundary:
    """Test that exactly +0.5% is class 0 (strictly greater required)."""

    def test_exact_threshold_is_class_0(self) -> None:
        # Construct a series where future return is exactly 0.5%
        n = 30
        timestamps = pd.date_range("2024-01-01", periods=n, freq="1h", tz=timezone.utc)
        close = np.full(n, 100.0)
        # C_{t+24} / C_t - 1 = 0.005 → C_24 = 100.5
        close[24] = 100.5  # Exactly 0.5% return from row 0

        df = pd.DataFrame({
            "timestamp": timestamps,
            "symbol": "TEST",
            "close": close,
        })

        targets = compute_targets(df, horizon=24, threshold=0.005)
        # Row 0: return = 100.5/100 - 1 = 0.005 → NOT strictly greater → class 0
        assert targets.loc[0, "target"] == 0


class TestAboveBoundary:
    """Test that values above 0.5% are class 1."""

    def test_above_threshold_is_class_1(self) -> None:
        n = 30
        timestamps = pd.date_range("2024-01-01", periods=n, freq="1h", tz=timezone.utc)
        close = np.full(n, 100.0)
        close[24] = 101.0  # 1% return → above threshold

        df = pd.DataFrame({
            "timestamp": timestamps,
            "symbol": "TEST",
            "close": close,
        })

        targets = compute_targets(df, horizon=24, threshold=0.005)
        assert targets.loc[0, "target"] == 1


class TestAlignment:
    """Test correct 24-candle alignment."""

    def test_24_candle_offset(self) -> None:
        n = 50
        df = _make_close_series(n)
        targets = compute_targets(df, horizon=24, threshold=0.005)

        # target_end_timestamp for row 0 should be timestamp of row 24
        expected_end = df["timestamp"].iloc[24]
        actual_end = targets["target_end_timestamp"].iloc[0]
        assert pd.Timestamp(actual_end) == expected_end

    def test_future_return_uses_correct_close(self) -> None:
        n = 50
        df = _make_close_series(n)
        targets = compute_targets(df, horizon=24, threshold=0.005)

        # Verify future return for row 5
        c_t = df["close"].iloc[5]
        c_t_h = df["close"].iloc[29]  # 5 + 24
        expected = c_t_h / c_t - 1
        np.testing.assert_almost_equal(targets["future_return"].iloc[5], expected)


class TestFinalRowsMissing:
    """Test that the final H target values remain missing before filtering."""

    def test_final_24_are_nan(self) -> None:
        n = 50
        df = _make_close_series(n)
        targets = compute_targets(df, horizon=24, threshold=0.005)

        # Last 24 rows should have NaN target
        last_24 = targets["target"].iloc[-24:]
        assert last_24.isna().all(), "Final 24 target values should be NaN"

    def test_non_final_have_values(self) -> None:
        n = 50
        df = _make_close_series(n)
        targets = compute_targets(df, horizon=24, threshold=0.005)

        # First n-24 rows should have values
        first_part = targets["target"].iloc[:n - 24]
        assert first_part.notna().all(), "Non-final target values should not be NaN"


class TestFutureCloseNotInFeatures:
    """Test that future close is not included in the feature matrix."""

    def test_target_df_columns(self) -> None:
        n = 50
        df = _make_close_series(n)
        targets = compute_targets(df, horizon=24, threshold=0.005)

        # Target DataFrame should not have 'close' or 'open' etc.
        # It should only have keys + target metadata
        allowed = {"timestamp", "symbol", "target", "future_return", "target_end_timestamp"}
        assert set(targets.columns) == allowed
