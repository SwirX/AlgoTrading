"""Tests for OHLCV data validation and cleaning."""
from __future__ import annotations

from datetime import timezone

import numpy as np
import pandas as pd
import pytest

from data.validation import ValidationError, validate_and_clean, validate_ohlcv


def _make_ohlcv(n: int = 10, freq: str = "1h") -> pd.DataFrame:
    """Create a minimal valid OHLCV DataFrame."""
    timestamps = pd.date_range("2024-01-01", periods=n, freq=freq, tz=timezone.utc)
    rng = np.random.default_rng(42)
    close = 100.0 + np.cumsum(rng.normal(0, 1, n))
    open_ = np.roll(close, 1)
    open_[0] = close[0]
    high = np.maximum(open_, close) + rng.uniform(0.1, 0.5, n)
    low = np.minimum(open_, close) - rng.uniform(0.1, 0.5, n)
    volume = rng.uniform(10, 100, n)

    return pd.DataFrame({
        "timestamp": timestamps,
        "symbol": "TEST",
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": volume,
    })


class TestValidOHCVAcceptance:
    """Test that valid OHLCV data passes validation."""

    def test_valid_data_passes(self) -> None:
        df = _make_ohlcv()
        report = validate_ohlcv(df)
        assert report.is_valid
        assert report.total_violations == 0

    def test_valid_data_strict_mode(self) -> None:
        df = _make_ohlcv()
        cleaned, report = validate_and_clean(df, strict=True)
        assert report.is_valid
        assert len(cleaned) == len(df)


class TestDuplicateDetection:
    """Test duplicate candle detection."""

    def test_detects_duplicates(self) -> None:
        df = _make_ohlcv()
        # Add a duplicate row
        df = pd.concat([df, df.iloc[[3]]], ignore_index=True)
        report = validate_ohlcv(df)
        assert report.duplicate_candles > 0
        assert not report.is_valid

    def test_strict_mode_fails_on_duplicates(self) -> None:
        df = _make_ohlcv()
        df = pd.concat([df, df.iloc[[3]]], ignore_index=True)
        with pytest.raises(ValidationError):
            validate_and_clean(df, strict=True)


class TestMissingCandleDetection:
    """Test missing timestamp gap detection."""

    def test_detects_gap(self) -> None:
        df = _make_ohlcv(20)
        # Remove rows to create a gap
        df = df.drop(index=[5, 6, 7]).reset_index(drop=True)
        report = validate_ohlcv(df, expected_freq="1h")
        assert report.missing_timestamps > 0


class TestMissingValueDetection:
    """Test missing value detection."""

    def test_detects_nan_close(self) -> None:
        df = _make_ohlcv()
        df.loc[3, "close"] = np.nan
        report = validate_ohlcv(df)
        assert "close" in report.missing_values
        assert not report.is_valid


class TestNegativePriceRejection:
    """Test negative and zero price rejection."""

    def test_negative_close(self) -> None:
        df = _make_ohlcv()
        df.loc[2, "close"] = -10.0
        report = validate_ohlcv(df)
        assert "close" in report.non_positive_prices

    def test_zero_price(self) -> None:
        df = _make_ohlcv()
        df.loc[2, "open"] = 0.0
        report = validate_ohlcv(df)
        assert "open" in report.non_positive_prices


class TestNegativeVolumeRejection:
    """Test negative volume rejection."""

    def test_negative_volume(self) -> None:
        df = _make_ohlcv()
        df.loc[4, "volume"] = -5.0
        report = validate_ohlcv(df)
        assert report.negative_volume > 0
        assert not report.is_valid


class TestInvalidHighLowRejection:
    """Test OHLC consistency violations."""

    def test_high_below_open_close(self) -> None:
        df = _make_ohlcv()
        # Set high below the max of open and close
        df.loc[3, "high"] = min(df.loc[3, "open"], df.loc[3, "close"]) - 1.0
        report = validate_ohlcv(df)
        assert report.ohlc_high_violations > 0

    def test_low_above_open_close(self) -> None:
        df = _make_ohlcv()
        # Set low above the min of open and close
        df.loc[3, "low"] = max(df.loc[3, "open"], df.loc[3, "close"]) + 1.0
        report = validate_ohlcv(df)
        assert report.ohlc_low_violations > 0


class TestUTCNormalization:
    """Test UTC timezone handling."""

    def test_detects_naive_timestamps(self) -> None:
        df = _make_ohlcv()
        df["timestamp"] = df["timestamp"].dt.tz_localize(None)
        report = validate_ohlcv(df)
        assert report.non_utc_timestamps > 0

    def test_non_strict_localizes_to_utc(self) -> None:
        df = _make_ohlcv()
        df["timestamp"] = df["timestamp"].dt.tz_localize(None)
        cleaned, report = validate_and_clean(df, strict=False)
        assert cleaned["timestamp"].dt.tz is not None
