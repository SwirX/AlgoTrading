"""Tests for technical indicator functions and leakage prevention."""
from __future__ import annotations

from datetime import timezone

import numpy as np
import pandas as pd
import pytest

from data.synthetic import generate_synthetic_ohlcv
from feature_engineering import indicators
from feature_engineering.pipeline import build_features


class TestSimpleReturn:
    """Test simple one-candle return."""

    def test_manual_values(self) -> None:
        close = pd.Series([100.0, 105.0, 102.0, 110.0])
        result = indicators.simple_return(close)
        assert np.isnan(result.iloc[0])
        np.testing.assert_almost_equal(result.iloc[1], 0.05)
        np.testing.assert_almost_equal(result.iloc[2], 102.0 / 105.0 - 1.0)
        np.testing.assert_almost_equal(result.iloc[3], 110.0 / 102.0 - 1.0)


class TestLogReturn:
    """Test log return."""

    def test_manual_values(self) -> None:
        close = pd.Series([100.0, 105.0, 102.0])
        result = indicators.log_return(close)
        assert np.isnan(result.iloc[0])
        np.testing.assert_almost_equal(result.iloc[1], np.log(105.0 / 100.0))
        np.testing.assert_almost_equal(result.iloc[2], np.log(102.0 / 105.0))


class TestSMA:
    """Test Simple Moving Average."""

    def test_manual_values(self) -> None:
        series = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0])
        result = indicators.sma(series, window=3)
        assert np.isnan(result.iloc[0])
        assert np.isnan(result.iloc[1])
        np.testing.assert_almost_equal(result.iloc[2], 2.0)  # (1+2+3)/3
        np.testing.assert_almost_equal(result.iloc[3], 3.0)  # (2+3+4)/3
        np.testing.assert_almost_equal(result.iloc[4], 4.0)  # (3+4+5)/3


class TestEMA:
    """Test Exponential Moving Average."""

    def test_returns_correct_length(self) -> None:
        series = pd.Series(range(1, 21), dtype=float)
        result = indicators.ema(series, span=5)
        assert len(result) == len(series)

    def test_warmup_nan(self) -> None:
        series = pd.Series(range(1, 21), dtype=float)
        result = indicators.ema(series, span=5)
        # First span-1 values should be NaN
        assert result.iloc[:4].isna().all()


class TestRSI:
    """Test RSI with Wilder-style smoothing."""

    def test_warmup_nan(self) -> None:
        close = pd.Series(range(1, 50), dtype=float)
        result = indicators.rsi(close, window=14)
        # First 'window' values should be NaN
        assert result.iloc[:14].isna().all()
        assert result.iloc[14:].notna().all()

    def test_range(self) -> None:
        rng = np.random.default_rng(42)
        close = pd.Series(100 + np.cumsum(rng.normal(0, 1, 100)))
        result = indicators.rsi(close, window=14)
        valid = result.dropna()
        assert (valid >= 0).all()
        assert (valid <= 100).all()


class TestMACD:
    """Test MACD indicator."""

    def test_returns_three_series(self) -> None:
        close = pd.Series(np.linspace(100, 200, 100))
        macd_line, signal, histogram = indicators.macd(close)
        assert len(macd_line) == 100
        assert len(signal) == 100
        assert len(histogram) == 100

    def test_histogram_is_macd_minus_signal(self) -> None:
        rng = np.random.default_rng(42)
        close = pd.Series(100 + np.cumsum(rng.normal(0, 1, 100)))
        macd_line, signal, histogram = indicators.macd(close)
        np.testing.assert_array_almost_equal(
            histogram.dropna().values,
            (macd_line - signal).dropna().values,
        )


class TestATR:
    """Test ATR with Wilder-style smoothing."""

    def test_warmup_nan(self) -> None:
        n = 50
        close = pd.Series(100 + np.arange(n, dtype=float))
        high = close + 1.0
        low = close - 1.0
        result = indicators.atr(high, low, close, window=14)
        assert result.iloc[:14].isna().all()
        assert result.iloc[14:].notna().all()

    def test_positive_values(self) -> None:
        rng = np.random.default_rng(42)
        n = 100
        close = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)))
        high = close + rng.uniform(0.5, 2, n)
        low = close - rng.uniform(0.5, 2, n)
        result = indicators.atr(high, low, close, window=14)
        valid = result.dropna()
        assert (valid > 0).all()


class TestLeakagePrevention:
    """Future-perturbation leakage test.

    1. Compute features for a deterministic dataset.
    2. Change OHLCV values only after a cutoff.
    3. Recompute features.
    4. Assert that every feature at or before the cutoff is unchanged.
    """

    def test_future_perturbation_does_not_affect_past_features(self) -> None:
        config = {
            "sma_windows": [10, 20],
            "ema_windows": [12],
            "rsi_window": 14,
            "atr_window": 14,
            "macd_fast": 12,
            "macd_slow": 26,
            "macd_signal": 9,
        }

        # Generate base dataset
        df = generate_synthetic_ohlcv(rows=200, seed=42)
        features_before = build_features(df, config)

        # Cutoff at row 100
        cutoff_idx = 100
        cutoff_ts = df["timestamp"].iloc[cutoff_idx]

        # Perturb future data (after cutoff)
        df_perturbed = df.copy()
        rng = np.random.default_rng(999)
        n_future = len(df) - cutoff_idx - 1
        df_perturbed.loc[cutoff_idx + 1:, "close"] *= (1 + rng.normal(0, 0.1, n_future))
        df_perturbed.loc[cutoff_idx + 1:, "high"] = (
            df_perturbed.loc[cutoff_idx + 1:, "close"] * 1.01
        )
        df_perturbed.loc[cutoff_idx + 1:, "low"] = (
            df_perturbed.loc[cutoff_idx + 1:, "close"] * 0.99
        )

        features_after = build_features(df_perturbed, config)

        # Feature columns (exclude timestamp and symbol)
        feat_cols = [c for c in features_before.columns if c not in ("timestamp", "symbol")]

        # All features at or before cutoff must be unchanged
        before_cutoff = features_before["timestamp"] <= cutoff_ts
        for col in feat_cols:
            orig = features_before.loc[before_cutoff, col].values
            perturbed = features_after.loc[before_cutoff, col].values

            # Both should have NaN in same positions
            nan_mask = np.isnan(orig) & np.isnan(perturbed)
            valid_mask = ~np.isnan(orig) & ~np.isnan(perturbed)

            # All NaN positions should match
            assert np.isnan(orig).sum() == np.isnan(perturbed).sum(), (
                f"Feature {col}: NaN count mismatch at/before cutoff"
            )

            # All valid values should be identical
            if valid_mask.any():
                np.testing.assert_array_almost_equal(
                    orig[valid_mask],
                    perturbed[valid_mask],
                    decimal=10,
                    err_msg=f"Feature {col} changed at/before cutoff after future perturbation",
                )
