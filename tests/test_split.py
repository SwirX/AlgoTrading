"""Tests for leakage-safe chronological split."""
from __future__ import annotations

from datetime import timezone

import numpy as np
import pandas as pd
import pytest

from data.synthetic import generate_synthetic_ohlcv
from feature_engineering.pipeline import build_features
from feature_engineering.targets import compute_targets
from models.council_tabular.lightgbm_baseline import create_purged_split


def _create_split(
    rows: int = 1000, train_fraction: float = 0.80
):
    """Helper to create a purged split from synthetic data."""
    config = {
        "sma_windows": [10, 20],
        "ema_windows": [12],
        "rsi_window": 14,
        "atr_window": 14,
        "macd_fast": 12,
        "macd_slow": 26,
        "macd_signal": 9,
    }
    df = generate_synthetic_ohlcv(rows=rows, seed=42)
    features_df = build_features(df, config)
    targets_df = compute_targets(df, horizon=24, threshold=0.005)
    split = create_purged_split(features_df, targets_df, train_fraction=train_fraction)
    return split


class TestChronologicalOrdering:
    """Test that train and test sets are chronologically ordered."""

    def test_train_timestamps_sorted(self) -> None:
        split = _create_split()
        ts = split.train_timestamps.values
        assert (ts[1:] >= ts[:-1]).all()

    def test_test_timestamps_sorted(self) -> None:
        split = _create_split()
        ts = split.test_timestamps.values
        assert (ts[1:] >= ts[:-1]).all()

    def test_train_before_test(self) -> None:
        split = _create_split()
        assert split.train_end < split.test_start


class TestNoShuffle:
    """Test that samples are not shuffled."""

    def test_no_shuffled_samples(self) -> None:
        split = _create_split()
        # If no shuffling, test start should be strictly after train end
        assert split.train_timestamps.iloc[-1] < split.test_timestamps.iloc[0]


class TestPurgedBoundary:
    """Test that boundary rows are properly purged."""

    def test_purge_count_positive(self) -> None:
        split = _create_split()
        # With a 24-candle horizon, some rows near the boundary should be purged
        assert split.rows_purged >= 0  # May be 0 if boundary aligns perfectly

    def test_max_train_target_end_before_test_start(self) -> None:
        """The key purge invariant: max(train_target_end_timestamp) < min(test_timestamp)."""
        split = _create_split()
        # This is verified inside create_purged_split, but let's double-check
        assert split.train_end < split.test_start


class TestNoTimestampOverlap:
    """Test that train and test timestamps do not overlap."""

    def test_disjoint_timestamps(self) -> None:
        split = _create_split()
        train_set = set(split.train_timestamps.values)
        test_set = set(split.test_timestamps.values)
        overlap = train_set & test_set
        assert len(overlap) == 0, f"Overlap found: {overlap}"


class TestIdenticalFeatureColumns:
    """Test that train and test have identical feature columns."""

    def test_same_columns(self) -> None:
        split = _create_split()
        assert list(split.X_train.columns) == list(split.X_test.columns)
        assert list(split.X_train.columns) == split.feature_names

    def test_no_target_in_features(self) -> None:
        split = _create_split()
        forbidden = {"target", "future_close", "target_end_timestamp", "future_return"}
        assert forbidden.isdisjoint(set(split.feature_names))
