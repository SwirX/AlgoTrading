"""Feature engineering pipeline — orchestrates indicator computation from config."""
from __future__ import annotations

import logging
from typing import Any

import pandas as pd

from feature_engineering import indicators

logger = logging.getLogger(__name__)


def build_features(
    df: pd.DataFrame,
    config: dict[str, Any],
) -> pd.DataFrame:
    """Compute all configured technical indicators and return a features DataFrame.

    The output preserves ``timestamp`` and ``symbol`` for alignment but
    these columns are excluded from the model matrix by the training
    pipeline.  Warm-up NaN values are preserved here — they are dropped
    only after features and targets are aligned.

    Parameters
    ----------
    df:
        Validated OHLCV DataFrame with columns: timestamp, symbol, open,
        high, low, close, volume.
    config:
        Feature configuration dictionary (from ``[features]`` in TOML).

    Returns
    -------
    pd.DataFrame
        Feature DataFrame with deterministic column names.
    """
    features = pd.DataFrame(
        {"timestamp": df["timestamp"], "symbol": df["symbol"]}
    )

    close = df["close"]
    high = df["high"]
    low = df["low"]

    # --- Returns ---
    features["return_1"] = indicators.simple_return(close)
    features["log_return_1"] = indicators.log_return(close)

    # --- SMA ---
    for w in config.get("sma_windows", [10, 20, 50]):
        features[f"sma_{w}"] = indicators.sma(close, window=w)

    # --- EMA ---
    for w in config.get("ema_windows", [12, 26]):
        features[f"ema_{w}"] = indicators.ema(close, span=w)

    # --- RSI ---
    rsi_window = config.get("rsi_window", 14)
    features[f"rsi_{rsi_window}"] = indicators.rsi(close, window=rsi_window)

    # --- MACD ---
    fast = config.get("macd_fast", 12)
    slow = config.get("macd_slow", 26)
    signal = config.get("macd_signal", 9)
    macd_line, signal_line, histogram = indicators.macd(
        close, fast=fast, slow=slow, signal_window=signal
    )
    features["macd_line"] = macd_line
    features["macd_signal"] = signal_line
    features["macd_histogram"] = histogram

    # --- ATR ---
    atr_window = config.get("atr_window", 14)
    features[f"atr_{atr_window}"] = indicators.atr(
        high, low, close, window=atr_window
    )

    feature_cols = [c for c in features.columns if c not in ("timestamp", "symbol")]
    logger.info(
        "Built %d features: %s", len(feature_cols), feature_cols
    )

    return features
