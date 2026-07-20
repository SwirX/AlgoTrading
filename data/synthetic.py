"""Deterministic synthetic OHLCV data generator for offline testing."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def generate_synthetic_ohlcv(
    symbol: str = "BTCUSDT",
    rows: int = 5000,
    seed: int = 42,
    start: datetime | None = None,
    interval_hours: int = 1,
) -> pd.DataFrame:
    """Generate deterministic, realistic-enough OHLCV data.

    Uses a geometric random walk (lognormal returns) to produce a price
    series where ``open[t]`` is based on the previous close, high and low
    are valid around open and close, and volume is always positive.

    Parameters
    ----------
    symbol:
        Ticker symbol string attached to every row.
    rows:
        Number of candles to generate (≥1).
    seed:
        Numpy random seed for reproducibility.
    start:
        UTC-aware start timestamp. Defaults to 2020-01-01 00:00 UTC.
    interval_hours:
        Hours between candles.

    Returns
    -------
    pd.DataFrame
        Canonical OHLCV DataFrame sorted chronologically.
    """
    if rows < 1:
        raise ValueError(f"rows must be >= 1, got {rows}")

    rng = np.random.default_rng(seed)

    if start is None:
        start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    elif start.tzinfo is None:
        start = start.replace(tzinfo=timezone.utc)

    timestamps = pd.date_range(
        start=start,
        periods=rows,
        freq=f"{interval_hours}h",
        tz=timezone.utc,
    )

    # Geometric random walk: log-returns ~ N(mu, sigma^2)
    mu = 0.00002  # slight drift
    sigma = 0.008  # per-candle volatility
    log_returns = rng.normal(mu, sigma, size=rows)

    # Build close prices from cumulative returns
    initial_price = 30_000.0  # BTC-like starting price
    close = initial_price * np.exp(np.cumsum(log_returns))

    # open[0] = initial_price, open[t] = close[t-1] for t >= 1
    open_ = np.empty(rows)
    open_[0] = initial_price
    open_[1:] = close[:-1]

    # Intra-candle noise for high/low
    wick_up = rng.exponential(0.003, size=rows)
    wick_down = rng.exponential(0.003, size=rows)

    candle_max = np.maximum(open_, close)
    candle_min = np.minimum(open_, close)

    high = candle_max * (1.0 + wick_up)
    low = candle_min * (1.0 - wick_down)

    # Ensure positivity
    low = np.maximum(low, candle_min * 0.99)
    low = np.maximum(low, 1e-8)

    # Volume: lognormal, centered around 100 BTC
    volume = rng.lognormal(mean=np.log(100.0), sigma=0.5, size=rows)

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "symbol": symbol,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )

    # Ensure correct dtypes
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype(np.float64)

    logger.info(
        "Generated %d synthetic candles for %s (seed=%d, range=%s to %s)",
        rows,
        symbol,
        seed,
        timestamps[0].isoformat(),
        timestamps[-1].isoformat(),
    )
    return df
