"""Technical indicator functions — pure, independently testable.

Every function uses only data at or before time *t* (no lookahead).
Rolling windows always use ``center=False``.
Warm-up NaN values are preserved — never silently replaced with zeros.
No target-related calculations are allowed in this module.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Returns
# ---------------------------------------------------------------------------

def simple_return(close: pd.Series) -> pd.Series:
    """One-candle simple return: R_t = C_t / C_{t-1} - 1.

    Parameters
    ----------
    close:
        Close price series.

    Returns
    -------
    pd.Series
        Simple returns with NaN at index 0.
    """
    return close / close.shift(1) - 1.0


def log_return(close: pd.Series) -> pd.Series:
    """One-candle log return: r_t = ln(C_t / C_{t-1}).

    Parameters
    ----------
    close:
        Close price series.

    Returns
    -------
    pd.Series
        Log returns with NaN at index 0.
    """
    return np.log(close / close.shift(1))


# ---------------------------------------------------------------------------
# Moving Averages
# ---------------------------------------------------------------------------

def sma(series: pd.Series, window: int) -> pd.Series:
    """Simple Moving Average.

    Parameters
    ----------
    series:
        Input price series.
    window:
        Rolling window size.

    Returns
    -------
    pd.Series
        SMA values with NaN for warm-up period.
    """
    return series.rolling(window=window, center=False, min_periods=window).mean()


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential Moving Average.

    Parameters
    ----------
    series:
        Input price series.
    span:
        EMA span (number of periods).

    Returns
    -------
    pd.Series
        EMA values.
    """
    return series.ewm(span=span, adjust=False, min_periods=span).mean()


# ---------------------------------------------------------------------------
# RSI (Wilder-style smoothing)
# ---------------------------------------------------------------------------

def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Relative Strength Index with Wilder-style smoothing.

    Parameters
    ----------
    close:
        Close price series.
    window:
        RSI lookback period (default 14).

    Returns
    -------
    pd.Series
        RSI values in [0, 100] with NaN for warm-up period.
    """
    delta = close.diff()

    gain = delta.where(delta > 0, 0.0)
    loss = (-delta).where(delta < 0, 0.0)

    # Wilder smoothing: equivalent to EWM with alpha = 1/window
    avg_gain = gain.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()

    rs = avg_gain / avg_loss
    result = 100.0 - (100.0 / (1.0 + rs))

    # Where avg_loss is zero, RSI is 100
    result = result.where(avg_loss > 0, 100.0)
    # Preserve warm-up NaN
    result.iloc[:window] = np.nan
    return result


# ---------------------------------------------------------------------------
# MACD
# ---------------------------------------------------------------------------

def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal_window: int = 9,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """MACD indicator: line, signal, and histogram.

    Parameters
    ----------
    close:
        Close price series.
    fast:
        Fast EMA span.
    slow:
        Slow EMA span.
    signal_window:
        Signal line EMA span.

    Returns
    -------
    tuple[pd.Series, pd.Series, pd.Series]
        ``(macd_line, signal_line, histogram)``
    """
    ema_fast = ema(close, span=fast)
    ema_slow = ema(close, span=slow)
    macd_line = ema_fast - ema_slow
    signal_line = macd_line.ewm(
        span=signal_window, adjust=False, min_periods=signal_window
    ).mean()
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram


# ---------------------------------------------------------------------------
# ATR (Wilder-style)
# ---------------------------------------------------------------------------

def true_range(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
) -> pd.Series:
    """True Range: max(H-L, |H-C_{t-1}|, |L-C_{t-1}|).

    Parameters
    ----------
    high:
        High price series.
    low:
        Low price series.
    close:
        Close price series.

    Returns
    -------
    pd.Series
        True range values (NaN at index 0 due to prev close).
    """
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def atr(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """Average True Range with Wilder-style smoothing.

    Parameters
    ----------
    high:
        High price series.
    low:
        Low price series.
    close:
        Close price series.
    window:
        ATR smoothing period.

    Returns
    -------
    pd.Series
        ATR values with NaN for warm-up period.
    """
    tr = true_range(high, low, close)
    result = tr.ewm(alpha=1.0 / window, min_periods=window, adjust=False).mean()
    # Ensure warm-up rows remain NaN
    result.iloc[:window] = np.nan
    return result
