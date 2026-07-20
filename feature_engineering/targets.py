"""Binary target formulation for the trading classifier.

The target is:
    y_t = 1 if C_{t+H} / C_t - 1 > X  else 0

where H = horizon_candles (default 24) and X = return_threshold (default 0.005).

Only this module may access future rows. The final H labels are kept as NaN
(nullable integer) and are never incorrectly converted to class 0.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_targets(
    df: pd.DataFrame,
    horizon: int = 24,
    threshold: float = 0.005,
) -> pd.DataFrame:
    """Compute the binary classification target.

    Parameters
    ----------
    df:
        DataFrame with at least ``timestamp``, ``symbol``, and ``close`` columns.
    horizon:
        Number of candles ahead for the future close (H).
    threshold:
        Minimum return for class 1 (X).  Strictly greater than, so
        exactly X is class 0.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns: ``timestamp``, ``symbol``, ``target``,
        ``future_return``, ``target_end_timestamp``.
        ``target`` is a nullable Int8 (NaN for the final H rows).
    """
    if horizon < 1:
        raise ValueError(f"horizon must be >= 1, got {horizon}")
    if threshold < 0:
        raise ValueError(f"threshold must be >= 0, got {threshold}")

    close = df["close"].values
    n = len(close)

    # Future close exactly H candles ahead (uses positive shift = lookahead)
    future_close = np.empty(n, dtype=np.float64)
    future_close[:] = np.nan
    if n > horizon:
        future_close[:n - horizon] = close[horizon:]

    # Future return
    current_close = close.astype(np.float64)
    future_return = future_close / current_close - 1.0

    # Binary target: strictly greater than threshold → 1, else 0
    # NaN comparisons correctly produce NaN (not False → 0)
    target = np.where(
        np.isnan(future_return),
        np.nan,
        np.where(future_return > threshold, 1.0, 0.0),
    )

    # Target end timestamp: the timestamp of C_{t+H}
    timestamps = df["timestamp"].values
    target_end_ts = np.full(n, np.datetime64("NaT", "ns"), dtype="datetime64[ns]")
    if n > horizon:
        target_end_ts[:n - horizon] = timestamps[horizon:]

    result = pd.DataFrame(
        {
            "timestamp": df["timestamp"].values,
            "symbol": df["symbol"].values,
            "target": target,
            "future_return": future_return,
            "target_end_timestamp": target_end_ts,
        }
    )

    # Store as nullable integer to preserve NaN distinction
    result["target"] = result["target"].astype("Int8")

    # Restore timezone info on timestamp columns
    if hasattr(df["timestamp"].dt, "tz") and df["timestamp"].dt.tz is not None:
        tz = df["timestamp"].dt.tz
        result["timestamp"] = pd.to_datetime(result["timestamp"]).dt.tz_localize(tz)
        result["target_end_timestamp"] = pd.to_datetime(
            result["target_end_timestamp"]
        ).dt.tz_localize(tz)

    valid_count = int(result["target"].notna().sum())
    class_1_count = int((result["target"] == 1).sum())
    class_0_count = int((result["target"] == 0).sum())
    na_count = int(result["target"].isna().sum())

    logger.info(
        "Computed targets: %d valid (%d class-1, %d class-0), %d NaN (final %d rows)",
        valid_count,
        class_1_count,
        class_0_count,
        na_count,
        horizon,
    )

    return result
