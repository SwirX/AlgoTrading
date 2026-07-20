"""OHLCV data validation and cleaning with structured reporting."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timezone

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = ["timestamp", "symbol", "open", "high", "low", "close", "volume"]
PRICE_COLUMNS = ["open", "high", "low", "close"]
NUMERIC_COLUMNS = ["open", "high", "low", "close", "volume"]


@dataclass
class ValidationReport:
    """Structured report of all validation violations found."""

    missing_columns: list[str] = field(default_factory=list)
    dtype_errors: list[str] = field(default_factory=list)
    non_utc_timestamps: int = 0
    duplicate_candles: int = 0
    missing_timestamps: int = 0
    missing_values: dict[str, int] = field(default_factory=dict)
    non_finite_values: dict[str, int] = field(default_factory=dict)
    non_positive_prices: dict[str, int] = field(default_factory=dict)
    negative_volume: int = 0
    ohlc_high_violations: int = 0
    ohlc_low_violations: int = 0
    chronological_violations: int = 0
    total_violations: int = 0
    rows_before: int = 0
    rows_after: int = 0
    rows_dropped: int = 0
    rows_imputed: int = 0
    is_valid: bool = True

    def compute_total(self) -> None:
        """Recompute the total violation count from individual counts."""
        self.total_violations = (
            len(self.missing_columns)
            + len(self.dtype_errors)
            + self.non_utc_timestamps
            + self.duplicate_candles
            + self.missing_timestamps
            + sum(self.missing_values.values())
            + sum(self.non_finite_values.values())
            + sum(self.non_positive_prices.values())
            + self.negative_volume
            + self.ohlc_high_violations
            + self.ohlc_low_violations
            + self.chronological_violations
        )
        self.is_valid = self.total_violations == 0

    def to_dict(self) -> dict:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "missing_columns": self.missing_columns,
            "dtype_errors": self.dtype_errors,
            "non_utc_timestamps": self.non_utc_timestamps,
            "duplicate_candles": self.duplicate_candles,
            "missing_timestamps": self.missing_timestamps,
            "missing_values": self.missing_values,
            "non_finite_values": self.non_finite_values,
            "non_positive_prices": self.non_positive_prices,
            "negative_volume": self.negative_volume,
            "ohlc_high_violations": self.ohlc_high_violations,
            "ohlc_low_violations": self.ohlc_low_violations,
            "chronological_violations": self.chronological_violations,
            "total_violations": self.total_violations,
            "rows_before": self.rows_before,
            "rows_after": self.rows_after,
            "rows_dropped": self.rows_dropped,
            "rows_imputed": self.rows_imputed,
            "is_valid": self.is_valid,
        }


class ValidationError(Exception):
    """Raised in strict mode when validation violations are found."""

    def __init__(self, report: ValidationReport) -> None:
        self.report = report
        super().__init__(
            f"Validation failed with {report.total_violations} violation(s). "
            f"Details: {report.to_dict()}"
        )


def validate_ohlcv(
    df: pd.DataFrame,
    expected_freq: str = "1h",
) -> ValidationReport:
    """Run all validation checks and return a structured report.

    Parameters
    ----------
    df:
        OHLCV DataFrame to validate.
    expected_freq:
        Expected candle frequency for gap detection (e.g. ``"1h"``).

    Returns
    -------
    ValidationReport
    """
    report = ValidationReport(rows_before=len(df))

    # 1. Required columns
    for col in REQUIRED_COLUMNS:
        if col not in df.columns:
            report.missing_columns.append(col)
    if report.missing_columns:
        report.compute_total()
        return report

    # 2. Timestamp parsing and UTC normalization
    if not pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        report.dtype_errors.append("timestamp is not datetime64")
    elif df["timestamp"].dt.tz is None:
        report.non_utc_timestamps = len(df)
    elif str(df["timestamp"].dt.tz) != "UTC":
        report.non_utc_timestamps = len(df)

    # 3. Numeric dtypes
    for col in NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            report.dtype_errors.append(f"{col} is not numeric")

    # 4. Chronological order
    if pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        ts = df["timestamp"]
        out_of_order = (ts.diff().dropna() < pd.Timedelta(0)).sum()
        report.chronological_violations = int(out_of_order)

    # 5. Duplicate candles
    dupes = df.duplicated(subset=["symbol", "timestamp"], keep=False)
    report.duplicate_candles = int(dupes.sum())

    # 6. Missing timestamps (gaps)
    if pd.api.types.is_datetime64_any_dtype(df["timestamp"]) and len(df) > 1:
        expected_delta = pd.tseries.frequencies.to_offset(expected_freq)
        if expected_delta is not None:
            actual_deltas = df["timestamp"].diff().dropna()
            gaps = (actual_deltas > expected_delta).sum()
            report.missing_timestamps = int(gaps)

    # 7. Missing or non-finite values
    for col in NUMERIC_COLUMNS:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            na_count = int(df[col].isna().sum())
            if na_count > 0:
                report.missing_values[col] = na_count
            inf_count = int(np.isinf(df[col].values).sum()) if np.issubdtype(df[col].dtype, np.floating) else 0
            if inf_count > 0:
                report.non_finite_values[col] = inf_count

    # 8. Prices <= 0
    for col in PRICE_COLUMNS:
        if col in df.columns and pd.api.types.is_numeric_dtype(df[col]):
            bad = int((df[col] <= 0).sum())
            if bad > 0:
                report.non_positive_prices[col] = bad

    # 9. Negative volume
    if "volume" in df.columns and pd.api.types.is_numeric_dtype(df["volume"]):
        report.negative_volume = int((df["volume"] < 0).sum())

    # 10. OHLC consistency
    if all(c in df.columns for c in PRICE_COLUMNS):
        candle_max = df[["open", "close", "low"]].max(axis=1)
        high_violations = (df["high"] < candle_max).sum()
        report.ohlc_high_violations = int(high_violations)

        candle_min = df[["open", "close", "high"]].min(axis=1)
        low_violations = (df["low"] > candle_min).sum()
        report.ohlc_low_violations = int(low_violations)

    report.rows_after = len(df)
    report.compute_total()
    return report


def validate_and_clean(
    df: pd.DataFrame,
    strict: bool = True,
    expected_freq: str = "1h",
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate OHLCV data and optionally clean in non-strict mode.

    Parameters
    ----------
    df:
        Input OHLCV DataFrame.
    strict:
        If ``True``, raise :class:`ValidationError` on any violation.
        If ``False``, attempt causal cleaning (forward-fill from prior data
        only, zero volume for imputed rows).
    expected_freq:
        Expected candle frequency for gap detection.

    Returns
    -------
    tuple[pd.DataFrame, ValidationReport]
        Cleaned DataFrame and validation report.

    Raises
    ------
    ValidationError
        When ``strict=True`` and violations are found.
    """
    report = validate_ohlcv(df, expected_freq=expected_freq)

    if strict and not report.is_valid:
        raise ValidationError(report)

    if report.is_valid:
        return df.copy(), report

    # --- Non-strict cleaning ---
    cleaned = df.copy()
    report.rows_before = len(cleaned)

    # Ensure UTC-aware timestamps
    if cleaned["timestamp"].dt.tz is None:
        cleaned["timestamp"] = cleaned["timestamp"].dt.tz_localize(timezone.utc)
        logger.info("Localized naive timestamps to UTC.")
    elif str(cleaned["timestamp"].dt.tz) != "UTC":
        cleaned["timestamp"] = cleaned["timestamp"].dt.tz_convert(timezone.utc)
        logger.info("Converted timestamps to UTC.")

    # Sort chronologically
    cleaned = cleaned.sort_values("timestamp").reset_index(drop=True)

    # Remove duplicates (keep first)
    before_dedup = len(cleaned)
    cleaned = cleaned.drop_duplicates(subset=["symbol", "timestamp"], keep="first")
    dropped = before_dedup - len(cleaned)
    if dropped > 0:
        logger.info("Dropped %d duplicate candles.", dropped)

    # Remove rows with non-positive prices
    for col in PRICE_COLUMNS:
        bad_mask = cleaned[col] <= 0
        if bad_mask.any():
            n = int(bad_mask.sum())
            cleaned = cleaned[~bad_mask]
            logger.info("Dropped %d rows with non-positive %s.", n, col)

    # Remove rows with negative volume
    bad_vol = cleaned["volume"] < 0
    if bad_vol.any():
        n = int(bad_vol.sum())
        cleaned = cleaned[~bad_vol]
        logger.info("Dropped %d rows with negative volume.", n)

    # Causal forward-fill for missing numeric values (prior data only)
    # Add imputation flag
    cleaned["imputed"] = False
    for col in NUMERIC_COLUMNS:
        na_mask = cleaned[col].isna()
        if na_mask.any():
            n = int(na_mask.sum())
            if col in PRICE_COLUMNS:
                # Forward-fill from prior data only (no backward fill)
                cleaned[col] = cleaned[col].ffill()
                cleaned.loc[na_mask, "imputed"] = True
                logger.info("Forward-filled %d missing %s values.", n, col)
            elif col == "volume":
                # Imputed volume is zero
                cleaned.loc[na_mask, col] = 0.0
                cleaned.loc[na_mask, "imputed"] = True
                logger.info("Set %d missing volume values to 0.", n)

    # Drop any remaining NaN rows (from leading NaN that can't be forward-filled)
    remaining_na = cleaned[NUMERIC_COLUMNS].isna().any(axis=1)
    if remaining_na.any():
        n = int(remaining_na.sum())
        cleaned = cleaned[~remaining_na]
        logger.info("Dropped %d rows with unfillable NaN values.", n)

    cleaned = cleaned.reset_index(drop=True)
    report.rows_after = len(cleaned)
    report.rows_dropped = report.rows_before - report.rows_after
    report.rows_imputed = int(cleaned["imputed"].sum()) if "imputed" in cleaned.columns else 0

    # Re-validate
    final_report = validate_ohlcv(cleaned, expected_freq=expected_freq)
    final_report.rows_before = report.rows_before
    final_report.rows_after = report.rows_after
    final_report.rows_dropped = report.rows_dropped
    final_report.rows_imputed = report.rows_imputed

    return cleaned, final_report
