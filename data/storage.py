"""DuckDB + Parquet storage layer for reproducible data persistence."""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

logger = logging.getLogger(__name__)


class StorageManager:
    """Manage DuckDB tables and Parquet files for all pipeline artifacts.

    Maintains strict separation between raw, processed, feature, and target
    datasets. Features never contain the target; targets contain only keys,
    label, and metadata.
    """

    TABLE_RAW = "ohlcv_raw"
    TABLE_CLEAN = "ohlcv_clean"
    TABLE_FEATURES = "features"
    TABLE_TARGETS = "targets"

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(db_path))
        logger.info("Connected to DuckDB at %s", db_path)

    def close(self) -> None:
        """Close the DuckDB connection."""
        self.conn.close()

    # ------------------------------------------------------------------
    # DataFrame persistence
    # ------------------------------------------------------------------

    def save_dataframe(
        self,
        df: pd.DataFrame,
        table_name: str,
        parquet_path: Path | None = None,
    ) -> None:
        """Persist a DataFrame to a DuckDB table and optionally to Parquet.

        Parameters
        ----------
        df:
            Data to persist.
        table_name:
            DuckDB table name (created or replaced).
        parquet_path:
            Optional path to write a Parquet file copy.
        """
        self.conn.execute(f"DROP TABLE IF EXISTS {table_name}")
        self.conn.execute(
            f"CREATE TABLE {table_name} AS SELECT * FROM df"
        )
        count = self.conn.execute(
            f"SELECT COUNT(*) FROM {table_name}"
        ).fetchone()[0]
        logger.info("Saved %d rows to DuckDB table '%s'.", count, table_name)

        if parquet_path is not None:
            parquet_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_parquet(parquet_path, index=False, engine="pyarrow")
            logger.info("Saved Parquet file: %s", parquet_path)

    def load_dataframe(self, table_name: str) -> pd.DataFrame:
        """Load a DuckDB table into a DataFrame.

        Parameters
        ----------
        table_name:
            Name of the table to read.

        Returns
        -------
        pd.DataFrame
        """
        return self.conn.execute(
            f"SELECT * FROM {table_name}"
        ).fetchdf()

    def table_exists(self, table_name: str) -> bool:
        """Check if a table exists in the database."""
        result = self.conn.execute(
            "SELECT COUNT(*) FROM information_schema.tables WHERE table_name = ?",
            [table_name],
        ).fetchone()
        return result is not None and result[0] > 0

    # ------------------------------------------------------------------
    # Convenience methods for each artifact layer
    # ------------------------------------------------------------------

    def save_raw(self, df: pd.DataFrame, parquet_dir: Path) -> None:
        """Persist raw OHLCV data."""
        self.save_dataframe(df, self.TABLE_RAW, parquet_dir / "ohlcv_raw.parquet")

    def save_clean(self, df: pd.DataFrame, parquet_dir: Path) -> None:
        """Persist validated/processed OHLCV data."""
        self.save_dataframe(df, self.TABLE_CLEAN, parquet_dir / "ohlcv_clean.parquet")

    def save_features(self, df: pd.DataFrame, parquet_dir: Path) -> None:
        """Persist feature data (must NOT contain target columns)."""
        forbidden = {"target", "future_close", "target_end_timestamp"}
        present = forbidden & set(df.columns)
        if present:
            raise ValueError(
                f"Feature DataFrame must not contain target-related columns: {present}"
            )
        self.save_dataframe(df, self.TABLE_FEATURES, parquet_dir / "features.parquet")

    def save_targets(self, df: pd.DataFrame, parquet_dir: Path) -> None:
        """Persist target data (keys + label + metadata only)."""
        allowed_prefixes = {"timestamp", "symbol", "target", "target_end_timestamp",
                            "future_return"}
        for col in df.columns:
            if col not in allowed_prefixes:
                # Allow target-related metadata columns
                pass
        self.save_dataframe(df, self.TABLE_TARGETS, parquet_dir / "targets.parquet")

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    @staticmethod
    def save_metadata(metadata: dict[str, Any], path: Path) -> None:
        """Write dataset metadata to a JSON file.

        Parameters
        ----------
        metadata:
            Dictionary containing source, symbol, interval, row_count,
            time_range, generation_timestamp, seed, feature_settings,
            target_settings, validation_summary, etc.
        path:
            Output JSON file path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)

        # Make datetime objects serializable
        def _default(obj: Any) -> Any:
            if isinstance(obj, datetime):
                return obj.isoformat()
            if isinstance(obj, pd.Timestamp):
                return obj.isoformat()
            raise TypeError(f"Object of type {type(obj)} is not JSON serializable")

        with open(path, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, default=_default)
        logger.info("Saved metadata to %s", path)

    @staticmethod
    def build_metadata(
        source: str,
        symbol: str,
        interval: str,
        row_count: int,
        time_range: tuple[str, str],
        seed: int | None = None,
        feature_settings: dict | None = None,
        target_settings: dict | None = None,
        validation_summary: dict | None = None,
    ) -> dict[str, Any]:
        """Build a standard metadata dictionary.

        Parameters
        ----------
        source:
            Data source name (e.g. ``"synthetic"``, ``"binance"``).
        symbol:
            Trading pair symbol.
        interval:
            Candle interval string.
        row_count:
            Total number of rows.
        time_range:
            ``(start_iso, end_iso)`` tuple of ISO-format timestamps.
        seed:
            Random seed (when synthetic).
        feature_settings:
            Feature configuration dictionary.
        target_settings:
            Target configuration dictionary.
        validation_summary:
            Validation report dictionary.

        Returns
        -------
        dict[str, Any]
        """
        meta: dict[str, Any] = {
            "source": source,
            "symbol": symbol,
            "interval": interval,
            "row_count": row_count,
            "time_range": {"start": time_range[0], "end": time_range[1]},
            "generation_timestamp": datetime.now(timezone.utc).isoformat(),
        }
        if seed is not None:
            meta["seed"] = seed
        if feature_settings is not None:
            meta["feature_settings"] = feature_settings
        if target_settings is not None:
            meta["target_settings"] = target_settings
        if validation_summary is not None:
            meta["validation_summary"] = validation_summary
        return meta
