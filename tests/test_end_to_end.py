"""End-to-end smoke test for the full baseline pipeline."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import pytest

from data.synthetic import generate_synthetic_ohlcv
from pipelines.baseline_pipeline import PipelineConfig, run_pipeline


@pytest.fixture
def temp_run_dir(tmp_path: Path):
    """Create a temporary directory structure for a test run."""
    run_dir = tmp_path / "test_run"
    run_dir.mkdir()
    return run_dir


@pytest.fixture
def small_config(tmp_path: Path) -> PipelineConfig:
    """Create a small config for fast testing."""
    cfg = PipelineConfig()
    cfg.source = "synthetic"
    cfg.symbol = "BTCUSDT"
    cfg.rows = 500  # Small dataset for speed
    cfg.seed = 42
    cfg.strict_validation = True
    cfg.sma_windows = [10, 20]
    cfg.ema_windows = [12]
    cfg.rsi_window = 14
    cfg.atr_window = 14
    cfg.macd_fast = 12
    cfg.macd_slow = 26
    cfg.macd_signal = 9
    cfg.horizon_candles = 24
    cfg.return_threshold = 0.005
    cfg.train_fraction = 0.80
    cfg.n_estimators = 50  # Fast training
    cfg.learning_rate = 0.1
    cfg.num_leaves = 15
    cfg.random_state = 42
    cfg.initial_cash = 10000.0
    cfg.probability_threshold = 0.50
    cfg.commission_bps = 5.0
    cfg.spread_bps = 2.0
    cfg.position_fraction = 1.0
    cfg.duckdb_path = str(tmp_path / "test.duckdb")
    cfg.experiments_path = str(tmp_path / "experiments")
    return cfg


class TestEndToEnd:
    """End-to-end smoke test for the complete pipeline."""

    def test_pipeline_runs_successfully(
        self, small_config: PipelineConfig, temp_run_dir: Path
    ) -> None:
        """Run the complete pipeline and verify all artifacts."""
        results = run_pipeline(small_config, temp_run_dir)

        # Assert successful model training
        assert "classification_metrics" in results
        assert "backtest_metrics" in results

        # Assert creation of all required artifacts
        assert (temp_run_dir / "config.json").exists()
        assert (temp_run_dir / "dataset_metadata.json").exists()
        assert (temp_run_dir / "validation_report.json").exists()
        assert (temp_run_dir / "model.txt").exists()
        assert (temp_run_dir / "model.features.json").exists()
        assert (temp_run_dir / "feature_columns.json").exists()
        assert (temp_run_dir / "test_predictions.csv").exists()
        assert (temp_run_dir / "classification_metrics.json").exists()
        assert (temp_run_dir / "backtest_metrics.json").exists()
        assert (temp_run_dir / "trade_ledger.json").exists()
        assert (temp_run_dir / "equity_curve.json").exists()
        assert (temp_run_dir / "split_summary.json").exists()

    def test_predictions_only_for_test_set(
        self, small_config: PipelineConfig, temp_run_dir: Path
    ) -> None:
        """Assert predictions exist only for the held-out test set."""
        results = run_pipeline(small_config, temp_run_dir)

        import pandas as pd
        preds = pd.read_csv(temp_run_dir / "test_predictions.csv")

        # Number of predictions should match test size
        test_size = results["split"]["test_size"]
        assert len(preds) == test_size

    def test_feature_storage_excludes_target(
        self, small_config: PipelineConfig, temp_run_dir: Path, tmp_path: Path
    ) -> None:
        """Assert the feature storage does not contain the target."""
        run_pipeline(small_config, temp_run_dir)

        import duckdb
        conn = duckdb.connect(small_config.duckdb_path)
        try:
            features_cols = conn.execute(
                "SELECT column_name FROM information_schema.columns "
                "WHERE table_name = 'features'"
            ).fetchall()
            col_names = {row[0] for row in features_cols}
            forbidden = {"target", "future_close", "target_end_timestamp"}
            assert forbidden.isdisjoint(col_names), (
                f"Feature table contains forbidden columns: {forbidden & col_names}"
            )
        finally:
            conn.close()

    def test_duckdb_tables_exist(
        self, small_config: PipelineConfig, temp_run_dir: Path, tmp_path: Path
    ) -> None:
        """Assert all required DuckDB tables exist."""
        run_pipeline(small_config, temp_run_dir)

        import duckdb
        conn = duckdb.connect(small_config.duckdb_path)
        try:
            tables = conn.execute(
                "SELECT table_name FROM information_schema.tables"
            ).fetchall()
            table_names = {row[0] for row in tables}

            required = {"ohlcv_raw", "ohlcv_clean", "features", "targets"}
            assert required.issubset(table_names), (
                f"Missing DuckDB tables: {required - table_names}"
            )
        finally:
            conn.close()

    def test_metrics_serialize_to_valid_json(
        self, small_config: PipelineConfig, temp_run_dir: Path
    ) -> None:
        """Assert all metrics files are valid JSON."""
        run_pipeline(small_config, temp_run_dir)

        json_files = [
            "config.json",
            "classification_metrics.json",
            "backtest_metrics.json",
            "trade_ledger.json",
            "equity_curve.json",
            "split_summary.json",
            "dataset_metadata.json",
            "validation_report.json",
        ]

        for fname in json_files:
            path = temp_run_dir / fname
            assert path.exists(), f"Missing JSON file: {fname}"
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            assert data is not None, f"Empty JSON file: {fname}"
