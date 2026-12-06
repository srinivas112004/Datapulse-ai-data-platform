"""Tests for ETL Pipeline Orchestration and Database Connection Handling."""

from __future__ import annotations

from unittest.mock import MagicMock

import pandas as pd

from src.config import Settings
from src.database.db import DatabaseManager
from src.pipeline.etl import run_etl_pipeline


def _make_fake_settings() -> Settings:
    return Settings(
        db_host="localhost",
        db_port=5432,
        db_name="datapulse_ai",
        db_user="postgres",
        db_password="wrong_password_12345",
        database_url_override="postgresql+psycopg2://postgres:wrong@127.0.0.1:59999/nope",
        readonly_database_url=None,
        gemini_api_key=None,
        gemini_model="gemini-4-hydrogen",
        app_env="test",
        sql_query_timeout_seconds=5,
        sql_max_rows=200,
    )


def test_database_connection_failure_returns_clean_message():
    db = DatabaseManager(_make_fake_settings())
    ok, msg = db.test_connection()
    assert ok is False
    assert "Could not connect to PostgreSQL" in msg
    # Must never leak raw password in message
    assert "wrong_password_12345" not in msg


def test_etl_pipeline_skips_duplicate_file_hash(tmp_path):
    csv_path = tmp_path / "retail.csv"
    pd.DataFrame(
        [
            {
                "InvoiceNo": "536365",
                "StockCode": "85123A",
                "Description": "LAMP",
                "Quantity": 2,
                "InvoiceDate": "2010-12-01 08:26:00",
                "UnitPrice": 5.0,
                "CustomerID": 12345,
                "Country": "United Kingdom",
            }
        ]
    ).to_csv(csv_path, index=False)

    mock_db = MagicMock(spec=DatabaseManager)
    mock_db.check_duplicate_file_hash.return_value = {
        "run_id": 7,
        "dataset_name": "retail.csv",
        "records_loaded": 1,
    }

    result = run_etl_pipeline(csv_path, db_manager=mock_db, force_reprocess=False)
    assert result.status == "skipped_duplicate"
    assert result.run_id == 7
    mock_db.create_etl_run.assert_not_called()


def test_etl_pipeline_retail_success_flow(tmp_path, monkeypatch):
    monkeypatch.setattr("src.pipeline.etl.DATA_PROCESSED_DIR", tmp_path / "processed")
    csv_path = tmp_path / "retail.csv"
    pd.DataFrame(
        [
            {
                "InvoiceNo": "536365",
                "StockCode": "85123A",
                "Description": "LAMP",
                "Quantity": 2,
                "InvoiceDate": "2010-12-01 08:26:00",
                "UnitPrice": 5.0,
                "CustomerID": 12345,
                "Country": "United Kingdom",
            },
            {
                "InvoiceNo": "536366",
                "StockCode": "85123B",
                "Description": "BAD",
                "Quantity": 0,
                "InvoiceDate": "2010-12-01 08:27:00",
                "UnitPrice": 5.0,
                "CustomerID": 12345,
                "Country": "United Kingdom",
            },
        ]
    ).to_csv(csv_path, index=False)

    mock_db = MagicMock(spec=DatabaseManager)
    mock_db.check_duplicate_file_hash.return_value = None
    mock_db.create_etl_run.return_value = 42
    mock_db.bulk_insert_dataframe.return_value = 1

    result = run_etl_pipeline(csv_path, db_manager=mock_db)
    assert result.status == "success"
    assert result.run_id == 42
    assert result.records_extracted == 2
    assert result.records_cleaned == 1
    assert result.records_rejected == 1
    assert result.records_loaded == 1
    # Verify raw, cleaned, and rejected tables were all targeted
    inserted_tables = [
        call.args[1] for call in mock_db.bulk_insert_dataframe.call_args_list
    ]
    assert inserted_tables == [
        "raw_retail_transactions",
        "cleaned_retail_transactions",
        "rejected_retail_records",
    ]


def test_clear_all_data_and_delete_etl_run_with_sqlite(tmp_path):
    from sqlalchemy import create_engine, text

    db = DatabaseManager(_make_fake_settings())
    db._engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}")
    with db.engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE etl_runs (
                    run_id INTEGER PRIMARY KEY,
                    dataset_name TEXT,
                    file_hash TEXT,
                    dataset_type TEXT,
                    status TEXT
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE custom_dataset_registry (
                    dataset_id INTEGER PRIMARY KEY,
                    run_id INTEGER,
                    dataset_name TEXT,
                    table_name TEXT
                )
                """
            )
        )
        conn.execute(text("CREATE TABLE custom_orders_abc (id INTEGER)"))
        conn.execute(
            text(
                "INSERT INTO etl_runs (run_id, dataset_name, file_hash, dataset_type, status) VALUES (1, 'orders.csv', 'abc', 'generic', 'success')"
            )
        )
        conn.execute(
            text(
                "INSERT INTO custom_dataset_registry (dataset_id, run_id, dataset_name, table_name) VALUES (1, 1, 'orders.csv', 'custom_orders_abc')"
            )
        )

    deleted_label = db.delete_etl_run(1)
    assert deleted_label == "orders.csv"
    remaining = db.fetch_dataframe("SELECT COUNT(*) AS cnt FROM etl_runs")
    assert int(remaining.iloc[0]["cnt"]) == 0
