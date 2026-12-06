"""Tests for Data Ingestion, Schema Detection, and Profiling."""

from __future__ import annotations

import io

import pandas as pd
import pytest

from src.ingestion.loader import (
    DatasetIngestionError,
    detect_retail_schema,
    load_dataset,
    profile_dataset,
)


def test_load_csv_and_profile(tmp_path):
    csv_path = tmp_path / "sample.csv"
    df_in = pd.DataFrame(
        {
            "InvoiceNo": ["536365", "536365", "C536366"],
            "StockCode": ["85123A", "85123A", "22423"],
            "Description": ["Item A", "Item A", None],
            "Quantity": [6, 6, -1],
            "InvoiceDate": ["2010-12-01 08:26", "2010-12-01 08:26", "2010-12-01 08:28"],
            "UnitPrice": [2.55, 2.55, 12.75],
            "CustomerID": [17850.0, 17850.0, None],
            "Country": ["United Kingdom", "United Kingdom", "France"],
        }
    )
    df_in.to_csv(csv_path, index=False)

    df_loaded, file_hash = load_dataset(csv_path)
    assert len(df_loaded) == 3
    assert len(file_hash) == 64
    assert detect_retail_schema(df_loaded) is True

    prof = profile_dataset(df_loaded)
    assert prof["row_count"] == 3
    assert prof["column_count"] == 8
    assert prof["duplicate_rows"] == 1
    assert prof["total_missing_cells"] == 2


def test_load_excel_bytes():
    df_in = pd.DataFrame({"OrderID": [1, 2], "Amount": [100.0, 200.0]})
    buf = io.BytesIO()
    df_in.to_excel(buf, index=False)

    df_loaded, _ = load_dataset(buf.getvalue(), file_name="orders.xlsx")
    assert len(df_loaded) == 2
    assert detect_retail_schema(df_loaded) is False


def test_empty_file_raises_error(tmp_path):
    empty_file = tmp_path / "empty.csv"
    empty_file.write_text("", encoding="utf-8")

    with pytest.raises(DatasetIngestionError, match="empty"):
        load_dataset(empty_file)


def test_unsupported_extension_raises_error(tmp_path):
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("hello", encoding="utf-8")

    with pytest.raises(DatasetIngestionError, match="Unsupported file format"):
        load_dataset(bad_file)


def test_missing_file_raises_error(tmp_path):
    with pytest.raises(DatasetIngestionError, match="File not found"):
        load_dataset(tmp_path / "does_not_exist.csv")
