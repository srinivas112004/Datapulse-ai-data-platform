"""Tests for Retail & Generic Data Cleaning and Validation."""

from __future__ import annotations

import pandas as pd

from src.transformation.cleaner import clean_generic_dataset, clean_retail_dataset
from src.validation.validator import (
    validate_generic_dataframe,
    validate_retail_dataframe,
)


def _sample_dirty_retail_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            # Valid sale
            {
                "InvoiceNo": "536365",
                "StockCode": "85123A",
                "Description": "WHITE HANGING HEART",
                "Quantity": 6,
                "InvoiceDate": "2010-12-01 08:26:00",
                "UnitPrice": 2.55,
                "CustomerID": 17850.0,
                "Country": "United Kingdom",
            },
            # Exact duplicate of row 1 -> should be removed
            {
                "InvoiceNo": "536365",
                "StockCode": "85123A",
                "Description": "WHITE HANGING HEART",
                "Quantity": 6,
                "InvoiceDate": "2010-12-01 08:26:00",
                "UnitPrice": 2.55,
                "CustomerID": 17850.0,
                "Country": "United Kingdom",
            },
            # Guest checkout (missing CustomerID) -> preserved with has_customer_id=False
            {
                "InvoiceNo": "536366",
                "StockCode": "22633",
                "Description": None,
                "Quantity": 2,
                "InvoiceDate": "2010-12-01 08:30:00",
                "UnitPrice": 1.85,
                "CustomerID": None,
                "Country": None,
            },
            # Cancelled invoice starting with C
            {
                "InvoiceNo": "C536379",
                "StockCode": "D",
                "Description": "Discount",
                "Quantity": -1,
                "InvoiceDate": "2010-12-01 09:41:00",
                "UnitPrice": 27.50,
                "CustomerID": 14527.0,
                "Country": "United Kingdom",
            },
            # Non-C return (negative quantity)
            {
                "InvoiceNo": "536400",
                "StockCode": "22423",
                "Description": "CAKESTAND",
                "Quantity": -2,
                "InvoiceDate": "2010-12-01 10:00:00",
                "UnitPrice": 10.00,
                "CustomerID": 15000.0,
                "Country": "France",
            },
            # Invalid zero price -> rejected
            {
                "InvoiceNo": "536401",
                "StockCode": "22424",
                "Description": "FREE SAMPLE",
                "Quantity": 1,
                "InvoiceDate": "2010-12-01 10:05:00",
                "UnitPrice": 0.0,
                "CustomerID": 15000.0,
                "Country": "France",
            },
            # Invalid zero quantity -> rejected
            {
                "InvoiceNo": "536402",
                "StockCode": "22425",
                "Description": "ZERO QTY",
                "Quantity": 0,
                "InvoiceDate": "2010-12-01 10:10:00",
                "UnitPrice": 5.0,
                "CustomerID": 15000.0,
                "Country": "France",
            },
        ]
    )


def test_clean_retail_dataset_business_rules():
    df = _sample_dirty_retail_df()
    res = clean_retail_dataset(df)

    # 7 extracted: 2 rejected (zero price, zero qty), 1 duplicate removed -> 4 cleaned
    assert res.summary["records_extracted"] == 7
    assert res.summary["records_cleaned"] == 4
    assert res.summary["records_rejected"] == 3
    assert res.summary["duplicates_removed"] == 1
    assert res.summary["sales_count"] == 2
    assert res.summary["cancellations_count"] == 1
    assert res.summary["returns_count"] == 1

    cleaned = res.cleaned_df
    assert cleaned.loc[0, "customer_id"] == "17850"
    assert bool(cleaned.loc[0, "has_customer_id"]) is True
    assert round(float(cleaned.loc[0, "revenue"]), 2) == 15.30

    # Guest checkout preserved with defaults
    guest = cleaned.loc[cleaned["invoice_no"] == "536366"].iloc[0]
    assert pd.isna(guest["customer_id"])
    assert bool(guest["has_customer_id"]) is False
    assert guest["description"] == "Unknown Product"
    assert guest["country"] == "Unknown"

    # Cancellation vs return classification
    cancel = cleaned.loc[cleaned["invoice_no"] == "C536379"].iloc[0]
    assert cancel["transaction_type"] == "cancellation"
    assert bool(cancel["is_cancelled"]) is True

    ret = cleaned.loc[cleaned["invoice_no"] == "536400"].iloc[0]
    assert ret["transaction_type"] == "return"
    assert bool(ret["is_return"]) is True

    report = validate_retail_dataframe(cleaned)
    assert report.is_valid is True
    assert report.errors == []


def test_clean_generic_dataset_does_not_apply_retail_rules():
    df = pd.DataFrame(
        {
            "Employee Name": ["Alice", "Alice", None],
            "Score": ["95", "95", None],
            "InvoiceNo": ["C100", "C100", None],  # Not full retail schema!
        }
    )
    res = clean_generic_dataset(df)
    assert res.summary["dataset_type"] == "generic"
    assert list(res.cleaned_df.columns) == ["employee_name", "score", "invoice_no"]
    assert len(res.cleaned_df) == 1
    assert pd.api.types.is_numeric_dtype(res.cleaned_df["score"])

    report = validate_generic_dataframe(res.cleaned_df)
    assert report.is_valid is True
