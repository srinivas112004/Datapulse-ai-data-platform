"""Data cleaning and business transformation rules for DataPulse AI.

Retail-specific rules are strictly isolated to `clean_retail_dataset` and are
only invoked when the uploaded dataset matches the UCI Online Retail schema.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.ingestion.loader import normalize_column_key

# Mapping from normalized column keys to canonical snake_case retail column names
RETAIL_COLUMN_ALIASES = {
    "invoiceno": "invoice_no",
    "stockcode": "stock_code",
    "description": "description",
    "quantity": "quantity",
    "invoicedate": "invoice_date",
    "unitprice": "unit_price",
    "customerid": "customer_id",
    "country": "country",
}


@dataclass
class RetailCleaningResult:
    """Container holding raw snapshot, cleaned data, rejected records, and audit summary."""

    raw_df: pd.DataFrame
    cleaned_df: pd.DataFrame
    rejected_df: pd.DataFrame
    summary: dict[str, Any]


@dataclass
class GenericCleaningResult:
    """Container holding cleaned generic dataset and transformation summary."""

    cleaned_df: pd.DataFrame
    summary: dict[str, Any]


def _to_snake_case(name: str) -> str:
    """Convert arbitrary column header text into a clean SQL-safe snake_case identifier."""
    text = str(name).strip()
    text = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", text)
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text)
    text = text.strip("_").lower()
    if not text:
        text = "column"
    if text[0].isdigit():
        text = f"col_{text}"
    return text


def standardize_column_names(df: pd.DataFrame, retail_mode: bool = False) -> pd.DataFrame:
    """Standardize DataFrame column names to snake_case and deduplicate collisions."""
    renamed: list[str] = []
    seen: dict[str, int] = {}

    for col in df.columns:
        norm_key = normalize_column_key(str(col))
        if retail_mode and norm_key in RETAIL_COLUMN_ALIASES:
            candidate = RETAIL_COLUMN_ALIASES[norm_key]
        else:
            candidate = _to_snake_case(str(col))

        if candidate in seen:
            seen[candidate] += 1
            candidate = f"{candidate}_{seen[candidate]}"
        else:
            seen[candidate] = 0
        renamed.append(candidate)

    result = df.copy()
    result.columns = renamed
    return result


def _clean_customer_id(val: Any) -> str | None:
    """Format CustomerID cleanly (e.g., 17850.0 -> '17850'), returning None if missing."""
    if pd.isna(val):
        return None
    text = str(val).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return None
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]
    return text


def clean_retail_dataset(df: pd.DataFrame) -> RetailCleaningResult:
    """Apply documented UCI Online Retail cleaning and business rules.

    Cleaning Decisions:
    1. Preserve `raw_row_number` (1-based) and raw string snapshot for traceability.
    2. Reject rows missing `InvoiceNo`, `StockCode`, or valid `InvoiceDate`.
    3. Reject rows with non-numeric or zero `Quantity`, or non-numeric / <= 0 `UnitPrice`.
    4. Identify cancellations where `InvoiceNo` starts with 'C' (`transaction_type = 'cancellation'`).
    5. Identify non-cancelled negative quantities as returns (`transaction_type = 'return'`).
    6. Preserve guest checkouts with missing `CustomerID` (`has_customer_id = False`) instead of
       discarding ~25% of valid revenue transactions.
    7. Fill missing `Description` with 'Unknown Product' and missing `Country` with 'Unknown'.
    8. Remove exact duplicate transaction rows (keeping the first occurrence).
    9. Compute `revenue = round(quantity * unit_price, 4)`.
    """
    working = standardize_column_names(df, retail_mode=True)
    working["raw_row_number"] = np.arange(1, len(working) + 1)

    # Raw snapshot (stringified safely for raw_retail_transactions table)
    raw_snapshot = working[
        [
            "raw_row_number",
            "invoice_no",
            "stock_code",
            "description",
            "quantity",
            "invoice_date",
            "unit_price",
            "customer_id",
            "country",
        ]
    ].copy()

    # Clean string identifiers first
    working["invoice_no"] = working["invoice_no"].astype("string").str.strip()
    working["stock_code"] = working["stock_code"].astype("string").str.strip()
    working["description"] = working["description"].astype("string").str.strip()
    working["country"] = working["country"].astype("string").str.strip()

    # Parse numeric and datetime columns
    parsed_date = pd.to_datetime(working["invoice_date"], errors="coerce")
    parsed_qty = pd.to_numeric(working["quantity"], errors="coerce")
    parsed_price = pd.to_numeric(working["unit_price"], errors="coerce")

    # Determine rejection reasons row-by-row (first matching rule applies)
    rejection_reason = pd.Series(pd.NA, index=working.index, dtype="object")

    missing_invoice = working["invoice_no"].isna() | (working["invoice_no"] == "")
    missing_stock = working["stock_code"].isna() | (working["stock_code"] == "")
    invalid_date = parsed_date.isna()
    invalid_qty = parsed_qty.isna() | (parsed_qty == 0) | ((parsed_qty % 1) != 0)
    invalid_price = parsed_price.isna() | (parsed_price <= 0)

    rejection_reason = rejection_reason.mask(missing_invoice, "Missing InvoiceNo")
    rejection_reason = rejection_reason.mask(
        rejection_reason.isna() & missing_stock, "Missing StockCode"
    )
    rejection_reason = rejection_reason.mask(
        rejection_reason.isna() & invalid_date, "Invalid or missing InvoiceDate"
    )
    rejection_reason = rejection_reason.mask(
        rejection_reason.isna() & invalid_qty, "Invalid or zero Quantity"
    )
    rejection_reason = rejection_reason.mask(
        rejection_reason.isna() & invalid_price, "Invalid or non-positive UnitPrice"
    )

    rejected_mask = rejection_reason.notna()
    rejected_rows = raw_snapshot.loc[rejected_mask].copy()
    rejected_rows["rejection_reason"] = rejection_reason.loc[rejected_mask].values

    # Keep valid rows for further cleaning
    valid = working.loc[~rejected_mask].copy()
    valid["invoice_date"] = parsed_date.loc[~rejected_mask]
    valid["quantity"] = parsed_qty.loc[~rejected_mask].astype("int64")
    valid["unit_price"] = parsed_price.loc[~rejected_mask].astype("float64").round(4)

    # Handle missing Description, Country, and CustomerID
    missing_desc_count = int(
        (valid["description"].isna() | (valid["description"] == "")).sum()
    )
    valid["description"] = (
        valid["description"].fillna("Unknown Product").replace("", "Unknown Product")
    )

    missing_country_count = int(
        (valid["country"].isna() | (valid["country"] == "")).sum()
    )
    valid["country"] = valid["country"].fillna("Unknown").replace("", "Unknown")

    valid["customer_id"] = pd.Series(
        [_clean_customer_id(v) for v in valid["customer_id"]],
        index=valid.index,
        dtype=object,
    )
    valid["has_customer_id"] = valid["customer_id"].notna()
    missing_customer_count = int((~valid["has_customer_id"]).sum())

    # Deduplicate exact duplicate rows across business columns
    dedup_subset = [
        "invoice_no",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "unit_price",
        "customer_id",
        "country",
    ]
    duplicate_mask = valid.duplicated(subset=dedup_subset, keep="first")
    duplicates_removed = int(duplicate_mask.sum())

    if duplicates_removed > 0:
        dup_rejected = raw_snapshot.loc[valid.index[duplicate_mask]].copy()
        dup_rejected["rejection_reason"] = "Exact duplicate transaction"
        rejected_rows = pd.concat([rejected_rows, dup_rejected], ignore_index=True)
        valid = valid.loc[~duplicate_mask].copy()

    # Classify cancellations, returns, and sales
    valid["is_cancelled"] = (
        valid["invoice_no"].astype(str).str.upper().str.startswith("C")
    )
    valid["is_return"] = (~valid["is_cancelled"]) & (valid["quantity"] < 0)

    valid["transaction_type"] = np.select(
        [valid["is_cancelled"], valid["is_return"]],
        ["cancellation", "return"],
        default="sale",
    )

    # Calculate revenue (Quantity * UnitPrice)
    valid["revenue"] = (valid["quantity"] * valid["unit_price"]).round(4)

    # Select final column order matching PostgreSQL schema
    cleaned_cols = [
        "invoice_no",
        "stock_code",
        "description",
        "quantity",
        "invoice_date",
        "unit_price",
        "revenue",
        "customer_id",
        "has_customer_id",
        "country",
        "is_cancelled",
        "is_return",
        "transaction_type",
    ]
    cleaned_df = valid[cleaned_cols].reset_index(drop=True)
    rejected_df = rejected_rows.reset_index(drop=True)

    summary = {
        "dataset_type": "retail",
        "records_extracted": int(len(df)),
        "records_cleaned": int(len(cleaned_df)),
        "records_rejected": int(len(rejected_df)),
        "duplicates_removed": duplicates_removed,
        "missing_customer_id_preserved": missing_customer_count,
        "missing_description_filled": missing_desc_count,
        "missing_country_filled": missing_country_count,
        "sales_count": int((cleaned_df["transaction_type"] == "sale").sum()),
        "cancellations_count": int(
            (cleaned_df["transaction_type"] == "cancellation").sum()
        ),
        "returns_count": int((cleaned_df["transaction_type"] == "return").sum()),
        "cleaning_decisions": [
            "Rejected rows missing InvoiceNo, StockCode, or valid InvoiceDate.",
            "Rejected rows with zero/non-integer Quantity or non-positive UnitPrice.",
            "Removed exact duplicate transaction records (kept first occurrence).",
            "Flagged invoices starting with 'C' as cancellations and negative non-C quantities as returns.",
            "Preserved guest transactions with missing CustomerID (marked has_customer_id=False).",
            "Imputed blank Description as 'Unknown Product' and blank Country as 'Unknown'.",
            "Computed revenue = Quantity * UnitPrice for net and gross KPI separation.",
        ],
    }

    return RetailCleaningResult(
        raw_df=raw_snapshot,
        cleaned_df=cleaned_df,
        rejected_df=rejected_df,
        summary=summary,
    )


def clean_generic_dataset(df: pd.DataFrame) -> GenericCleaningResult:
    """Clean a non-retail uploaded dataset without applying retail-specific rules."""
    extracted_count = int(len(df))
    cleaned = standardize_column_names(df, retail_mode=False)

    # Drop completely empty rows
    empty_rows = int(cleaned.isna().all(axis=1).sum())
    cleaned = cleaned.dropna(how="all").copy()

    # Remove exact duplicate rows
    dup_count = int(cleaned.duplicated().sum())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Gentle type inference for object/string columns
    converted_columns: list[str] = []
    for col in cleaned.columns:
        if pd.api.types.is_object_dtype(cleaned[col]) or pd.api.types.is_string_dtype(
            cleaned[col]
        ):
            non_null = cleaned[col].dropna()
            if non_null.empty:
                continue
            numeric_try = pd.to_numeric(non_null, errors="coerce")
            if numeric_try.notna().mean() >= 0.9:
                cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
                converted_columns.append(f"{col} -> numeric")

    summary = {
        "dataset_type": "generic",
        "records_extracted": extracted_count,
        "records_cleaned": int(len(cleaned)),
        "records_rejected": empty_rows + dup_count,
        "empty_rows_removed": empty_rows,
        "duplicates_removed": dup_count,
        "converted_columns": converted_columns,
        "cleaning_decisions": [
            "Standardized column headers to SQL-safe snake_case.",
            "Removed completely empty rows and exact duplicate rows.",
            "Converted predominantly numeric text columns to numeric dtypes.",
            "Skipped retail-specific rules because dataset does not match UCI Retail schema.",
        ],
    }

    return GenericCleaningResult(cleaned_df=cleaned, summary=summary)
