"""Validation checks executed after transformation and before database loading."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pandas as pd

REQUIRED_CLEAN_RETAIL_COLUMNS = {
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
}


@dataclass
class ValidationReport:
    """Structured result of dataset validation checks."""

    is_valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def validate_retail_dataframe(df: pd.DataFrame) -> ValidationReport:
    """Validate cleaned retail data before loading into PostgreSQL."""
    errors: list[str] = []
    warnings: list[str] = []

    missing_cols = REQUIRED_CLEAN_RETAIL_COLUMNS - set(df.columns)
    if missing_cols:
        errors.append(f"Missing required cleaned columns: {sorted(missing_cols)}")
        return ValidationReport(is_valid=False, errors=errors)

    if df.empty:
        errors.append("Cleaned dataset has 0 valid rows after filtering.")
        return ValidationReport(is_valid=False, errors=errors)

    if df["invoice_no"].isna().any():
        errors.append("Null values found in invoice_no.")
    if df["stock_code"].isna().any():
        errors.append("Null values found in stock_code.")
    if df["invoice_date"].isna().any():
        errors.append("Null values found in invoice_date.")
    if (df["unit_price"] <= 0).any():
        errors.append("Non-positive unit_price values remain in cleaned data.")
    if (df["quantity"] == 0).any():
        errors.append("Zero quantity values remain in cleaned data.")

    valid_types = {"sale", "cancellation", "return"}
    observed_types = set(df["transaction_type"].unique())
    if not observed_types.issubset(valid_types):
        errors.append(f"Unexpected transaction_type values: {observed_types - valid_types}")

    guest_pct = round(float((~df["has_customer_id"]).mean()) * 100, 2)
    if guest_pct > 0:
        warnings.append(
            f"{guest_pct}% of cleaned transactions have no CustomerID (preserved as guest checkouts)."
        )

    metrics = {
        "row_count": int(len(df)),
        "sales_rows": int((df["transaction_type"] == "sale").sum()),
        "cancellation_rows": int((df["transaction_type"] == "cancellation").sum()),
        "return_rows": int((df["transaction_type"] == "return").sum()),
        "min_date": str(df["invoice_date"].min()),
        "max_date": str(df["invoice_date"].max()),
        "guest_checkout_pct": guest_pct,
    }

    return ValidationReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        metrics=metrics,
    )


def validate_generic_dataframe(df: pd.DataFrame) -> ValidationReport:
    """Validate a cleaned generic dataset before loading into PostgreSQL."""
    errors: list[str] = []
    warnings: list[str] = []

    if df.empty or len(df.columns) == 0:
        errors.append("Cleaned dataset is empty.")
        return ValidationReport(is_valid=False, errors=errors)

    if len(set(df.columns)) != len(df.columns):
        errors.append("Duplicate column names detected after standardization.")

    all_null_cols = [col for col in df.columns if df[col].isna().all()]
    if all_null_cols:
        warnings.append(f"Columns with 100% missing values: {all_null_cols}")

    return ValidationReport(
        is_valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        metrics={"row_count": int(len(df)), "column_count": int(len(df.columns))},
    )
