"""Tests for Streamlit UI Arrow-safety and formatting helpers."""

from __future__ import annotations

from datetime import date
from decimal import Decimal

import pandas as pd
import pyarrow as pa

from app.ui_helpers import make_arrow_safe


def test_make_arrow_safe_handles_mixed_invoice_and_decimal_columns():
    df = pd.DataFrame(
        {
            "InvoiceNo": [536365, 536366, "C536379", None],
            "Revenue": [Decimal("12.50"), Decimal("20.00"), Decimal("-5.00"), None],
            "InvoiceDate": [date(2010, 12, 1), date(2010, 12, 1), date(2010, 12, 2), None],
        }
    )
    safe = make_arrow_safe(df)
    arrow_table = pa.Table.from_pandas(safe)
    assert arrow_table.num_rows == 4
    assert safe.loc[2, "InvoiceNo"] == "C536379"
    assert pd.api.types.is_float_dtype(safe["Revenue"])
