"""Dataset ingestion, schema detection, hashing, and profiling utilities."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

# Canonical UCI Online Retail dataset column names (normalized lowercase without spaces/underscores)
RETAIL_EXPECTED_COLUMNS = {
    "invoiceno",
    "stockcode",
    "description",
    "quantity",
    "invoicedate",
    "unitprice",
    "customerid",
    "country",
}


class DatasetIngestionError(Exception):
    """Raised when an uploaded or local dataset cannot be read or validated."""


def normalize_column_key(col_name: str) -> str:
    """Normalize a column name for schema comparison (lowercase, alphanumeric only)."""
    return "".join(ch for ch in str(col_name).lower() if ch.isalnum())


def detect_retail_schema(df: pd.DataFrame) -> bool:
    """Return True if the DataFrame contains all expected UCI Online Retail columns."""
    normalized_cols = {normalize_column_key(c) for c in df.columns}
    return RETAIL_EXPECTED_COLUMNS.issubset(normalized_cols)


def compute_file_hash(file_source: str | Path | bytes | BinaryIO) -> str:
    """Compute a SHA-256 hex digest for deduplicating repeated ETL runs."""
    sha256 = hashlib.sha256()

    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha256.update(chunk)
        return sha256.hexdigest()

    if isinstance(file_source, bytes):
        sha256.update(file_source)
        return sha256.hexdigest()

    # File-like object (e.g., Streamlit UploadedFile or BytesIO)
    pos = file_source.tell() if hasattr(file_source, "tell") else None
    if hasattr(file_source, "seek"):
        file_source.seek(0)
    while True:
        chunk = file_source.read(65536)
        if not chunk:
            break
        sha256.update(chunk)
    if pos is not None and hasattr(file_source, "seek"):
        file_source.seek(pos)
    return sha256.hexdigest()


def _read_csv_with_fallback(raw_bytes: bytes) -> pd.DataFrame:
    """Attempt to decode CSV bytes using common encodings."""
    last_error: Exception | None = None
    for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
        try:
            return pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding, low_memory=False)
        except UnicodeDecodeError as exc:
            last_error = exc
        except pd.errors.EmptyDataError as exc:
            raise DatasetIngestionError("The uploaded CSV file is empty.") from exc
        except Exception as exc:
            raise DatasetIngestionError(f"Failed to parse CSV file: {exc}") from exc

    raise DatasetIngestionError(
        f"Unable to decode CSV file with supported encodings: {last_error}"
    )


def load_dataset(
    file_source: str | Path | bytes | BinaryIO,
    file_name: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """Load a CSV or Excel dataset into a DataFrame and return (df, sha256_hash).

    Args:
        file_source: Path to local file, raw bytes, or binary file-like object.
        file_name: Original filename (required when file_source is bytes or BytesIO).

    Raises:
        DatasetIngestionError: If file format is unsupported, missing, or empty.
    """
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise DatasetIngestionError(f"File not found: {path}")
        if path.stat().st_size == 0:
            raise DatasetIngestionError(f"File is empty: {path.name}")
        ext = path.suffix.lower()
        raw_bytes = path.read_bytes()
        resolved_name = path.name
    elif isinstance(file_source, bytes):
        if len(file_source) == 0:
            raise DatasetIngestionError("Uploaded file is empty (0 bytes).")
        if not file_name:
            raise DatasetIngestionError("file_name is required when loading from bytes.")
        ext = Path(file_name).suffix.lower()
        raw_bytes = file_source
        resolved_name = file_name
    else:
        resolved_name = file_name or getattr(file_source, "name", "")
        if not resolved_name:
            raise DatasetIngestionError("Unable to determine uploaded file extension.")
        ext = Path(resolved_name).suffix.lower()
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        raw_bytes = file_source.read()
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        if not raw_bytes:
            raise DatasetIngestionError(f"Uploaded file '{resolved_name}' is empty.")

    if ext not in SUPPORTED_EXTENSIONS:
        raise DatasetIngestionError(
            f"Unsupported file format '{ext}'. Supported formats: CSV (.csv), Excel (.xlsx, .xls)."
        )

    file_hash = compute_file_hash(raw_bytes)

    if ext == ".csv":
        df = _read_csv_with_fallback(raw_bytes)
    else:
        try:
            df = pd.read_excel(io.BytesIO(raw_bytes))
        except Exception as exc:
            raise DatasetIngestionError(
                f"Failed to parse Excel file '{resolved_name}': {exc}"
            ) from exc

    if df.empty or len(df.columns) == 0:
        raise DatasetIngestionError(
            f"Dataset '{resolved_name}' contains no rows or columns."
        )

    return df, file_hash


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Generate a structural and data quality profile for any uploaded DataFrame."""
    row_count = int(len(df))
    col_count = int(len(df.columns))
    duplicate_rows = int(df.duplicated().sum())

    columns_profile: list[dict[str, Any]] = []
    for col in df.columns:
        series = df[col]
        missing_count = int(series.isna().sum())
        missing_pct = round((missing_count / row_count) * 100, 2) if row_count > 0 else 0.0
        unique_count = int(series.nunique(dropna=True))
        columns_profile.append(
            {
                "column": str(col),
                "dtype": str(series.dtype),
                "non_null_count": row_count - missing_count,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "unique_count": unique_count,
            }
        )

    total_missing = int(df.isna().sum().sum())
    memory_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 2)

    return {
        "row_count": row_count,
        "column_count": col_count,
        "duplicate_rows": duplicate_rows,
        "total_missing_cells": total_missing,
        "memory_mb": memory_mb,
        "is_retail_schema": detect_retail_schema(df),
        "columns": columns_profile,
    }
