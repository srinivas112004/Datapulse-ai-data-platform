"""Data ingestion package for CSV, Excel, profiling, and dataset downloads."""

from src.ingestion.loader import (
    RETAIL_EXPECTED_COLUMNS,
    DatasetIngestionError,
    compute_file_hash,
    detect_retail_schema,
    load_dataset,
    profile_dataset,
)

__all__ = [
    "RETAIL_EXPECTED_COLUMNS",
    "DatasetIngestionError",
    "compute_file_hash",
    "detect_retail_schema",
    "load_dataset",
    "profile_dataset",
]
