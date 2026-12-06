"""Modular ETL Pipeline: Extract -> Transform -> Validate -> Load to PostgreSQL."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import pandas as pd

from src.config import DATA_PROCESSED_DIR
from src.database.db import DatabaseManager, get_db_manager
from src.ingestion.loader import detect_retail_schema, load_dataset
from src.transformation.cleaner import clean_generic_dataset, clean_retail_dataset
from src.validation.validator import (
    ValidationReport,
    validate_generic_dataframe,
    validate_retail_dataframe,
)


@dataclass
class ETLExecutionResult:
    """Structured summary returned after running the ETL pipeline."""

    status: str  # 'success', 'skipped_duplicate', 'failed'
    dataset_name: str
    dataset_type: str
    file_hash: str
    run_id: int | None = None
    records_extracted: int = 0
    records_cleaned: int = 0
    records_rejected: int = 0
    records_loaded: int = 0
    duration_seconds: float = 0.0
    summary: dict[str, Any] = field(default_factory=dict)
    validation_report: ValidationReport | None = None
    processed_file_path: str | None = None
    custom_table_name: str | None = None
    error_message: str | None = None


def _build_safe_custom_table_name(dataset_name: str, file_hash: str) -> str:
    """Generate a deterministic, SQL-safe PostgreSQL table name for custom datasets."""
    stem = Path(dataset_name).stem.lower()
    slug = re.sub(r"[^a-z0-9]+", "_", stem).strip("_")[:40] or "dataset"
    return f"custom_{slug}_{file_hash[:8]}"


def _prepare_rejected_payloads(rejected_df: pd.DataFrame, run_id: int) -> pd.DataFrame:
    """Convert rejected DataFrame rows into (run_id, raw_row_number, rejection_reason, raw_payload)."""
    if rejected_df.empty:
        return pd.DataFrame(
            columns=["run_id", "raw_row_number", "rejection_reason", "raw_payload"]
        )

    payload_cols = [
        c for c in rejected_df.columns if c not in {"raw_row_number", "rejection_reason"}
    ]
    records = []
    for _, row in rejected_df.iterrows():
        payload = {
            col: (None if pd.isna(row[col]) else str(row[col]))
            for col in payload_cols
        }
        records.append(
            {
                "run_id": run_id,
                "raw_row_number": int(row["raw_row_number"]),
                "rejection_reason": str(row["rejection_reason"]),
                "raw_payload": json.dumps(payload),
            }
        )
    return pd.DataFrame(records)


def run_etl_pipeline(
    file_source: str | Path | bytes | BinaryIO,
    dataset_name: str | None = None,
    db_manager: DatabaseManager | None = None,
    force_reprocess: bool = False,
    save_processed_copy: bool = True,
) -> ETLExecutionResult:
    """Execute the full Extract -> Transform -> Validate -> Load workflow."""
    start_time = time.perf_counter()
    resolved_name = dataset_name or (
        Path(file_source).name
        if isinstance(file_source, (str, Path))
        else getattr(file_source, "name", "uploaded_dataset.csv")
    )

    db = db_manager or get_db_manager()
    run_id: int | None = None

    try:
        # 1. EXTRACT
        raw_df, file_hash = load_dataset(file_source, file_name=resolved_name)
        is_retail = detect_retail_schema(raw_df)
        dataset_type = "retail" if is_retail else "generic"

        # Ensure DB tables exist before checking duplicate runs
        db.initialize_schema()

        if not force_reprocess:
            existing = db.check_duplicate_file_hash(file_hash)
            if existing is not None:
                duration = time.perf_counter() - start_time
                return ETLExecutionResult(
                    status="skipped_duplicate",
                    dataset_name=resolved_name,
                    dataset_type=dataset_type,
                    file_hash=file_hash,
                    run_id=int(existing["run_id"]),
                    records_extracted=int(len(raw_df)),
                    records_loaded=0,
                    duration_seconds=round(duration, 3),
                    summary={
                        "message": (
                            f"Dataset '{resolved_name}' was already processed in Run "
                            f"#{existing['run_id']} ({existing['records_loaded']} rows). "
                            "Enable 'Force Reprocess' to load again."
                        )
                    },
                )

        run_id = db.create_etl_run(
            dataset_name=resolved_name,
            file_hash=file_hash,
            dataset_type=dataset_type,
        )

        # 2. TRANSFORM & 3. VALIDATE
        if is_retail:
            cleaning_res = clean_retail_dataset(raw_df)
            validation = validate_retail_dataframe(cleaning_res.cleaned_df)
            if not validation.is_valid:
                raise ValueError(
                    "Retail validation failed: " + "; ".join(validation.errors)
                )

            # Prepare raw, cleaned, and rejected DataFrames with run_id
            raw_to_load = cleaning_res.raw_df.copy()
            raw_to_load.insert(0, "run_id", run_id)
            for col in [
                "invoice_no",
                "stock_code",
                "description",
                "quantity",
                "invoice_date",
                "unit_price",
                "customer_id",
                "country",
            ]:
                raw_to_load[col] = raw_to_load[col].where(
                    raw_to_load[col].notna(), None
                )
                raw_to_load[col] = raw_to_load[col].map(
                    lambda v: None if v is None or pd.isna(v) else str(v)
                )

            cleaned_to_load = cleaning_res.cleaned_df.copy()
            cleaned_to_load.insert(0, "run_id", run_id)

            rejected_to_load = _prepare_rejected_payloads(
                cleaning_res.rejected_df, run_id
            )

            # 4. LOAD (Preserve raw, cleaned, and rejected separately in PostgreSQL)
            db.bulk_insert_dataframe(raw_to_load, "raw_retail_transactions")
            loaded_count = db.bulk_insert_dataframe(
                cleaned_to_load, "cleaned_retail_transactions"
            )
            if not rejected_to_load.empty:
                db.bulk_insert_dataframe(rejected_to_load, "rejected_retail_records")

            processed_path_str: str | None = None
            if save_processed_copy:
                DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
                processed_path = (
                    DATA_PROCESSED_DIR / f"cleaned_retail_run_{run_id}.csv"
                )
                cleaning_res.cleaned_df.to_csv(processed_path, index=False)
                processed_path_str = str(processed_path)

            duration = time.perf_counter() - start_time
            db.update_etl_run(
                run_id=run_id,
                status="success",
                records_extracted=cleaning_res.summary["records_extracted"],
                records_cleaned=cleaning_res.summary["records_cleaned"],
                records_rejected=cleaning_res.summary["records_rejected"],
                records_loaded=loaded_count,
                duration_seconds=duration,
                cleaning_summary=cleaning_res.summary,
            )

            return ETLExecutionResult(
                status="success",
                dataset_name=resolved_name,
                dataset_type="retail",
                file_hash=file_hash,
                run_id=run_id,
                records_extracted=cleaning_res.summary["records_extracted"],
                records_cleaned=cleaning_res.summary["records_cleaned"],
                records_rejected=cleaning_res.summary["records_rejected"],
                records_loaded=loaded_count,
                duration_seconds=round(duration, 3),
                summary=cleaning_res.summary,
                validation_report=validation,
                processed_file_path=processed_path_str,
            )

        # Generic (non-retail) dataset flow
        generic_res = clean_generic_dataset(raw_df)
        validation = validate_generic_dataframe(generic_res.cleaned_df)
        if not validation.is_valid:
            raise ValueError(
                "Dataset validation failed: " + "; ".join(validation.errors)
            )

        custom_table = _build_safe_custom_table_name(resolved_name, file_hash)
        loaded_count = db.bulk_insert_dataframe(
            generic_res.cleaned_df, custom_table, if_exists="replace"
        )
        db.grant_readonly_select(custom_table)

        columns_info = [
            {"column": str(col), "dtype": str(generic_res.cleaned_df[col].dtype)}
            for col in generic_res.cleaned_df.columns
        ]
        db.execute_statement(
            """
            INSERT INTO custom_dataset_registry
                (run_id, dataset_name, table_name, row_count, column_count, columns_info)
            VALUES
                (:run_id, :dataset_name, :table_name, :row_count, :column_count, CAST(:columns_info AS JSONB))
            ON CONFLICT (table_name) DO UPDATE
            SET run_id = EXCLUDED.run_id,
                row_count = EXCLUDED.row_count,
                column_count = EXCLUDED.column_count,
                columns_info = EXCLUDED.columns_info
            """,
            params={
                "run_id": run_id,
                "dataset_name": resolved_name,
                "table_name": custom_table,
                "row_count": loaded_count,
                "column_count": int(len(generic_res.cleaned_df.columns)),
                "columns_info": json.dumps(columns_info),
            },
        )

        processed_path_str = None
        if save_processed_copy:
            DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
            processed_path = DATA_PROCESSED_DIR / f"{custom_table}.csv"
            generic_res.cleaned_df.to_csv(processed_path, index=False)
            processed_path_str = str(processed_path)

        duration = time.perf_counter() - start_time
        db.update_etl_run(
            run_id=run_id,
            status="success",
            records_extracted=generic_res.summary["records_extracted"],
            records_cleaned=generic_res.summary["records_cleaned"],
            records_rejected=generic_res.summary["records_rejected"],
            records_loaded=loaded_count,
            duration_seconds=duration,
            cleaning_summary=generic_res.summary,
        )

        return ETLExecutionResult(
            status="success",
            dataset_name=resolved_name,
            dataset_type="generic",
            file_hash=file_hash,
            run_id=run_id,
            records_extracted=generic_res.summary["records_extracted"],
            records_cleaned=generic_res.summary["records_cleaned"],
            records_rejected=generic_res.summary["records_rejected"],
            records_loaded=loaded_count,
            duration_seconds=round(duration, 3),
            summary=generic_res.summary,
            validation_report=validation,
            processed_file_path=processed_path_str,
            custom_table_name=custom_table,
        )

    except Exception as exc:
        duration = time.perf_counter() - start_time
        if run_id is not None:
            try:
                db.update_etl_run(
                    run_id=run_id,
                    status="failed",
                    duration_seconds=duration,
                    error_message=str(exc),
                )
            except Exception:
                pass
        return ETLExecutionResult(
            status="failed",
            dataset_name=resolved_name,
            dataset_type="unknown",
            file_hash="",
            run_id=run_id,
            duration_seconds=round(duration, 3),
            error_message=str(exc),
        )
