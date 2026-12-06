"""PostgreSQL connection, schema initialization, bulk loading, and safe query execution."""

from __future__ import annotations

import io
import json
import re
from contextlib import contextmanager
from typing import Any, Iterator

import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from src.config import DATA_PROCESSED_DIR, SQL_SCHEMA_PATH, Settings, get_settings

# Only these tables are exposed to the Gemini AI SQL Assistant
APPROVED_AI_TABLES = {
    "cleaned_retail_transactions",
    "etl_runs",
    "sales_forecasts",
    "rejected_retail_records",
    "custom_dataset_registry",
}


class DatabaseConnectionError(Exception):
    """Raised when PostgreSQL cannot be reached or credentials are invalid."""


class DatabaseManager:
    """Manages SQLAlchemy engines, schema creation, bulk loads, and read queries."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._engine: Engine | None = None
        self._readonly_engine: Engine | None = None

    @property
    def engine(self) -> Engine:
        """Lazily create and cache the primary read/write PostgreSQL engine."""
        if self._engine is None:
            self._engine = create_engine(
                self.settings.database_url,
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10,
                connect_args={"connect_timeout": 5},
            )
        return self._engine

    @property
    def readonly_engine(self) -> Engine:
        """Lazily create and cache the read-only engine used by the AI SQL Assistant."""
        if self._readonly_engine is None:
            self._readonly_engine = create_engine(
                self.settings.effective_readonly_url,
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=5,
                connect_args={"connect_timeout": 5},
            )
        return self._readonly_engine

    def test_connection(self) -> tuple[bool, str]:
        """Verify PostgreSQL connectivity without exposing sensitive credentials."""
        try:
            with self.engine.connect() as conn:
                version = conn.execute(text("SELECT version()")).scalar()
            return True, f"Connected to PostgreSQL ({str(version).split(',')[0]})"
        except SQLAlchemyError as exc:
            return False, (
                "Could not connect to PostgreSQL. Verify DB_HOST, DB_PORT, DB_NAME, "
                f"DB_USER, and DB_PASSWORD in your .env file. Details: {exc.__class__.__name__}"
            )

    def initialize_schema(self) -> None:
        """Execute sql/schema.sql statements to create all required tables and indexes."""
        if not SQL_SCHEMA_PATH.exists():
            raise FileNotFoundError(f"Schema file not found: {SQL_SCHEMA_PATH}")
        schema_sql = SQL_SCHEMA_PATH.read_text(encoding="utf-8")

        try:
            raw_conn = self.engine.raw_connection()
            try:
                with raw_conn.cursor() as cur:
                    cur.execute(schema_sql)
                raw_conn.commit()
            finally:
                raw_conn.close()
        except SQLAlchemyError as exc:
            raise DatabaseConnectionError(f"Failed to initialize schema: {exc}") from exc

    @contextmanager
    def session_connection(self) -> Iterator[Any]:
        """Provide a transactional SQLAlchemy connection."""
        try:
            with self.engine.begin() as conn:
                yield conn
        except SQLAlchemyError as exc:
            raise DatabaseConnectionError(f"Database operation failed: {exc}") from exc

    def fetch_dataframe(
        self,
        sql_query: str,
        params: dict[str, Any] | None = None,
        readonly: bool = False,
        timeout_seconds: int | None = None,
    ) -> pd.DataFrame:
        """Execute a parameterized SELECT query and return results as a DataFrame."""
        target_engine = self.readonly_engine if readonly else self.engine
        timeout_ms = (
            (timeout_seconds or self.settings.sql_query_timeout_seconds) * 1000
        )

        try:
            with target_engine.connect() as conn:
                if readonly:
                    # Enforce read-only transaction and statement timeout at the DB level
                    with conn.begin():
                        if target_engine.dialect.name == "postgresql":
                            conn.execute(text("SET TRANSACTION READ ONLY"))
                            conn.execute(
                                text("SET LOCAL statement_timeout = :ms"),
                                {"ms": timeout_ms},
                            )
                        result = conn.execute(text(sql_query), params or {})
                        rows = result.fetchall()
                        columns = list(result.keys())
                else:
                    result = conn.execute(text(sql_query), params or {})
                    rows = result.fetchall()
                    columns = list(result.keys())

            return pd.DataFrame(rows, columns=columns)
        except SQLAlchemyError as exc:
            raise DatabaseConnectionError(f"Query execution error: {exc}") from exc

    def execute_statement(
        self, sql_query: str, params: dict[str, Any] | None = None
    ) -> Any:
        """Execute a parameterized DML/DDL statement inside a transaction."""
        try:
            with self.engine.begin() as conn:
                return conn.execute(text(sql_query), params or {})
        except SQLAlchemyError as exc:
            raise DatabaseConnectionError(f"Statement execution error: {exc}") from exc

    def bulk_insert_dataframe(
        self,
        df: pd.DataFrame,
        table_name: str,
        if_exists: str = "append",
        chunk_size: int = 50000,
    ) -> int:
        """Bulk-load a DataFrame into PostgreSQL using fast COPY when available."""
        if df.empty:
            return 0

        if if_exists == "replace":
            df.head(0).to_sql(table_name, self.engine, if_exists="replace", index=False)

        if self.engine.dialect.name != "postgresql":
            df.to_sql(
                table_name,
                self.engine,
                if_exists="append",
                index=False,
                chunksize=5000,
            )
            return int(len(df))

        # Fast PostgreSQL COPY via in-memory CSV chunks
        columns_sql = ", ".join(f'"{col}"' for col in df.columns)
        copy_sql = (
            f'COPY "{table_name}" ({columns_sql}) '
            "FROM STDIN WITH (FORMAT CSV, NULL '\\N')"
        )

        raw_conn = self.engine.raw_connection()
        try:
            with raw_conn.cursor() as cur:
                for start in range(0, len(df), chunk_size):
                    chunk = df.iloc[start : start + chunk_size]
                    buffer = io.StringIO()
                    chunk.to_csv(buffer, index=False, header=False, na_rep="\\N")
                    buffer.seek(0)
                    cur.copy_expert(copy_sql, buffer)
            raw_conn.commit()
            return int(len(df))
        except Exception as exc:
            raw_conn.rollback()
            raise DatabaseConnectionError(
                f"Bulk load into '{table_name}' failed: {exc}"
            ) from exc
        finally:
            raw_conn.close()

    def get_approved_schema_context(self) -> dict[str, list[dict[str, str]]]:
        """Inspect approved tables and columns for Gemini AI prompt grounding."""
        try:
            inspector = inspect(self.readonly_engine)
            existing_tables = set(inspector.get_table_names())
            schema_info: dict[str, list[dict[str, str]]] = {}

            for table in sorted(APPROVED_AI_TABLES & existing_tables):
                cols = inspector.get_columns(table)
                schema_info[table] = [
                    {"name": col["name"], "type": str(col["type"])} for col in cols
                ]

            # Also expose any registered custom tables
            if "custom_dataset_registry" in existing_tables:
                custom_df = self.fetch_dataframe(
                    "SELECT table_name FROM custom_dataset_registry ORDER BY created_at DESC LIMIT 10",
                    readonly=True,
                )
                for tbl in custom_df["table_name"].tolist():
                    if tbl in existing_tables and tbl not in schema_info:
                        cols = inspector.get_columns(tbl)
                        schema_info[tbl] = [
                            {"name": col["name"], "type": str(col["type"])}
                            for col in cols
                        ]

            return schema_info
        except SQLAlchemyError as exc:
            raise DatabaseConnectionError(f"Failed to inspect schema: {exc}") from exc

    def get_allowed_table_columns(self) -> dict[str, set[str]]:
        """Return mapping of approved table_name -> set of valid column names."""
        schema_context = self.get_approved_schema_context()
        return {
            table: {col["name"] for col in cols}
            for table, cols in schema_context.items()
        }

    def get_approved_schema_details(self) -> dict[str, Any]:
        """Return tables, columns, foreign-key relations, and custom dataset metadata."""
        schema_context = self.get_approved_schema_context()
        inspector = inspect(self.readonly_engine)
        relations: list[dict[str, str]] = []

        for table in schema_context:
            try:
                for fk in inspector.get_foreign_keys(table):
                    referred_table = fk.get("referred_table")
                    constrained_cols = fk.get("constrained_columns") or []
                    referred_cols = fk.get("referred_columns") or []
                    if referred_table and constrained_cols:
                        relations.append(
                            {
                                "from_table": table,
                                "from_column": ", ".join(constrained_cols),
                                "to_table": referred_table,
                                "to_column": ", ".join(referred_cols),
                            }
                        )
            except Exception:
                pass

        custom_datasets: list[dict[str, Any]] = []
        if "custom_dataset_registry" in schema_context:
            try:
                cdf = self.fetch_dataframe(
                    "SELECT dataset_name, table_name, row_count, column_count FROM custom_dataset_registry ORDER BY created_at DESC LIMIT 10",
                    readonly=True,
                )
                custom_datasets = cdf.to_dict(orient="records")
            except Exception:
                pass

        return {
            "tables": schema_context,
            "relations": relations,
            "custom_datasets": custom_datasets,
        }

    def grant_readonly_select(self, table_name: str) -> None:
        """Grant SELECT on a newly created custom table to datapulse_readonly if that role exists."""
        if self.engine.dialect.name != "postgresql":
            return
        try:
            with self.session_connection() as conn:
                role_exists = conn.execute(
                    text("SELECT 1 FROM pg_roles WHERE rolname = 'datapulse_readonly'")
                ).scalar()
                if role_exists:
                    safe_ident = table_name.replace('"', "")
                    conn.execute(
                        text(f'GRANT SELECT ON TABLE "{safe_ident}" TO datapulse_readonly')
                    )
        except Exception:
            pass

    def check_duplicate_file_hash(self, file_hash: str) -> dict[str, Any] | None:
        """Check whether a dataset with this SHA-256 hash was already loaded cleanly."""
        df = self.fetch_dataframe(
            """
            SELECT run_id, dataset_name, records_loaded, created_at
            FROM etl_runs
            WHERE file_hash = :file_hash AND status = 'success'
            ORDER BY created_at DESC
            LIMIT 1
            """,
            params={"file_hash": file_hash},
        )
        if df.empty:
            return None
        return df.iloc[0].to_dict()

    def create_etl_run(
        self, dataset_name: str, file_hash: str, dataset_type: str
    ) -> int:
        """Insert a new pending ETL audit row and return its run_id."""
        with self.session_connection() as conn:
            result = conn.execute(
                text(
                    """
                    INSERT INTO etl_runs (dataset_name, file_hash, dataset_type, status)
                    VALUES (:dataset_name, :file_hash, :dataset_type, 'pending')
                    RETURNING run_id
                    """
                ),
                {
                    "dataset_name": dataset_name,
                    "file_hash": file_hash,
                    "dataset_type": dataset_type,
                },
            )
            return int(result.scalar_one())

    def update_etl_run(
        self,
        run_id: int,
        status: str,
        records_extracted: int = 0,
        records_cleaned: int = 0,
        records_rejected: int = 0,
        records_loaded: int = 0,
        duration_seconds: float = 0.0,
        error_message: str | None = None,
        cleaning_summary: dict[str, Any] | None = None,
    ) -> None:
        """Update an ETL execution audit record with final metrics and status."""
        self.execute_statement(
            """
            UPDATE etl_runs
            SET status = :status,
                records_extracted = :records_extracted,
                records_cleaned = :records_cleaned,
                records_rejected = :records_rejected,
                records_loaded = :records_loaded,
                duration_seconds = :duration_seconds,
                error_message = :error_message,
                cleaning_summary = CAST(:cleaning_summary AS JSONB)
            WHERE run_id = :run_id
            """,
            params={
                "run_id": run_id,
                "status": status,
                "records_extracted": records_extracted,
                "records_cleaned": records_cleaned,
                "records_rejected": records_rejected,
                "records_loaded": records_loaded,
                "duration_seconds": round(duration_seconds, 3),
                "error_message": error_message,
                "cleaning_summary": json.dumps(cleaning_summary)
                if cleaning_summary
                else None,
            },
        )

    def delete_etl_run(self, run_id: int) -> str:
        """Delete a single ETL run and all cascaded raw/cleaned/rejected/custom data."""
        custom_df = self.fetch_dataframe(
            "SELECT table_name FROM custom_dataset_registry WHERE run_id = :run_id",
            params={"run_id": int(run_id)},
        )
        run_info = self.fetch_dataframe(
            "SELECT dataset_name FROM etl_runs WHERE run_id = :run_id",
            params={"run_id": int(run_id)},
        )
        dataset_label = (
            str(run_info.iloc[0]["dataset_name"])
            if not run_info.empty
            else f"Run #{run_id}"
        )

        cascade_sql = " CASCADE" if self.engine.dialect.name == "postgresql" else ""
        with self.session_connection() as conn:
            for tbl in custom_df.get("table_name", pd.Series(dtype=str)).tolist():
                if re.fullmatch(r"[a-zA-Z0-9_]+", str(tbl)):
                    conn.execute(text(f'DROP TABLE IF EXISTS "{tbl}"{cascade_sql}'))
            conn.execute(
                text("DELETE FROM etl_runs WHERE run_id = :run_id"),
                {"run_id": int(run_id)},
            )

        # Remove processed CSV snapshot for this run if it exists
        processed_file = DATA_PROCESSED_DIR / f"cleaned_retail_run_{int(run_id)}.csv"
        if processed_file.exists():
            processed_file.unlink(missing_ok=True)
        for tbl in custom_df.get("table_name", pd.Series(dtype=str)).tolist():
            custom_csv = DATA_PROCESSED_DIR / f"{tbl}.csv"
            if custom_csv.exists():
                custom_csv.unlink(missing_ok=True)

        return dataset_label

    def clear_all_data(self) -> dict[str, int]:
        """Truncate all ETL, retail, custom dataset, and forecast tables in PostgreSQL."""
        core_tables = {
            "cleaned_retail_transactions",
            "custom_dataset_registry",
            "etl_runs",
            "raw_retail_transactions",
            "rejected_retail_records",
            "sales_forecasts",
        }
        dropped_custom = 0
        is_pg = self.engine.dialect.name == "postgresql"
        cascade_sql = " CASCADE" if is_pg else ""
        with self.session_connection() as conn:
            inspector = inspect(self.engine)
            for tbl in inspector.get_table_names():
                if tbl not in core_tables and re.fullmatch(r"[a-zA-Z0-9_]+", tbl):
                    conn.execute(text(f'DROP TABLE IF EXISTS "{tbl}"{cascade_sql}'))
                    dropped_custom += 1

            if is_pg:
                conn.execute(
                    text(
                        """
                        TRUNCATE TABLE
                            sales_forecasts,
                            rejected_retail_records,
                            cleaned_retail_transactions,
                            raw_retail_transactions,
                            custom_dataset_registry,
                            etl_runs
                        RESTART IDENTITY CASCADE
                        """
                    )
                )
            else:
                existing = set(inspector.get_table_names())
                for tbl in [
                    "sales_forecasts",
                    "rejected_retail_records",
                    "cleaned_retail_transactions",
                    "raw_retail_transactions",
                    "custom_dataset_registry",
                    "etl_runs",
                ]:
                    if tbl in existing:
                        conn.execute(text(f'DELETE FROM "{tbl}"'))

        removed_files = 0
        if DATA_PROCESSED_DIR.exists():
            for path in DATA_PROCESSED_DIR.iterdir():
                if path.is_file() and path.name != ".gitkeep":
                    path.unlink(missing_ok=True)
                    removed_files += 1

        return {
            "dropped_custom_tables": dropped_custom,
            "removed_processed_files": removed_files,
        }


def get_db_manager() -> DatabaseManager:
    """Create a DatabaseManager using current environment settings."""
    return DatabaseManager(get_settings())
