"""SQL-backed Business Analytics Engine for DataPulse AI.

All KPI calculations apply consistent rules for sales vs. cancellations and returns:
- Gross Sales Metrics (Orders, AOV, Top Products, Top Customers, Country Revenue)
  use `transaction_type = 'sale'` so cancelled/returned items do not inflate sales.
- Net Revenue includes cancellations and returns (`SUM(revenue)` across all types)
  and is explicitly reported alongside Gross Sales Revenue and Return/Cancellation impact.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd

from src.database.db import DatabaseManager, get_db_manager


class RetailAnalyticsEngine:
    """Executes parameterized SQL analytics queries against PostgreSQL."""

    def __init__(self, db_manager: DatabaseManager | None = None) -> None:
        self.db = db_manager or get_db_manager()

    @staticmethod
    def _build_date_country_filter(
        start_date: date | None = None,
        end_date: date | None = None,
        country: str | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Build safe parameterized WHERE clauses for optional date/country filters."""
        clauses: list[str] = []
        params: dict[str, Any] = {}

        if start_date is not None:
            clauses.append("invoice_date >= :start_date")
            params["start_date"] = start_date
        if end_date is not None:
            clauses.append("invoice_date < (:end_date + INTERVAL '1 day')")
            params["end_date"] = end_date
        if country and country != "All":
            clauses.append("country = :country")
            params["country"] = country

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return where_sql, params

    def has_retail_data(self) -> bool:
        """Return True if at least one cleaned retail record exists in PostgreSQL."""
        try:
            df = self.db.fetch_dataframe(
                "SELECT EXISTS (SELECT 1 FROM cleaned_retail_transactions) AS has_data",
                readonly=True,
            )
            return bool(df.iloc[0]["has_data"]) if not df.empty else False
        except Exception:
            return False

    def get_available_filters(self) -> dict[str, Any]:
        """Fetch min/max invoice dates and distinct country list for UI filters."""
        bounds = self.db.fetch_dataframe(
            """
            SELECT
                MIN(invoice_date)::date AS min_date,
                MAX(invoice_date)::date AS max_date
            FROM cleaned_retail_transactions
            """,
            readonly=True,
        )
        countries_df = self.db.fetch_dataframe(
            """
            SELECT DISTINCT country
            FROM cleaned_retail_transactions
            WHERE country IS NOT NULL
            ORDER BY country
            """,
            readonly=True,
        )
        return {
            "min_date": bounds.iloc[0]["min_date"] if not bounds.empty else None,
            "max_date": bounds.iloc[0]["max_date"] if not bounds.empty else None,
            "countries": countries_df["country"].tolist()
            if not countries_df.empty
            else [],
        }

    def get_kpi_summary(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
        country: str | None = None,
    ) -> dict[str, Any]:
        """Compute core retail KPIs with consistent sales vs. cancellation handling."""
        where_sql, params = self._build_date_country_filter(
            start_date, end_date, country
        )
        query = f"""
        SELECT
            COALESCE(SUM(CASE WHEN transaction_type = 'sale' THEN revenue ELSE 0 END), 0) AS gross_revenue,
            COALESCE(SUM(revenue), 0) AS net_revenue,
            COALESCE(SUM(CASE WHEN transaction_type IN ('cancellation', 'return') THEN revenue ELSE 0 END), 0) AS returns_cancellations_value,
            COUNT(DISTINCT CASE WHEN transaction_type = 'sale' THEN invoice_no END) AS total_orders,
            COUNT(DISTINCT CASE WHEN transaction_type = 'cancellation' THEN invoice_no END) AS cancelled_orders,
            COUNT(DISTINCT CASE WHEN transaction_type = 'sale' AND has_customer_id THEN customer_id END) AS total_customers,
            COALESCE(SUM(CASE WHEN transaction_type = 'sale' THEN quantity ELSE 0 END), 0) AS total_units_sold,
            COUNT(*) AS total_line_items
        FROM cleaned_retail_transactions
        {where_sql}
        """
        df = self.db.fetch_dataframe(query, params=params, readonly=True)
        if df.empty:
            return {
                "gross_revenue": 0.0,
                "net_revenue": 0.0,
                "returns_cancellations_value": 0.0,
                "total_orders": 0,
                "cancelled_orders": 0,
                "total_customers": 0,
                "average_order_value": 0.0,
                "total_units_sold": 0,
                "total_line_items": 0,
            }

        row = df.iloc[0]
        gross_rev = float(row["gross_revenue"] or 0.0)
        total_orders = int(row["total_orders"] or 0)
        aov = round(gross_rev / total_orders, 2) if total_orders > 0 else 0.0

        return {
            "gross_revenue": round(gross_rev, 2),
            "net_revenue": round(float(row["net_revenue"] or 0.0), 2),
            "returns_cancellations_value": round(
                float(row["returns_cancellations_value"] or 0.0), 2
            ),
            "total_orders": total_orders,
            "cancelled_orders": int(row["cancelled_orders"] or 0),
            "total_customers": int(row["total_customers"] or 0),
            "average_order_value": aov,
            "total_units_sold": int(row["total_units_sold"] or 0),
            "total_line_items": int(row["total_line_items"] or 0),
        }

    def get_monthly_revenue(
        self,
        start_date: date | None = None,
        end_date: date | None = None,
        country: str | None = None,
    ) -> pd.DataFrame:
        """Return monthly gross revenue, net revenue, and completed order counts."""
        where_sql, params = self._build_date_country_filter(
            start_date, end_date, country
        )
        query = f"""
        SELECT
            DATE_TRUNC('month', invoice_date)::date AS month,
            ROUND(COALESCE(SUM(CASE WHEN transaction_type = 'sale' THEN revenue ELSE 0 END), 0)::numeric, 2) AS gross_revenue,
            ROUND(COALESCE(SUM(revenue), 0)::numeric, 2) AS net_revenue,
            COUNT(DISTINCT CASE WHEN transaction_type = 'sale' THEN invoice_no END) AS total_orders,
            COUNT(DISTINCT CASE WHEN transaction_type = 'sale' AND has_customer_id THEN customer_id END) AS active_customers
        FROM cleaned_retail_transactions
        {where_sql}
        GROUP BY DATE_TRUNC('month', invoice_date)
        ORDER BY month ASC
        """
        return self.db.fetch_dataframe(query, params=params, readonly=True)

    def get_daily_sales_series(self) -> pd.DataFrame:
        """Return daily completed sales revenue series ordered chronologically for ML/trends."""
        query = """
        SELECT
            invoice_date::date AS sales_date,
            ROUND(COALESCE(SUM(revenue), 0)::numeric, 2) AS daily_revenue,
            COUNT(DISTINCT invoice_no) AS daily_orders,
            SUM(quantity) AS daily_units
        FROM cleaned_retail_transactions
        WHERE transaction_type = 'sale'
        GROUP BY invoice_date::date
        ORDER BY sales_date ASC
        """
        return self.db.fetch_dataframe(query, readonly=True)

    def get_top_products(
        self,
        limit: int = 10,
        start_date: date | None = None,
        end_date: date | None = None,
        country: str | None = None,
    ) -> pd.DataFrame:
        """Return top-performing products by gross sales revenue."""
        where_sql, params = self._build_date_country_filter(
            start_date, end_date, country
        )
        sale_condition = "transaction_type = 'sale'"
        combined_where = (
            f"{where_sql} AND {sale_condition}" if where_sql else f"WHERE {sale_condition}"
        )
        params["limit"] = int(limit)

        query = f"""
        SELECT
            stock_code,
            MAX(description) AS description,
            SUM(quantity) AS units_sold,
            COUNT(DISTINCT invoice_no) AS order_count,
            ROUND(SUM(revenue)::numeric, 2) AS total_revenue
        FROM cleaned_retail_transactions
        {combined_where}
        GROUP BY stock_code
        ORDER BY total_revenue DESC
        LIMIT :limit
        """
        return self.db.fetch_dataframe(query, params=params, readonly=True)

    def get_top_customers(
        self,
        limit: int = 10,
        start_date: date | None = None,
        end_date: date | None = None,
        country: str | None = None,
    ) -> pd.DataFrame:
        """Return highest-spending identified customers (excludes guest checkouts)."""
        where_sql, params = self._build_date_country_filter(
            start_date, end_date, country
        )
        extra = "transaction_type = 'sale' AND has_customer_id = TRUE"
        combined_where = f"{where_sql} AND {extra}" if where_sql else f"WHERE {extra}"
        params["limit"] = int(limit)

        query = f"""
        SELECT
            customer_id,
            MAX(country) AS country,
            COUNT(DISTINCT invoice_no) AS total_orders,
            SUM(quantity) AS units_purchased,
            ROUND(SUM(revenue)::numeric, 2) AS total_revenue
        FROM cleaned_retail_transactions
        {combined_where}
        GROUP BY customer_id
        ORDER BY total_revenue DESC
        LIMIT :limit
        """
        return self.db.fetch_dataframe(query, params=params, readonly=True)

    def get_revenue_by_country(
        self,
        limit: int = 15,
        start_date: date | None = None,
        end_date: date | None = None,
    ) -> pd.DataFrame:
        """Return sales revenue and order counts grouped by country."""
        where_sql, params = self._build_date_country_filter(start_date, end_date, None)
        extra = "transaction_type = 'sale'"
        combined_where = f"{where_sql} AND {extra}" if where_sql else f"WHERE {extra}"
        params["limit"] = int(limit)

        query = f"""
        SELECT
            country,
            COUNT(DISTINCT invoice_no) AS total_orders,
            COUNT(DISTINCT CASE WHEN has_customer_id THEN customer_id END) AS total_customers,
            SUM(quantity) AS units_sold,
            ROUND(SUM(revenue)::numeric, 2) AS total_revenue
        FROM cleaned_retail_transactions
        {combined_where}
        GROUP BY country
        ORDER BY total_revenue DESC
        LIMIT :limit
        """
        return self.db.fetch_dataframe(query, params=params, readonly=True)

    def get_transaction_type_breakdown(self) -> pd.DataFrame:
        """Return counts and revenue totals split by sale, cancellation, and return."""
        query = """
        SELECT
            transaction_type,
            COUNT(*) AS record_count,
            COUNT(DISTINCT invoice_no) AS unique_invoices,
            ROUND(SUM(revenue)::numeric, 2) AS total_revenue
        FROM cleaned_retail_transactions
        GROUP BY transaction_type
        ORDER BY record_count DESC
        """
        return self.db.fetch_dataframe(query, readonly=True)

    def get_etl_run_history(self, limit: int = 20) -> pd.DataFrame:
        """Fetch recent ETL execution history from etl_runs."""
        return self.db.fetch_dataframe(
            """
            SELECT
                run_id,
                dataset_name,
                dataset_type,
                records_extracted,
                records_cleaned,
                records_rejected,
                records_loaded,
                duration_seconds,
                status,
                error_message,
                created_at
            FROM etl_runs
            ORDER BY created_at DESC
            LIMIT :limit
            """,
            params={"limit": int(limit)},
            readonly=True,
        )

    def get_rejection_summary(self) -> pd.DataFrame:
        """Summarize rejected records by rejection reason across ETL runs."""
        return self.db.fetch_dataframe(
            """
            SELECT
                rejection_reason,
                COUNT(*) AS rejected_count
            FROM rejected_retail_records
            GROUP BY rejection_reason
            ORDER BY rejected_count DESC
            """,
            readonly=True,
        )

    def get_rejected_samples(self, limit: int = 50) -> pd.DataFrame:
        """Return sample quarantined rows for Data Quality inspection."""
        return self.db.fetch_dataframe(
            """
            SELECT
                run_id,
                raw_row_number,
                rejection_reason,
                raw_payload::text AS raw_payload,
                created_at
            FROM rejected_retail_records
            ORDER BY id DESC
            LIMIT :limit
            """,
            params={"limit": int(limit)},
            readonly=True,
        )

    def get_platform_summary(self) -> dict[str, Any]:
        """Compute real platform-level ETL and Data Quality KPIs from etl_runs."""
        try:
            df = self.db.fetch_dataframe(
                """
                SELECT
                    COUNT(DISTINCT dataset_name) AS total_datasets,
                    COUNT(*) AS total_runs,
                    COUNT(*) FILTER (WHERE status = 'success') AS successful_pipelines,
                    COUNT(*) FILTER (WHERE status = 'failed') AS failed_pipelines,
                    COALESCE(SUM(records_extracted) FILTER (WHERE status = 'success'), 0) AS total_extracted,
                    COALESCE(SUM(records_cleaned) FILTER (WHERE status = 'success'), 0) AS total_cleaned,
                    COALESCE(SUM(records_rejected) FILTER (WHERE status = 'success'), 0) AS total_rejected,
                    COALESCE(SUM(records_loaded) FILTER (WHERE status = 'success'), 0) AS total_loaded,
                    COALESCE(SUM(COALESCE((cleaning_summary->>'duplicates_removed')::bigint, 0)) FILTER (WHERE status = 'success'), 0) AS duplicates_removed
                FROM etl_runs
                """,
                readonly=True,
            )
            if df.empty:
                return {
                    "total_datasets": 0,
                    "total_runs": 0,
                    "successful_pipelines": 0,
                    "failed_pipelines": 0,
                    "total_extracted": 0,
                    "total_cleaned": 0,
                    "total_rejected": 0,
                    "total_loaded": 0,
                    "duplicates_removed": 0,
                    "data_quality_score": 0.0,
                    "success_rate": 0.0,
                }
            row = df.iloc[0]
            extracted = int(row["total_extracted"] or 0)
            cleaned = int(row["total_cleaned"] or 0)
            total_runs = int(row["total_runs"] or 0)
            success_runs = int(row["successful_pipelines"] or 0)
            dq_score = round((cleaned / extracted) * 100, 2) if extracted > 0 else 0.0
            success_rate = round((success_runs / total_runs) * 100, 1) if total_runs > 0 else 0.0

            return {
                "total_datasets": int(row["total_datasets"] or 0),
                "total_runs": total_runs,
                "successful_pipelines": success_runs,
                "failed_pipelines": int(row["failed_pipelines"] or 0),
                "total_extracted": extracted,
                "total_cleaned": cleaned,
                "total_rejected": int(row["total_rejected"] or 0),
                "total_loaded": int(row["total_loaded"] or 0),
                "duplicates_removed": int(row["duplicates_removed"] or 0),
                "data_quality_score": dq_score,
                "success_rate": success_rate,
            }
        except Exception:
            return {
                "total_datasets": 0,
                "total_runs": 0,
                "successful_pipelines": 0,
                "failed_pipelines": 0,
                "total_extracted": 0,
                "total_cleaned": 0,
                "total_rejected": 0,
                "total_loaded": 0,
                "duplicates_removed": 0,
                "data_quality_score": 0.0,
                "success_rate": 0.0,
            }

    def get_etl_status_breakdown(self) -> pd.DataFrame:
        """Return ETL execution counts grouped by status."""
        return self.db.fetch_dataframe(
            """
            SELECT status, COUNT(*) AS run_count, COALESCE(SUM(records_loaded), 0) AS total_loaded
            FROM etl_runs
            GROUP BY status
            ORDER BY run_count DESC
            """,
            readonly=True,
        )

    def get_raw_and_cleaned_samples(
        self, limit: int = 25
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Fetch raw vs cleaned sample records from PostgreSQL for cleaning inspection."""
        raw_df = self.db.fetch_dataframe(
            """
            SELECT raw_row_number, invoice_no, stock_code, description, quantity,
                   invoice_date, unit_price, customer_id, country
            FROM raw_retail_transactions
            ORDER BY id ASC
            LIMIT :limit
            """,
            params={"limit": int(limit)},
            readonly=False,
        )
        cleaned_df = self.db.fetch_dataframe(
            """
            SELECT invoice_no, stock_code, description, quantity, invoice_date,
                   unit_price, revenue, customer_id, has_customer_id, country, transaction_type
            FROM cleaned_retail_transactions
            ORDER BY id ASC
            LIMIT :limit
            """,
            params={"limit": int(limit)},
            readonly=True,
        )
        return raw_df, cleaned_df

    def get_custom_datasets(self) -> pd.DataFrame:
        """List non-retail custom datasets loaded into PostgreSQL."""
        try:
            return self.db.fetch_dataframe(
                """
                SELECT dataset_id, run_id, dataset_name, table_name, row_count, column_count, created_at
                FROM custom_dataset_registry
                ORDER BY created_at DESC
                """,
                readonly=True,
            )
        except Exception:
            return pd.DataFrame()

    def preview_custom_table(self, table_name: str, limit: int = 100) -> pd.DataFrame:
        """Preview rows from a registered custom table safely."""
        registered = self.get_custom_datasets()
        valid_tables = set(registered.get("table_name", pd.Series(dtype=str)).tolist())
        if table_name not in valid_tables:
            raise ValueError(f"Table '{table_name}' is not a registered custom dataset.")
        return self.db.fetch_dataframe(
            f'SELECT * FROM "{table_name}" LIMIT :limit',
            params={"limit": int(limit)},
            readonly=True,
        )
