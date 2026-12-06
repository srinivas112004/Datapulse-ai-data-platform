"""Tests for SQLGlot Security Validator."""

from __future__ import annotations

from src.ai.sql_validator import validate_sql

ALLOWED_TABLES = {"cleaned_retail_transactions", "etl_runs"}
ALLOWED_COLS = {
    "cleaned_retail_transactions": {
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
        "transaction_type",
    },
    "etl_runs": {"run_id", "dataset_name", "status", "records_loaded"},
}


def test_valid_select_query_with_limit_capping():
    sql = """
    ```sql
    SELECT country, SUM(revenue) AS total_revenue
    FROM cleaned_retail_transactions
    WHERE transaction_type = 'sale'
    GROUP BY country
    ORDER BY total_revenue DESC
    LIMIT 5000
    ```
    """
    res = validate_sql(sql, ALLOWED_TABLES, ALLOWED_COLS, max_rows=200)
    assert res.is_valid is True
    assert "LIMIT 200" in res.sanitized_sql.upper()
    assert res.referenced_tables == ["cleaned_retail_transactions"]


def test_valid_cte_query_allowed():
    sql = """
    WITH monthly AS (
        SELECT DATE_TRUNC('month', invoice_date) AS m, SUM(revenue) AS rev
        FROM cleaned_retail_transactions
        WHERE transaction_type = 'sale'
        GROUP BY 1
    )
    SELECT m, rev FROM monthly ORDER BY m
    """
    res = validate_sql(sql, ALLOWED_TABLES, ALLOWED_COLS, max_rows=50)
    assert res.is_valid is True


def test_rejects_dml_and_ddl_statements():
    dangerous_queries = [
        "DELETE FROM cleaned_retail_transactions",
        "UPDATE cleaned_retail_transactions SET revenue = 0",
        "INSERT INTO etl_runs (dataset_name) VALUES ('hack')",
        "DROP TABLE cleaned_retail_transactions",
        "ALTER TABLE cleaned_retail_transactions ADD COLUMN x INT",
    ]
    for query in dangerous_queries:
        res = validate_sql(query, ALLOWED_TABLES, ALLOWED_COLS)
        assert res.is_valid is False


def test_rejects_multiple_statements():
    sql = "SELECT * FROM etl_runs; DROP TABLE etl_runs;"
    res = validate_sql(sql, ALLOWED_TABLES, ALLOWED_COLS)
    assert res.is_valid is False
    assert "single SQL statement" in res.reason


def test_rejects_select_into_and_pg_sleep():
    res_into = validate_sql(
        "SELECT * INTO evil_table FROM cleaned_retail_transactions",
        ALLOWED_TABLES,
        ALLOWED_COLS,
    )
    assert res_into.is_valid is False

    res_sleep = validate_sql(
        "SELECT pg_sleep(10), country FROM cleaned_retail_transactions",
        ALLOWED_TABLES,
        ALLOWED_COLS,
    )
    assert res_sleep.is_valid is False


def test_rejects_unapproved_table_and_column():
    res_tbl = validate_sql(
        "SELECT * FROM pg_catalog.pg_tables",
        ALLOWED_TABLES,
        ALLOWED_COLS,
    )
    assert res_tbl.is_valid is False

    res_col = validate_sql(
        "SELECT secret_password FROM cleaned_retail_transactions",
        ALLOWED_TABLES,
        ALLOWED_COLS,
    )
    assert res_col.is_valid is False
