"""AST-based SQL security validator powered by SQLGlot.

Ensures that AI-generated SQL is strictly a single, read-only SELECT query
targeting only approved tables and columns, with an enforced row LIMIT.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

FORBIDDEN_EXPRESSION_TYPES = (
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Drop,
    exp.Alter,
    exp.Create,
    exp.Command,
    exp.Merge,
    exp.TruncateTable if hasattr(exp, "TruncateTable") else exp.Command,
    exp.Grant if hasattr(exp, "Grant") else exp.Command,
    exp.Use if hasattr(exp, "Use") else exp.Command,
    exp.Set if hasattr(exp, "Set") else exp.Command,
)

FORBIDDEN_FUNCTIONS = {
    "pg_sleep",
    "pg_read_file",
    "pg_read_binary_file",
    "pg_ls_dir",
    "pg_stat_file",
    "pg_terminate_backend",
    "pg_cancel_backend",
    "dblink",
    "dblink_exec",
    "lo_import",
    "lo_export",
    "query_to_xml",
}


@dataclass
class SQLValidationResult:
    """Result of validating an AI-generated SQL query."""

    is_valid: bool
    sanitized_sql: str = ""
    reason: str = ""
    referenced_tables: list[str] = field(default_factory=list)


def strip_markdown_fences(raw_sql: str) -> str:
    """Remove markdown code fences (```sql ... ```) if present."""
    cleaned = raw_sql.strip()
    fence_match = re.match(
        r"^```(?:sql|postgresql|postgres)?\s*(.*?)\s*```$",
        cleaned,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if fence_match:
        cleaned = fence_match.group(1).strip()
    return cleaned.rstrip(";").strip()


def validate_sql(
    raw_sql: str,
    allowed_tables: set[str],
    allowed_table_columns: dict[str, set[str]] | None = None,
    max_rows: int = 200,
) -> SQLValidationResult:
    """Validate and sanitize a SQL query using SQLGlot AST inspection.

    Rules enforced:
    1. Non-empty single SQL statement (multiple statements rejected).
    2. Top-level statement must be SELECT (or UNION/INTERSECT/EXCEPT of SELECTs).
    3. No DML/DDL/admin AST nodes (INSERT, UPDATE, DELETE, DROP, ALTER, INTO, etc.).
    4. No dangerous PostgreSQL system functions (e.g., pg_sleep, pg_read_file).
    5. Every referenced table (excluding CTE aliases) must be in `allowed_tables`.
    6. Qualified/unqualified columns are checked against `allowed_table_columns` when provided.
    7. Enforces `LIMIT <= max_rows`.
    """
    cleaned_sql = strip_markdown_fences(raw_sql or "")
    if not cleaned_sql:
        return SQLValidationResult(is_valid=False, reason="SQL query is empty.")

    try:
        parsed_statements = sqlglot.parse(cleaned_sql, read="postgres")
    except Exception as exc:
        return SQLValidationResult(
            is_valid=False, reason=f"SQL syntax error: {exc}"
        )

    # Filter out None statements (e.g., trailing empty statements)
    statements = [stmt for stmt in parsed_statements if stmt is not None]
    if len(statements) != 1:
        return SQLValidationResult(
            is_valid=False,
            reason="Only a single SQL statement is permitted (multiple statements rejected).",
        )

    stmt = statements[0]

    # Top-level must be a read-only query (Select or Set-operation like Union of Selects)
    if not isinstance(stmt, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        return SQLValidationResult(
            is_valid=False,
            reason=f"Only SELECT queries are allowed (detected {type(stmt).__name__}).",
        )

    # Reject SELECT ... INTO table creation
    if any(stmt.find_all(exp.Into)):
        return SQLValidationResult(
            is_valid=False,
            reason="SELECT ... INTO statements are not allowed.",
        )

    # Reject any forbidden DDL/DML/Command nodes anywhere in the AST
    for forbidden_cls in FORBIDDEN_EXPRESSION_TYPES:
        if any(stmt.find_all(forbidden_cls)):
            return SQLValidationResult(
                is_valid=False,
                reason=f"Forbidden SQL operation detected: {forbidden_cls.__name__}.",
            )

    # Reject dangerous PostgreSQL functions
    for func in stmt.find_all(exp.Anonymous, exp.Func):
        func_name = (
            func.name.lower() if hasattr(func, "name") and func.name else func.sql_name().lower()
        )
        if func_name in FORBIDDEN_FUNCTIONS:
            return SQLValidationResult(
                is_valid=False,
                reason=f"Forbidden SQL function '{func_name}' is not allowed.",
            )

    # Collect CTE and derived subquery aliases so they are not mistaken for physical tables
    cte_names = {
        cte.alias_or_name.lower()
        for cte in stmt.find_all(exp.CTE)
        if cte.alias_or_name
    }
    subquery_aliases = {
        sub.alias_or_name.lower()
        for sub in stmt.find_all(exp.Subquery)
        if sub.alias_or_name
    }
    virtual_aliases = cte_names | subquery_aliases

    # Check all physical tables referenced in the query
    allowed_lower = {t.lower() for t in allowed_tables}
    referenced_tables: list[str] = []
    alias_to_table: dict[str, str] = {}

    for tbl in stmt.find_all(exp.Table):
        tbl_name = tbl.name.lower() if tbl.name else ""
        schema_name = tbl.db.lower() if tbl.db else ""

        if not tbl_name:
            continue
        if tbl_name in cte_names and not schema_name:
            continue

        if schema_name and schema_name != "public":
            return SQLValidationResult(
                is_valid=False,
                reason=f"Access to schema '{schema_name}' is not allowed.",
            )

        if tbl_name not in allowed_lower:
            return SQLValidationResult(
                is_valid=False,
                reason=(
                    f"Table '{tbl_name}' is not in the approved allowlist: "
                    f"{sorted(allowed_lower)}"
                ),
            )

        if tbl_name not in referenced_tables:
            referenced_tables.append(tbl_name)

        alias = tbl.alias_or_name.lower() if tbl.alias_or_name else tbl_name
        alias_to_table[alias] = tbl_name
        alias_to_table[tbl_name] = tbl_name

    if not referenced_tables:
        return SQLValidationResult(
            is_valid=False,
            reason="Query must reference at least one approved database table.",
        )

    # Column-level allowlist validation (when schema columns are provided)
    if allowed_table_columns:
        normalized_col_map = {
            t.lower(): {c.lower() for c in cols}
            for t, cols in allowed_table_columns.items()
        }
        # Collect SELECT output aliases so ORDER BY / GROUP BY alias is allowed
        select_aliases = {
            alias.alias.lower()
            for alias in stmt.find_all(exp.Alias)
            if alias.alias
        }
        all_allowed_cols_for_query = set()
        for t in referenced_tables:
            all_allowed_cols_for_query |= normalized_col_map.get(t, set())

        for col_node in stmt.find_all(exp.Column):
            col_name = col_node.name.lower() if col_node.name else ""
            if not col_name or col_name == "*":
                continue
            table_ref = col_node.table.lower() if col_node.table else ""
            if table_ref:
                if table_ref in virtual_aliases:
                    continue
                resolved_table = alias_to_table.get(table_ref, table_ref)
                valid_cols = normalized_col_map.get(resolved_table, set())
                if valid_cols and col_name not in valid_cols:
                    return SQLValidationResult(
                        is_valid=False,
                        reason=f"Column '{col_name}' does not exist on approved table '{resolved_table}'.",
                    )
            else:
                # Allow SELECT output aliases and CTE/subquery columns; otherwise verify column exists
                if not virtual_aliases and col_name not in select_aliases:
                    if all_allowed_cols_for_query and col_name not in all_allowed_cols_for_query:
                        return SQLValidationResult(
                            is_valid=False,
                            reason=f"Column '{col_name}' is not in the approved columns for {referenced_tables}.",
                        )

    # Enforce LIMIT <= max_rows
    existing_limit = stmt.args.get("limit")
    if existing_limit is not None and isinstance(existing_limit, exp.Limit):
        limit_expr = existing_limit.expression
        if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
            requested_limit = int(limit_expr.this)
            if requested_limit > max_rows:
                stmt.set("limit", exp.Limit(expression=exp.Literal.number(max_rows)))
        else:
            stmt.set("limit", exp.Limit(expression=exp.Literal.number(max_rows)))
    else:
        stmt = stmt.limit(max_rows) if hasattr(stmt, "limit") else stmt

    sanitized_sql = stmt.sql(dialect="postgres")
    # Ensure a LIMIT is definitely applied even for Union queries
    if "LIMIT" not in sanitized_sql.upper():
        sanitized_sql = f"SELECT * FROM ({sanitized_sql}) AS _limited_q LIMIT {max_rows}"

    return SQLValidationResult(
        is_valid=True,
        sanitized_sql=sanitized_sql,
        reason="Query passed AST read-only validation.",
        referenced_tables=referenced_tables,
    )
