"""Gemini-powered Natural Language to SQL Assistant and Business Insights generator.

Security architecture:
- Gemini NEVER connects directly to PostgreSQL.
- Python retrieves only approved schema metadata and sends schema + question to Gemini.
- Gemini generates a candidate SQL query.
- SQLGlot validates that the query is strictly a single read-only SELECT on approved tables.
- Python executes the validated SQL on a read-only PostgreSQL connection with timeouts.
- Python sends only limited actual query results back to Gemini for explanation.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import pandas as pd
from google import genai
from google.genai import types
from google.genai.errors import APIError

from src.ai.sql_validator import validate_sql
from src.config import Settings, get_settings
from src.database.db import DatabaseConnectionError, DatabaseManager, get_db_manager

# Predefined read-only SQL queries used when GEMINI_API_KEY is missing (Demo Mode)
DEMO_QUERY_CATALOG: list[dict[str, str]] = [
    {
        "label": "Which country generated the highest revenue?",
        "keywords": "country highest revenue top countries",
        "sql": (
            "SELECT country, COUNT(DISTINCT invoice_no) AS total_orders, "
            "ROUND(SUM(revenue)::numeric, 2) AS total_revenue "
            "FROM cleaned_retail_transactions "
            "WHERE transaction_type = 'sale' "
            "GROUP BY country ORDER BY total_revenue DESC LIMIT 10"
        ),
    },
    {
        "label": "What are our top 10 products?",
        "keywords": "top 10 products best selling items",
        "sql": (
            "SELECT stock_code, MAX(description) AS description, "
            "SUM(quantity) AS units_sold, ROUND(SUM(revenue)::numeric, 2) AS total_revenue "
            "FROM cleaned_retail_transactions "
            "WHERE transaction_type = 'sale' "
            "GROUP BY stock_code ORDER BY total_revenue DESC LIMIT 10"
        ),
    },
    {
        "label": "Which month had the highest sales?",
        "keywords": "month highest sales monthly revenue trend last month",
        "sql": (
            "SELECT DATE_TRUNC('month', invoice_date)::date AS month, "
            "COUNT(DISTINCT invoice_no) AS total_orders, "
            "ROUND(SUM(revenue)::numeric, 2) AS gross_revenue "
            "FROM cleaned_retail_transactions "
            "WHERE transaction_type = 'sale' "
            "GROUP BY DATE_TRUNC('month', invoice_date) "
            "ORDER BY gross_revenue DESC LIMIT 12"
        ),
    },
    {
        "label": "Who are our top customers?",
        "keywords": "top customers highest spending buyers",
        "sql": (
            "SELECT customer_id, MAX(country) AS country, "
            "COUNT(DISTINCT invoice_no) AS total_orders, "
            "ROUND(SUM(revenue)::numeric, 2) AS total_revenue "
            "FROM cleaned_retail_transactions "
            "WHERE transaction_type = 'sale' AND has_customer_id = TRUE "
            "GROUP BY customer_id ORDER BY total_revenue DESC LIMIT 10"
        ),
    },
    {
        "label": "Compare sales between United Kingdom and Germany",
        "keywords": "compare sales countries united kingdom germany france",
        "sql": (
            "SELECT country, COUNT(DISTINCT invoice_no) AS total_orders, "
            "SUM(quantity) AS total_units, ROUND(SUM(revenue)::numeric, 2) AS total_revenue "
            "FROM cleaned_retail_transactions "
            "WHERE transaction_type = 'sale' AND country IN ('United Kingdom', 'Germany', 'France', 'EIRE', 'Netherlands') "
            "GROUP BY country ORDER BY total_revenue DESC LIMIT 10"
        ),
    },
]


def get_demo_questions() -> list[str]:
    """Return example natural-language questions supported in Demo Mode and AI Mode."""
    return [item["label"] for item in DEMO_QUERY_CATALOG]


@dataclass
class AIAssistantResponse:
    """Structured response from the AI Data Assistant."""

    question: str
    answer: str
    sql_query: str = ""
    result_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    mode: str = "gemini"  # 'gemini', 'demo', or 'error'
    model_used: str = ""
    error_message: str | None = None


class GeminiSQLAssistant:
    """Coordinates Gemini NL-to-SQL generation, validation, DB execution, and explanation."""

    def __init__(
        self,
        settings: Settings | None = None,
        db_manager: DatabaseManager | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.db = db_manager or get_db_manager()
        self._client: genai.Client | None = None

    @property
    def client(self) -> genai.Client:
        """Lazily initialize the official Google Gen AI SDK client with a bounded HTTP timeout."""
        if self._client is None:
            if not self.settings.is_gemini_configured:
                raise RuntimeError("GEMINI_API_KEY is not configured.")
            self._client = genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(timeout=15000),
            )
        return self._client

    def _candidate_models(self) -> list[str]:
        """Return ordered unique list of primary + fallback Gemini models."""
        candidates = [self.settings.gemini_model, *self.settings.gemini_fallback_models]
        seen: set[str] = set()
        ordered: list[str] = []
        for m in candidates:
            name = m.strip()
            if name and name not in seen:
                seen.add(name)
                ordered.append(name)
        return ordered

    @staticmethod
    def _is_retryable_model_error(exc: Exception) -> bool:
        """Return True if an error indicates transient capacity/quota/model-level unavailability."""
        lower = str(exc).lower()
        if any(tok in lower for tok in ("401", "403", "api_key", "api key not valid", "permission_denied")):
            return False
        return any(
            tok in lower
            for tok in (
                "503",
                "504",
                "429",
                "404",
                "unavailable",
                "high demand",
                "deadline_exceeded",
                "resource_exhausted",
                "quota",
                "not found",
                "timeout",
                "timed out",
            )
        )

    def _generate_with_fallback(self, prompt: str) -> tuple[str, str]:
        """Call Gemini trying primary model first, falling back automatically on 503/429/504."""
        last_exc: Exception | None = None
        for model_name in self._candidate_models():
            try:
                response = self.client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                text = (response.text or "").strip()
                if text:
                    return text, model_name
                last_exc = RuntimeError(f"Empty response from model '{model_name}'.")
            except (APIError, Exception) as exc:
                last_exc = exc
                if not self._is_retryable_model_error(exc):
                    raise

        if last_exc is not None:
            raise last_exc
        raise RuntimeError("No Gemini models configured.")

    @staticmethod
    def _format_schema_for_prompt(
        schema_context: dict[str, list[dict[str, str]]],
        relations: list[dict[str, str]] | None = None,
        custom_datasets: list[dict[str, Any]] | None = None,
    ) -> str:
        """Format approved table, column, relation, and custom dataset info for LLM grounding."""
        custom_map = {
            c["table_name"]: c for c in (custom_datasets or []) if "table_name" in c
        }
        lines = []
        for table_name, cols in schema_context.items():
            col_desc = ", ".join(f"{c['name']} ({c['type']})" for c in cols)
            extra = ""
            if table_name in custom_map:
                meta = custom_map[table_name]
                extra = (
                    f" [Uploaded file: '{meta.get('dataset_name')}', "
                    f"{meta.get('row_count')} rows]"
                )
            lines.append(f"- Table `{table_name}`{extra}: {col_desc}")

        if relations:
            lines.append("\nTable Foreign-Key Relationships:")
            for rel in relations:
                lines.append(
                    f"- `{rel['from_table']}.{rel['from_column']}` -> `{rel['to_table']}.{rel['to_column']}`"
                )
        return "\n".join(lines)

    @staticmethod
    def _build_schema_overview_df(
        schema_context: dict[str, list[dict[str, str]]],
        relations: list[dict[str, str]] | None = None,
    ) -> pd.DataFrame:
        """Build a clean DataFrame summarizing approved tables, columns, types, and relations."""
        fk_lookup: dict[tuple[str, str], str] = {}
        for rel in relations or []:
            fk_lookup[(rel["from_table"], rel["from_column"])] = (
                f"FK -> {rel['to_table']}.{rel['to_column']}"
            )

        rows = []
        for table_name, cols in schema_context.items():
            for col in cols:
                rows.append(
                    {
                        "table_name": table_name,
                        "column_name": col["name"],
                        "data_type": col["type"],
                        "relationship": fk_lookup.get((table_name, col["name"]), ""),
                    }
                )
        return pd.DataFrame(rows)

    @staticmethod
    def _is_schema_metadata_question(question: str) -> bool:
        """Detect questions asking about database tables, columns, or schema relationships."""
        lower = question.lower()
        schema_terms = (
            "columns",
            "column",
            "tables",
            "schema",
            "relation",
            "relations",
            "relationship",
            "relationships",
            "foreign key",
            "structure",
        )
        return any(term in lower for term in schema_terms) and not any(
            data_term in lower
            for data_term in ("revenue", "sales", "top ", "highest", "lowest", "count", "how many", "average", "sum", "total")
        )

    @staticmethod
    def _classify_gemini_error(exc: Exception) -> str:
        """Convert API/quota errors into clear, beginner-friendly messages."""
        msg = str(exc)
        lower_msg = msg.lower()
        if "503" in msg or "unavailable" in lower_msg or "high demand" in lower_msg:
            return (
                "Gemini API is temporarily experiencing high demand (HTTP 503 UNAVAILABLE). "
                "Please retry in a few moments, or use Demo Mode for predefined SQL queries."
            )
        if "429" in msg or "resource_exhausted" in lower_msg or "quota" in lower_msg:
            return (
                "Gemini API free-tier quota or rate limit exceeded (HTTP 429). "
                "Please wait ~30-60 seconds and try again, or switch GEMINI_MODEL in .env."
            )
        if "401" in msg or "403" in msg or "api_key" in lower_msg or "permission" in lower_msg:
            return (
                "Gemini API authentication failed. Please verify your GEMINI_API_KEY in .env."
            )
        if "404" in msg or "not found" in lower_msg:
            return (
                f"Configured Gemini model '{msg}' was not found. "
                "Update GEMINI_MODEL in .env (e.g., gemini-4-hydrogen)."
            )
        return f"Gemini API request failed: {msg}"

    def get_data_signature(self) -> tuple[Any, ...] | None:
        """Return a tuple representing currently loaded ETL data, or None if DB has no data."""
        try:
            runs_df = self.db.fetch_dataframe(
                """
                SELECT
                    COUNT(*) FILTER (WHERE status = 'success') AS success_runs,
                    COALESCE(MAX(run_id) FILTER (WHERE status = 'success'), 0) AS max_run_id,
                    COALESCE(SUM(records_loaded) FILTER (WHERE status = 'success'), 0) AS total_loaded
                FROM etl_runs
                """,
                readonly=True,
            )
            retail_df = self.db.fetch_dataframe(
                "SELECT EXISTS (SELECT 1 FROM cleaned_retail_transactions) AS has_retail",
                readonly=True,
            )
            custom_df = self.db.fetch_dataframe(
                "SELECT table_name FROM custom_dataset_registry ORDER BY created_at DESC LIMIT 5",
                readonly=True,
            )
        except Exception:
            return None

        success_runs = int(runs_df.iloc[0]["success_runs"] or 0) if not runs_df.empty else 0
        has_retail = bool(retail_df.iloc[0]["has_retail"]) if not retail_df.empty else False
        custom_tables = tuple(custom_df["table_name"].tolist()) if not custom_df.empty else ()

        if success_runs == 0 and not has_retail and not custom_tables:
            return None

        return (
            success_runs,
            int(runs_df.iloc[0]["max_run_id"] or 0) if not runs_df.empty else 0,
            int(runs_df.iloc[0]["total_loaded"] or 0) if not runs_df.empty else 0,
            has_retail,
            custom_tables,
        )

    @staticmethod
    def _build_custom_schema_questions(
        dataset_name: str,
        table_name: str,
        cols: list[dict[str, str]],
        max_questions: int = 6,
    ) -> list[str]:
        """Build deterministic, schema-accurate analytical questions for any non-retail dataset."""
        numeric_cols = [
            c["name"]
            for c in cols
            if any(
                t in c["type"].lower()
                for t in ("int", "float", "numeric", "double", "decimal", "real", "bigint")
            )
            and not c["name"].lower().endswith("_id")
            and c["name"].lower() != "id"
        ]
        cat_cols = [
            c["name"]
            for c in cols
            if any(t in c["type"].lower() for t in ("char", "text", "string", "object", "bool"))
        ]
        date_cols = [
            c["name"]
            for c in cols
            if any(t in c["type"].lower() for t in ("date", "time", "timestamp"))
        ]

        questions: list[str] = [f"How many total records are in {dataset_name}?"]
        if cat_cols and numeric_cols:
            questions.append(
                f"What is the total and average {numeric_cols[0]} by {cat_cols[0]}?"
            )
        if numeric_cols:
            questions.append(
                f"Show the top 10 rows in {table_name} ordered by {numeric_cols[0]} descending."
            )
            questions.append(
                f"What are the minimum, average, and maximum values of {numeric_cols[0]}?"
            )
        if cat_cols:
            questions.append(
                f"Show the record count distribution grouped by {cat_cols[0]}."
            )
        if date_cols and numeric_cols:
            questions.append(
                f"How does {numeric_cols[0]} trend over {date_cols[0]}?"
            )
        elif len(cat_cols) > 1:
            questions.append(
                f"How many distinct {cat_cols[1]} values exist per {cat_cols[0]}?"
            )

        questions.append(f"What are the columns and structure of {table_name}?")
        # Deduplicate while preserving order
        seen: set[str] = set()
        unique_q: list[str] = []
        for q in questions:
            if q not in seen:
                seen.add(q)
                unique_q.append(q)
        return unique_q[:max_questions]

    def suggest_dynamic_questions(self, max_questions: int = 6) -> list[str]:
        """Generate analytical prompt suggestions strictly from currently loaded ETL data.

        Returns an empty list if no dataset has been loaded via ETL yet.
        """
        sig = self.get_data_signature()
        if sig is None:
            return []

        _, _, _, has_retail, custom_tables = sig

        # Determine which dataset was loaded most recently
        latest_type = "retail" if has_retail else "generic"
        try:
            latest_run = self.db.fetch_dataframe(
                "SELECT dataset_type FROM etl_runs WHERE status = 'success' ORDER BY run_id DESC LIMIT 1",
                readonly=True,
            )
            if not latest_run.empty:
                latest_type = str(latest_run.iloc[0]["dataset_type"])
        except Exception:
            pass

        # Branch 1: Custom (non-retail) dataset is active
        if custom_tables and (not has_retail or latest_type == "generic"):
            try:
                cdf = self.db.fetch_dataframe(
                    """
                    SELECT dataset_name, table_name, row_count
                    FROM custom_dataset_registry
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    readonly=True,
                )
                schema_details = self.db.get_approved_schema_details()
                tables_map = schema_details.get("tables", {})
                if not cdf.empty:
                    tbl = str(cdf.iloc[0]["table_name"])
                    ds_name = str(cdf.iloc[0]["dataset_name"])
                    row_cnt = int(cdf.iloc[0]["row_count"] or 0)
                    cols = tables_map.get(tbl, [])
                    fallback_qs = self._build_custom_schema_questions(
                        ds_name, tbl, cols, max_questions=max_questions
                    )

                    if self.settings.is_gemini_configured and cols:
                        col_summary = ", ".join(f"{c['name']} ({c['type']})" for c in cols)
                        prompt = f"""Generate {max_questions} short, insightful, natural-language data analysis questions
that a business user would ask about this uploaded PostgreSQL table.
Table `{tbl}` (from file `{ds_name}`, {row_cnt:,} rows) has columns: {col_summary}.
Rules:
- Questions must be directly answerable with SQL SELECT on those exact columns.
- Output ONLY a JSON array of {max_questions} plain strings (no markdown, no numbering).
"""
                        try:
                            raw_resp, _ = self._generate_with_fallback(prompt)
                            cleaned_txt = raw_resp.strip().strip("`")
                            if cleaned_txt.lower().startswith("json"):
                                cleaned_txt = cleaned_txt[4:].strip()
                            parsed = json.loads(cleaned_txt)
                            if isinstance(parsed, list):
                                ai_qs = [str(q).strip() for q in parsed if str(q).strip()]
                                if ai_qs:
                                    return ai_qs[:max_questions]
                        except Exception:
                            pass
                    return fallback_qs
            except Exception:
                return []

        # Branch 2: Retail dataset is loaded -> build dynamic prompts from real loaded rows
        if has_retail:
            questions: list[str] = []
            try:
                top_countries = self.db.fetch_dataframe(
                    """
                    SELECT country, ROUND(SUM(revenue)::numeric, 2) AS total_rev
                    FROM cleaned_retail_transactions
                    WHERE transaction_type = 'sale' AND country IS NOT NULL
                    GROUP BY country
                    ORDER BY total_rev DESC
                    LIMIT 2
                    """,
                    readonly=True,
                )
                stats_df = self.db.fetch_dataframe(
                    """
                    SELECT
                        COUNT(*) FILTER (WHERE transaction_type = 'cancellation') AS cancel_rows,
                        COUNT(*) FILTER (WHERE has_customer_id = TRUE) AS named_cust_rows,
                        COUNT(DISTINCT DATE_TRUNC('month', invoice_date)) AS month_count
                    FROM cleaned_retail_transactions
                    """,
                    readonly=True,
                )

                if not top_countries.empty:
                    questions.append("Which country generated the highest revenue?")
                questions.append("What are our top 10 products by sales revenue?")

                if not stats_df.empty:
                    row = stats_df.iloc[0]
                    if int(row["month_count"] or 0) > 1:
                        questions.append("Which month had the highest sales revenue?")
                    if int(row["named_cust_rows"] or 0) > 0:
                        questions.append("Who are our top 10 identified customers?")
                    if int(row["cancel_rows"] or 0) > 0:
                        questions.append(
                            "How many orders were cancelled vs completed?"
                        )

                if len(top_countries) >= 2:
                    c1 = str(top_countries.iloc[0]["country"])
                    c2 = str(top_countries.iloc[1]["country"])
                    questions.append(f"Compare sales between {c1} and {c2}")
            except Exception:
                return []

            return questions[:max_questions]

        return []

    def _run_demo_mode(self, question: str, reason: str) -> AIAssistantResponse:
        """Execute a matching predefined safe SQL query when Gemini is unavailable."""
        q_lower = question.lower()
        best_match = DEMO_QUERY_CATALOG[0]
        best_score = -1

        for item in DEMO_QUERY_CATALOG:
            score = sum(1 for kw in item["keywords"].split() if kw in q_lower)
            if score > best_score:
                best_score = score
                best_match = item

        if best_score == 0:
            return AIAssistantResponse(
                question=question,
                answer=(
                    f"{reason}\n\n"
                    "In **Demo Mode**, I can execute predefined analytical queries such as:\n"
                    + "\n".join(f"- {q}" for q in get_demo_questions())
                ),
                mode="demo",
                error_message=reason,
            )

        try:
            allowed_cols = self.db.get_allowed_table_columns()
            validation = validate_sql(
                best_match["sql"],
                allowed_tables=set(allowed_cols.keys()),
                allowed_table_columns=allowed_cols,
                max_rows=self.settings.sql_max_rows,
            )
            if not validation.is_valid:
                return AIAssistantResponse(
                    question=question,
                    answer=f"Demo query blocked by validator: {validation.reason}",
                    mode="error",
                    error_message=validation.reason,
                )

            df = self.db.fetch_dataframe(validation.sanitized_sql, readonly=True)
            preview_summary = (
                f"**Demo Mode** ({reason})\n\n"
                f"Executed predefined query for: *{best_match['label']}*. "
                f"Returned **{len(df)}** row(s) from PostgreSQL."
            )
            return AIAssistantResponse(
                question=question,
                answer=preview_summary,
                sql_query=validation.sanitized_sql,
                result_df=df,
                mode="demo",
                error_message=reason,
            )
        except DatabaseConnectionError as exc:
            return AIAssistantResponse(
                question=question,
                answer=f"Database error while running Demo Mode query: {exc}",
                mode="error",
                error_message=str(exc),
            )

    def ask_question(self, question: str) -> AIAssistantResponse:
        """Run the full 12-step NL-to-SQL workflow safely."""
        clean_question = (question or "").strip()
        if not clean_question:
            return AIAssistantResponse(
                question="",
                answer="Please enter a question about your data.",
                mode="error",
                error_message="Empty question.",
            )

        # Fallback to Demo Mode if API key is missing
        if not self.settings.is_gemini_configured:
            return self._run_demo_mode(
                clean_question,
                reason="GEMINI_API_KEY is not configured in .env. Running in limited Demo Mode.",
            )

        # Step 2: Retrieve approved schema (+ FK relations & custom datasets) from PostgreSQL
        try:
            schema_details = (
                self.db.get_approved_schema_details()
                if hasattr(self.db, "get_approved_schema_details")
                else None
            )
            if isinstance(schema_details, dict) and isinstance(
                schema_details.get("tables"), dict
            ):
                schema_context = schema_details["tables"]
                relations = schema_details.get("relations", [])
                custom_datasets = schema_details.get("custom_datasets", [])
            else:
                schema_context = self.db.get_approved_schema_context()
                relations = []
                custom_datasets = []
        except DatabaseConnectionError as exc:
            return AIAssistantResponse(
                question=clean_question,
                answer=f"Unable to inspect PostgreSQL schema: {exc}",
                mode="error",
                error_message=str(exc),
            )

        if not schema_context:
            return AIAssistantResponse(
                question=clean_question,
                answer="No approved tables were found in PostgreSQL. Please run the ETL pipeline first.",
                mode="error",
                error_message="Schema is empty.",
            )

        schema_text = self._format_schema_for_prompt(
            schema_context, relations=relations, custom_datasets=custom_datasets
        )
        allowed_table_columns = {
            t: {c["name"] for c in cols} for t, cols in schema_context.items()
        }

        def _answer_schema_question(model_hint: str = "") -> AIAssistantResponse:
            schema_df = self._build_schema_overview_df(schema_context, relations)
            schema_explain_prompt = f"""You are a helpful PostgreSQL Data Engineer.
Answer the user's question about the database tables, columns, data types, and relationships
using ONLY the verified schema metadata below. Keep it clear and beginner-friendly.

User Question: {clean_question}

Approved Database Schema:
{schema_text}
"""
            used_model = model_hint or self.settings.gemini_model
            try:
                explanation, used_model = self._generate_with_fallback(schema_explain_prompt)
            except (APIError, Exception):
                explanation = (
                    "Here are the approved tables, columns, and relationships currently available in PostgreSQL:"
                )
            return AIAssistantResponse(
                question=clean_question,
                answer=explanation,
                sql_query="-- Answered directly from approved PostgreSQL schema metadata (no system catalog query needed).",
                result_df=schema_df,
                mode="gemini",
                model_used=used_model,
            )

        # Step 3 & 4: Ask Gemini to generate PostgreSQL SELECT SQL (or SCHEMA_OVERVIEW for metadata questions)
        sql_prompt = f"""You are a senior PostgreSQL Data Engineer.
Convert the user's question into a single, valid, read-only PostgreSQL SELECT query.

Available database schema:
{schema_text}

Important rules:
- If the user is ONLY asking about the database schema itself (table names, columns, data types, or foreign-key relationships between tables), output exact token: SCHEMA_OVERVIEW
- NEVER query `information_schema` or `pg_catalog`.
- For `cleaned_retail_transactions`: `transaction_type` has values `'sale'`, `'cancellation'`, `'return'`. For revenue/sales/orders/products/customers/country questions, filter `WHERE transaction_type = 'sale'` unless the user specifically asks about cancellations, returns, or net revenue.
- For named customer counts/rankings, filter `has_customer_id = TRUE`.
- In PostgreSQL, cast float expressions to `::numeric` before `ROUND(val::numeric, 2)`.
- Always include a `LIMIT` (<= {self.settings.sql_max_rows}).
- Use ONLY the tables and columns listed above.
- Output ONLY raw SQL (no markdown fences, no commentary) or SCHEMA_OVERVIEW.

User Question: {clean_question}
"""

        try:
            generated_sql, sql_model_used = self._generate_with_fallback(sql_prompt)
        except (APIError, Exception) as exc:
            friendly_err = self._classify_gemini_error(exc)
            return AIAssistantResponse(
                question=clean_question,
                answer=friendly_err,
                mode="error",
                model_used=self.settings.gemini_model,
                error_message=friendly_err,
            )

        if generated_sql.strip().upper().startswith("SCHEMA_OVERVIEW"):
            return _answer_schema_question(sql_model_used)

        # Step 5, 6, 7: Validate SQL strictly via SQLGlot (with 1 automatic repair attempt on accidental errors)
        validation = validate_sql(
            generated_sql,
            allowed_tables=set(allowed_table_columns.keys()),
            allowed_table_columns=allowed_table_columns,
            max_rows=self.settings.sql_max_rows,
        )

        if (
            not validation.is_valid
            and "information_schema" in validation.reason.lower()
            and self._is_schema_metadata_question(clean_question)
        ):
            return _answer_schema_question(sql_model_used)

        def _try_repair_sql(bad_sql: str, err_reason: str) -> tuple[str, str] | None:
            # Never auto-repair explicit destructive DML/DDL attempts
            if any(
                kw in err_reason.lower()
                for kw in ("forbidden sql operation", "only select queries are allowed", "multiple statements")
            ):
                return None
            repair_prompt = f"""Fix the PostgreSQL SELECT query below so it resolves the error and uses ONLY the approved tables and columns.
Output ONLY raw valid PostgreSQL SELECT SQL (no markdown fences).

User Question: {clean_question}
Failed SQL: {bad_sql}
Error: {err_reason}

Approved Schema:
{schema_text}
"""
            try:
                return self._generate_with_fallback(repair_prompt)
            except (APIError, Exception):
                return None

        if not validation.is_valid:
            repaired = _try_repair_sql(generated_sql, validation.reason)
            if repaired is not None:
                repaired_sql, sql_model_used = repaired
                if repaired_sql.strip().upper().startswith("SCHEMA_OVERVIEW"):
                    return _answer_schema_question(sql_model_used)
                re_val = validate_sql(
                    repaired_sql,
                    allowed_tables=set(allowed_table_columns.keys()),
                    allowed_table_columns=allowed_table_columns,
                    max_rows=self.settings.sql_max_rows,
                )
                if re_val.is_valid:
                    validation = re_val
                else:
                    generated_sql = repaired_sql
                    validation = re_val

        if not validation.is_valid:
            return AIAssistantResponse(
                question=clean_question,
                answer=(
                    "The generated SQL did not pass security validation and was blocked:\n"
                    f"**Reason:** {validation.reason}"
                ),
                sql_query=generated_sql,
                mode="error",
                model_used=sql_model_used,
                error_message=validation.reason,
            )

        # Step 8 & 9: Execute validated SQL against PostgreSQL (with 1 repair attempt if DB syntax error)
        try:
            result_df = self.db.fetch_dataframe(validation.sanitized_sql, readonly=True)
        except DatabaseConnectionError as exc:
            repaired = _try_repair_sql(validation.sanitized_sql, str(exc))
            if repaired is not None:
                repaired_sql, sql_model_used = repaired
                re_val = validate_sql(
                    repaired_sql,
                    allowed_tables=set(allowed_table_columns.keys()),
                    allowed_table_columns=allowed_table_columns,
                    max_rows=self.settings.sql_max_rows,
                )
                if re_val.is_valid:
                    try:
                        result_df = self.db.fetch_dataframe(re_val.sanitized_sql, readonly=True)
                        validation = re_val
                    except DatabaseConnectionError as exc2:
                        return AIAssistantResponse(
                            question=clean_question,
                            answer=f"PostgreSQL could not execute the validated SQL query: {exc2}",
                            sql_query=re_val.sanitized_sql,
                            mode="error",
                            model_used=sql_model_used,
                            error_message=str(exc2),
                        )
                else:
                    return AIAssistantResponse(
                        question=clean_question,
                        answer=f"PostgreSQL could not execute the validated SQL query: {exc}",
                        sql_query=validation.sanitized_sql,
                        mode="error",
                        model_used=sql_model_used,
                        error_message=str(exc),
                    )
            else:
                return AIAssistantResponse(
                    question=clean_question,
                    answer=f"PostgreSQL could not execute the validated SQL query: {exc}",
                    sql_query=validation.sanitized_sql,
                    mode="error",
                    model_used=sql_model_used,
                    error_message=str(exc),
                )

        # Step 10 & 11: Send ONLY question + limited results back to Gemini for explanation
        limited_records = result_df.head(50).to_dict(orient="records")
        explain_prompt = f"""You are a helpful Business Data Analyst.
Answer the user's question clearly and concisely using ONLY the actual PostgreSQL query results below.
Do NOT invent any numbers, rows, or trends that are not present in the results.
If the query returned 0 rows, state clearly that no matching records were found.

User Question: {clean_question}
Executed SQL: {validation.sanitized_sql}
Total Rows Returned: {len(result_df)}
Query Results (JSON, up to 50 rows):
{json.dumps(limited_records, default=str)}
"""

        explain_model_used = sql_model_used
        try:
            explanation, explain_model_used = self._generate_with_fallback(explain_prompt)
        except (APIError, Exception) as exc:
            # Query succeeded, even if explanation hit a rate limit; show real data honestly
            friendly_err = self._classify_gemini_error(exc)
            explanation = (
                f"Query executed successfully and returned **{len(result_df)}** row(s), "
                f"but Gemini could not generate a narrative summary ({friendly_err})."
            )

        return AIAssistantResponse(
            question=clean_question,
            answer=explanation,
            sql_query=validation.sanitized_sql,
            result_df=result_df,
            mode="gemini",
            model_used=explain_model_used,
        )

    def generate_business_insights(
        self, analytics_snapshot: dict[str, Any]
    ) -> tuple[str, str]:
        """Generate grounded business insights from actual SQL analytics results.

        Returns:
            Tuple of (insights_markdown, source_mode) where source_mode is 'gemini' or 'fallback'.
        """
        if not analytics_snapshot:
            return "No analytics data available to summarize.", "fallback"

        if not self.settings.is_gemini_configured:
            return self._build_deterministic_insights(
                analytics_snapshot,
                reason="GEMINI_API_KEY is not configured. Showing deterministic summary from actual SQL results.",
            ), "fallback"

        prompt = f"""You are a Senior Business Intelligence Analyst presenting to leadership.
Using ONLY the verified PostgreSQL analytics metrics provided below, produce a structured executive summary covering:
1. Overall Revenue & Order Health (mention Gross vs. Net Revenue and Cancellation/Return impact)
2. Monthly Revenue Trends & Seasonality / Peak Performance
3. Top-Performing Products
4. Country-Wise Sales Performance
5. Unusual Patterns / Operational Risks (e.g., cancellations, returns, concentration in one market)
6. 2-3 Concrete, Actionable Recommendations

CRITICAL RULE: Never invent or extrapolate statistics not present in the JSON below.

Verified SQL Analytics Snapshot:
{json.dumps(analytics_snapshot, default=str)}
"""

        try:
            text, _ = self._generate_with_fallback(prompt)
            if text:
                return text, "gemini"
        except (APIError, Exception) as exc:
            reason = self._classify_gemini_error(exc)
            return self._build_deterministic_insights(
                analytics_snapshot, reason=reason
            ), "fallback"

        return self._build_deterministic_insights(
            analytics_snapshot, reason="Empty response from Gemini."
        ), "fallback"

    @staticmethod
    def _build_deterministic_insights(
        snapshot: dict[str, Any], reason: str
    ) -> str:
        """Build a 100% truthful rule-based summary strictly from SQL results."""
        kpis = snapshot.get("kpis", {})
        top_countries = snapshot.get("top_countries", [])
        top_products = snapshot.get("top_products", [])
        monthly = snapshot.get("monthly_revenue", [])

        lines = [f"> **Note:** {reason}", ""]
        lines.append("### Executive Summary (SQL-Verified Metrics)")
        lines.append(
            f"- **Gross Sales Revenue:** {kpis.get('gross_revenue', 0):,.2f} "
            f"across **{kpis.get('total_orders', 0):,}** completed orders "
            f"(Average Order Value: **{kpis.get('average_order_value', 0):,.2f}**)."
        )
        lines.append(
            f"- **Net Revenue (after cancellations/returns):** {kpis.get('net_revenue', 0):,.2f} "
            f"(Returns/Cancellations impact: {kpis.get('returns_cancellations_value', 0):,.2f} "
            f"across {kpis.get('cancelled_orders', 0):,} cancelled invoices)."
        )

        if top_countries:
            lead = top_countries[0]
            lines.append(
                f"- **Top Market:** **{lead.get('country')}** leads with "
                f"{float(lead.get('total_revenue', 0)):,.2f} in sales revenue."
            )
        if top_products:
            prod = top_products[0]
            lines.append(
                f"- **Top Product:** `{prod.get('stock_code')}` ({prod.get('description')}) "
                f"generated {float(prod.get('total_revenue', 0)):,.2f}."
            )
        if monthly:
            peak_month = max(monthly, key=lambda r: float(r.get("gross_revenue", 0)))
            lines.append(
                f"- **Peak Sales Month:** {peak_month.get('month')} with "
                f"{float(peak_month.get('gross_revenue', 0)):,.2f} in gross revenue."
            )
        return "\n".join(lines)

    def explain_forecast(self, forecast_summary: dict[str, Any]) -> tuple[str, str]:
        """Use Gemini to explain ML forecasting metrics and predicted trajectory."""
        if not self.settings.is_gemini_configured:
            return (
                f"Model **{forecast_summary.get('model_name')}** achieved MAE of "
                f"**{forecast_summary.get('mae', 0):,.2f}** vs. naive baseline MAE of "
                f"**{forecast_summary.get('baseline_mae', 0):,.2f}**. "
                "Note: Forecasts are statistical estimates, not guaranteed outcomes."
            ), "fallback"

        prompt = f"""You are a Senior Data Scientist explaining a sales forecast to a business stakeholder.
Using ONLY the verified ML model evaluation and prediction summary below:
- Summarize how the model compares to the naive baseline (MAE & RMSE).
- Describe the projected revenue direction over the forecast horizon.
- Clearly note that predictions are estimates and explain any data limitations.

Forecast Summary (JSON):
{json.dumps(forecast_summary, default=str)}
"""
        try:
            narrative, _ = self._generate_with_fallback(prompt)
            return narrative, "gemini"
        except (APIError, Exception) as exc:
            err = self._classify_gemini_error(exc)
            return (
                f"ML forecast completed (MAE: {forecast_summary.get('mae', 0):,.2f}, "
                f"Baseline MAE: {forecast_summary.get('baseline_mae', 0):,.2f}). "
                f"Gemini narrative unavailable: {err}"
            ), "fallback"
