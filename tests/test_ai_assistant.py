"""Tests for Gemini AI Assistant, Demo Mode, Rate-Limit Handling, and Insights."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd

from src.ai.gemini_assistant import GeminiSQLAssistant
from src.config import Settings
from src.database.db import DatabaseManager


def _settings(api_key: str | None) -> Settings:
    return Settings(
        db_host="localhost",
        db_port=5432,
        db_name="datapulse_ai",
        db_user="postgres",
        db_password="pw",
        database_url_override=None,
        readonly_database_url=None,
        gemini_api_key=api_key,
        gemini_model="gemini-4-hydrogen",
        app_env="test",
        sql_query_timeout_seconds=10,
        sql_max_rows=200,
    )


def _mock_db() -> MagicMock:
    db = MagicMock(spec=DatabaseManager)
    schema = {
        "cleaned_retail_transactions": [
            {"name": "country", "type": "VARCHAR"},
            {"name": "revenue", "type": "NUMERIC"},
            {"name": "invoice_no", "type": "VARCHAR"},
            {"name": "transaction_type", "type": "VARCHAR"},
        ]
    }
    db.get_approved_schema_context.return_value = schema
    db.get_allowed_table_columns.return_value = {
        "cleaned_retail_transactions": {
            "country",
            "revenue",
            "invoice_no",
            "transaction_type",
        }
    }
    db.fetch_dataframe.return_value = pd.DataFrame(
        [{"country": "United Kingdom", "total_revenue": 12345.67}]
    )
    return db


def test_demo_mode_when_api_key_missing():
    assistant = GeminiSQLAssistant(settings=_settings(None), db_manager=_mock_db())
    resp = assistant.ask_question("Which country generated the highest revenue?")
    assert resp.mode == "demo"
    assert not resp.result_df.empty
    assert "United Kingdom" in resp.result_df.to_string()


def test_gemini_end_to_end_workflow_with_mocked_client():
    db = _mock_db()
    assistant = GeminiSQLAssistant(settings=_settings("fake-key-123"), db_manager=db)

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = [
        SimpleNamespace(
            text="SELECT country, SUM(revenue) AS total_revenue FROM cleaned_retail_transactions WHERE transaction_type = 'sale' GROUP BY country ORDER BY total_revenue DESC LIMIT 10"
        ),
        SimpleNamespace(
            text="United Kingdom generated the highest revenue at 12,345.67."
        ),
    ]
    assistant._client = fake_client

    resp = assistant.ask_question("Which country generated the highest revenue?")
    assert resp.mode == "gemini"
    assert "United Kingdom" in resp.answer
    assert "LIMIT 10" in resp.sql_query
    assert len(resp.result_df) == 1
    db.fetch_dataframe.assert_called_once()


def test_gemini_blocks_unsafe_sql_and_never_executes_db():
    db = _mock_db()
    assistant = GeminiSQLAssistant(settings=_settings("fake-key-123"), db_manager=db)

    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(
        text="DROP TABLE cleaned_retail_transactions"
    )
    assistant._client = fake_client

    resp = assistant.ask_question("Drop all records")
    assert resp.mode == "error"
    assert "blocked" in resp.answer.lower()
    db.fetch_dataframe.assert_not_called()


def test_gemini_handles_quota_429_gracefully():
    db = _mock_db()
    assistant = GeminiSQLAssistant(settings=_settings("fake-key-123"), db_manager=db)

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = RuntimeError(
        "429 RESOURCE_EXHAUSTED: Quota exceeded"
    )
    assistant._client = fake_client

    resp = assistant.ask_question("What are our top 10 products?")
    assert resp.mode == "error"
    assert "quota" in resp.answer.lower() or "rate limit" in resp.answer.lower()
    db.fetch_dataframe.assert_not_called()


def test_business_insights_fallback_uses_only_verified_metrics():
    assistant = GeminiSQLAssistant(settings=_settings(None), db_manager=_mock_db())
    snapshot = {
        "kpis": {
            "gross_revenue": 5000.0,
            "net_revenue": 4800.0,
            "returns_cancellations_value": -200.0,
            "total_orders": 50,
            "cancelled_orders": 2,
            "average_order_value": 100.0,
        },
        "top_countries": [{"country": "United Kingdom", "total_revenue": 4000.0}],
        "top_products": [
            {"stock_code": "85123A", "description": "LAMP", "total_revenue": 1200.0}
        ],
        "monthly_revenue": [{"month": "2011-11-01", "gross_revenue": 5000.0}],
    }
    insights, mode = assistant.generate_business_insights(snapshot)
    assert mode == "fallback"
    assert "5,000.00" in insights
    assert "United Kingdom" in insights


def test_gemini_automatic_fallback_on_503_unavailable():
    db = _mock_db()
    settings = Settings(
        db_host="localhost",
        db_port=5432,
        db_name="datapulse_ai",
        db_user="postgres",
        db_password="pw",
        database_url_override=None,
        readonly_database_url=None,
        gemini_api_key="fake-key-123",
        gemini_model="gemini-4-hydrogen",
        app_env="test",
        sql_query_timeout_seconds=10,
        sql_max_rows=200,
        gemini_fallback_models=("gemini-3.8-flash", "gemini-3.6-flash"),
    )
    assistant = GeminiSQLAssistant(settings=settings, db_manager=db)

    def fake_generate(model, contents):
        if model == "gemini-4-hydrogen":
            raise RuntimeError("503 UNAVAILABLE: high demand")
        if model == "gemini-3.8-flash":
            raise RuntimeError("503 UNAVAILABLE: high demand")
        if "Convert the user's question" in contents:
            return SimpleNamespace(
                text="SELECT country, SUM(revenue) AS total_revenue FROM cleaned_retail_transactions WHERE transaction_type = 'sale' GROUP BY country LIMIT 5"
            )
        return SimpleNamespace(text="United Kingdom leads with 12,345.67.")

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = fake_generate
    assistant._client = fake_client

    resp = assistant.ask_question("Which country generated the highest revenue?")
    assert resp.mode == "gemini"
    assert resp.model_used == "gemini-3.6-flash"
    assert "United Kingdom" in resp.answer


def test_gemini_does_not_retry_on_401_auth_error():
    db = _mock_db()
    assistant = GeminiSQLAssistant(settings=_settings("bad-key"), db_manager=db)
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = RuntimeError("401 API key not valid")
    assistant._client = fake_client

    resp = assistant.ask_question("Which country generated the highest revenue?")
    assert resp.mode == "error"
    assert "authentication failed" in resp.answer.lower()
    assert fake_client.models.generate_content.call_count == 1


def test_schema_metadata_question_answers_without_information_schema():
    db = _mock_db()
    assistant = GeminiSQLAssistant(settings=_settings("fake-key-123"), db_manager=db)

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = [
        SimpleNamespace(text="SELECT * FROM information_schema.columns"),
        SimpleNamespace(
            text="The table `cleaned_retail_transactions` has columns country, revenue, invoice_no, and transaction_type."
        ),
    ]
    assistant._client = fake_client

    resp = assistant.ask_question("what the columns and relations between them?")
    assert resp.mode == "gemini"
    assert not resp.result_df.empty
    assert "column_name" in resp.result_df.columns
    assert "cleaned_retail_transactions" in resp.answer
    db.fetch_dataframe.assert_not_called()


def test_sql_auto_repair_recovers_from_db_syntax_error():
    db = _mock_db()
    from src.database.db import DatabaseConnectionError

    db.fetch_dataframe.side_effect = [
        DatabaseConnectionError("function round(double precision, integer) does not exist"),
        pd.DataFrame([{"country": "United Kingdom", "total_revenue": 9001744.09}]),
    ]
    assistant = GeminiSQLAssistant(settings=_settings("fake-key-123"), db_manager=db)

    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = [
        SimpleNamespace(
            text="SELECT country, ROUND(SUM(revenue), 2) AS total_revenue FROM cleaned_retail_transactions GROUP BY country LIMIT 5"
        ),
        SimpleNamespace(
            text="SELECT country, ROUND(SUM(revenue)::numeric, 2) AS total_revenue FROM cleaned_retail_transactions GROUP BY country LIMIT 5"
        ),
        SimpleNamespace(text="United Kingdom leads with 9,001,744.09."),
    ]
    assistant._client = fake_client

    resp = assistant.ask_question("Top country revenue rounded to 2 decimals")
    assert resp.mode == "gemini"
    assert "CAST(" in resp.sql_query or "::numeric" in resp.sql_query
    assert "United Kingdom" in resp.answer


def test_dynamic_questions_empty_before_etl():
    db = MagicMock(spec=DatabaseManager)
    db.fetch_dataframe.side_effect = [
        pd.DataFrame([{"success_runs": 0, "max_run_id": 0, "total_loaded": 0}]),
        pd.DataFrame([{"has_retail": False}]),
        pd.DataFrame(columns=["table_name"]),
    ]
    assistant = GeminiSQLAssistant(settings=_settings(None), db_manager=db)
    assert assistant.suggest_dynamic_questions() == []


def test_dynamic_questions_for_retail_uses_real_countries():
    db = MagicMock(spec=DatabaseManager)
    db.fetch_dataframe.side_effect = [
        # get_data_signature
        pd.DataFrame([{"success_runs": 1, "max_run_id": 1, "total_loaded": 100}]),
        pd.DataFrame([{"has_retail": True}]),
        pd.DataFrame(columns=["table_name"]),
        # latest_type
        pd.DataFrame([{"dataset_type": "retail"}]),
        # top_countries
        pd.DataFrame(
            [
                {"country": "India", "total_rev": 5000.0},
                {"country": "Singapore", "total_rev": 2000.0},
            ]
        ),
        # stats_df
        pd.DataFrame([{"cancel_rows": 3, "named_cust_rows": 80, "month_count": 4}]),
    ]
    assistant = GeminiSQLAssistant(settings=_settings(None), db_manager=db)
    qs = assistant.suggest_dynamic_questions()
    assert any("India and Singapore" in q for q in qs)
    assert not any("United Kingdom and Germany" in q for q in qs)


def test_dynamic_questions_for_custom_dataset():
    db = MagicMock(spec=DatabaseManager)
    db.fetch_dataframe.side_effect = [
        # get_data_signature
        pd.DataFrame([{"success_runs": 1, "max_run_id": 2, "total_loaded": 50}]),
        pd.DataFrame([{"has_retail": False}]),
        pd.DataFrame([{"table_name": "custom_hr_12345678"}]),
        # latest_type
        pd.DataFrame([{"dataset_type": "generic"}]),
        # custom_dataset_registry lookup
        pd.DataFrame(
            [
                {
                    "dataset_name": "hr_salaries.csv",
                    "table_name": "custom_hr_12345678",
                    "row_count": 50,
                }
            ]
        ),
    ]
    db.get_approved_schema_details.return_value = {
        "tables": {
            "custom_hr_12345678": [
                {"name": "department", "type": "TEXT"},
                {"name": "salary", "type": "DOUBLE PRECISION"},
            ]
        },
        "relations": [],
        "custom_datasets": [],
    }
    assistant = GeminiSQLAssistant(settings=_settings(None), db_manager=db)
    qs = assistant.suggest_dynamic_questions()
    assert len(qs) > 0
    assert any("hr_salaries.csv" in q or "salary" in q for q in qs)
    assert not any("United Kingdom" in q for q in qs)
