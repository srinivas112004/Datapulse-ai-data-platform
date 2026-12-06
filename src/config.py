"""Application configuration loader for DataPulse AI.

Reads database credentials, Gemini API settings, and runtime limits
from environment variables (and `.env` if present).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote_plus

from dotenv import load_dotenv

# Project root directory (two levels up from src/config.py)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
SQL_SCHEMA_PATH = PROJECT_ROOT / "sql" / "schema.sql"

# Load environment variables from .env in project root if present
load_dotenv(PROJECT_ROOT / ".env", override=False)

DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEFAULT_GEMINI_FALLBACK_MODELS = (
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-2.5-flash",
    "gemini-3.5-flash",
    "gemini-3.5-flash-lite",
)


@dataclass(frozen=True)
class Settings:
    """Immutable container for application configuration."""

    db_host: str
    db_port: int
    db_name: str
    db_user: str
    db_password: str
    database_url_override: str | None
    readonly_database_url: str | None
    gemini_api_key: str | None
    gemini_model: str
    app_env: str
    sql_query_timeout_seconds: int
    sql_max_rows: int
    gemini_fallback_models: tuple[str, ...] = DEFAULT_GEMINI_FALLBACK_MODELS

    @property
    def database_url(self) -> str:
        """Build or return the primary PostgreSQL SQLAlchemy URL."""
        if self.database_url_override:
            return self.database_url_override
        encoded_user = quote_plus(self.db_user)
        encoded_password = quote_plus(self.db_password)
        return (
            f"postgresql+psycopg2://{encoded_user}:{encoded_password}"
            f"@{self.db_host}:{self.db_port}/{self.db_name}"
        )

    @property
    def effective_readonly_url(self) -> str:
        """Return read-only DB URL if configured, otherwise primary DB URL."""
        return self.readonly_database_url or self.database_url

    @property
    def is_gemini_configured(self) -> bool:
        """Check whether a non-placeholder Gemini API key is configured."""
        if not self.gemini_api_key:
            return False
        placeholder_values = {
            "your_gemini_api_key_here",
            "changeme",
            "",
        }
        return self.gemini_api_key.strip() not in placeholder_values

    @property
    def is_db_password_configured(self) -> bool:
        """Check whether DB credentials appear configured (not obvious placeholder)."""
        if self.database_url_override:
            return True
        return self.db_password not in {"", "your_postgres_password_here"}


def get_settings() -> Settings:
    """Load and return current settings from environment variables."""
    # Re-load .env in case user updated it while app is running
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    raw_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", "")
    fallback_models = (
        tuple(m.strip() for m in raw_fallbacks.split(",") if m.strip())
        if raw_fallbacks.strip()
        else DEFAULT_GEMINI_FALLBACK_MODELS
    )

    return Settings(
        db_host=os.getenv("DB_HOST", "localhost"),
        db_port=int(os.getenv("DB_PORT", "5432")),
        db_name=os.getenv("DB_NAME", "datapulse_ai"),
        db_user=os.getenv("DB_USER", "postgres"),
        db_password=os.getenv("DB_PASSWORD", ""),
        database_url_override=os.getenv("DATABASE_URL") or None,
        readonly_database_url=os.getenv("READONLY_DATABASE_URL") or None,
        gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
        gemini_model=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
        or DEFAULT_GEMINI_MODEL,
        gemini_fallback_models=fallback_models,
        app_env=os.getenv("APP_ENV", "development"),
        sql_query_timeout_seconds=int(os.getenv("SQL_QUERY_TIMEOUT_SECONDS", "10")),
        sql_max_rows=int(os.getenv("SQL_MAX_ROWS", "200")),
    )
