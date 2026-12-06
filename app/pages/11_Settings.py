"""Page 11: Platform Settings, Security & Connection Diagnostics."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_helpers import (
    clear_app_session_state,
    inject_custom_css,
    render_kpi_cards,
    render_sidebar_status,
    render_top_navbar,
)
from src.config import get_settings
from src.database.db import APPROVED_AI_TABLES, get_db_manager

st.set_page_config(
    page_title="Settings | DataPulse AI",
    page_icon=":material/settings:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()
db_ok, db_msg = render_sidebar_status()

render_top_navbar(
    title="Platform Settings & Security Diagnostics",
    description="Inspect PostgreSQL connectivity, read-only AI permissions, Gemini model settings, and query limits.",
    db_ok=db_ok,
)

settings = get_settings()
db = get_db_manager()

render_kpi_cards(
    [
        {
            "label": "PostgreSQL Status",
            "value": "Connected" if db_ok else "Offline",
            "badge": f"{settings.db_host}:{settings.db_port}",
            "badge_class": "dp-badge-good" if db_ok else "dp-badge-warn",
            "subtext": settings.db_name,
            "icon": "database",
            "accent": "teal",
        },
        {
            "label": "AI Read-Only Role",
            "value": "Enabled" if settings.readonly_database_url else "Default DB",
            "badge": "Least Privilege",
            "badge_class": "dp-badge-good"
            if settings.readonly_database_url
            else "dp-badge-warn",
            "subtext": "AI query isolation",
            "icon": "shield",
            "accent": "purple",
        },
        {
            "label": "Active Gemini Model",
            "value": settings.gemini_model,
            "badge": "API Key Set" if settings.is_gemini_configured else "Demo Mode",
            "badge_class": "dp-badge-good"
            if settings.is_gemini_configured
            else "dp-badge-warn",
            "subtext": "via GEMINI_MODEL env",
            "icon": "activity",
            "accent": "cyan",
        },
        {
            "label": "Query Guardrails",
            "value": f"{settings.sql_max_rows} rows",
            "badge": f"{settings.sql_query_timeout_seconds}s timeout",
            "badge_class": "dp-badge-info",
            "subtext": "SQLGlot AST enforced",
            "icon": "check",
            "accent": "violet",
        },
    ]
)

st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

col1, col2 = st.columns(2)
with col1:
    st.markdown("#### Database Diagnostics")
    if st.button("Test Primary & Read-Only PostgreSQL Connections", type="primary"):
        ok, msg = db.test_connection()
        if ok:
            st.success(msg)
        else:
            st.error(msg)
        try:
            schema = db.get_approved_schema_context()
            st.success(f"Read-only schema inspection succeeded ({len(schema)} approved tables).")
        except Exception as exc:
            st.error(f"Read-only connection failed: {exc}")

    st.markdown(
        f"""
        <div class="dp-section-card">
            <div class="dp-section-heading">Connection Parameters (Secrets Masked)</div>
            <ul style="margin:6px 0 0 0;padding-left:1.1rem;color:#CBD5E1;font-size:0.86rem;line-height:1.7;">
                <li><strong>Host:</strong> <code>{settings.db_host}</code></li>
                <li><strong>Port:</strong> <code>{settings.db_port}</code></li>
                <li><strong>Database:</strong> <code>{settings.db_name}</code></li>
                <li><strong>Primary User:</strong> <code>{settings.db_user}</code></li>
                <li><strong>Read-Only URL Configured:</strong> <code>{bool(settings.readonly_database_url)}</code></li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown("#### AI & Security Allowlist")
    st.markdown(
        f"""
        <div class="dp-section-card">
            <div class="dp-section-heading">Approved Tables Exposed to Gemini AI</div>
            <div class="dp-section-sub">Any query targeting tables outside this allowlist is blocked by SQLGlot.</div>
            <ul style="margin:6px 0 0 0;padding-left:1.1rem;color:#CBD5E1;font-size:0.86rem;line-height:1.7;">
                {''.join(f'<li><code>{t}</code></li>' for t in sorted(APPROVED_AI_TABLES))}
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.info(
        "To change `GEMINI_MODEL`, `DB_PASSWORD`, or `GEMINI_API_KEY`, update your `.env` file and restart the app."
    )

st.divider()
st.markdown("#### Database Data Management")
if db_ok:
    confirm_settings_wipe = st.checkbox(
        "Confirm deleting all uploaded datasets, ETL runs, and forecasts from PostgreSQL",
        value=False,
        key="settings_confirm_wipe",
    )
    if st.button(
        "Clear All Database Data",
        disabled=not confirm_settings_wipe,
    ):
        db.clear_all_data()
        clear_app_session_state(keep_upload=False)
        st.success("All PostgreSQL tables and processed snapshots have been cleared.")
        st.rerun()
