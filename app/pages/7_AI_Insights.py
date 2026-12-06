"""Page 7: AI Business Insights, Anomaly Signals & Recommendations."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_helpers import (
    inject_custom_css,
    render_kpi_cards,
    render_sidebar_status,
    render_top_navbar,
)
from src.ai.gemini_assistant import GeminiSQLAssistant
from src.analytics.queries import RetailAnalyticsEngine
from src.config import get_settings
from src.database.db import get_db_manager

st.set_page_config(
    page_title="AI Insights | DataPulse AI",
    page_icon=":material/auto_awesome:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()
db_ok, db_msg = render_sidebar_status()

render_top_navbar(
    title="AI Business Insights & Anomaly Detection",
    description="Executive summaries, anomaly signals, and data recommendations grounded strictly in PostgreSQL outputs.",
    db_ok=db_ok,
)

if not db_ok:
    st.error(db_msg)
    st.stop()

db = get_db_manager()
analytics = RetailAnalyticsEngine(db)
if not analytics.has_retail_data():
    st.warning("No cleaned retail data found in PostgreSQL yet. Run the ETL Pipeline first.")
    st.stop()

kpis = analytics.get_kpi_summary()
platform = analytics.get_platform_summary()
top_countries = analytics.get_revenue_by_country(limit=5)
rej_summary = analytics.get_rejection_summary()
monthly_df = analytics.get_monthly_revenue()

# Compute real SQL-backed anomaly signals
uk_share = (
    round((float(top_countries.iloc[0]["total_revenue"]) / max(kpis["gross_revenue"], 1)) * 100, 1)
    if not top_countries.empty
    else 0.0
)
cancel_rate = round((kpis["cancelled_orders"] / max(kpis["total_orders"], 1)) * 100, 2)
peak_month_row = (
    monthly_df.loc[monthly_df["gross_revenue"].idxmax()] if not monthly_df.empty else None
)

render_kpi_cards(
    [
        {
            "label": "Peak Monthly Revenue",
            "value": f"${float(peak_month_row['gross_revenue']):,.0f}"
            if peak_month_row is not None
            else "$0",
            "badge": str(peak_month_row["month"]) if peak_month_row is not None else "-",
            "badge_class": "dp-badge-good",
            "subtext": "highest sales month",
            "icon": "activity",
            "accent": "purple",
        },
        {
            "label": "Market Concentration",
            "value": f"{uk_share}%",
            "badge": str(top_countries.iloc[0]["country"])
            if not top_countries.empty
            else "-",
            "badge_class": "dp-badge-warn" if uk_share > 70 else "dp-badge-info",
            "subtext": "share of gross revenue",
            "icon": "dollar",
            "accent": "cyan",
        },
        {
            "label": "Cancellation Ratio",
            "value": f"{cancel_rate}%",
            "badge": f"{kpis['cancelled_orders']:,} invoices",
            "badge_class": "dp-badge-warn",
            "subtext": "vs completed orders",
            "icon": "shield",
            "accent": "violet",
        },
        {
            "label": "Quality Pass Rate",
            "value": f"{platform['data_quality_score']:.2f}%",
            "badge": f"{platform['total_rejected']:,} quarantined",
            "badge_class": "dp-badge-good",
            "subtext": "ETL validation score",
            "icon": "check",
            "accent": "teal",
        },
    ]
)

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

col_anom, col_rec = st.columns(2)
with col_anom:
    top_rej = (
        f"{rej_summary.iloc[0]['rejection_reason']} ({int(rej_summary.iloc[0]['rejected_count']):,} rows)"
        if not rej_summary.empty
        else "None"
    )
    st.markdown(
        f"""
        <div class="dp-section-card">
            <div class="dp-section-heading">Detected Operational &amp; Data Anomalies</div>
            <div class="dp-section-sub">Identified from SQL aggregations</div>
            <ul style="margin:0;padding-left:1.15rem;color:#CBD5E1;font-size:0.88rem;line-height:1.65;">
                <li><strong>High Geographic Concentration:</strong> {top_countries.iloc[0]['country'] if not top_countries.empty else 'Top market'} drives {uk_share}% of total sales revenue.</li>
                <li><strong>Revenue Leakage via Cancellations:</strong> {kpis['cancelled_orders']:,} cancelled invoices reduced revenue by ${abs(kpis['returns_cancellations_value']):,.2f}.</li>
                <li><strong>Primary Rejection Pattern:</strong> {top_rej}.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_rec:
    st.markdown(
        """
        <div class="dp-section-card">
            <div class="dp-section-heading">Data Engineering &amp; Business Recommendations</div>
            <div class="dp-section-sub">Actionable next steps</div>
            <ul style="margin:0;padding-left:1.15rem;color:#CBD5E1;font-size:0.88rem;line-height:1.65;">
                <li>Enforce <code>CustomerID</code> capture at checkout to convert guest transactions into trackable LTV cohorts.</li>
                <li>Audit top cancelled SKUs and invoices to lower the cancellation ratio and protect net revenue.</li>
                <li>Maintain upstream validation for non-positive <code>UnitPrice</code> and zero <code>Quantity</code> entries before ERP export.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

if st.button("Generate Gemini AI Executive Narrative", type="primary"):
    with st.spinner("Querying PostgreSQL metrics and generating narrative..."):
        snapshot = {
            "kpis": kpis,
            "monthly_revenue": monthly_df.to_dict(orient="records"),
            "top_products": analytics.get_top_products(limit=5).to_dict(orient="records"),
            "top_countries": top_countries.to_dict(orient="records"),
            "transaction_breakdown": analytics.get_transaction_type_breakdown().to_dict(
                orient="records"
            ),
        }
        assistant = GeminiSQLAssistant(settings=get_settings(), db_manager=db)
        insights_md, mode = assistant.generate_business_insights(snapshot)
        st.session_state["latest_insights"] = insights_md
        st.session_state["latest_insights_mode"] = mode
        st.session_state["latest_snapshot"] = snapshot

if "latest_insights" in st.session_state:
    mode = st.session_state["latest_insights_mode"]
    if mode == "gemini":
        st.success("Generated using Gemini AI grounded strictly on PostgreSQL SQL outputs.")
    else:
        st.info("Showing SQL-verified deterministic summary (Gemini fallback mode).")

    st.markdown(
        '<div class="dp-section-card"><div class="dp-section-heading">Natural-Language Executive Summary</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(st.session_state["latest_insights"])

    with st.expander("Inspect Verified SQL Snapshot Sent to AI"):
        st.json(st.session_state["latest_snapshot"])
