"""Page 4: Data Quality & Quarantined Records Report."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_helpers import (
    display_dataframe,
    inject_custom_css,
    render_kpi_cards,
    render_sidebar_status,
    render_top_navbar,
    style_plotly_chart,
)
from src.analytics.queries import RetailAnalyticsEngine
from src.database.db import get_db_manager

st.set_page_config(
    page_title="Data Quality | DataPulse AI",
    page_icon=":material/verified_user:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()
db_ok, db_msg = render_sidebar_status()

render_top_navbar(
    title="Data Quality & Audit Report",
    description="Monitor data quality score, missing CustomerIDs, duplicates removed, and invalid records.",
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

platform = analytics.get_platform_summary()
cust_df = db.fetch_dataframe(
    """
    SELECT
        has_customer_id,
        COUNT(*) AS line_items,
        ROUND(SUM(revenue)::numeric, 2) AS net_revenue
    FROM cleaned_retail_transactions
    GROUP BY has_customer_id
    """,
    readonly=True,
)
missing_cust_rows = int(
    cust_df.loc[cust_df["has_customer_id"] == False, "line_items"].sum()  # noqa: E712
)

render_kpi_cards(
    [
        {
            "label": "Data Quality Score",
            "value": f"{platform['data_quality_score']:.2f}%",
            "badge": "Cleaned / Raw",
            "badge_class": "dp-badge-good",
            "subtext": "validation pass rate",
            "icon": "shield",
            "accent": "teal",
        },
        {
            "label": "Missing CustomerIDs",
            "value": f"{missing_cust_rows:,}",
            "badge": "Preserved",
            "badge_class": "dp-badge-info",
            "subtext": "guest checkouts retained",
            "icon": "users",
            "accent": "cyan",
        },
        {
            "label": "Duplicate Records Removed",
            "value": f"{platform['duplicates_removed']:,}",
            "badge": "Deduplicated",
            "badge_class": "dp-badge-info",
            "subtext": "exact row matches",
            "icon": "layers",
            "accent": "purple",
        },
        {
            "label": "Invalid / Rejected Rows",
            "value": f"{platform['total_rejected']:,}",
            "badge": "Quarantined",
            "badge_class": "dp-badge-warn"
            if platform["total_rejected"] > 0
            else "dp-badge-good",
            "subtext": "logged in PostgreSQL",
            "icon": "database",
            "accent": "violet",
        },
    ]
)

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Transaction Classification Distribution")
    tx_df = analytics.get_transaction_type_breakdown()
    if not tx_df.empty:
        fig_tx = go.Figure(
            data=[
                go.Pie(
                    labels=tx_df["transaction_type"],
                    values=tx_df["record_count"],
                    hole=0.6,
                    marker=dict(colors=["#16B8A6", "#7C5CFC", "#38BDF8"]),
                )
            ]
        )
        st.plotly_chart(style_plotly_chart(fig_tx, height=340), width="stretch")
        display_dataframe(tx_df)

with col2:
    st.markdown("#### Rejected Records by Reason")
    rej_df = analytics.get_rejection_summary()
    if not rej_df.empty:
        fig_rej = px.bar(
            rej_df.sort_values("rejected_count", ascending=True),
            x="rejected_count",
            y="rejection_reason",
            orientation="h",
            color_discrete_sequence=["#7C5CFC"],
            labels={"rejected_count": "Rejected Rows", "rejection_reason": "Reason"},
        )
        st.plotly_chart(style_plotly_chart(fig_rej, height=340), width="stretch")
        display_dataframe(rej_df)
    else:
        st.success("Zero rejected rows recorded!")

st.divider()
st.markdown("#### Customer ID Completeness Summary")
display_dataframe(cust_df)
st.caption(
    "Guest checkouts (`has_customer_id = FALSE`) are intentionally preserved so revenue totals remain accurate, "
    "while named-customer rankings filter `has_customer_id = TRUE`."
)

st.markdown("#### Sample Quarantined Records (Latest 50)")
display_dataframe(analytics.get_rejected_samples(limit=50))
