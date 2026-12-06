"""Page 5: Interactive SQL Sales Analytics."""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.express as px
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
    page_title="Sales Analytics | DataPulse AI",
    page_icon=":material/bar_chart:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()
db_ok, db_msg = render_sidebar_status()

render_top_navbar(
    title="SQL Sales Analytics",
    description="Interactive PostgreSQL business analytics with consistent sales, return, and cancellation rules.",
    db_ok=db_ok,
)

if not db_ok:
    st.error(db_msg)
    st.stop()

db = get_db_manager()
analytics = RetailAnalyticsEngine(db)
if not analytics.has_retail_data():
    custom_df = analytics.get_custom_datasets()
    if not custom_df.empty:
        st.info(
            "No retail dataset is loaded; showing your **Custom Uploaded Datasets** in PostgreSQL. "
            "Use **AI SQL Assistant** to run natural-language queries on these tables."
        )
        display_dataframe(custom_df)
        selected_tbl = st.selectbox(
            "Inspect Custom Dataset Rows",
            custom_df["table_name"].tolist(),
            key="analytics_custom_tbl",
        )
        preview_df = analytics.preview_custom_table(selected_tbl, limit=200)
        display_dataframe(preview_df)
        num_cols = preview_df.select_dtypes(include="number").columns.tolist()
        if num_cols:
            st.markdown("#### Numeric Summary Statistics")
            display_dataframe(preview_df[num_cols].describe().reset_index())
        st.stop()

    st.warning("No cleaned data found in PostgreSQL yet. Run the ETL Pipeline first.")
    st.stop()

filters = analytics.get_available_filters()
min_date = filters["min_date"]
max_date = filters["max_date"]
countries = ["All"] + filters["countries"]

with st.expander("Slice & Filter Analytics", expanded=True):
    f1, f2, f3 = st.columns(3)
    with f1:
        start_date = st.date_input("Start Date", value=min_date, min_value=min_date, max_value=max_date)
    with f2:
        end_date = st.date_input("End Date", value=max_date, min_value=min_date, max_value=max_date)
    with f3:
        selected_country = st.selectbox("Country", countries)

if start_date > end_date:
    st.error("Start Date cannot be after End Date.")
    st.stop()

kpis = analytics.get_kpi_summary(start_date, end_date, selected_country)
render_kpi_cards(
    [
        {
            "label": "Gross Sales Revenue",
            "value": f"${kpis['gross_revenue']:,.2f}",
            "badge": "Sales Only",
            "badge_class": "dp-badge-good",
            "subtext": f"{kpis['total_units_sold']:,} units",
            "icon": "dollar",
            "accent": "purple",
        },
        {
            "label": "Net Revenue",
            "value": f"${kpis['net_revenue']:,.2f}",
            "badge": f"${kpis['returns_cancellations_value']:,.2f}",
            "badge_class": "dp-badge-warn",
            "subtext": "after cancellations",
            "icon": "activity",
            "accent": "teal",
        },
        {
            "label": "Completed Orders",
            "value": f"{kpis['total_orders']:,}",
            "badge": f"{kpis['cancelled_orders']:,} cancelled",
            "badge_class": "dp-badge-info",
            "subtext": "distinct invoices",
            "icon": "shopping",
            "accent": "cyan",
        },
        {
            "label": "Average Order Value",
            "value": f"${kpis['average_order_value']:,.2f}",
            "badge": f"{kpis['total_customers']:,} customers",
            "badge_class": "dp-badge-info",
            "subtext": "identified buyers",
            "icon": "users",
            "accent": "violet",
        },
    ]
)

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

monthly_df = analytics.get_monthly_revenue(start_date, end_date, selected_country)
if not monthly_df.empty:
    col_m1, col_m2 = st.columns(2)
    with col_m1:
        st.markdown("#### Monthly Gross vs. Net Revenue")
        fig_rev = px.line(
            monthly_df,
            x="month",
            y=["gross_revenue", "net_revenue"],
            markers=True,
            color_discrete_sequence=["#7C5CFC", "#16B8A6"],
        )
        st.plotly_chart(style_plotly_chart(fig_rev, height=340), width="stretch")
    with col_m2:
        st.markdown("#### Monthly Order Volume")
        fig_ord = px.bar(
            monthly_df,
            x="month",
            y="total_orders",
            color_discrete_sequence=["#38BDF8"],
        )
        st.plotly_chart(style_plotly_chart(fig_ord, height=340), width="stretch")

col_p, col_c = st.columns(2)
with col_p:
    st.markdown("#### Top 10 Products by Revenue")
    top_products = analytics.get_top_products(10, start_date, end_date, selected_country)
    if not top_products.empty:
        fig_p = px.bar(
            top_products.sort_values("total_revenue", ascending=True),
            x="total_revenue",
            y="description",
            orientation="h",
            color_discrete_sequence=["#7C5CFC"],
        )
        st.plotly_chart(style_plotly_chart(fig_p, height=360), width="stretch")
        display_dataframe(top_products)

with col_c:
    st.markdown("#### Top 10 Identified Customers")
    top_customers = analytics.get_top_customers(10, start_date, end_date, selected_country)
    if not top_customers.empty:
        fig_cust = px.bar(
            top_customers.sort_values("total_revenue", ascending=True),
            x="total_revenue",
            y="customer_id",
            orientation="h",
            color_discrete_sequence=["#16B8A6"],
        )
        st.plotly_chart(style_plotly_chart(fig_cust, height=360), width="stretch")
        display_dataframe(top_customers)

if selected_country == "All":
    st.markdown("#### Revenue by Country (Top 15)")
    country_df = analytics.get_revenue_by_country(15, start_date, end_date)
    display_dataframe(country_df)
