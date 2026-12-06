"""Shared Executive Dashboard view rendered by streamlit_app.py and 1_Overview.py."""

from __future__ import annotations

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.ui_helpers import (
    CHART_COLORS,
    display_dataframe,
    inject_custom_css,
    render_kpi_cards,
    render_sidebar_status,
    render_top_navbar,
    style_plotly_chart,
)
from src.ai.gemini_assistant import GeminiSQLAssistant
from src.analytics.queries import RetailAnalyticsEngine
from src.config import get_settings
from src.database.db import get_db_manager
from src.forecasting.forecaster import SalesForecaster


def render_dashboard() -> None:
    """Render the main DataPulse AI SaaS Dashboard connected to PostgreSQL."""
    inject_custom_css()
    db_ok, db_msg = render_sidebar_status()

    search_query = render_top_navbar(
        title="Executive Overview Dashboard",
        description="Real-time data engineering telemetry, quality distribution, SQL analytics, and AI summaries.",
        db_ok=db_ok,
        show_search=True,
        search_key="dashboard_search",
    )

    if not db_ok:
        st.error(f"PostgreSQL connection unavailable: {db_msg}")
        st.info("Configure your database settings on the **Settings** page or in `.env`.")
        st.stop()

    db = get_db_manager()
    analytics = RetailAnalyticsEngine(db)
    platform = analytics.get_platform_summary()
    has_retail = analytics.has_retail_data()

    # 1. Four Primary Platform KPI Cards
    dq_badge_cls = (
        "dp-badge-good" if platform["data_quality_score"] >= 95 else "dp-badge-warn"
    )
    render_kpi_cards(
        [
            {
                "label": "Total Datasets",
                "value": f"{platform['total_datasets']:,}",
                "badge": f"{platform['total_runs']} ETL runs",
                "badge_class": "dp-badge-info",
                "subtext": "tracked in PostgreSQL",
                "icon": "database",
                "accent": "purple",
            },
            {
                "label": "Total Records Processed",
                "value": f"{platform['total_extracted']:,}",
                "badge": f"{platform['total_cleaned']:,} valid",
                "badge_class": "dp-badge-good",
                "subtext": "raw records ingested",
                "icon": "layers",
                "accent": "cyan",
            },
            {
                "label": "Successful Pipelines",
                "value": f"{platform['successful_pipelines']:,}",
                "badge": f"{platform['success_rate']:.1f}% pass rate",
                "badge_class": "dp-badge-good"
                if platform["success_rate"] >= 80
                else "dp-badge-warn",
                "subtext": f"{platform['failed_pipelines']} failed",
                "icon": "check",
                "accent": "teal",
            },
            {
                "label": "Data Quality Score",
                "value": f"{platform['data_quality_score']:.2f}%",
                "badge": f"{platform['total_rejected']:,} quarantined",
                "badge_class": dq_badge_cls,
                "subtext": f"{platform['duplicates_removed']:,} duplicates removed",
                "icon": "shield",
                "accent": "violet",
            },
        ]
    )

    st.markdown("<div style='height: 14px;'></div>", unsafe_allow_html=True)

    if not has_retail:
        custom_df = analytics.get_custom_datasets()
        if not custom_df.empty:
            st.info(
                "Displaying **Custom Uploaded Datasets** stored in PostgreSQL. "
                "You can also ask questions about these tables in **AI SQL Assistant**."
            )
            display_dataframe(custom_df)
            chosen_tbl = st.selectbox(
                "Preview Custom Table",
                custom_df["table_name"].tolist(),
                key="dash_custom_tbl",
            )
            display_dataframe(analytics.preview_custom_table(chosen_tbl, limit=100))
            st.markdown("#### Recent ETL Activity")
            display_dataframe(analytics.get_etl_run_history(limit=8))
            st.stop()

        st.warning(
            "No dataset is currently loaded in PostgreSQL. "
            "Visit **Data Upload** and run the **ETL Pipeline** to populate live analytics."
        )
        st.stop()

    # Secondary Business KPI Strip
    kpis = analytics.get_kpi_summary()
    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Gross Sales Revenue", f"${kpis['gross_revenue']:,.2f}")
    b2.metric(
        "Net Revenue (After Returns)",
        f"${kpis['net_revenue']:,.2f}",
        delta=f"${kpis['returns_cancellations_value']:,.2f} returns/cancels",
    )
    b3.metric("Completed Orders", f"{kpis['total_orders']:,}")
    b4.metric("Average Order Value", f"${kpis['average_order_value']:,.2f}")

    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)

    # 2. Analytics Section (4 Interactive Plotly Charts)
    row1_left, row1_right = st.columns((3, 2))

    with row1_left:
        st.markdown("#### Records & Revenue Processed Over Time")
        daily_df = analytics.get_daily_sales_series()
        if not daily_df.empty:
            fig_time = px.area(
                daily_df,
                x="sales_date",
                y="daily_revenue",
                color_discrete_sequence=["#7C5CFC"],
                labels={"sales_date": "Date", "daily_revenue": "Daily Sales Revenue ($)"},
            )
            fig_time.update_traces(
                fillcolor="rgba(124, 92, 252, 0.22)",
                line=dict(width=2.2, color="#7C5CFC"),
            )
            st.plotly_chart(style_plotly_chart(fig_time, height=340), width="stretch")

    with row1_right:
        st.markdown("#### Data Quality Distribution")
        tx_df = analytics.get_transaction_type_breakdown()
        sales_cnt = int(
            tx_df.loc[tx_df["transaction_type"] == "sale", "record_count"].sum()
        )
        cancel_cnt = int(
            tx_df.loc[
                tx_df["transaction_type"].isin(["cancellation", "return"]),
                "record_count",
            ].sum()
        )
        rejected_cnt = int(platform["total_rejected"])

        dq_labels = ["Valid Sales", "Cancellations / Returns", "Rejected / Quarantined"]
        dq_vals = [sales_cnt, cancel_cnt, rejected_cnt]
        fig_dq = go.Figure(
            data=[
                go.Pie(
                    labels=dq_labels,
                    values=dq_vals,
                    hole=0.62,
                    marker=dict(colors=["#16B8A6", "#38BDF8", "#7C5CFC"]),
                    textinfo="percent",
                )
            ]
        )
        st.plotly_chart(style_plotly_chart(fig_dq, height=340), width="stretch")

    row2_left, row2_right = st.columns((3, 2))

    with row2_left:
        st.markdown("#### Top Markets by Sales Revenue")
        country_df = analytics.get_revenue_by_country(limit=10)
        if search_query:
            country_df = country_df[
                country_df["country"].str.contains(search_query, case=False, na=False)
            ]
        if not country_df.empty:
            fig_country = px.bar(
                country_df.sort_values("total_revenue", ascending=True),
                x="total_revenue",
                y="country",
                orientation="h",
                color_discrete_sequence=["#16B8A6"],
                labels={"total_revenue": "Gross Revenue ($)", "country": "Country"},
            )
            st.plotly_chart(style_plotly_chart(fig_country, height=330), width="stretch")
        else:
            st.info("No countries match your current search filter.")

    with row2_right:
        st.markdown("#### ETL Pipeline Execution Status")
        status_df = analytics.get_etl_status_breakdown()
        if not status_df.empty:
            fig_status = px.bar(
                status_df,
                x="status",
                y="run_count",
                color="status",
                color_discrete_map={
                    "success": "#16B8A6",
                    "failed": "#EF4444",
                    "skipped_duplicate": "#38BDF8",
                    "pending": "#F59E0B",
                },
                labels={"status": "Pipeline Status", "run_count": "Executions"},
            )
            fig_status.update_layout(showlegend=False)
            st.plotly_chart(style_plotly_chart(fig_status, height=330), width="stretch")

    # 3. Recent Activity + AI Insights Section
    act_col, ai_col = st.columns((3, 2))

    with act_col:
        st.markdown("#### Recent ETL Activity")
        history_df = analytics.get_etl_run_history(limit=8)
        if search_query and not history_df.empty:
            history_df = history_df[
                history_df["dataset_name"].str.contains(search_query, case=False, na=False)
                | history_df["status"].str.contains(search_query, case=False, na=False)
            ]
        display_dataframe(history_df)

    with ai_col:
        st.markdown("#### AI Insights & Predictive Summary")
        rej_summary = analytics.get_rejection_summary()
        top_rej = (
            f"{rej_summary.iloc[0]['rejection_reason']} ({int(rej_summary.iloc[0]['rejected_count']):,} rows)"
            if not rej_summary.empty
            else "None"
        )
        cancel_pct = (
            round((kpis["cancelled_orders"] / max(kpis["total_orders"], 1)) * 100, 2)
        )

        # Latest saved ML forecast from PostgreSQL
        forecaster = SalesForecaster(db)
        saved_fc = forecaster.get_saved_forecasts(limit=100)
        if not saved_fc.empty:
            fc_total = float(saved_fc["predicted_revenue"].sum())
            fc_days = int(saved_fc["horizon_days"].iloc[0])
            fc_mae = float(saved_fc["mae"].iloc[0])
            fc_line = f"{fc_days}-day ML estimate: **${fc_total:,.2f}** projected revenue (MAE `${fc_mae:,.2f}`)."
        else:
            fc_line = "No forecast saved yet — open **Predictions** to train the ML model."

        st.markdown(
            f"""
            <div class="dp-section-card">
                <div class="dp-section-heading">Automated Intelligence Snapshot</div>
                <div class="dp-section-sub">Derived directly from PostgreSQL queries</div>
                <ul style="margin:0;padding-left:1.15rem;color:#CBD5E1;font-size:0.86rem;line-height:1.6;">
                    <li><strong>Top Anomaly / Quality Signal:</strong> {top_rej}.</li>
                    <li><strong>Cancellation Rate:</strong> {cancel_pct}% vs. completed orders (${kpis['returns_cancellations_value']:,.2f} net impact).</li>
                    <li><strong>Forecast Status:</strong> {fc_line}</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("Generate Full AI Executive Summary", width="stretch"):
            with st.spinner("Generating grounded summary from SQL metrics..."):
                snapshot = {
                    "kpis": kpis,
                    "monthly_revenue": analytics.get_monthly_revenue().to_dict(orient="records"),
                    "top_products": analytics.get_top_products(limit=5).to_dict(orient="records"),
                    "top_countries": analytics.get_revenue_by_country(limit=5).to_dict(orient="records"),
                }
                assistant = GeminiSQLAssistant(settings=get_settings(), db_manager=db)
                summary_md, _ = assistant.generate_business_insights(snapshot)
                st.session_state["dashboard_ai_summary"] = summary_md

        if "dashboard_ai_summary" in st.session_state:
            with st.expander("View AI Executive Summary", expanded=True):
                st.markdown(st.session_state["dashboard_ai_summary"])
