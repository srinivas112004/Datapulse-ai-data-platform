"""Page 10: Executive Reports & Downloadable CSV / PDF Exports."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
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
)
from src.analytics.queries import RetailAnalyticsEngine
from src.database.db import get_db_manager
from src.forecasting.forecaster import SalesForecaster
from src.reports.pdf_generator import build_executive_pdf_report

st.set_page_config(
    page_title="Reports | DataPulse AI",
    page_icon=":material/description:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()
db_ok, db_msg = render_sidebar_status()

render_top_navbar(
    title="Reports & Executive Exports",
    description="Generate downloadable CSV datasets and formatted PDF analytics & ETL reports from PostgreSQL.",
    db_ok=db_ok,
)

if not db_ok:
    st.error(db_msg)
    st.stop()

db = get_db_manager()
analytics = RetailAnalyticsEngine(db)
platform = analytics.get_platform_summary()
has_retail = analytics.has_retail_data()

if not has_retail:
    st.warning("No cleaned retail data found in PostgreSQL yet. Run the ETL Pipeline first.")
    st.stop()

kpis = analytics.get_kpi_summary()
monthly_df = analytics.get_monthly_revenue()
country_df = analytics.get_revenue_by_country(limit=25)
products_df = analytics.get_top_products(limit=25)
etl_history_df = analytics.get_etl_run_history(limit=50)
forecast_df = SalesForecaster(db).get_saved_forecasts(limit=100)

render_kpi_cards(
    [
        {
            "label": "ETL Runs Logged",
            "value": f"{platform['total_runs']:,}",
            "badge": f"{platform['successful_pipelines']} passed",
            "badge_class": "dp-badge-good",
            "subtext": "exportable audit rows",
            "icon": "layers",
            "accent": "purple",
        },
        {
            "label": "Gross Sales Revenue",
            "value": f"${kpis['gross_revenue']:,.2f}",
            "badge": "Verified SQL",
            "badge_class": "dp-badge-info",
            "subtext": "included in PDF",
            "icon": "dollar",
            "accent": "teal",
        },
        {
            "label": "Markets Analyzed",
            "value": f"{len(country_df):,}",
            "badge": "Top 25 CSV",
            "badge_class": "dp-badge-info",
            "subtext": "country breakdown",
            "icon": "database",
            "accent": "cyan",
        },
        {
            "label": "Saved Forecast Rows",
            "value": f"{len(forecast_df):,}",
            "badge": "ML Estimates",
            "badge_class": "dp-badge-warn" if not forecast_df.empty else "dp-badge-info",
            "subtext": "ready for export",
            "icon": "activity",
            "accent": "violet",
        },
    ]
)

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

col_pdf, col_csv = st.columns((2, 3))

with col_pdf:
    st.markdown(
        """
        <div class="dp-section-card">
            <div class="dp-section-heading">Executive PDF Report</div>
            <div class="dp-section-sub">
                Includes ETL pipeline metrics, Data Quality Score, Gross vs. Net Revenue KPIs,
                Top Countries, Top Products, and Latest ML Sales Forecast summary.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    pdf_bytes = build_executive_pdf_report(
        platform_summary=platform,
        retail_kpis=kpis,
        top_countries_df=country_df,
        top_products_df=products_df,
        forecast_df=forecast_df,
    )
    st.download_button(
        label="Download Executive PDF Report (.pdf)",
        data=pdf_bytes,
        file_name="datapulse_executive_report.pdf",
        mime="application/pdf",
        type="primary",
        width="stretch",
    )

with col_csv:
    st.markdown(
        """
        <div class="dp-section-card">
            <div class="dp-section-heading">Structured CSV Exports</div>
            <div class="dp-section-sub">Download raw SQL-verified analytical tables directly as UTF-8 CSV files.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2 = st.columns(2)
    with c1:
        st.download_button(
            "Download Monthly Revenue CSV",
            data=monthly_df.to_csv(index=False).encode("utf-8"),
            file_name="monthly_revenue.csv",
            mime="text/csv",
            width="stretch",
        )
        st.download_button(
            "Download Country Revenue CSV",
            data=country_df.to_csv(index=False).encode("utf-8"),
            file_name="country_revenue.csv",
            mime="text/csv",
            width="stretch",
        )
    with c2:
        st.download_button(
            "Download Top Products CSV",
            data=products_df.to_csv(index=False).encode("utf-8"),
            file_name="top_products.csv",
            mime="text/csv",
            width="stretch",
        )
        st.download_button(
            "Download ETL Audit History CSV",
            data=etl_history_df.to_csv(index=False).encode("utf-8"),
            file_name="etl_execution_history.csv",
            mime="text/csv",
            width="stretch",
        )

    if not forecast_df.empty:
        st.download_button(
            "Download Latest ML Sales Forecast CSV",
            data=forecast_df.to_csv(index=False).encode("utf-8"),
            file_name="sales_forecast_estimates.csv",
            mime="text/csv",
            width="stretch",
        )

st.divider()
st.markdown("#### Preview: Processing & Analytics Summary")
summary_table = pd.DataFrame(
    [
        {"Category": "ETL", "Metric": "Total Datasets", "Value": f"{platform['total_datasets']:,}"},
        {"Category": "ETL", "Metric": "Total Records Extracted", "Value": f"{platform['total_extracted']:,}"},
        {"Category": "ETL", "Metric": "Data Quality Score", "Value": f"{platform['data_quality_score']:.2f}%"},
        {"Category": "Sales", "Metric": "Gross Sales Revenue", "Value": f"${kpis['gross_revenue']:,.2f}"},
        {"Category": "Sales", "Metric": "Net Revenue", "Value": f"${kpis['net_revenue']:,.2f}"},
        {"Category": "Sales", "Metric": "Completed Orders", "Value": f"{kpis['total_orders']:,}"},
    ]
)
display_dataframe(summary_table)
