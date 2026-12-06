"""Page 2: Data Upload & Profiling."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_helpers import (
    clear_app_session_state,
    display_dataframe,
    inject_custom_css,
    render_kpi_cards,
    render_sidebar_status,
    render_top_navbar,
    style_plotly_chart,
)
from src.analytics.queries import RetailAnalyticsEngine
from src.database.db import get_db_manager
from src.ingestion.loader import DatasetIngestionError, load_dataset, profile_dataset

st.set_page_config(
    page_title="Data Upload | DataPulse AI",
    page_icon=":material/cloud_upload:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()
db_ok, _ = render_sidebar_status()

render_top_navbar(
    title="Data Upload & Profiling",
    description="Drag-and-drop CSV or Excel files, inspect column types, and detect schemas before ETL.",
    db_ok=db_ok,
)

st.markdown(
    """
    <div class="dp-section-card">
        <div class="dp-section-heading">Upload Dataset (CSV or Excel)</div>
        <div class="dp-section-sub">
            Supports <code>.csv</code>, <code>.xlsx</code>, and <code>.xls</code> files.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

uploaded_file = st.file_uploader(
    "Drag and drop a CSV or Excel file here",
    type=["csv", "xlsx", "xls"],
    label_visibility="collapsed",
)

# Dataset / Database Reset Bar for easy dataset switching
col_rst1, col_rst2 = st.columns(2)
with col_rst1:
    if "active_profile" in st.session_state and st.button(
        "Clear Current Preview from Session", width="stretch"
    ):
        clear_app_session_state(keep_upload=False)
        st.rerun()
with col_rst2:
    if db_ok:
        platform_summary = RetailAnalyticsEngine(get_db_manager()).get_platform_summary()
        if platform_summary["total_runs"] > 0:
            if st.button(
                f"Delete Previous Database Data ({platform_summary['total_runs']} run(s))",
                width="stretch",
            ):
                get_db_manager().clear_all_data()
                clear_app_session_state(keep_upload=True)
                st.success("Previous database data cleared! Ready to process a new dataset.")
                st.rerun()

if uploaded_file is not None:
    raw_bytes = uploaded_file.getvalue()
    with st.spinner(f"Ingesting and profiling `{uploaded_file.name}`..."):
        try:
            df, file_hash = load_dataset(raw_bytes, file_name=uploaded_file.name)
            st.session_state["active_dataset_name"] = uploaded_file.name
            st.session_state["active_dataset_bytes"] = raw_bytes
            st.session_state["active_df_preview"] = df.head(200)
            st.session_state["active_profile"] = profile_dataset(df)
            st.session_state["active_file_hash"] = file_hash
            st.success(
                f"Upload Ready: `{uploaded_file.name}` ({len(df):,} rows, SHA-256 `{file_hash[:10]}...`). "
                "Proceed to **Data Cleaning** or **ETL Pipeline**."
            )
        except DatasetIngestionError as exc:
            st.error(f"Upload failed: {exc}")

if "active_profile" in st.session_state:
    prof = st.session_state["active_profile"]
    name = st.session_state.get("active_dataset_name", "Dataset")

    st.divider()
    st.markdown(f"### File Profile: `{name}`")

    if prof["is_retail_schema"]:
        st.success(
            "Schema Match: **UCI Online Retail Schema** — Retail transformation and KPI rules enabled."
        )
    else:
        st.info(
            "Schema Match: **Generic Custom Dataset** — Standard cleaning rules apply."
        )

    render_kpi_cards(
        [
            {
                "label": "Total Rows",
                "value": f"{prof['row_count']:,}",
                "badge": f"{prof['memory_mb']} MB",
                "badge_class": "dp-badge-info",
                "subtext": "in memory",
                "icon": "layers",
                "accent": "purple",
            },
            {
                "label": "Total Columns",
                "value": f"{prof['column_count']:,}",
                "badge": "Retail" if prof["is_retail_schema"] else "Generic",
                "badge_class": "dp-badge-good",
                "subtext": "detected schema",
                "icon": "database",
                "accent": "teal",
            },
            {
                "label": "Missing Cells",
                "value": f"{prof['total_missing_cells']:,}",
                "badge": "Profiled",
                "badge_class": "dp-badge-warn"
                if prof["total_missing_cells"] > 0
                else "dp-badge-good",
                "subtext": "across all columns",
                "icon": "shield",
                "accent": "cyan",
            },
            {
                "label": "Duplicate Rows",
                "value": f"{prof['duplicate_rows']:,}",
                "badge": "Exact match",
                "badge_class": "dp-badge-warn"
                if prof["duplicate_rows"] > 0
                else "dp-badge-good",
                "subtext": "to be deduplicated",
                "icon": "check",
                "accent": "violet",
            },
        ]
    )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    col_tab, col_chart = st.columns((3, 2))
    col_df = pd.DataFrame(prof["columns"])

    with col_tab:
        st.markdown("#### Column Data Types & Null Summary")
        display_dataframe(col_df)

    with col_chart:
        st.markdown("#### Missing Value Percentage")
        fig_miss = px.bar(
            col_df,
            x="column",
            y="missing_pct",
            color_discrete_sequence=["#7C5CFC"],
            labels={"column": "Column", "missing_pct": "Missing (%)"},
        )
        st.plotly_chart(style_plotly_chart(fig_miss, height=340), width="stretch")

    st.markdown("#### Source Data Preview (First 200 Rows)")
    display_dataframe(st.session_state["active_df_preview"])
