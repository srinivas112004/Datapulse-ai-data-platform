"""Page 9: Interactive Data Cleaning & Before/After Validation Preview."""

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
    display_dataframe,
    inject_custom_css,
    render_kpi_cards,
    render_sidebar_status,
    render_top_navbar,
    style_plotly_chart,
)
from src.analytics.queries import RetailAnalyticsEngine
from src.database.db import get_db_manager
from src.ingestion.loader import detect_retail_schema, load_dataset
from src.transformation.cleaner import clean_generic_dataset, clean_retail_dataset
from src.validation.validator import (
    validate_generic_dataframe,
    validate_retail_dataframe,
)

st.set_page_config(
    page_title="Data Cleaning | DataPulse AI",
    page_icon=":material/cleaning_services:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()
db_ok, db_msg = render_sidebar_status()

render_top_navbar(
    title="Data Cleaning & Transformation Preview",
    description="Inspect missing values, duplicate detection, dtype validation, and before-vs-after records.",
    db_ok=db_ok,
)

# Source 1: Active uploaded dataset in session_state (non-destructive dry-run preview)
active_bytes = st.session_state.get("active_dataset_bytes")
active_name = st.session_state.get("active_dataset_name")

if active_bytes is not None:
    st.info(f"Running interactive cleaning preview on uploaded file: **{active_name}**")
    raw_df, _ = load_dataset(active_bytes, file_name=active_name)
    is_retail = detect_retail_schema(raw_df)

    if is_retail:
        res = clean_retail_dataset(raw_df)
        val_report = validate_retail_dataframe(res.cleaned_df)
        before_df = res.raw_df.head(100)
        after_df = res.cleaned_df.head(100)
        rejected_df = res.rejected_df.head(100)
    else:
        res_gen = clean_generic_dataset(raw_df)
        val_report = validate_generic_dataframe(res_gen.cleaned_df)
        before_df = raw_df.head(100)
        after_df = res_gen.cleaned_df.head(100)
        rejected_df = pd.DataFrame()
        res = type("Obj", (), {"summary": res_gen.summary})()

    summary = res.summary
    render_kpi_cards(
        [
            {
                "label": "Raw Input Rows",
                "value": f"{summary['records_extracted']:,}",
                "badge": "Extracted",
                "badge_class": "dp-badge-info",
                "subtext": "before cleaning",
                "icon": "layers",
                "accent": "purple",
            },
            {
                "label": "Cleaned Valid Rows",
                "value": f"{summary['records_cleaned']:,}",
                "badge": "Validated" if val_report.is_valid else "Errors",
                "badge_class": "dp-badge-good" if val_report.is_valid else "dp-badge-warn",
                "subtext": "ready for load",
                "icon": "check",
                "accent": "teal",
            },
            {
                "label": "Duplicates Removed",
                "value": f"{summary.get('duplicates_removed', 0):,}",
                "badge": "Deduplicated",
                "badge_class": "dp-badge-info",
                "subtext": "exact row matches",
                "icon": "database",
                "accent": "cyan",
            },
            {
                "label": "Rejected / Invalid",
                "value": f"{summary['records_rejected']:,}",
                "badge": "Quarantined",
                "badge_class": "dp-badge-warn"
                if summary["records_rejected"] > 0
                else "dp-badge-good",
                "subtext": "excluded from analytics",
                "icon": "shield",
                "accent": "violet",
            },
        ]
    )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Missing Values Before Cleaning")
        miss_df = pd.DataFrame(
            {
                "column": raw_df.columns.astype(str),
                "missing_count": [int(raw_df[c].isna().sum()) for c in raw_df.columns],
            }
        )
        fig_m = px.bar(
            miss_df,
            x="column",
            y="missing_count",
            color_discrete_sequence=["#7C5CFC"],
        )
        st.plotly_chart(style_plotly_chart(fig_m, height=300), width="stretch")

    with c2:
        st.markdown("#### Data Type & Schema Validation")
        dtype_df = pd.DataFrame(
            {
                "column": after_df.columns.astype(str),
                "cleaned_dtype": [str(after_df[c].dtype) for c in after_df.columns],
                "null_count_after": [int(after_df[c].isna().sum()) for c in after_df.columns],
            }
        )
        display_dataframe(dtype_df)

    st.markdown("#### Documented Cleaning Rules Applied")
    for rule in summary.get("cleaning_decisions", []):
        st.write(f"- {rule}")

    if val_report.warnings:
        for warn in val_report.warnings:
            st.warning(warn)

    tab_before, tab_after, tab_rej = st.tabs(
        ["Before Cleaning (Raw Sample)", "After Cleaning (Validated Sample)", "Rejected Records"]
    )
    with tab_before:
        display_dataframe(before_df)
    with tab_after:
        display_dataframe(after_df)
    with tab_rej:
        if not rejected_df.empty:
            display_dataframe(rejected_df)
        else:
            st.success("No rejected rows in this dataset.")

else:
    # Source 2: Compare real raw vs cleaned records stored in PostgreSQL
    if not db_ok:
        st.error(db_msg)
        st.stop()

    db = get_db_manager()
    analytics = RetailAnalyticsEngine(db)
    if not analytics.has_retail_data():
        st.warning(
            "Upload a dataset on **Data Upload** or run the **ETL Pipeline** to preview "
            "before-and-after cleaning transformations."
        )
        st.stop()

    platform = analytics.get_platform_summary()
    render_kpi_cards(
        [
            {
                "label": "Raw Rows Stored",
                "value": f"{platform['total_extracted']:,}",
                "badge": "PostgreSQL",
                "badge_class": "dp-badge-info",
                "subtext": "raw_retail_transactions",
                "icon": "database",
                "accent": "purple",
            },
            {
                "label": "Cleaned Rows Stored",
                "value": f"{platform['total_cleaned']:,}",
                "badge": f"{platform['data_quality_score']:.2f}%",
                "badge_class": "dp-badge-good",
                "subtext": "cleaned_retail_transactions",
                "icon": "check",
                "accent": "teal",
            },
            {
                "label": "Duplicates Removed",
                "value": f"{platform['duplicates_removed']:,}",
                "badge": "Deduplicated",
                "badge_class": "dp-badge-info",
                "subtext": "exact transactions",
                "icon": "layers",
                "accent": "cyan",
            },
            {
                "label": "Quarantined Rows",
                "value": f"{platform['total_rejected']:,}",
                "badge": "Audit logged",
                "badge_class": "dp-badge-warn",
                "subtext": "rejected_retail_records",
                "icon": "shield",
                "accent": "violet",
            },
        ]
    )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
    raw_sample, cleaned_sample = analytics.get_raw_and_cleaned_samples(limit=50)

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Before Cleaning (`raw_retail_transactions` sample)")
        display_dataframe(raw_sample)
    with col_right:
        st.markdown("#### After Cleaning (`cleaned_retail_transactions` sample)")
        display_dataframe(cleaned_sample)

    st.markdown("#### Quarantined / Invalid Records Breakdown")
    rej_summary = analytics.get_rejection_summary()
    if not rej_summary.empty:
        fig_r = px.bar(
            rej_summary,
            x="rejected_count",
            y="rejection_reason",
            orientation="h",
            color_discrete_sequence=["#7C5CFC"],
        )
        st.plotly_chart(style_plotly_chart(fig_r, height=300), width="stretch")
