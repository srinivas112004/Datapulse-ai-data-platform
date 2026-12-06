"""Page 3: Modular ETL Pipeline Execution & Audit History."""

from __future__ import annotations

import sys
from pathlib import Path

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
)
from src.analytics.queries import RetailAnalyticsEngine
from src.database.db import get_db_manager
from src.pipeline.etl import run_etl_pipeline

st.set_page_config(
    page_title="ETL Pipeline | DataPulse AI",
    page_icon=":material/account_tree:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()
db_ok, db_msg = render_sidebar_status()

render_top_navbar(
    title="ETL Pipeline Orchestrator",
    description="Automated Extract -> Transform & Validate -> PostgreSQL Bulk Load with SHA-256 deduplication.",
    db_ok=db_ok,
)

if not db_ok:
    st.error(db_msg)
    st.stop()

db = get_db_manager()
analytics = RetailAnalyticsEngine(db)
platform = analytics.get_platform_summary()

# 3-Stage Visual Pipeline Status Stepper
last_res = st.session_state.get("last_etl_result")
ext_state = (
    f"{last_res.records_extracted:,} rows"
    if last_res and last_res.status == "success"
    else f"{platform['total_extracted']:,} total extracted"
)
trn_state = (
    f"{last_res.records_cleaned:,} valid / {last_res.records_rejected:,} rejected"
    if last_res and last_res.status == "success"
    else f"{platform['total_cleaned']:,} total cleaned"
)
lod_state = (
    f"{last_res.records_loaded:,} rows in {last_res.duration_seconds}s"
    if last_res and last_res.status == "success"
    else f"{platform['successful_pipelines']} successful loads"
)

s1, s2, s3 = st.columns(3)
with s1:
    st.markdown(
        f"""
        <div class="dp-section-card">
            <div style="color:#7C5CFC;font-size:0.75rem;font-weight:700;text-transform:uppercase;">Stage 1 • Extract</div>
            <div class="dp-section-heading">File Reader &amp; Hashing</div>
            <div class="dp-section-sub">CSV / Excel parsing + SHA-256 check<br/><strong>{ext_state}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with s2:
    st.markdown(
        f"""
        <div class="dp-section-card">
            <div style="color:#38BDF8;font-size:0.75rem;font-weight:700;text-transform:uppercase;">Stage 2 • Transform &amp; Validate</div>
            <div class="dp-section-heading">Cleaning &amp; Business Rules</div>
            <div class="dp-section-sub">Deduplication + schema-aware rules<br/><strong>{trn_state}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with s3:
    st.markdown(
        f"""
        <div class="dp-section-card">
            <div style="color:#16B8A6;font-size:0.75rem;font-weight:700;text-transform:uppercase;">Stage 3 • Load</div>
            <div class="dp-section-heading">PostgreSQL COPY &amp; Audit</div>
            <div class="dp-section-sub">Separate raw, cleaned &amp; rejected tables<br/><strong>{lod_state}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

uploaded_bytes = st.session_state.get("active_dataset_bytes")
uploaded_name = st.session_state.get("active_dataset_name")

if uploaded_bytes is None:
    st.warning(
        "No uploaded dataset in session. Please upload a CSV or Excel file on the **Data Upload** page first."
    )
else:
    c_sel, c_chk, c_btn = st.columns((3, 2, 1))
    with c_sel:
        st.text_input("Active Uploaded Dataset", value=str(uploaded_name), disabled=True)
    with c_chk:
        st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
        force_reprocess = st.checkbox("Force Reprocess (bypass hash check)", value=False)
    with c_btn:
        st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
        run_clicked = st.button("Run ETL Pipeline", type="primary", width="stretch")

    if run_clicked:
        with st.spinner("Executing Extract -> Transform -> Validate -> PostgreSQL Load..."):
            result = run_etl_pipeline(
                file_source=uploaded_bytes,
                dataset_name=uploaded_name,
                db_manager=db,
                force_reprocess=force_reprocess,
            )
        st.session_state["last_etl_result"] = result

        if result.status == "success":
            st.success(
                f"ETL Run #{result.run_id} succeeded in {result.duration_seconds}s!"
            )
        elif result.status == "skipped_duplicate":
            st.info(result.summary.get("message", "Duplicate dataset skipped."))
        else:
            st.error(f"ETL Failed: {result.error_message}")

        render_kpi_cards(
            [
                {
                    "label": "Extracted",
                    "value": f"{result.records_extracted:,}",
                    "badge": result.status,
                    "badge_class": "dp-badge-good"
                    if result.status == "success"
                    else "dp-badge-info",
                    "subtext": f"in {result.duration_seconds}s",
                    "icon": "layers",
                    "accent": "purple",
                },
                {
                    "label": "Cleaned",
                    "value": f"{result.records_cleaned:,}",
                    "badge": result.dataset_type,
                    "badge_class": "dp-badge-info",
                    "subtext": "passed validation",
                    "icon": "check",
                    "accent": "teal",
                },
                {
                    "label": "Rejected",
                    "value": f"{result.records_rejected:,}",
                    "badge": "Quarantined",
                    "badge_class": "dp-badge-warn"
                    if result.records_rejected > 0
                    else "dp-badge-good",
                    "subtext": "logged with reasons",
                    "icon": "shield",
                    "accent": "cyan",
                },
                {
                    "label": "Loaded to PostgreSQL",
                    "value": f"{result.records_loaded:,}",
                    "badge": f"Run #{result.run_id or '-'}",
                    "badge_class": "dp-badge-good",
                    "subtext": "bulk COPY complete",
                    "icon": "database",
                    "accent": "violet",
                },
            ]
        )

        if result.summary.get("cleaning_decisions"):
            with st.expander("Documented Cleaning Decisions", expanded=True):
                for decision in result.summary["cleaning_decisions"]:
                    st.write(f"- {decision}")

st.divider()
st.markdown("### Pipeline Execution History (`etl_runs`)")
try:
    history_df = analytics.get_etl_run_history(limit=25)
    display_dataframe(history_df)

    if not history_df.empty:
        st.divider()
        st.markdown("### Manage & Delete Loaded Data")
        st.caption(
            "Delete a specific ETL dataset run or wipe all loaded data before switching to a new dataset."
        )
        del_col1, del_col2 = st.columns(2)

        with del_col1:
            run_options = {
                f"Run #{int(r['run_id'])} — {r['dataset_name']} ({r['status']}, {int(r['records_loaded']):,} rows)": int(
                    r["run_id"]
                )
                for _, r in history_df.iterrows()
            }
            selected_run_label = st.selectbox(
                "Select ETL Run to Delete", list(run_options.keys())
            )
            if st.button("Delete Selected Dataset Run", width="stretch"):
                target_id = run_options[selected_run_label]
                deleted_name = db.delete_etl_run(target_id)
                clear_app_session_state(keep_upload=True)
                st.success(f"Deleted Run #{target_id} ({deleted_name}) from PostgreSQL.")
                st.rerun()

        with del_col2:
            confirm_wipe = st.checkbox(
                "Confirm deleting ALL datasets, analytics rows, and forecasts",
                value=False,
                key="etl_confirm_wipe",
            )
            if st.button(
                "Clear All Database Data",
                type="secondary",
                disabled=not confirm_wipe,
                width="stretch",
            ):
                stats = db.clear_all_data()
                clear_app_session_state(keep_upload=False)
                st.success(
                    f"Database cleared (dropped {stats['dropped_custom_tables']} custom table(s), "
                    f"removed {stats['removed_processed_files']} processed file(s))."
                )
                st.rerun()
except Exception as exc:
    st.info(f"ETL history will appear after your first run ({exc}).")
