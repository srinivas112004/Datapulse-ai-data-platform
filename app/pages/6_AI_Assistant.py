"""Page 6: Gemini-Powered AI Data Assistant (Natural Language to SQL)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_helpers import (
    display_dataframe,
    inject_custom_css,
    render_sidebar_status,
    render_top_navbar,
)
from src.ai.gemini_assistant import GeminiSQLAssistant
from src.config import get_settings
from src.database.db import get_db_manager

st.set_page_config(
    page_title="AI SQL Assistant | DataPulse AI",
    page_icon=":material/chat:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()
db_ok, db_msg = render_sidebar_status()

render_top_navbar(
    title="AI SQL Data Assistant",
    description="Natural-language querying guarded by SQLGlot AST validation and read-only PostgreSQL execution.",
    db_ok=db_ok,
)

if not db_ok:
    st.error(db_msg)
    st.stop()

settings = get_settings()
db = get_db_manager()
assistant = GeminiSQLAssistant(settings=settings, db_manager=db)

st.markdown(
    f"""
    <div class="dp-section-card">
        <div class="dp-section-heading">Zero-Trust AI Query Pipeline</div>
        <div class="dp-section-sub">
            1. Schema Inspection &rarr; 2. Gemini ({settings.gemini_model}) SQL Generation &rarr;
            3. SQLGlot Read-Only AST Validation &rarr; 4. Read-Only PostgreSQL Execution &rarr; 5. Grounded Answer
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

if not settings.is_gemini_configured:
    st.warning(
        "Gemini API Key is not configured in `.env`. Running in **Demo Mode** with predefined safe SQL queries."
    )

if "ai_chat_history" not in st.session_state:
    st.session_state["ai_chat_history"] = []

# Check whether any dataset has been loaded via ETL before showing dynamic prompts
data_sig = assistant.get_data_signature()

if data_sig is None:
    # Clear stale prompt cache when database has no loaded datasets
    st.session_state.pop("dynamic_ai_prompts", None)
    st.session_state.pop("dynamic_ai_prompts_sig", None)
    st.info(
        "No dataset has been loaded via the **ETL Pipeline** yet. "
        "Upload a CSV/Excel file on **Data Upload**, run the **ETL Pipeline**, and explore visualizations "
        "to generate dynamic analytical questions tailored to your dataset."
    )
    st.stop()

# Regenerate dynamic prompts automatically whenever the underlying ETL data changes
if st.session_state.get("dynamic_ai_prompts_sig") != data_sig:
    with st.spinner("Extracting dataset-specific analytical questions..."):
        st.session_state["dynamic_ai_prompts"] = assistant.suggest_dynamic_questions(
            max_questions=6
        )
        st.session_state["dynamic_ai_prompts_sig"] = data_sig

dynamic_questions: list[str] = st.session_state.get("dynamic_ai_prompts", [])
selected_example: str | None = None

if dynamic_questions:
    hdr_col, ref_col = st.columns((5, 1))
    with hdr_col:
        st.markdown("#### Suggested Questions for Your Loaded Data")
    with ref_col:
        if st.button("Refresh Prompts", width="stretch"):
            st.session_state["dynamic_ai_prompts"] = assistant.suggest_dynamic_questions(
                max_questions=6
            )
            st.rerun()

    example_cols = st.columns(3)
    for idx, q in enumerate(dynamic_questions):
        if example_cols[idx % 3].button(q, key=f"dyn_q_{idx}", width="stretch"):
            selected_example = q

for entry in st.session_state["ai_chat_history"]:
    with st.chat_message("user"):
        st.write(entry["question"])
    with st.chat_message("assistant"):
        if entry.get("mode") == "demo":
            st.caption("Mode: Demo Mode (Predefined Safe SQL)")
        elif entry.get("model_used"):
            st.caption(f"Mode: Gemini AI (`{entry['model_used']}`)")

        st.markdown(entry["answer"])
        if entry.get("sql_query"):
            with st.expander("View Validated SQL Query"):
                st.code(entry["sql_query"], language="sql")
        if entry.get("result_df") is not None and not entry["result_df"].empty:
            display_dataframe(entry["result_df"])

user_prompt = st.chat_input("Ask any question about your loaded dataset...")
active_question = selected_example or user_prompt

if active_question:
    with st.chat_message("user"):
        st.write(active_question)

    with st.chat_message("assistant"):
        with st.spinner("Generating, validating, and executing SQL query..."):
            resp = assistant.ask_question(active_question)

        if resp.mode == "demo":
            st.caption("Mode: Demo Mode (Predefined Safe SQL)")
        elif resp.model_used:
            st.caption(f"Mode: Gemini AI (`{resp.model_used}`)")

        st.markdown(resp.answer)
        if resp.sql_query:
            with st.expander("View Validated SQL Query", expanded=True):
                st.code(resp.sql_query, language="sql")
        if not resp.result_df.empty:
            display_dataframe(resp.result_df)

    st.session_state["ai_chat_history"].append(
        {
            "question": resp.question,
            "answer": resp.answer,
            "sql_query": resp.sql_query,
            "result_df": resp.result_df,
            "mode": resp.mode,
            "model_used": resp.model_used,
        }
    )
