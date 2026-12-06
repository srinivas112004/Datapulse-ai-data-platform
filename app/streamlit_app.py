"""DataPulse AI - Main Streamlit Application Entrypoint (Dashboard)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.dashboard_view import render_dashboard

st.set_page_config(
    page_title="Dashboard | DataPulse AI",
    page_icon=":material/space_dashboard:",
    layout="wide",
    initial_sidebar_state="expanded",
)

render_dashboard()
