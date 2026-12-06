"""Shared SaaS UI design system, sidebar navigation, KPI cards, and Plotly styling."""

from __future__ import annotations

import html
import sys
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is on sys.path so `src.*` imports work from any page
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import get_settings
from src.database.db import get_db_manager

PALETTE = {
    "bg_main": "#0B1120",
    "bg_sidebar": "#101827",
    "bg_card": "#17243A",
    "bg_card_hover": "#1C2C46",
    "accent_purple": "#7C5CFC",
    "accent_teal": "#16B8A6",
    "accent_cyan": "#38BDF8",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "border": "rgba(148, 163, 184, 0.16)",
}

CHART_COLORS = ["#7C5CFC", "#16B8A6", "#38BDF8", "#A78BFA", "#2DD4BF", "#60A5FA"]

# Crisp inline Lucide-style SVGs for KPI cards and branding
ICONS_SVG = {
    "database": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/></svg>',
    "layers": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/></svg>',
    "check": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/></svg>',
    "shield": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/></svg>',
    "dollar": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="12" y1="1" x2="12" y2="23"/><path d="M17 5H9.5a3.5 3.5 0 0 0 0 7h5a3.5 3.5 0 0 1 0 7H6"/></svg>',
    "activity": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/></svg>',
    "shopping": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="9" cy="21" r="1"/><circle cx="20" cy="21" r="1"/><path d="M1 1h4l2.68 13.39a2 2 0 0 0 2 1.61h9.72a2 2 0 0 0 2-1.61L23 6H6"/></svg>',
    "users": '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M17 21v-2a4 4 0 0 0-4-4H5a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M23 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/></svg>',
}


def inject_custom_css() -> None:
    """Inject the enterprise dark-navy SaaS stylesheet across Streamlit elements."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: #F8FAFC;
        }

        /* Main application canvas */
        [data-testid="stAppViewContainer"] {
            background-color: #0B1120;
        }
        [data-testid="stHeader"] {
            background-color: rgba(11, 17, 32, 0.92);
            backdrop-filter: blur(8px);
            height: 3.25rem;
        }
        [data-testid="stMainBlockContainer"],
        .block-container {
            padding-top: 4.25rem !important;
            padding-bottom: 2.5rem;
            max-width: 1400px;
        }

        /* Sidebar Dark Navy Theme */
        [data-testid="stSidebar"] {
            background-color: #101827;
            border-right: 1px solid rgba(148, 163, 184, 0.14);
        }
        [data-testid="stSidebar"] > div:first-child {
            padding-top: 1rem;
        }

        /* Sidebar Navigation Links */
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {
            border-radius: 9px;
            padding: 0.48rem 0.72rem;
            margin-bottom: 2px;
            border: 1px solid transparent;
            color: #94A3B8;
            transition: background-color 0.16s ease, border-color 0.16s ease, color 0.16s ease;
        }
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {
            background-color: rgba(124, 92, 252, 0.12);
            border-color: rgba(124, 92, 252, 0.25);
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] [data-testid="stPageLink-NavLink"][aria-current="page"] {
            background: linear-gradient(90deg, rgba(124, 92, 252, 0.22), rgba(56, 189, 248, 0.08));
            border-color: rgba(124, 92, 252, 0.45);
            color: #F8FAFC;
            font-weight: 600;
        }

        .dp-nav-section {
            font-size: 0.70rem;
            font-weight: 600;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: #64748B;
            margin: 0.9rem 0 0.35rem 0.55rem;
        }

        .dp-brand-box {
            display: flex;
            align-items: center;
            gap: 11px;
            padding: 10px 12px;
            margin-bottom: 10px;
            background: #17243A;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
        }
        .dp-brand-logo {
            width: 36px;
            height: 36px;
            border-radius: 10px;
            background: linear-gradient(135deg, #7C5CFC 0%, #16B8A6 100%);
            display: flex;
            align-items: center;
            justify-content: center;
            color: #FFFFFF;
            flex-shrink: 0;
        }
        .dp-brand-title {
            font-size: 1.02rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.15;
        }
        .dp-brand-sub {
            font-size: 0.73rem;
            color: #94A3B8;
        }

        /* Top Navigation Header */
        .dp-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 16px;
            padding: 14px 20px;
            margin-bottom: 1.2rem;
            background-color: #101827;
            border: 1px solid rgba(148, 163, 184, 0.14);
            border-radius: 14px;
        }
        .dp-topbar-title {
            font-size: 1.42rem;
            font-weight: 700;
            color: #F8FAFC;
            margin: 0;
            line-height: 1.25;
        }
        .dp-topbar-desc {
            font-size: 0.87rem;
            color: #94A3B8;
            margin: 3px 0 0 0;
        }
        .dp-topbar-actions {
            display: flex;
            align-items: center;
            gap: 10px;
            flex-shrink: 0;
        }
        .dp-pill {
            display: inline-flex;
            align-items: center;
            gap: 7px;
            padding: 6px 12px;
            border-radius: 999px;
            background-color: #17243A;
            border: 1px solid rgba(148, 163, 184, 0.18);
            font-size: 0.80rem;
            color: #E2E8F0;
        }
        .dp-dot {
            width: 8px;
            height: 8px;
            border-radius: 50%;
            display: inline-block;
        }
        .dp-avatar {
            width: 28px;
            height: 28px;
            border-radius: 50%;
            background: linear-gradient(135deg, #7C5CFC, #38BDF8);
            color: #FFFFFF;
            font-size: 0.72rem;
            font-weight: 700;
            display: inline-flex;
            align-items: center;
            justify-content: center;
        }

        /* Premium SaaS KPI Cards */
        .dp-kpi-card {
            background-color: #17243A;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 16px 18px;
            position: relative;
            overflow: hidden;
            transition: transform 0.18s ease, border-color 0.18s ease, background-color 0.18s ease;
            height: 100%;
        }
        .dp-kpi-card:hover {
            transform: translateY(-2px);
            border-color: rgba(124, 92, 252, 0.45);
            background-color: #1B2A43;
        }
        .dp-kpi-accent {
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
        }
        .dp-kpi-top {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 10px;
        }
        .dp-kpi-label {
            font-size: 0.82rem;
            font-weight: 500;
            color: #94A3B8;
        }
        .dp-kpi-icon {
            width: 34px;
            height: 34px;
            border-radius: 10px;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .dp-kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #F8FAFC;
            font-variant-numeric: tabular-nums;
            line-height: 1.2;
            margin-bottom: 6px;
        }
        .dp-kpi-foot {
            font-size: 0.77rem;
            color: #94A3B8;
            display: flex;
            align-items: center;
            gap: 6px;
        }
        .dp-badge-good {
            color: #16B8A6;
            background: rgba(22, 184, 166, 0.14);
            padding: 2px 8px;
            border-radius: 999px;
            font-weight: 600;
        }
        .dp-badge-info {
            color: #38BDF8;
            background: rgba(56, 189, 248, 0.14);
            padding: 2px 8px;
            border-radius: 999px;
            font-weight: 600;
        }
        .dp-badge-warn {
            color: #F59E0B;
            background: rgba(245, 158, 11, 0.14);
            padding: 2px 8px;
            border-radius: 999px;
            font-weight: 600;
        }

        /* Section Surface Card */
        .dp-section-card {
            background-color: #17243A;
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 14px;
            padding: 16px 18px;
            margin-bottom: 14px;
        }
        .dp-section-heading {
            font-size: 1.02rem;
            font-weight: 600;
            color: #F8FAFC;
            margin: 0 0 4px 0;
        }
        .dp-section-sub {
            font-size: 0.80rem;
            color: #94A3B8;
            margin: 0 0 10px 0;
        }

        /* Native Streamlit Metric & Container Refinements */
        div[data-testid="stMetric"] {
            background-color: #17243A;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
            padding: 14px 16px;
        }
        div[data-testid="stMetricLabel"] p {
            color: #94A3B8 !important;
            font-size: 0.82rem !important;
        }
        div[data-testid="stMetricValue"] {
            color: #F8FAFC !important;
            font-variant-numeric: tabular-nums;
        }
        div[data-testid="stExpander"] {
            background-color: #101827;
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 12px;
        }
        [data-testid="stFileUploaderDropzone"] {
            background-color: #17243A;
            border: 1.5px dashed rgba(124, 92, 252, 0.55);
            border-radius: 14px;
        }
        .stButton > button[kind="primary"] {
            background: linear-gradient(90deg, #7C5CFC 0%, #6344E8 100%);
            border: none;
            border-radius: 9px;
            font-weight: 600;
        }
        .stButton > button[kind="primary"]:hover {
            background: linear-gradient(90deg, #8B6EFF 0%, #7C5CFC 100%);
        }
        .stButton > button[kind="secondary"], .stDownloadButton > button {
            background-color: #17243A;
            border: 1px solid rgba(148, 163, 184, 0.24);
            color: #F8FAFC;
            border-radius: 9px;
        }
        .stButton > button[kind="secondary"]:hover, .stDownloadButton > button:hover {
            border-color: #38BDF8;
            color: #38BDF8;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid rgba(148, 163, 184, 0.15);
            border-radius: 12px;
            overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar_status() -> tuple[bool, str]:
    """Render the branded SaaS sidebar navigation and live system status."""
    settings = get_settings()
    db = get_db_manager()
    db_ok, db_msg = db.test_connection()

    with st.sidebar:
        st.markdown(
            """
            <div class="dp-brand-box">
                <div class="dp-brand-logo">
                    <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round">
                        <polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>
                    </svg>
                </div>
                <div>
                    <div class="dp-brand-title">DataPulse AI</div>
                    <div class="dp-brand-sub">Analytics &amp; Predictive Suite</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="dp-nav-section">Workspace</div>', unsafe_allow_html=True)
        st.page_link("streamlit_app.py", label="Dashboard", icon=":material/space_dashboard:")
        st.page_link("pages/2_Data_Upload.py", label="Data Upload", icon=":material/cloud_upload:")
        st.page_link("pages/9_Data_Cleaning.py", label="Data Cleaning", icon=":material/cleaning_services:")
        st.page_link("pages/3_ETL_Pipeline.py", label="ETL Pipeline", icon=":material/account_tree:")
        st.page_link("pages/4_Data_Quality.py", label="Data Quality", icon=":material/verified_user:")

        st.markdown('<div class="dp-nav-section">Intelligence & BI</div>', unsafe_allow_html=True)
        st.page_link("pages/5_Analytics.py", label="Sales Analytics", icon=":material/bar_chart:")
        st.page_link("pages/6_AI_Assistant.py", label="AI SQL Assistant", icon=":material/chat:")
        st.page_link("pages/7_AI_Insights.py", label="AI Insights", icon=":material/auto_awesome:")
        st.page_link("pages/8_Forecasting.py", label="Predictions", icon=":material/trending_up:")

        st.markdown('<div class="dp-nav-section">Operations</div>', unsafe_allow_html=True)
        st.page_link("pages/10_Reports.py", label="Reports", icon=":material/description:")
        st.page_link("pages/11_Settings.py", label="Settings", icon=":material/settings:")

        st.divider()
        db_dot = "#16B8A6" if db_ok else "#EF4444"
        db_text = "PostgreSQL Connected" if db_ok else "PostgreSQL Offline"
        ai_dot = "#38BDF8" if settings.is_gemini_configured else "#F59E0B"
        ai_text = (
            f"Gemini ({settings.gemini_model})"
            if settings.is_gemini_configured
            else "AI Demo Mode"
        )
        st.markdown(
            f"""
            <div style="background:#17243A;border:1px solid rgba(148,163,184,0.16);border-radius:10px;padding:10px 12px;font-size:0.78rem;color:#CBD5E1;">
                <div style="font-weight:600;color:#94A3B8;font-size:0.70rem;text-transform:uppercase;letter-spacing:0.06em;margin-bottom:6px;">System Health</div>
                <div style="display:flex;align-items:center;gap:7px;margin-bottom:4px;">
                    <span class="dp-dot" style="background:{db_dot};"></span>
                    <span>{html.escape(db_text)}</span>
                </div>
                <div style="display:flex;align-items:center;gap:7px;">
                    <span class="dp-dot" style="background:{ai_dot};"></span>
                    <span>{html.escape(ai_text)}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if not db_ok:
            st.caption(db_msg)

    return db_ok, db_msg


def render_top_navbar(
    title: str,
    description: str,
    db_ok: bool = True,
    show_search: bool = False,
    search_key: str = "global_search",
) -> str:
    """Render the SaaS top navigation bar with notifications, profile, and optional search."""
    settings = get_settings()
    notif_color = "#16B8A6" if (db_ok and settings.is_gemini_configured) else "#F59E0B"
    notif_label = (
        "All Systems Active"
        if (db_ok and settings.is_gemini_configured)
        else ("Demo AI Mode" if db_ok else "Check DB Connection")
    )

    st.markdown(
        f"""
        <div class="dp-topbar">
            <div>
                <div class="dp-topbar-title">{html.escape(title)}</div>
                <div class="dp-topbar-desc">{html.escape(description)}</div>
            </div>
            <div class="dp-topbar-actions">
                <div class="dp-pill" title="System Notifications">
                    <span class="dp-dot" style="background:{notif_color};"></span>
                    <span>&#128276; {html.escape(notif_label)}</span>
                </div>
                <div class="dp-pill">
                    <span class="dp-avatar">DE</span>
                    <span>DataPulse Workspace</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if show_search:
        return st.text_input(
            "Quick Search",
            key=search_key,
            placeholder="Filter tables, countries, products, or datasets...",
            label_visibility="collapsed",
        )
    return ""


def render_kpi_cards(cards: list[dict[str, Any]]) -> None:
    """Render a row of styled enterprise SaaS KPI cards using st.columns."""
    cols = st.columns(len(cards))
    accent_map = {
        "purple": ("#7C5CFC", "rgba(124, 92, 252, 0.16)"),
        "teal": ("#16B8A6", "rgba(22, 184, 166, 0.16)"),
        "cyan": ("#38BDF8", "rgba(56, 189, 248, 0.16)"),
        "violet": ("#A855F7", "rgba(168, 85, 247, 0.16)"),
    }

    for col, card in zip(cols, cards):
        accent_hex, icon_bg = accent_map.get(
            card.get("accent", "purple"), accent_map["purple"]
        )
        icon_svg = ICONS_SVG.get(card.get("icon", "activity"), ICONS_SVG["activity"])
        badge_cls = card.get("badge_class", "dp-badge-info")
        badge_text = card.get("badge", "")
        badge_html = (
            f'<span class="{badge_cls}">{html.escape(str(badge_text))}</span>'
            if badge_text
            else ""
        )

        with col:
            st.markdown(
                f"""
                <div class="dp-kpi-card">
                    <div class="dp-kpi-accent" style="background:{accent_hex};"></div>
                    <div class="dp-kpi-top">
                        <span class="dp-kpi-label">{html.escape(str(card['label']))}</span>
                        <span class="dp-kpi-icon" style="background:{icon_bg};color:{accent_hex};">
                            {icon_svg}
                        </span>
                    </div>
                    <div class="dp-kpi-value">{html.escape(str(card['value']))}</div>
                    <div class="dp-kpi-foot">
                        {badge_html}
                        <span>{html.escape(str(card.get('subtext', '')))}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def style_plotly_chart(fig: go.Figure, height: int = 360) -> go.Figure:
    """Apply consistent dark-navy transparent styling to all Plotly charts."""
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", color="#CBD5E1", size=12),
        margin=dict(l=14, r=14, t=34, b=18),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text="",
        ),
        hoverlabel=dict(
            bgcolor="#101827",
            bordercolor="#7C5CFC",
            font_color="#F8FAFC",
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor="rgba(148, 163, 184, 0.18)",
        tickfont=dict(color="#94A3B8"),
    )
    fig.update_yaxes(
        gridcolor="rgba(148, 163, 184, 0.10)",
        zeroline=False,
        tickfont=dict(color="#94A3B8"),
    )
    return fig


def make_arrow_safe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize mixed-type object and Decimal columns so PyArrow serializes cleanly."""
    if df is None or df.empty:
        return df

    safe_df = df.copy()
    for col in safe_df.columns:
        series = safe_df[col]
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            non_null = series.dropna()
            if non_null.empty:
                continue
            observed_types = set(non_null.map(type).unique())
            if observed_types <= {date, datetime, pd.Timestamp}:
                continue
            if observed_types <= {Decimal, int, float}:
                safe_df[col] = pd.to_numeric(series, errors="coerce")
            elif len(observed_types) > 1:
                safe_df[col] = series.map(
                    lambda v: None if pd.isna(v) else str(v)
                )
    return safe_df


def display_dataframe(df: pd.DataFrame, **kwargs) -> None:
    """Render an Arrow-safe DataFrame using Streamlit's modern `width='stretch'` API."""
    kwargs.setdefault("width", "stretch")
    st.dataframe(make_arrow_safe(df), **kwargs)


def clear_app_session_state(keep_upload: bool = False) -> None:
    """Reset cached analytics, insights, forecasts, and optionally upload state."""
    keys_to_clear = [
        "last_etl_result",
        "latest_forecast_result",
        "forecast_ai_narrative",
        "latest_insights",
        "latest_insights_mode",
        "latest_snapshot",
        "dashboard_ai_summary",
        "ai_chat_history",
        "dynamic_ai_prompts",
        "dynamic_ai_prompts_sig",
    ]
    if not keep_upload:
        keys_to_clear.extend(
            [
                "active_dataset_name",
                "active_dataset_bytes",
                "active_dataset_path",
                "active_df_preview",
                "active_profile",
                "active_file_hash",
            ]
        )
    for k in keys_to_clear:
        st.session_state.pop(k, None)
