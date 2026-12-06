"""Page 8: Predictive Analytics & Sales Revenue Forecasting."""

from __future__ import annotations

import sys
from pathlib import Path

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
from src.ai.gemini_assistant import GeminiSQLAssistant
from src.analytics.queries import RetailAnalyticsEngine
from src.config import get_settings
from src.database.db import get_db_manager
from src.forecasting.forecaster import ForecastInsufficientDataError, SalesForecaster

st.set_page_config(
    page_title="Predictions | DataPulse AI",
    page_icon=":material/trending_up:",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()
db_ok, db_msg = render_sidebar_status()

render_top_navbar(
    title="Predictive Analytics & Sales Forecasting",
    description="Scikit-learn time-series forecasting with chronological splits, baseline comparisons, and PostgreSQL persistence.",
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

forecaster = SalesForecaster(db_manager=db)

col_cfg1, col_cfg2, col_cfg3 = st.columns((2, 2, 1))
with col_cfg1:
    horizon_days = st.radio(
        "Forecast Horizon (Days Ahead)",
        options=[7, 30, 90],
        index=1,
        horizontal=True,
    )
with col_cfg2:
    st.markdown("<div style='height: 24px;'></div>", unsafe_allow_html=True)
    save_forecasts = st.checkbox("Persist forecast batch to PostgreSQL", value=True)
with col_cfg3:
    st.markdown("<div style='height: 20px;'></div>", unsafe_allow_html=True)
    train_btn = st.button("Run Forecast", type="primary", width="stretch")

if train_btn:
    with st.spinner("Preparing continuous daily series and training RandomForestRegressor..."):
        try:
            result = forecaster.train_and_forecast(
                horizon_days=horizon_days,
                save_to_db=save_forecasts,
            )
            st.session_state["latest_forecast_result"] = result
            st.success(
                f"Forecast Batch `{result.forecast_batch_id}` complete! "
                + ("Saved to `sales_forecasts`." if result.saved_to_db else "")
            )
        except ForecastInsufficientDataError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Forecasting error: {exc}")

if "latest_forecast_result" in st.session_state:
    res = st.session_state["latest_forecast_result"]

    st.warning(
        "**Estimate Notice:** Predictions are statistical ML estimates based on historical patterns, not guaranteed outcomes."
    )

    render_kpi_cards(
        [
            {
                "label": "ML Model MAE",
                "value": f"${res.mae:,.2f}",
                "badge": "Lower is better",
                "badge_class": "dp-badge-good"
                if res.mae <= res.baseline_mae
                else "dp-badge-warn",
                "subtext": f"vs ${res.baseline_mae:,.2f} baseline",
                "icon": "activity",
                "accent": "purple",
            },
            {
                "label": "Naive Baseline MAE",
                "value": f"${res.baseline_mae:,.2f}",
                "badge": "7-Day Seasonal",
                "badge_class": "dp-badge-info",
                "subtext": "benchmark error",
                "icon": "layers",
                "accent": "cyan",
            },
            {
                "label": "ML Model RMSE",
                "value": f"${res.rmse:,.2f}",
                "badge": f"{res.training_rows} train rows",
                "badge_class": "dp-badge-info",
                "subtext": f"vs ${res.baseline_rmse:,.2f} baseline",
                "icon": "shield",
                "accent": "teal",
            },
            {
                "label": f"{res.horizon_days}-Day Projected Total",
                "value": f"${float(res.forecast_df['predicted_revenue'].sum()):,.2f}",
                "badge": "Estimate",
                "badge_class": "dp-badge-warn",
                "subtext": f"Batch {res.forecast_batch_id}",
                "icon": "dollar",
                "accent": "violet",
            },
        ]
    )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    st.markdown("#### Historical Daily Revenue & Future Forecast (Estimate)")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=res.historical_df["sales_date"],
            y=res.historical_df["daily_revenue"],
            mode="lines",
            name="Historical Actual",
            line=dict(color="#38BDF8", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=res.forecast_df["forecast_date"],
            y=res.forecast_df["predicted_revenue"],
            mode="lines+markers",
            name="ML Forecast (Estimate)",
            line=dict(color="#7C5CFC", width=2.4, dash="dash"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=list(res.forecast_df["forecast_date"])
            + list(res.forecast_df["forecast_date"][::-1]),
            y=list(res.forecast_df["upper_bound"])
            + list(res.forecast_df["lower_bound"][::-1]),
            fill="toself",
            fillcolor="rgba(124, 92, 252, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="Uncertainty Band",
        )
    )
    st.plotly_chart(style_plotly_chart(fig, height=400), width="stretch")

    st.markdown("#### Chronological Holdout Validation: Actual vs. Predicted")
    fig_eval = go.Figure()
    fig_eval.add_trace(
        go.Scatter(
            x=res.test_evaluation_df["sales_date"],
            y=res.test_evaluation_df["actual_revenue"],
            mode="lines+markers",
            name="Actual Revenue",
            line=dict(color="#16B8A6", width=2),
        )
    )
    fig_eval.add_trace(
        go.Scatter(
            x=res.test_evaluation_df["sales_date"],
            y=res.test_evaluation_df["predicted_revenue"],
            mode="lines+markers",
            name="ML Predicted",
            line=dict(color="#7C5CFC", width=2),
        )
    )
    fig_eval.add_trace(
        go.Scatter(
            x=res.test_evaluation_df["sales_date"],
            y=res.test_evaluation_df["baseline_revenue"],
            mode="lines",
            name="7-Day Baseline",
            line=dict(color="#94A3B8", dash="dot"),
        )
    )
    st.plotly_chart(style_plotly_chart(fig_eval, height=340), width="stretch")

    col_lim, col_ai = st.columns(2)
    with col_lim:
        st.markdown("#### Model Limitations & Assumptions")
        for note in res.limitations:
            st.write(f"- {note}")
    with col_ai:
        if st.button("Explain Forecast with Gemini AI", width="stretch"):
            assistant = GeminiSQLAssistant(settings=get_settings(), db_manager=db)
            summary_payload = {
                "model_name": res.model_name,
                "horizon_days": res.horizon_days,
                "training_rows": res.training_rows,
                "mae": res.mae,
                "rmse": res.rmse,
                "baseline_mae": res.baseline_mae,
                "baseline_rmse": res.baseline_rmse,
                "predicted_total_revenue": round(
                    float(res.forecast_df["predicted_revenue"].sum()), 2
                ),
                "predicted_daily_avg": round(
                    float(res.forecast_df["predicted_revenue"].mean()), 2
                ),
                "limitations": res.limitations,
            }
            narrative, _ = assistant.explain_forecast(summary_payload)
            st.session_state["forecast_ai_narrative"] = narrative

        if "forecast_ai_narrative" in st.session_state:
            st.markdown(st.session_state["forecast_ai_narrative"])

    st.markdown("#### Forecast Data Table (Estimates)")
    display_dataframe(res.forecast_df)

else:
    # Auto-display latest persisted forecast batch from PostgreSQL if available
    saved_fc = forecaster.get_saved_forecasts(limit=100)
    if not saved_fc.empty:
        batch_id = saved_fc["forecast_batch_id"].iloc[0]
        horizon = int(saved_fc["horizon_days"].iloc[0])
        mae = float(saved_fc["mae"].iloc[0])
        base_mae = float(saved_fc["baseline_mae"].iloc[0])
        rmse = float(saved_fc["rmse"].iloc[0])
        total_proj = float(saved_fc["predicted_revenue"].sum())

        st.info(
            f"Displaying latest persisted forecast from PostgreSQL (Batch `{batch_id}`). "
            "Click **Run Forecast** above to train a new horizon."
        )
        render_kpi_cards(
            [
                {
                    "label": "Saved Model MAE",
                    "value": f"${mae:,.2f}",
                    "badge": "Saved Batch",
                    "badge_class": "dp-badge-good",
                    "subtext": f"vs ${base_mae:,.2f} baseline",
                    "icon": "activity",
                    "accent": "purple",
                },
                {
                    "label": "Saved Model RMSE",
                    "value": f"${rmse:,.2f}",
                    "badge": f"{horizon}-Day Horizon",
                    "badge_class": "dp-badge-info",
                    "subtext": str(saved_fc["model_name"].iloc[0]),
                    "icon": "shield",
                    "accent": "teal",
                },
                {
                    "label": f"{horizon}-Day Projected Total",
                    "value": f"${total_proj:,.2f}",
                    "badge": "Estimate",
                    "badge_class": "dp-badge-warn",
                    "subtext": f"Batch {batch_id}",
                    "icon": "dollar",
                    "accent": "cyan",
                },
                {
                    "label": "Forecast Points",
                    "value": f"{len(saved_fc):,}",
                    "badge": "PostgreSQL",
                    "badge_class": "dp-badge-info",
                    "subtext": "sales_forecasts table",
                    "icon": "database",
                    "accent": "violet",
                },
            ]
        )

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        hist_df = forecaster.prepare_daily_series(analytics.get_daily_sales_series())
        fig_saved = go.Figure()
        fig_saved.add_trace(
            go.Scatter(
                x=hist_df["sales_date"],
                y=hist_df["daily_revenue"],
                mode="lines",
                name="Historical Actual",
                line=dict(color="#38BDF8", width=2),
            )
        )
        fig_saved.add_trace(
            go.Scatter(
                x=saved_fc["forecast_date"],
                y=saved_fc["predicted_revenue"],
                mode="lines+markers",
                name="Saved Forecast (Estimate)",
                line=dict(color="#7C5CFC", width=2.4, dash="dash"),
            )
        )
        st.plotly_chart(style_plotly_chart(fig_saved, height=390), width="stretch")
        display_dataframe(saved_fc)
    else:
        st.info("Click **Run Forecast** to train the ML model and generate predictions.")
