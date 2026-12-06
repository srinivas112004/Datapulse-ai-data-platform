"""Tests for Executive PDF Report Generator and UI Chart Styling."""

from __future__ import annotations

import pandas as pd
import plotly.express as px

from app.ui_helpers import style_plotly_chart
from src.reports.pdf_generator import build_executive_pdf_report


def test_build_executive_pdf_report_returns_valid_pdf():
    platform_summary = {
        "total_datasets": 1,
        "successful_pipelines": 1,
        "total_runs": 1,
        "total_extracted": 541909,
        "total_cleaned": 534129,
        "total_rejected": 7780,
        "data_quality_score": 98.56,
    }
    retail_kpis = {
        "gross_revenue": 10642110.80,
        "net_revenue": 9748131.07,
        "returns_cancellations_value": -893979.73,
        "total_orders": 19960,
        "average_order_value": 533.17,
        "total_customers": 4338,
    }
    countries_df = pd.DataFrame(
        [{"country": "United Kingdom", "total_orders": 18019, "total_revenue": 9001744.09}]
    )
    products_df = pd.DataFrame(
        [{"stock_code": "22423", "description": "REGENCY CAKESTAND", "total_revenue": 174484.74}]
    )
    forecast_df = pd.DataFrame(
        [
            {
                "forecast_batch_id": "abc123",
                "model_name": "RandomForestRegressor",
                "horizon_days": 30,
                "mae": 13535.35,
                "predicted_revenue": 25000.0,
            }
        ]
    )

    pdf_bytes = build_executive_pdf_report(
        platform_summary=platform_summary,
        retail_kpis=retail_kpis,
        top_countries_df=countries_df,
        top_products_df=products_df,
        forecast_df=forecast_df,
    )
    assert isinstance(pdf_bytes, bytes)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000


def test_style_plotly_chart_applies_dark_transparent_theme():
    df = pd.DataFrame({"x": [1, 2], "y": [10, 20]})
    fig = px.line(df, x="x", y="y")
    styled = style_plotly_chart(fig, height=320)
    assert styled.layout.height == 320
    assert styled.layout.paper_bgcolor == "rgba(0,0,0,0)"
    assert styled.layout.plot_bgcolor == "rgba(0,0,0,0)"
