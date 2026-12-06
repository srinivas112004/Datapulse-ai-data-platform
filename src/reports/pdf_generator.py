"""PDF Executive Report Generator using fpdf2 from verified PostgreSQL metrics."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd
from fpdf import FPDF
from fpdf.enums import XPos, YPos


def _ascii_safe(text: Any) -> str:
    """Sanitize strings to Latin-1 compatible ASCII for built-in PDF Helvetica font."""
    return str(text).encode("latin-1", errors="replace").decode("latin-1")


class _DataPulsePDF(FPDF):
    def header(self) -> None:
        self.set_fill_color(11, 17, 32)
        self.rect(0, 0, 210, 22, "F")
        self.set_font("Helvetica", "B", 14)
        self.set_text_color(248, 250, 252)
        self.set_xy(12, 6)
        self.cell(
            0,
            8,
            "DataPulse AI - Executive Analytics & ETL Report",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.set_font("Helvetica", "", 8)
        self.set_text_color(148, 163, 184)
        self.set_xy(12, 13)
        self.cell(
            0,
            5,
            f"Generated {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | PostgreSQL Verified Metrics",
            new_x=XPos.LMARGIN,
            new_y=YPos.NEXT,
        )
        self.ln(8)

    def footer(self) -> None:
        self.set_y(-14)
        self.set_font("Helvetica", "I", 8)
        self.set_text_color(100, 116, 139)
        self.cell(0, 10, f"DataPulse AI | Page {self.page_no()}", align="C")


def build_executive_pdf_report(
    platform_summary: dict[str, Any],
    retail_kpis: dict[str, Any],
    top_countries_df: pd.DataFrame,
    top_products_df: pd.DataFrame,
    forecast_df: pd.DataFrame | None = None,
) -> bytes:
    """Build a downloadable PDF report strictly from verified database metrics."""
    pdf = _DataPulsePDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    def section_title(title: str) -> None:
        pdf.set_font("Helvetica", "B", 12)
        pdf.set_text_color(124, 92, 252)
        pdf.cell(0, 8, _ascii_safe(title), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_draw_color(203, 213, 225)
        pdf.line(10, pdf.get_y(), 200, pdf.get_y())
        pdf.ln(3)

    # 1. Platform & ETL Summary
    section_title("1. Data Engineering & ETL Pipeline Summary")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(30, 41, 59)
    etl_rows = [
        ("Total Datasets Processed", f"{platform_summary.get('total_datasets', 0):,}"),
        (
            "Successful Pipelines / Total Runs",
            f"{platform_summary.get('successful_pipelines', 0)} / {platform_summary.get('total_runs', 0)}",
        ),
        ("Total Records Extracted", f"{platform_summary.get('total_extracted', 0):,}"),
        ("Total Records Cleaned & Loaded", f"{platform_summary.get('total_cleaned', 0):,}"),
        ("Rejected / Quarantined Records", f"{platform_summary.get('total_rejected', 0):,}"),
        ("Data Quality Score", f"{platform_summary.get('data_quality_score', 0.0):.2f}%"),
    ]
    for label, val in etl_rows:
        pdf.cell(90, 6, _ascii_safe(label), border=0)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, _ascii_safe(val), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
    pdf.ln(4)

    # 2. Business Sales KPIs
    section_title("2. Business Sales Analytics KPIs")
    kpi_rows = [
        ("Gross Sales Revenue", f"${retail_kpis.get('gross_revenue', 0.0):,.2f}"),
        (
            "Net Revenue (After Returns/Cancellations)",
            f"${retail_kpis.get('net_revenue', 0.0):,.2f}",
        ),
        (
            "Returns & Cancellations Impact",
            f"${retail_kpis.get('returns_cancellations_value', 0.0):,.2f}",
        ),
        ("Completed Orders", f"{retail_kpis.get('total_orders', 0):,}"),
        (
            "Average Order Value (AOV)",
            f"${retail_kpis.get('average_order_value', 0.0):,.2f}",
        ),
        ("Identified Customers", f"{retail_kpis.get('total_customers', 0):,}"),
    ]
    for label, val in kpi_rows:
        pdf.cell(90, 6, _ascii_safe(label), border=0)
        pdf.set_font("Helvetica", "B", 10)
        pdf.cell(0, 6, _ascii_safe(val), new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 10)
    pdf.ln(4)

    # 3. Top Markets
    if top_countries_df is not None and not top_countries_df.empty:
        section_title("3. Top Countries by Sales Revenue")
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(70, 6, "Country", border=1)
        pdf.cell(45, 6, "Orders", border=1)
        pdf.cell(65, 6, "Total Revenue", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)
        for _, row in top_countries_df.head(8).iterrows():
            pdf.cell(70, 6, _ascii_safe(row.get("country", ""))[:32], border=1)
            pdf.cell(45, 6, f"{int(row.get('total_orders', 0)):,}", border=1)
            pdf.cell(
                65,
                6,
                f"${float(row.get('total_revenue', 0)):,.2f}",
                border=1,
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
        pdf.ln(4)

    # 4. Top Products
    if top_products_df is not None and not top_products_df.empty:
        section_title("4. Top Products by Revenue")
        pdf.set_font("Helvetica", "B", 9)
        pdf.cell(30, 6, "StockCode", border=1)
        pdf.cell(95, 6, "Description", border=1)
        pdf.cell(55, 6, "Total Revenue", border=1, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        pdf.set_font("Helvetica", "", 9)
        for _, row in top_products_df.head(8).iterrows():
            pdf.cell(30, 6, _ascii_safe(row.get("stock_code", ""))[:12], border=1)
            pdf.cell(95, 6, _ascii_safe(row.get("description", ""))[:44], border=1)
            pdf.cell(
                55,
                6,
                f"${float(row.get('total_revenue', 0)):,.2f}",
                border=1,
                new_x=XPos.LMARGIN,
                new_y=YPos.NEXT,
            )
        pdf.ln(4)

    # 5. Latest Forecast Summary
    if forecast_df is not None and not forecast_df.empty:
        section_title("5. Latest ML Sales Forecast Summary (Estimates)")
        first_row = forecast_df.iloc[0]
        total_pred = float(forecast_df["predicted_revenue"].sum())
        avg_pred = float(forecast_df["predicted_revenue"].mean())
        pdf.set_font("Helvetica", "", 9)
        pdf.multi_cell(
            0,
            5,
            _ascii_safe(
                f"Batch ID: {first_row.get('forecast_batch_id', 'N/A')} | "
                f"Model: {first_row.get('model_name', 'N/A')} | "
                f"Horizon: {first_row.get('horizon_days', len(forecast_df))} days | "
                f"MAE: ${float(first_row.get('mae', 0)):,.2f} | "
                f"Projected Cumulative Revenue (Estimate): ${total_pred:,.2f} "
                f"(Avg Daily: ${avg_pred:,.2f}). "
                "Note: Forecasts are statistical estimates, not guaranteed outcomes."
            ),
        )

    return bytes(pdf.output())
