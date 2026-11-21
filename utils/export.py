"""
AgriTrend Analytics - Utility: Data & PDF Report Exporting
Generates in-memory CSV downloads and enterprise PDF analytical reports using ReportLab.
"""

import io
from datetime import datetime
from typing import Dict, List, Any, Optional
import pandas as pd

# ReportLab imports
try:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, HRFlowable, KeepTogether
    )
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False


def export_dataframe_to_csv(df: pd.DataFrame) -> bytes:
    """Exports any Pandas DataFrame to UTF-8 encoded CSV bytes for download."""
    if df is None or df.empty:
        return b""
    return df.to_csv(index=False).encode("utf-8")


def generate_comprehensive_pdf_report(
    summary_stats: Dict[str, Any],
    trend_df: Optional[pd.DataFrame] = None,
    seasonal_summary: Optional[Dict[str, Any]] = None,
    clustering_df: Optional[pd.DataFrame] = None,
    forecasting_metrics_df: Optional[pd.DataFrame] = None,
    forecast_predictions_df: Optional[pd.DataFrame] = None,
    commodity_name: str = "Multi-Commodity Market Selection"
) -> bytes:
    """
    Builds a multi-page PDF analytical data mining report.
    Includes Executive Summary, ETL Metrics, Trends, Clustering, and Forecasting.
    """
    if not REPORTLAB_AVAILABLE:
        return b""

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    # Custom Palette Colors
    c_primary = colors.HexColor("#1B4332")
    c_secondary = colors.HexColor("#2D6A4F")
    c_accent = colors.HexColor("#52B788")
    c_light_bg = colors.HexColor("#F8FAF8")
    c_charcoal = colors.HexColor("#1E293B")
    c_muted = colors.HexColor("#64748B")

    # Custom Typography Styles
    title_style = ParagraphStyle(
        "DocTitle",
        parent=styles["Heading1"],
        fontName="Helvetica-Bold",
        fontSize=20,
        leading=24,
        textColor=c_primary,
        spaceAfter=4
    )
    subtitle_style = ParagraphStyle(
        "DocSubtitle",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=11,
        leading=14,
        textColor=c_secondary,
        spaceAfter=12
    )
    section_heading = ParagraphStyle(
        "SectionHeading",
        parent=styles["Heading2"],
        fontName="Helvetica-Bold",
        fontSize=13,
        leading=16,
        textColor=c_primary,
        spaceBefore=12,
        spaceAfter=6
    )
    body_style = ParagraphStyle(
        "DocBody",
        parent=styles["Normal"],
        fontName="Helvetica",
        fontSize=9,
        leading=12,
        textColor=c_charcoal
    )
    meta_style = ParagraphStyle(
        "MetaText",
        parent=styles["Normal"],
        fontName="Helvetica-Oblique",
        fontSize=8,
        leading=10,
        textColor=c_muted
    )

    story = []

    # 1. Header Banner
    story.append(Paragraph("AgriTrend Analytics", title_style))
    story.append(Paragraph("Agricultural Commodity Price Trend Mining & Forecasting Report", subtitle_style))
    story.append(Paragraph(
        f"<b>Scope:</b> {commodity_name} &nbsp;|&nbsp; "
        f"<b>Generated:</b> {datetime.now().strftime('%d %B %Y, %I:%M %p')} &nbsp;|&nbsp; "
        f"<b>Academic Level:</b> Third-Year B.Tech Information Technology",
        meta_style
    ))
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=2, color=c_accent, spaceBefore=4, spaceAfter=14))

    # 2. Executive Summary & Warehouse Health
    story.append(Paragraph("1. Executive Summary & Warehouse Overview", section_heading))
    
    exec_data = [
        ["Total Warehouse Records", f"{summary_stats.get('total_records', 0):,}", "Active Commodities", str(summary_stats.get('total_commodities', 0))],
        ["Monitored Mandis / Markets", str(summary_stats.get('total_markets', 0)), "States Represented", str(summary_stats.get('total_states', 0))],
        ["Average Modal Price", f"₹ {summary_stats.get('avg_modal_price', 0):,.2f}/qtl", "Temporal Span", f"{summary_stats.get('date_range', ('N/A', 'N/A'))[0]} to {summary_stats.get('date_range', ('N/A', 'N/A'))[1]}"]
    ]
    exec_table = Table(exec_data, colWidths=[150, 115, 150, 115])
    exec_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), c_light_bg),
        ("TEXTCOLOR", (0, 0), (-1, -1), c_charcoal),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTNAME", (2, 0), (2, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(exec_table)
    story.append(Spacer(1, 14))

    # 3. Commodity Price Trend Summary
    if trend_df is not None and not trend_df.empty:
        story.append(Paragraph("2. Commodity Price Summary & Volatility Statistics", section_heading))
        t_headers = ["Commodity", "Avg Price (₹)", "Min (₹)", "Max (₹)", "Spread (₹)", "Volatility (CV %)"]
        t_rows = [t_headers]
        for _, r in trend_df.head(8).iterrows():
            t_rows.append([
                str(r.get("Commodity", "")),
                f"₹{r.get('Avg_Price', 0):,.0f}",
                f"₹{r.get('Min_Observed', r.get('Min_Price', 0)):,.0f}",
                f"₹{r.get('Max_Observed', r.get('Max_Price', 0)):,.0f}",
                f"₹{r.get('Spread', 0):,.0f}",
                f"{r.get('Volatility_CV', 0):.1f}%"
            ])
        t_table = Table(t_rows, colWidths=[110, 85, 80, 80, 85, 90])
        t_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), c_secondary),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, c_light_bg]),
            ("ALIGN", (1, 0), (-1, -1), "RIGHT"),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(t_table)
        story.append(Spacer(1, 14))

    # 4. Seasonal Insights
    if seasonal_summary:
        story.append(Paragraph("3. Seasonal Pattern Mining & Agro-Climatic Insights", section_heading))
        s_text = (
            f"<b>Seasonality Assessment:</b> {seasonal_summary.get('strength', 'N/A')}<br/>"
            f"<b>Interpretation:</b> {seasonal_summary.get('interpretation', 'N/A')}<br/>"
            f"<b>Historical Peak Month:</b> {seasonal_summary.get('peak_month', 'N/A')} "
            f"(Avg: ₹{seasonal_summary.get('peak_avg_price', 0):,.0f}/qtl) &nbsp;|&nbsp; "
            f"<b>Historical Trough Month:</b> {seasonal_summary.get('trough_month', 'N/A')} "
            f"(Avg: ₹{seasonal_summary.get('trough_avg_price', 0):,.0f}/qtl)"
        )
        story.append(Paragraph(s_text, body_style))
        story.append(Spacer(1, 14))

    # 5. K-Means Clustering Results
    if clustering_df is not None and not clustering_df.empty:
        story.append(Paragraph("4. Price Pattern Mining (K-Means Clustering Analysis)", section_heading))
        c_headers = ["Cluster ID", "Behavioral Label", "Count", "Commodities Included", "Avg Price (₹)", "CV (%)"]
        c_rows = [c_headers]
        for _, r in clustering_df.iterrows():
            c_rows.append([
                f"Cluster {r.get('Cluster_ID', '')}",
                str(r.get("Short_Tag", r.get("Behavior_Label", ""))),
                str(r.get("Commodity_Count", "")),
                str(r.get("Commodities", ""))[:32] + ("..." if len(str(r.get("Commodities", ""))) > 32 else ""),
                f"₹{r.get('Avg_Cluster_Price', 0):,.0f}",
                f"{r.get('Avg_Volatility_CV', 0):.1f}%"
            ])
        c_table = Table(c_rows, colWidths=[65, 110, 45, 150, 80, 80])
        c_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), c_primary),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, c_light_bg]),
            ("ALIGN", (2, 0), (2, -1), "CENTER"),
            ("ALIGN", (4, 0), (-1, -1), "RIGHT"),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(c_table)
        story.append(Spacer(1, 14))

    # 6. Forecasting & Model Evaluation
    if forecasting_metrics_df is not None and not forecasting_metrics_df.empty:
        story.append(Paragraph("5. Price Forecasting & Model Evaluation Metrics", section_heading))
        m_headers = list(forecasting_metrics_df.columns)
        m_rows = [m_headers]
        for _, r in forecasting_metrics_df.iterrows():
            m_rows.append([str(r[c]) for c in m_headers])
        m_table = Table(m_rows, colWidths=[130, 90, 90, 80, 70, 70][:len(m_headers)])
        m_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), c_secondary),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#E2E8F0")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, c_light_bg]),
            ("PADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(m_table)
        story.append(Spacer(1, 10))

    if forecast_predictions_df is not None and not forecast_predictions_df.empty:
        story.append(Paragraph("Future Price Forecast Table (Out-of-Sample Projections)", body_style))
        story.append(Spacer(1, 4))
        p_headers = ["Date", "Forecast Price (₹)", "95% CI Lower (₹)", "95% CI Upper (₹)", "Model"]
        p_rows = [p_headers]
        for _, r in forecast_predictions_df.head(10).iterrows():
            dt_str = pd.to_datetime(r["Date"]).strftime("%d-%b-%Y") if pd.notna(r.get("Date")) else "N/A"
            p_rows.append([
                dt_str,
                f"₹ {r.get('Forecast_Price', 0):,.2f}",
                f"₹ {r.get('CI_Lower_95', 0):,.2f}",
                f"₹ {r.get('CI_Upper_95', 0):,.2f}",
                str(r.get("Model", ""))
            ])
        p_table = Table(p_rows, colWidths=[90, 110, 110, 110, 110])
        p_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 7.5),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#CBD5E1")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, c_light_bg]),
            ("ALIGN", (1, 0), (3, -1), "RIGHT"),
            ("PADDING", (0, 0), (-1, -1), 3),
        ]))
        story.append(p_table)

    story.append(Spacer(1, 16))
    story.append(HRFlowable(width="100%", thickness=1, color=colors.HexColor("#CBD5E1"), spaceBefore=4, spaceAfter=8))
    story.append(Paragraph(
        "<b>Academic Project Disclaimer:</b> This report was automatically generated by AgriTrend Analytics, "
        "a Data Mining academic system. Predictions are generated via mathematical time-series modeling (ARIMA) "
        "and supervised feature regression. Actual market prices may fluctuate due to real-time weather and geopolitical shocks.",
        meta_style
    ))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
