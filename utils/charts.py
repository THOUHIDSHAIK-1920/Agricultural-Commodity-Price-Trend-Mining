"""
AgriTrend Analytics - Utility: Interactive Plotly Visualizations
Custom high-end Plotly charts styled to the deep forest green and emerald agricultural theme.
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional

try:
    from config import THEME_COLORS, CHART_COLOR_SEQUENCE
except ImportError:
    from AgriTrend_Analytics.config import THEME_COLORS, CHART_COLOR_SEQUENCE


def apply_chart_theme(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    """Applies clean enterprise typography, subtle gridlines, and brand margins."""
    fig.update_layout(
        title={
            "text": title,
            "y": 0.95,
            "x": 0.02,
            "xanchor": "left",
            "yanchor": "top",
            "font": {"family": "Plus Jakarta Sans, sans-serif", "size": 16, "color": THEME_COLORS["primary"]}
        },
        height=height,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FAFCFA",
        font={"family": "Plus Jakarta Sans, sans-serif", "size": 12, "color": THEME_COLORS["charcoal"]},
        margin={"l": 50, "r": 30, "t": 60, "b": 40},
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1.0,
            "font": {"size": 11}
        },
        xaxis={
            "gridcolor": "#E9EFEA",
            "showline": True,
            "linecolor": "#CBD5E1",
            "tickfont": {"size": 11}
        },
        yaxis={
            "gridcolor": "#E9EFEA",
            "showline": True,
            "linecolor": "#CBD5E1",
            "tickprefix": "₹",
            "tickfont": {"size": 11}
        }
    )
    return fig


def plot_daily_price_trend(daily_df: pd.DataFrame, commodity_name: str) -> go.Figure:
    """Creates interactive historical daily price trends with Min, Max, Modal and MAs."""
    fig = go.Figure()

    if daily_df.empty:
        return apply_chart_theme(fig, "No Historical Data Available")

    # Min-Max shaded envelope
    fig.add_trace(go.Scatter(
        x=daily_df["Arrival_Date"],
        y=daily_df["Max_Price"],
        mode="lines",
        line={"width": 0},
        showlegend=False,
        hoverinfo="skip"
    ))
    fig.add_trace(go.Scatter(
        x=daily_df["Arrival_Date"],
        y=daily_df["Min_Price"],
        mode="lines",
        line={"width": 0},
        fill="tonexty",
        fillcolor="rgba(82, 183, 136, 0.15)",
        name="Price Range (Min - Max)",
        hoverinfo="skip"
    ))

    # Modal Price Line
    fig.add_trace(go.Scatter(
        x=daily_df["Arrival_Date"],
        y=daily_df["Modal_Price"],
        mode="lines",
        name="Modal Price (₹/qtl)",
        line={"color": THEME_COLORS["primary"], "width": 2.5}
    ))

    # 7-day Moving Average
    if "MA_7" in daily_df.columns:
        fig.add_trace(go.Scatter(
            x=daily_df["Arrival_Date"],
            y=daily_df["MA_7"],
            mode="lines",
            name="7-Day MA",
            line={"color": THEME_COLORS["highlight"], "width": 1.8, "dash": "dot"}
        ))

    # 30-day Moving Average
    if "MA_30" in daily_df.columns:
        fig.add_trace(go.Scatter(
            x=daily_df["Arrival_Date"],
            y=daily_df["MA_30"],
            mode="lines",
            name="30-Day MA",
            line={"color": THEME_COLORS["warning"], "width": 2, "dash": "dash"}
        ))

    fig = apply_chart_theme(fig, f"Daily Price Movement & Moving Averages: {commodity_name}")
    # Add Range Selector Buttons
    fig.update_xaxes(
        rangeselector={
            "buttons": [
                {"count": 1, "label": "1M", "step": "month", "stepmode": "backward"},
                {"count": 3, "label": "3M", "step": "month", "stepmode": "backward"},
                {"count": 6, "label": "6M", "step": "month", "stepmode": "backward"},
                {"count": 1, "label": "1Y", "step": "year", "stepmode": "backward"},
                {"step": "all", "label": "All"}
            ]
        }
    )
    return fig


def plot_commodity_comparison(comp_df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing average modal prices and price volatility across commodities."""
    if comp_df.empty:
        return apply_chart_theme(go.Figure(), "No Commodities to Compare")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=comp_df["Commodity"],
        y=comp_df["Avg_Price"],
        name="Average Modal Price (₹/qtl)",
        marker_color=THEME_COLORS["secondary"],
        text=[f"₹{v:,.0f}" for v in comp_df["Avg_Price"]],
        textposition="outside"
    ))

    fig = apply_chart_theme(fig, "Cross-Commodity Average Modal Price Comparison")
    return fig


def plot_monthly_trend_bar(monthly_df: pd.DataFrame, commodity_name: str) -> go.Figure:
    """Monthly average prices bar chart with MoM growth percentage indicator."""
    if monthly_df.empty:
        return apply_chart_theme(go.Figure(), "No Monthly Data Available")

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=monthly_df["Period"],
        y=monthly_df["Avg_Modal"],
        name="Monthly Avg Price (₹/qtl)",
        marker_color=THEME_COLORS["accent"]
    ))

    fig = apply_chart_theme(fig, f"Monthly Average Price Progression: {commodity_name}")
    fig.update_xaxes(tickangle=-45)
    return fig


def plot_seasonal_distribution_box(df: pd.DataFrame, commodity_name: str) -> go.Figure:
    """Boxplot displaying price distribution across Indian agricultural seasons."""
    if df.empty:
        return apply_chart_theme(go.Figure(), "No Seasonal Data Available")

    fig = px.box(
        df,
        x="Season",
        y="Modal_Price",
        color="Season",
        color_discrete_sequence=[THEME_COLORS["secondary"], THEME_COLORS["highlight"], THEME_COLORS["warning"]],
        points="outliers"
    )
    fig = apply_chart_theme(fig, f"Seasonal Price Dispersion (Kharif / Rabi / Zaid): {commodity_name}")
    return fig


def plot_monthly_heatmap(heatmap_df: pd.DataFrame, commodity_name: str) -> go.Figure:
    """2D calendar heatmap of Year vs Month average modal prices."""
    if heatmap_df.empty:
        return apply_chart_theme(go.Figure(), "Insufficient Data for Heatmap")

    fig = go.Figure(data=go.Heatmap(
        z=heatmap_df.values,
        x=list(heatmap_df.columns),
        y=list(heatmap_df.index),
        colorscale="Greens",
        colorbar={"title": "₹/qtl", "tickprefix": "₹"},
        hoverongaps=False
    ))
    fig = apply_chart_theme(fig, f"Month-Wise Average Price Heatmap (Year vs Month): {commodity_name}")
    fig.update_yaxes(tickprefix="")
    return fig


def plot_kmeans_clusters_2d(features_df: pd.DataFrame) -> go.Figure:
    """Interactive 2D PCA scatter plot showing commodity clusters."""
    if features_df.empty or "PCA1" not in features_df.columns:
        return apply_chart_theme(go.Figure(), "Clustering Data Unavailable")

    fig = px.scatter(
        features_df,
        x="PCA1",
        y="PCA2",
        color="Cluster_Name",
        hover_name="Commodity",
        hover_data=["avg_price", "volatility_cv", "price_spread"],
        color_discrete_sequence=CHART_COLOR_SEQUENCE,
        text="Commodity"
    )
    fig.update_traces(
        marker={"size": 16, "line": {"width": 2, "color": "#FFFFFF"}},
        textposition="top center",
        textfont={"size": 11, "family": "Plus Jakarta Sans"}
    )
    fig = apply_chart_theme(fig, "K-Means Commodity Price Pattern Clusters (PCA Projections)", height=480)
    fig.update_xaxes(title="Principal Component 1", tickprefix="")
    fig.update_yaxes(title="Principal Component 2", tickprefix="")
    return fig


def plot_elbow_curve(k_vals: List[int], inertias: List[float], silhouettes: List[float]) -> go.Figure:
    """Dual-axis plot showing Elbow Method (Inertia) and Silhouette Scores."""
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=k_vals,
        y=inertias,
        mode="lines+markers",
        name="Inertia (Elbow Criterion)",
        line={"color": THEME_COLORS["primary"], "width": 2.5},
        marker={"size": 8}
    ))

    fig = apply_chart_theme(fig, "Optimal Cluster Evaluation (Elbow Method)", height=350)
    fig.update_xaxes(title="Number of Clusters (k)", tickmode="linear", dtick=1, tickprefix="")
    fig.update_yaxes(title="Sum of Squared Errors (Inertia)", tickprefix="")
    return fig


def plot_forecasting_results(
    historical_df: pd.DataFrame,
    future_df: pd.DataFrame,
    test_comp_df: Optional[pd.DataFrame],
    commodity_name: str,
    model_name: str
) -> go.Figure:
    """
    Combined visualization showing:
    - Historical actual prices
    - Out-of-sample test actuals vs predicted (validation)
    - Future horizon forecast with 95% Confidence Interval band
    """
    fig = go.Figure()

    # Historical Price Line
    if not historical_df.empty:
        # Show last 120 days of historical for clear view
        recent_hist = historical_df.tail(120)
        fig.add_trace(go.Scatter(
            x=recent_hist["Arrival_Date"],
            y=recent_hist["Modal_Price"],
            mode="lines",
            name="Historical Actual Price",
            line={"color": THEME_COLORS["charcoal"], "width": 2}
        ))

    # Test Validation Actual vs Predicted (if available)
    if test_comp_df is not None and not test_comp_df.empty:
        pred_col = [c for c in test_comp_df.columns if "pred" in c.lower()][0]
        fig.add_trace(go.Scatter(
            x=test_comp_df["Date"],
            y=test_comp_df[pred_col],
            mode="lines",
            name="Test Validation Predicted",
            line={"color": THEME_COLORS["warning"], "width": 2, "dash": "dot"}
        ))

    # Future Out-of-sample Forecast
    if not future_df.empty:
        # Connect last historical date to first forecast date
        if not historical_df.empty:
            last_hist_row = historical_df.iloc[-1]
            future_plot_df = pd.concat([
                pd.DataFrame({
                    "Date": [last_hist_row["Arrival_Date"]],
                    "Forecast_Price": [last_hist_row["Modal_Price"]],
                    "CI_Lower_95": [last_hist_row["Modal_Price"]],
                    "CI_Upper_95": [last_hist_row["Modal_Price"]]
                }),
                future_df
            ], ignore_index=True)
        else:
            future_plot_df = future_df

        # Shaded Confidence Interval Band
        if "CI_Lower_95" in future_plot_df.columns and "CI_Upper_95" in future_plot_df.columns:
            fig.add_trace(go.Scatter(
                x=future_plot_df["Date"],
                y=future_plot_df["CI_Upper_95"],
                mode="lines",
                line={"width": 0},
                showlegend=False,
                hoverinfo="skip"
            ))
            fig.add_trace(go.Scatter(
                x=future_plot_df["Date"],
                y=future_plot_df["CI_Lower_95"],
                mode="lines",
                line={"width": 0},
                fill="tonexty",
                fillcolor="rgba(45, 106, 79, 0.20)",
                name="95% Confidence Interval",
                hoverinfo="skip"
            ))

        # Predicted Future Price Line
        fig.add_trace(go.Scatter(
            x=future_plot_df["Date"],
            y=future_plot_df["Forecast_Price"],
            mode="lines+markers",
            name=f"Future Forecast ({model_name})",
            line={"color": THEME_COLORS["secondary"], "width": 3},
            marker={"size": 6, "color": THEME_COLORS["secondary"]}
        ))

    fig = apply_chart_theme(fig, f"Price Forecast & Confidence Intervals: {commodity_name} ({model_name})")
    return fig
