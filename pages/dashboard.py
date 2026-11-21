"""
AgriTrend Analytics - Page: Executive Dashboard Overview
High-level market intelligence summary with dynamic KPIs, trend snapshots,
and multi-commodity analytics.
"""

import streamlit as st
import pandas as pd
from typing import Dict, Any

try:
    from database.database import get_warehouse_stats, query_prices, get_filter_options
    from modules.price_trend_analysis import PriceTrendAnalyzer
    from modules.seasonal_analysis import SeasonalPriceAnalyzer
    from modules.price_pattern_mining import CommodityPriceClusterMiner
    from modules.forecasting import CommodityPriceForecaster
    from utils.charts import (
        plot_daily_price_trend, plot_commodity_comparison, plot_monthly_trend_bar,
        plot_seasonal_distribution_box, plot_kmeans_clusters_2d, plot_forecasting_results
    )
    from utils.helpers import format_rupees, format_number, format_percentage, render_badge
except ImportError:
    from AgriTrend_Analytics.database.database import get_warehouse_stats, query_prices, get_filter_options
    from AgriTrend_Analytics.modules.price_trend_analysis import PriceTrendAnalyzer
    from AgriTrend_Analytics.modules.seasonal_analysis import SeasonalPriceAnalyzer
    from AgriTrend_Analytics.modules.price_pattern_mining import CommodityPriceClusterMiner
    from AgriTrend_Analytics.modules.forecasting import CommodityPriceForecaster
    from AgriTrend_Analytics.utils.charts import (
        plot_daily_price_trend, plot_commodity_comparison, plot_monthly_trend_bar,
        plot_seasonal_distribution_box, plot_kmeans_clusters_2d, plot_forecasting_results
    )
    from AgriTrend_Analytics.utils.helpers import format_rupees, format_number, format_percentage, render_badge


def render_dashboard_page():
    """Renders the central executive market overview dashboard."""
    stats = get_warehouse_stats()

    if not stats["is_populated"]:
        st.warning(
            "⚠️ **Warehouse is currently empty.** Please navigate to **Module 1: Data Collection & ETL** "
            "to load the AGMARKNET dataset and populate the database."
        )
        if st.button("🚀 Go to Module 1: Data Collection & ETL"):
            st.session_state["nav_selection"] = "Module 1: Data Collection & ETL"
            st.rerun()
        return

    # Global KPI Row
    st.markdown("### 🌾 Agricultural Market Overview")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Total Price Records", f"{stats['total_records']:,}", help="Clean price observations stored in SQLite warehouse")
    with col2:
        st.metric("Monitored Commodities", str(stats["total_commodities"]), help="Active crops tracked across mandis")
    with col3:
        st.metric("Wholesale Mandis", str(stats["total_markets"]), help="Regulated agricultural produce markets")
    with col4:
        st.metric("Avg Modal Price", f"₹ {stats['avg_modal_price']:,.0f}/qtl", help="Weighted average modal trading price")
    with col5:
        start_d, end_d = stats["date_range"]
        st.metric("Date Span", f"{start_d[:7]} to {end_d[:7]}", help="Historical observation time horizon")

    st.markdown("---")

    # Interactive Filter Toolbar
    filter_opts = get_filter_options()
    all_commodities = filter_opts["commodities"]
    all_states = filter_opts["states"]

    f_col1, f_col2, f_col3 = st.columns([2, 2, 2])
    with f_col1:
        selected_commodity = st.selectbox(
            "Focus Commodity:",
            ["All Commodities"] + all_commodities,
            index=1 if len(all_commodities) > 0 else 0
        )
    with f_col2:
        selected_state = st.selectbox(
            "State Filter:",
            ["All States"] + all_states,
            index=0
        )
    with f_col3:
        price_metric = st.selectbox("Display Metric:", ["Modal Price", "Min Price", "Max Price"])

    # Query warehouse data: both multi-commodity base and targeted crop
    state_filter = None if selected_state == "All States" else [selected_state]
    df_all = query_prices(states=state_filter)

    if df_all.empty:
        st.info("No records matched the selected filters. Please adjust your criteria.")
        return

    target_comm = selected_commodity if selected_commodity != "All Commodities" else all_commodities[0]
    df_comm = df_all[df_all["Commodity"] == target_comm] if not df_all.empty else df_all

    analyzer_comm = PriceTrendAnalyzer(df_comm)
    analyzer_all = PriceTrendAnalyzer(df_all)

    # Top Visual Analytics Grid (2 Columns)
    c_left, c_right = st.columns([3, 2])

    with c_left:
        daily_df = analyzer_comm.get_daily_trend(commodity=target_comm)
        fig_daily = plot_daily_price_trend(daily_df, target_comm)
        st.plotly_chart(fig_daily, use_container_width=True)

    with c_right:
        # Cross-commodity comparison across entire market
        comp_df = analyzer_all.get_commodity_comparison(top_n=6)
        fig_comp = plot_commodity_comparison(comp_df)
        st.plotly_chart(fig_comp, use_container_width=True)

    # Middle Analytics Row
    m_left, m_right = st.columns(2)

    with m_left:
        # Monthly Average Progression
        monthly_df = analyzer_comm.get_monthly_average_prices(commodity=target_comm)
        fig_monthly = plot_monthly_trend_bar(monthly_df, target_comm)
        st.plotly_chart(fig_monthly, use_container_width=True)

    with m_right:
        # Seasonal Distribution
        fig_season = plot_seasonal_distribution_box(df_comm, target_comm)
        st.plotly_chart(fig_season, use_container_width=True)

    # Bottom Row: K-Means Clustering Preview & Quick Forecasting Snapshot
    b_left, b_right = st.columns(2)

    with b_left:
        st.markdown("#### 🔬 Price Pattern Mining Snapshot")
        cluster_miner = CommodityPriceClusterMiner(df_all)
        cluster_res = cluster_miner.perform_clustering(n_clusters=3)
        fig_clusters = plot_kmeans_clusters_2d(cluster_res["features_df"])
        st.plotly_chart(fig_clusters, use_container_width=True)

    with b_right:
        st.markdown(f"#### 🔮 15-Day Price Forecast Preview ({target_comm})")
        forecaster = CommodityPriceForecaster(df_comm, commodity=target_comm)
        forecast_res = forecaster.forecast_linear_regression(horizon_days=15)
        if forecast_res.get("success"):
            fig_fc = plot_forecasting_results(
                historical_df=forecaster.df,
                future_df=forecast_res["future_forecast"],
                test_comp_df=forecast_res["test_comparison"],
                commodity_name=target_comm,
                model_name="Linear Regression"
            )
            st.plotly_chart(fig_fc, use_container_width=True)
            
            # Key metric callouts
            m = forecast_res["metrics"]
            st.caption(f"**Validation Performance:** MAE: ₹{m['MAE']}/qtl | RMSE: ₹{m['RMSE']}/qtl | MAPE: {m['MAPE']}% | R²: {m['R2']}")
        else:
            st.info(forecast_res.get("error", "Forecast preview unavailable for this selection."))
