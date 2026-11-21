"""
AgriTrend Analytics - Page: Module 2 - Commodity Price Trend and Pattern Analysis
Integrates:
1. Historical Price Trend Analysis (Daily, Monthly, Yearly, Market Comparison)
2. Seasonal Analysis (Kharif, Rabi, Zaid, Heatmaps, ANOVA Significance Test)
3. Price Pattern Mining (K-Means Clustering, PCA 2D Projections, Dynamic Interpretation)
"""

import streamlit as st
import pandas as pd
from typing import Dict, Any

try:
    from database.database import query_prices, get_filter_options
    from modules.price_trend_analysis import PriceTrendAnalyzer
    from modules.seasonal_analysis import SeasonalPriceAnalyzer
    from modules.price_pattern_mining import CommodityPriceClusterMiner
    from utils.charts import (
        plot_daily_price_trend, plot_commodity_comparison, plot_monthly_trend_bar,
        plot_seasonal_distribution_box, plot_monthly_heatmap, plot_kmeans_clusters_2d,
        plot_elbow_curve
    )
    from utils.helpers import format_rupees, format_percentage, format_number
except ImportError:
    from AgriTrend_Analytics.database.database import query_prices, get_filter_options
    from AgriTrend_Analytics.modules.price_trend_analysis import PriceTrendAnalyzer
    from AgriTrend_Analytics.modules.seasonal_analysis import SeasonalPriceAnalyzer
    from AgriTrend_Analytics.modules.price_pattern_mining import CommodityPriceClusterMiner
    from AgriTrend_Analytics.utils.charts import (
        plot_daily_price_trend, plot_commodity_comparison, plot_monthly_trend_bar,
        plot_seasonal_distribution_box, plot_monthly_heatmap, plot_kmeans_clusters_2d,
        plot_elbow_curve
    )
    from AgriTrend_Analytics.utils.helpers import format_rupees, format_percentage, format_number


def render_module2_page():
    """Renders Module 2: Trend, Seasonal, and K-Means Pattern Mining."""
    st.markdown("## 📈 MODULE 2: COMMODITY PRICE TREND AND PATTERN ANALYSIS")
    st.markdown(
        "Explore historical price trajectories, uncover agro-climatic seasonal cycles, "
        "and discover behavioral commodity clusters using unsupervised machine learning."
    )

    # Filter Toolbar
    opts = get_filter_options()
    if not opts["commodities"]:
        st.warning("⚠️ No commodity data found in warehouse. Please load data in Module 1 first.")
        return

    f_col1, f_col2, f_col3 = st.columns([2, 2, 2])
    with f_col1:
        selected_commodity = st.selectbox("Selected Commodity:", opts["commodities"], index=0)
    with f_col2:
        selected_state = st.selectbox("State Filter:", ["All States"] + opts["states"], index=0)
    with f_col3:
        selected_market = st.selectbox("Market / Mandi Filter:", ["All Markets"] + opts["markets"], index=0)

    # Fetch data
    s_filter = None if selected_state == "All States" else [selected_state]
    m_filter = None if selected_market == "All Markets" else [selected_market]
    df_all = query_prices(states=s_filter, markets=m_filter)
    df_comm = df_all[df_all["Commodity"] == selected_commodity] if not df_all.empty else pd.DataFrame()

    if df_all.empty:
        st.info("No records found for current filter selection.")
        return

    tab_trend, tab_seasonal, tab_kmeans = st.tabs([
        "📊 1. Historical Price Trend Analysis",
        "🌱 2. Seasonal & Calendar Analysis",
        "🔬 3. Price Pattern Mining (K-Means)"
    ])

    # =========================================================================
    # TAB 1: HISTORICAL PRICE TREND ANALYSIS
    # =========================================================================
    with tab_trend:
        st.markdown(f"### 📊 Historical Price Trends: **{selected_commodity}**")

        analyzer = PriceTrendAnalyzer(df_comm)
        summary = analyzer.calculate_summary_metrics()

        # Summary KPIs
        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            st.metric("Avg Modal Price", f"₹ {summary['avg_modal']:,.2f}/qtl")
        with k2:
            st.metric("Min Floor Price", f"₹ {summary['min_price']:,.0f}/qtl")
        with k3:
            st.metric("Max Ceiling Price", f"₹ {summary['max_price']:,.0f}/qtl")
        with k4:
            st.metric("Price Volatility (CV)", f"{summary['volatility_cv']}%", help="Coefficient of Variation (Std / Mean)")
        with k5:
            st.metric("Net Horizon Change", format_percentage(summary["overall_change_pct"]))

        # Daily Trend Chart
        daily_df = analyzer.get_daily_trend(selected_commodity)
        if not daily_df.empty:
            fig_daily = plot_daily_price_trend(daily_df, selected_commodity)
            st.plotly_chart(fig_daily, use_container_width=True)

        st.markdown("---")

        # Monthly & Yearly Tables
        t_left, t_right = st.columns(2)

        with t_left:
            st.markdown("#### 📅 Monthly Average Prices & MoM Trends")
            monthly_df = analyzer.get_monthly_average_prices(selected_commodity)
            if not monthly_df.empty:
                st.dataframe(
                    monthly_df[["Period", "Avg_Modal", "Min_Price", "Max_Price", "MoM_Change_Pct"]].rename(
                        columns={
                            "Avg_Modal": "Avg Price (₹)",
                            "Min_Price": "Min (₹)",
                            "Max_Price": "Max (₹)",
                            "MoM_Change_Pct": "MoM Growth (%)"
                        }
                    ),
                    use_container_width=True
                )

        with t_right:
            st.markdown("#### 📆 Annual Price Summary & YoY Trends")
            yearly_df = analyzer.get_yearly_average_prices(selected_commodity)
            if not yearly_df.empty:
                st.dataframe(
                    yearly_df[["Year", "Avg_Modal", "Min_Price", "Max_Price", "YoY_Change_Pct"]].rename(
                        columns={
                            "Avg_Modal": "Annual Avg (₹)",
                            "Min_Price": "Min (₹)",
                            "Max_Price": "Max (₹)",
                            "YoY_Change_Pct": "YoY Growth (%)"
                        }
                    ),
                    use_container_width=True
                )

        st.markdown("---")
        st.markdown(f"#### 🏛️ Cross-Market Mandi Comparison for **{selected_commodity}**")
        all_analyzer = PriceTrendAnalyzer(df_all)
        mandi_comp_df = all_analyzer.get_market_comparison(selected_commodity)
        if not mandi_comp_df.empty:
            st.dataframe(mandi_comp_df, use_container_width=True)
        else:
            st.caption("No cross-mandi records available.")

    # =========================================================================
    # TAB 2: SEASONAL & CALENDAR ANALYSIS
    # =========================================================================
    with tab_seasonal:
        st.markdown(f"### 🌱 Agro-Climatic Seasonal Analysis: **{selected_commodity}**")
        st.caption("Investigates price patterns across Kharif (Monsoon), Rabi (Winter), and Zaid (Summer) crop cycles.")

        seasonal_analyzer = SeasonalPriceAnalyzer(df_comm)
        season_eval = seasonal_analyzer.evaluate_seasonality_strength(selected_commodity)

        # Statistical ANOVA Seasonality Card
        st.markdown(
            f"""
            <div class="alert-box {'alert-info' if season_eval['has_seasonality'] else 'alert-warning'}">
                <div>
                    <b>Statistical Seasonality Assessment: {season_eval['strength']}</b> (ANOVA F = {season_eval['f_statistic']}, p = {season_eval['p_value']})<br/>
                    {season_eval['interpretation']}
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        s_col1, s_col2, s_col3 = st.columns(3)
        with s_col1:
            st.metric("Historical Peak Month", f"{season_eval['peak_month']} (₹ {season_eval['peak_avg_price']:,.0f})")
        with s_col2:
            st.metric("Historical Trough Month", f"{season_eval['trough_month']} (₹ {season_eval['trough_avg_price']:,.0f})")
        with s_col3:
            st.metric("Peak-Trough Price Swing", f"{season_eval['price_spread_pct']}%")

        # Seasonal Visualizations Row
        sv_left, sv_right = st.columns(2)

        with sv_left:
            # Boxplot distribution by Season
            fig_box = plot_seasonal_distribution_box(df_comm, selected_commodity)
            st.plotly_chart(fig_box, use_container_width=True)

        with sv_right:
            # Heatmap Year vs Month
            heatmap_matrix = seasonal_analyzer.get_monthly_heatmap_matrix(selected_commodity)
            fig_heat = plot_monthly_heatmap(heatmap_matrix, selected_commodity)
            st.plotly_chart(fig_heat, use_container_width=True)

        st.markdown("---")
        st.markdown("#### 🌾 Indian Agricultural Seasons Breakdown")
        season_table = seasonal_analyzer.get_seasonal_crops_comparison(selected_commodity)
        if not season_table.empty:
            st.table(season_table)

    # =========================================================================
    # TAB 3: PRICE PATTERN MINING (K-MEANS)
    # =========================================================================
    with tab_kmeans:
        st.markdown("### 🔬 Price Pattern Mining using K-Means Clustering")
        st.markdown(
            "Groups agricultural commodities based on multi-dimensional price behavior features: "
            "**Mean Price, Minimum, Maximum, Price Spread, Standard Deviation, Volatility CV, and Monthly % Change**."
        )

        cluster_miner = CommodityPriceClusterMiner(df_all)
        features_df = cluster_miner.extract_commodity_features()

        if features_df.empty or len(features_df) < 2:
            st.warning("⚠️ At least 2 commodities are required to perform clustering. Please ensure multi-commodity data is loaded.")
            return

        with st.expander("📋 View Extracted Commodity Feature Matrix (Before Standardization)", expanded=False):
            st.dataframe(features_df, use_container_width=True)

        # Elbow and Silhouette evaluation
        k_eval = cluster_miner.calculate_elbow_and_silhouette(max_k=min(6, len(features_df) - 1))

        # Clustering Configuration
        cfg_col1, cfg_col2 = st.columns([2, 3])
        with cfg_col1:
            n_clusters = st.slider(
                "Select Number of Clusters (k):",
                min_value=2,
                max_value=min(5, len(features_df)),
                value=min(3, len(features_df)),
                help="Optimal k determined via Elbow Method and Silhouette Analysis"
            )
            run_btn = st.button("🚀 Re-Run K-Means Clustering", type="primary")

        with cfg_col2:
            if k_eval["k_values"]:
                fig_elbow = plot_elbow_curve(k_eval["k_values"], k_eval["inertias"], k_eval["silhouette_scores"])
                st.plotly_chart(fig_elbow, use_container_width=True)

        # Perform Clustering
        cluster_results = cluster_miner.perform_clustering(n_clusters=n_clusters)
        
        # Display Silhouette Score metric
        st.metric(
            "Silhouette Clustering Quality Score",
            f"{cluster_results['silhouette_score']}",
            help="Silhouette Coefficient ranges from -1 to +1. Values > 0.35 indicate robust cluster separation."
        )

        # 2D PCA Projections Chart
        fig_pca = plot_kmeans_clusters_2d(cluster_results["features_df"])
        st.plotly_chart(fig_pca, use_container_width=True)
        st.caption(
            f"**Dimensionality Reduction:** PCA Component 1 explains {cluster_results['explained_variance'][0]}% variance; "
            f"PCA Component 2 explains {cluster_results['explained_variance'][1]}% variance. "
            f"Total Captured: {sum(cluster_results['explained_variance']):.1f}%."
        )

        st.markdown("---")
        st.markdown("#### 🏷️ Dynamic Cluster Characterization & Interpretations")

        stats_df = cluster_results["cluster_stats_df"]
        for _, c_row in stats_df.iterrows():
            st.markdown(
                f"""
                <div class="agri-card" style="margin-bottom: 12px; border-left: 5px solid #2D6A4F;">
                    <div style="font-weight: 700; font-size: 16px; color: #1B4332;">
                        Cluster {c_row['Cluster_ID']}: {c_row['Behavior_Label']}
                    </div>
                    <div style="font-size: 13.5px; color: #334155; margin-top: 6px;">
                        {c_row['Description']}
                    </div>
                    <div style="font-size: 13px; color: #475569; margin-top: 8px;">
                        <b>Assigned Commodities ({c_row['Commodity_Count']}):</b> {c_row['Commodities']} &nbsp;|&nbsp; 
                        <b>Centroid Avg Price:</b> ₹{c_row['Avg_Cluster_Price']:,.0f}/qtl &nbsp;|&nbsp; 
                        <b>Centroid Volatility:</b> {c_row['Avg_Volatility_CV']}%
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Download Cluster Assignments
        st.write("")
        c_csv = cluster_results["features_df"].to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download K-Means Cluster Assignments (CSV)",
            data=c_csv,
            file_name="kmeans_commodity_clusters.csv",
            mime="text/csv"
        )
