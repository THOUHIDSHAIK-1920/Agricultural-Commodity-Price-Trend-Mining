"""
AgriTrend Analytics - Page: Reports & Analytical Exports Center
Allows users to download analytical CSV extracts and generate full-scale multi-page PDF reports.
"""

import streamlit as st
import pandas as pd
from typing import Dict, Any

try:
    from database.database import query_prices, get_warehouse_stats, get_filter_options
    from modules.price_trend_analysis import PriceTrendAnalyzer
    from modules.seasonal_analysis import SeasonalPriceAnalyzer
    from modules.price_pattern_mining import CommodityPriceClusterMiner
    from modules.forecasting import CommodityPriceForecaster
    from utils.export import export_dataframe_to_csv, generate_comprehensive_pdf_report
except ImportError:
    from AgriTrend_Analytics.database.database import query_prices, get_warehouse_stats, get_filter_options
    from AgriTrend_Analytics.modules.price_trend_analysis import PriceTrendAnalyzer
    from AgriTrend_Analytics.modules.seasonal_analysis import SeasonalPriceAnalyzer
    from AgriTrend_Analytics.modules.price_pattern_mining import CommodityPriceClusterMiner
    from AgriTrend_Analytics.modules.forecasting import CommodityPriceForecaster
    from AgriTrend_Analytics.utils.export import export_dataframe_to_csv, generate_comprehensive_pdf_report


def render_reports_page():
    """Renders the comprehensive reports and download manager."""
    st.markdown("## 📑 REPORTS & ANALYTICAL EXPORTS")
    st.markdown(
        "Generate formal academic reports, executive summaries, and raw analytical datasets "
        "covering ETL metrics, trend analyses, seasonal patterns, K-Means clustering, and forecasting."
    )

    stats = get_warehouse_stats()
    if not stats["is_populated"]:
        st.warning("⚠️ Warehouse is empty. Please load and process a dataset in Module 1 before generating reports.")
        return

    opts = get_filter_options()
    selected_comm = st.selectbox(
        "Select Scope / Focal Commodity for Report:",
        ["All Commodities"] + opts["commodities"],
        index=0
    )

    comm_param = None if selected_comm == "All Commodities" else [selected_comm]
    df = query_prices(commodities=comm_param)

    st.markdown("---")
    st.markdown("### 📄 1. Formal PDF Analytical Report")
    st.markdown(
        "Generate an publication-grade multi-page PDF report incorporating Executive Summary, "
        "ETL Audit, Volatility Matrices, Seasonal Inferences, K-Means Clusters, and Model Forecast Tables."
    )

    if st.button("🔨 Compile Comprehensive PDF Report", type="primary", key="btn_compile_pdf"):
        with st.spinner("Compiling analytical models and rendering PDF with ReportLab..."):
            analyzer = PriceTrendAnalyzer(df)
            trend_comp = analyzer.get_commodity_comparison()

            target_comm = selected_comm if selected_comm != "All Commodities" else (opts["commodities"][0] if opts["commodities"] else "Tomato")
            seasonal_analyzer = SeasonalPriceAnalyzer(df[df["Commodity"] == target_comm] if not df.empty else df)
            season_eval = seasonal_analyzer.evaluate_seasonality_strength(target_comm)

            cluster_miner = CommodityPriceClusterMiner(df)
            c_res = cluster_miner.perform_clustering(n_clusters=3)

            forecaster = CommodityPriceForecaster(df, commodity=target_comm)
            comp_forecast = forecaster.compare_models(horizon_days=15)
            fc_table = comp_forecast["metrics_comparison_table"]
            future_fc = comp_forecast["arima"].get("future_forecast", pd.DataFrame())

            pdf_bytes = generate_comprehensive_pdf_report(
                summary_stats=stats,
                trend_df=trend_comp,
                seasonal_summary=season_eval,
                clustering_df=c_res["cluster_stats_df"],
                forecasting_metrics_df=fc_table,
                forecast_predictions_df=future_fc,
                commodity_name=selected_comm
            )

            st.session_state["pdf_report_bytes"] = pdf_bytes
            st.success("✅ PDF Report successfully compiled and ready for download!")

    if "pdf_report_bytes" in st.session_state and st.session_state["pdf_report_bytes"]:
        st.download_button(
            label="📥 Download Formal PDF Report",
            data=st.session_state["pdf_report_bytes"],
            file_name=f"AgriTrend_Analytics_Report_{selected_comm.replace(' ', '_')}.pdf",
            mime="application/pdf"
        )

    st.markdown("---")
    st.markdown("### 📊 2. Analytical CSV Data Exports")
    st.markdown("Download granular data mining tables in standard CSV format for external academic research or spreadsheet verification.")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### A. Warehouse Clean Dataset")
        st.caption("All cleaned and standardized price observations currently in SQLite.")
        csv_warehouse = export_dataframe_to_csv(df)
        st.download_button(
            "📥 Export Cleaned Dataset (CSV)",
            data=csv_warehouse,
            file_name="agritrend_clean_prices.csv",
            mime="text/csv"
        )

        st.markdown("#### B. Historical Price Trend Summary")
        st.caption("Commodity-wise statistics, min/max spreads, and volatility coefficients.")
        analyzer = PriceTrendAnalyzer(df)
        trend_summary_df = analyzer.get_commodity_comparison()
        st.download_button(
            "📥 Export Price Trend Summary (CSV)",
            data=export_dataframe_to_csv(trend_summary_df),
            file_name="agritrend_trend_summary.csv",
            mime="text/csv"
        )

        st.markdown("#### C. Seasonal Patterns Breakdown")
        st.caption("Average prices and distributions across Kharif, Rabi, and Zaid.")
        target_comm = selected_comm if selected_comm != "All Commodities" else opts["commodities"][0]
        s_analyzer = SeasonalPriceAnalyzer(df[df["Commodity"] == target_comm] if not df.empty else df)
        seasonal_df = s_analyzer.get_seasonal_crops_comparison(target_comm)
        st.download_button(
            "📥 Export Seasonal Breakdown (CSV)",
            data=export_dataframe_to_csv(seasonal_df),
            file_name="agritrend_seasonal_analysis.csv",
            mime="text/csv"
        )

    with c2:
        st.markdown("#### D. K-Means Clustering Results")
        st.caption("Extracted multi-dimensional price features and cluster labels.")
        cluster_miner = CommodityPriceClusterMiner(df)
        c_res = cluster_miner.perform_clustering(n_clusters=3)
        st.download_button(
            "📥 Export K-Means Clusters (CSV)",
            data=export_dataframe_to_csv(c_res["features_df"]),
            file_name="agritrend_kmeans_clusters.csv",
            mime="text/csv"
        )

        st.markdown("#### E. ARIMA Forecast Table")
        st.caption("Future 15-day price projections with 95% Confidence Intervals.")
        forecaster = CommodityPriceForecaster(df, commodity=target_comm)
        arima_res = forecaster.forecast_arima(horizon_days=15)
        arima_df = arima_res.get("future_forecast", pd.DataFrame())
        st.download_button(
            "📥 Export ARIMA Forecasts (CSV)",
            data=export_dataframe_to_csv(arima_df),
            file_name="agritrend_arima_forecasts.csv",
            mime="text/csv"
        )

        st.markdown("#### F. Model Evaluation Benchmark")
        st.caption("Chronological test set error metrics (MAE, RMSE, MAPE, R²).")
        comp_fc = forecaster.compare_models(horizon_days=15)
        st.download_button(
            "📥 Export Model Benchmark (CSV)",
            data=export_dataframe_to_csv(comp_fc["metrics_comparison_table"]),
            file_name="agritrend_model_evaluation.csv",
            mime="text/csv"
        )
