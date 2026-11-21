"""
AgriTrend Analytics - Page: Module 3 - Price Forecasting and Analytics Dashboard
Integrates:
1. ARIMA Time-Series Forecasting (Statsmodels with 95% Confidence Intervals)
2. Linear Regression Forecasting (Scikit-Learn with Date & Cyclical Features)
3. Comparative Model Evaluation (Chronological Split: MAE, RMSE, MAPE, R²)
4. Forecast Report Export Center
"""

import streamlit as st
import pandas as pd
from typing import Dict, Any

try:
    from database.database import query_prices, get_filter_options
    from modules.forecasting import CommodityPriceForecaster
    from utils.charts import plot_forecasting_results
    from utils.helpers import format_rupees, format_percentage
    from utils.export import generate_comprehensive_pdf_report
except ImportError:
    from AgriTrend_Analytics.database.database import query_prices, get_filter_options
    from AgriTrend_Analytics.modules.forecasting import CommodityPriceForecaster
    from AgriTrend_Analytics.utils.charts import plot_forecasting_results
    from AgriTrend_Analytics.utils.helpers import format_rupees, format_percentage
    from AgriTrend_Analytics.utils.export import generate_comprehensive_pdf_report


def render_module3_page():
    """Renders Module 3: Forecasting, Comparative Evaluation, and Analytics."""
    st.markdown("## 🔮 MODULE 3: PRICE FORECASTING AND ANALYTICS DASHBOARD")
    st.markdown(
        "Generate out-of-sample forward projections using mathematical time-series modeling (ARIMA) "
        "and supervised feature regression (Linear Regression) evaluated on chronological holdout sets."
    )

    # Filter Toolbar
    opts = get_filter_options()
    if not opts["commodities"]:
        st.warning("⚠️ No data in warehouse. Please load data in Module 1 first.")
        return

    f_col1, f_col2, f_col3 = st.columns([2, 2, 2])
    with f_col1:
        target_commodity = st.selectbox("Select Target Commodity:", opts["commodities"], index=0)
    with f_col2:
        target_market = st.selectbox("Select Mandi / Market:", ["All Markets"] + opts["markets"], index=0)
    with f_col3:
        forecast_horizon = st.selectbox("Forecast Horizon:", [7, 15, 30], index=1, format_func=lambda d: f"{d} Days Ahead")

    # Fetch data
    m_param = None if target_market == "All Markets" else [target_market]
    df = query_prices(commodities=[target_commodity], markets=m_param)

    if df.empty:
        st.info("No records found for the selected commodity/market combination.")
        return

    forecaster = CommodityPriceForecaster(df, commodity=target_commodity, market=target_market)
    ok, msg = forecaster.has_sufficient_data(min_samples=25)
    if not ok:
        st.warning(f"⚠️ {msg}")
        return

    tab_arima, tab_lr, tab_compare = st.tabs([
        "📈 1. ARIMA Time-Series Forecasting",
        "📉 2. Linear Regression Forecasting",
        "⚖️ 3. Comparative Evaluation Dashboard"
    ])

    # =========================================================================
    # TAB 1: ARIMA FORECASTING
    # =========================================================================
    with tab_arima:
        st.markdown(f"### 📈 Autoregressive Integrated Moving Average (ARIMA)")
        st.caption("Captures temporal autocorrelation and stationarity for univariate price series.")

        col_cfg1, col_cfg2, col_cfg3 = st.columns([1, 1, 2])
        with col_cfg1:
            p_val = st.number_input("AR Order (p)", min_value=0, max_value=3, value=1)
            d_val = st.number_input("Diff Order (d)", min_value=0, max_value=2, value=1)
        with col_cfg2:
            q_val = st.number_input("MA Order (q)", min_value=0, max_value=3, value=1)
            test_split_pct = st.slider("Validation Test Split %", 10, 25, 15) / 100.0

        with col_cfg3:
            st.write("")
            st.write("")
            run_arima_btn = st.button("🚀 Fit ARIMA & Forecast", type="primary", key="btn_arima")

        with st.spinner("Training ARIMA model..."):
            arima_res = forecaster.forecast_arima(
                horizon_days=forecast_horizon,
                test_pct=test_split_pct,
                order=(int(p_val), int(d_val), int(q_val))
            )

        if arima_res.get("success"):
            m = arima_res["metrics"]

            # Metric Cards
            mc1, mc2, mc3, mc4 = st.columns(4)
            with mc1:
                st.metric("Test MAE", f"₹ {m['MAE']}/qtl", help="Mean Absolute Error on holdout test set")
            with mc2:
                st.metric("Test RMSE", f"₹ {m['RMSE']}/qtl", help="Root Mean Squared Error")
            with mc3:
                st.metric("Test MAPE", f"{m['MAPE']}%", help="Mean Absolute Percentage Error")
            with mc4:
                st.metric("Model AIC", f"{arima_res.get('aic', 'N/A')}", help="Akaike Information Criterion (lower is better)")

            # Chart
            fig_arima = plot_forecasting_results(
                historical_df=forecaster.df,
                future_df=arima_res["future_forecast"],
                test_comp_df=arima_res["test_comparison"],
                commodity_name=target_commodity,
                model_name=arima_res["model_name"]
            )
            st.plotly_chart(fig_arima, use_container_width=True)

            # Tables in tabs
            t_tab1, t_tab2 = st.tabs(["🔮 Future Forecast Table", "🔍 Chronological Holdout Validation"])
            with t_tab1:
                st.dataframe(arima_res["future_forecast"], use_container_width=True)
            with t_tab2:
                st.dataframe(arima_res["test_comparison"], use_container_width=True)
        else:
            st.error(f"ARIMA Model Error: {arima_res.get('error')}")

    # =========================================================================
    # TAB 2: LINEAR REGRESSION FORECASTING
    # =========================================================================
    with tab_lr:
        st.markdown("### 📉 Multiple Linear Regression (Date & Cyclical Features)")
        st.caption("Estimates long-term price velocity and cyclical seasonal harmonics using supervised regression.")

        with st.spinner("Training Linear Regression model..."):
            lr_res = forecaster.forecast_linear_regression(
                horizon_days=forecast_horizon,
                test_pct=0.15
            )

        if lr_res.get("success"):
            m = lr_res["metrics"]

            # Metric Cards
            lc1, lc2, lc3, lc4 = st.columns(4)
            with lc1:
                st.metric("Test MAE", f"₹ {m['MAE']}/qtl")
            with lc2:
                st.metric("Test RMSE", f"₹ {m['RMSE']}/qtl")
            with lc3:
                st.metric("Test MAPE", f"{m['MAPE']}%")
            with lc4:
                st.metric("Model R² Score", f"{m['R2']}")

            # Regression Trend Insights
            st.caption(
                f"**Trend Slope:** ₹{lr_res['slope_per_day']} / day &nbsp;|&nbsp; "
                f"**Annualized Secular Trend:** ₹{lr_res['annual_trend_rupees']:+,.2f} / quintal / year."
            )

            # Chart
            fig_lr = plot_forecasting_results(
                historical_df=forecaster.df,
                future_df=lr_res["future_forecast"],
                test_comp_df=lr_res["test_comparison"],
                commodity_name=target_commodity,
                model_name="Linear Regression"
            )
            st.plotly_chart(fig_lr, use_container_width=True)

            # Tables in tabs
            l_tab1, l_tab2 = st.tabs(["🔮 Future Forecast Table", "🔍 Chronological Holdout Validation"])
            with l_tab1:
                st.dataframe(lr_res["future_forecast"], use_container_width=True)
            with l_tab2:
                st.dataframe(lr_res["test_comparison"], use_container_width=True)
        else:
            st.error(f"Regression Error: {lr_res.get('error')}")

    # =========================================================================
    # TAB 3: COMPARATIVE EVALUATION DASHBOARD
    # =========================================================================
    with tab_compare:
        st.markdown(f"### ⚖️ Model Evaluation & Comparative Performance")
        st.markdown(
            "Side-by-side benchmarking of **ARIMA** versus **Linear Regression** on the identical "
            "chronological holdout test set (no future lookahead bias)."
        )

        with st.spinner("Evaluating comparative models..."):
            comp_res = forecaster.compare_models(horizon_days=forecast_horizon, test_pct=0.15)

        comp_table = comp_res["metrics_comparison_table"]
        if not comp_table.empty:
            st.table(comp_table)

            # Recommendation Callout
            arima_mape = comp_res["arima"]["metrics"]["MAPE"] if comp_res["arima"].get("success") else 999
            lr_mape = comp_res["linear_regression"]["metrics"]["MAPE"] if comp_res["linear_regression"].get("success") else 999

            if arima_mape < lr_mape:
                best_model = "ARIMA"
                reason = f"ARIMA demonstrated superior accuracy (MAPE: {arima_mape}% vs LR: {lr_mape}%) due to effective capture of short-term autoregressive price shocks."
            else:
                best_model = "Linear Regression"
                reason = f"Linear Regression achieved lower error (MAPE: {lr_mape}% vs ARIMA: {arima_mape}%) driven by steady macroeconomic trend progression."

            st.markdown(
                f"""
                <div class="alert-box alert-info">
                    <div>
                        <b>💡 System Recommendation:</b> For <b>{target_commodity}</b>, <b>{best_model}</b> is the recommended forecasting model.<br/>
                        {reason}
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        # Combined Forecast Comparison Table
        st.markdown("#### 📋 Consolidated Future Projections Table")
        future_arima = comp_res["arima"].get("future_forecast", pd.DataFrame())
        future_lr = comp_res["linear_regression"].get("future_forecast", pd.DataFrame())

        if not future_arima.empty and not future_lr.empty:
            merged_forecast = pd.DataFrame({
                "Date": [dt.strftime("%d-%b-%Y") for dt in future_arima["Date"]],
                "ARIMA_Forecast (₹)": future_arima["Forecast_Price"],
                "ARIMA_95%_CI_Lower (₹)": future_arima["CI_Lower_95"],
                "ARIMA_95%_CI_Upper (₹)": future_arima["CI_Upper_95"],
                "Linear_Regression_Forecast (₹)": future_lr["Forecast_Price"],
                "Ensemble_Mean_Price (₹)": ((future_arima["Forecast_Price"] + future_lr["Forecast_Price"]) / 2).round(2)
            })
            st.dataframe(merged_forecast, use_container_width=True)

            # Download CSV
            fc_csv = merged_forecast.to_csv(index=False).encode("utf-8")
            st.download_button(
                label=f"📥 Download {target_commodity} Forecast Table (CSV)",
                data=fc_csv,
                file_name=f"{target_commodity}_price_forecast_{forecast_horizon}d.csv",
                mime="text/csv"
            )
