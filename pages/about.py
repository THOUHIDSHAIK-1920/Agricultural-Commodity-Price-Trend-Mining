"""
AgriTrend Analytics - Page: System Architecture, Academic Methodology & Viva Guide
B.Tech Information Technology - Academic Data Mining Project
"""

import streamlit as st

try:
    from config import APP_NAME, APP_TAGLINE, APP_VERSION, ACADEMIC_CREDITS
    from database.database import get_warehouse_stats
except ImportError:
    from AgriTrend_Analytics.config import APP_NAME, APP_TAGLINE, APP_VERSION, ACADEMIC_CREDITS
    from AgriTrend_Analytics.database.database import get_warehouse_stats


def render_about_page():
    """Renders the architecture documentation and student viva guide."""
    st.markdown(f"## ℹ️ ABOUT {APP_NAME.upper()}")
    st.markdown(f"**Tagline:** *{APP_TAGLINE}*")
    st.caption(f"{ACADEMIC_CREDITS} | Version {APP_VERSION}")

    st.markdown("---")

    tab_arch, tab_math, tab_viva = st.tabs([
        "🏗️ System Architecture & Workflow",
        "🧮 Data Mining Algorithms & Methods",
        "🎓 Viva & Presentation Preparation Guide"
    ])

    # =========================================================================
    # TAB 1: SYSTEM ARCHITECTURE
    # =========================================================================
    with tab_arch:
        st.markdown("### 🏛️ Three-Tier Modular Architecture")
        st.markdown(
            "AgriTrend Analytics is structured into exactly three cohesive enterprise modules "
            "encapsulating the seven core data mining functionalities:"
        )

        st.code(
            """
+-------------------------------------------------------------------------------------------------+
|                                 AGRITREND ANALYTICS DASHBOARD                                  |
|                          (Streamlit UI + Plotly Interactive Visuals)                            |
+-------------------------------------------------------------------------------------------------+
                                               |
      +----------------------------------------+----------------------------------------+
      |                                        |                                        |
      v                                        v                                        v
+-------------------------------+  +-------------------------------+  +-------------------------------+
|           MODULE 1            |  |           MODULE 2            |  |           MODULE 3            |
|   DATA COLLECTION & ETL       |  |  TREND & PATTERN ANALYSIS     |  |    FORECASTING & ANALYTICS    |
+-------------------------------+  +-------------------------------+  +-------------------------------+
| - CSV & AGMARKNET Ingestion   |  | - Daily & Monthly Price Trends|  | - Statsmodels ARIMA Time-     |
| - Data Cleaning & Schema Map  |  | - Volatility & Price Spreads  |  |   Series Modeling             |
| - Anomaly & Duplicate Removal |  | - Agro-Climatic Seasonality   |  | - Scikit-Learn Linear         |
| - Temporal Feature Engineering|  |   (Kharif, Rabi, Zaid)        |  |   Regression (Cyclical/Trend) |
| - SQLite Commodity Warehouse  |  | - ANOVA Seasonality F-Test    |  | - Chronological Holdout Split |
| - Ingestion Audit & Logs      |  | - Scikit-Learn K-Means        |  | - Metrics (MAE, RMSE, MAPE)   |
| - Before & After Comparisons  |  |   Clustering with PCA 2D      |  | - 7, 15, 30 Day Projections   |
+-------------------------------+  +-------------------------------+  +-------------------------------+
                                               |
                                               v
+-------------------------------------------------------------------------------------------------+
|                                  SQLITE DATA WAREHOUSE (agritrend.db)                           |
|       Tables: commodities | markets | historical_prices | dataset_metadata | etl_logs           |
+-------------------------------------------------------------------------------------------------+
            """,
            language="text"
        )

        st.markdown("#### Database Schema Organization")
        st.markdown(
            "- **`commodities`**: Lookup table standardizing agricultural crop names and classifications (Vegetable, Cereal, Oilseed, Cash Crop).\n"
            "- **`markets`**: Regulated wholesale agricultural produce market committees (APMC mandis) mapped to districts and states.\n"
            "- **`historical_prices`**: Denormalized central fact table holding daily Min, Max, Modal prices, and engineered temporal dimensions.\n"
            "- **`dataset_metadata`**: Audit record tracking dataset lineage, raw vs clean counts, and source classification.\n"
            "- **`etl_processing_logs`**: Step-by-step transaction logs tracking extraction, cleaning, and load outcomes."
        )

    # =========================================================================
    # TAB 2: DATA MINING ALGORITHMS
    # =========================================================================
    with tab_math:
        st.markdown("### 🧮 Mathematical & Machine Learning Foundations")

        st.markdown("#### 1. ETL & Temporal Feature Engineering")
        st.markdown(
            "Raw AGMARKNET feeds are heterogeneous. The transform engine eliminates duplicates on `(Arrival_Date, Commodity, Market, Variety)` "
            "and filters non-positive prices. It derives key temporal attributes:\n"
            r"- **Agricultural Season:** $\text{Month} \in [7..10] \implies \text{Kharif}, [11..3] \implies \text{Rabi}, [4..6] \implies \text{Zaid}$."
        )

        st.markdown("#### 2. K-Means Clustering on Price Behavioral Vectors")
        st.markdown(
            "Each commodity $i$ is transformed into a standardized 7-dimensional feature vector:\n"
            r"$$\mathbf{x}_i = [\mu_{\text{price}}, \min, \max, \text{spread}, \sigma, \text{CV}, \Delta_{\text{MoM}}]^T$$"
            r"where Coefficient of Variation $\text{CV} = \frac{\sigma}{\mu} \times 100\%$. Features are standard-scaled "
            r"($z = \frac{x - \bar{x}}{s}$) to prevent high-value crops from dominating distance metrics. "
            "Dimensionality is reduced to 2 components via Principal Component Analysis (PCA) for visualization."
        )

        st.markdown("#### 3. Statsmodels ARIMA $(p, d, q)$ Time-Series Forecasting")
        st.markdown(
            r"An Autoregressive Integrated Moving Average model operates on the integrated price series $y_t'$:"
            r"$$y_t' = c + \sum_{i=1}^p \phi_i y_{t-i}' + \sum_{j=1}^q \theta_j \epsilon_{t-j} + \epsilon_t$$"
            "Future forecasts are computed over 7, 15, and 30 day horizons with 95% Confidence Interval bounds."
        )

        st.markdown("#### 4. Scikit-Learn Multiple Linear Regression with Cyclical Harmonics")
        st.markdown(
            r"Supervised price regression modeling secular trend and annual cyclical harmonics:"
            r"$$\hat{y}_t = \beta_0 + \beta_1 t_{\text{ordinal}} + \beta_2 \text{DayOfYear} + \beta_3 \sin\left(\frac{2\pi m}{12}\right) + \beta_4 \cos\left(\frac{2\pi m}{12}\right)$$"
        )

        st.markdown("#### 5. Chronological Train-Test Split (Zero Future Leakage)")
        st.markdown(
            "Unlike standard cross-validation which shuffles data, time-series evaluation must strictly preserve chronological order. "
            "The initial $85\%$ of observations serve as training history, and the remaining $15\%$ serve as the blind holdout test set."
        )

    # =========================================================================
    # TAB 3: VIVA PREPARATION GUIDE
    # =========================================================================
    with tab_viva:
        st.markdown("### 🎓 Student Viva Voce Preparation Guide")
        st.markdown(
            "Essential viva questions and high-scoring technical explanations for third-year B.Tech examinations."
        )

        with st.expander("Q1: What is the primary Data Mining objective of AgriTrend Analytics?", expanded=True):
            st.markdown(
                "**Answer:** The objective is to discover hidden patterns, seasonal cycles, and behavioral groupings in agricultural "
                "commodity spot prices, and generate accurate short-term forward forecasts (7 to 30 days) to mitigate market uncertainty "
                "for farmers, traders, and procurement analysts."
            )

        with st.expander("Q2: Why must time-series data use a chronological split instead of K-Fold Cross Validation?"):
            st.markdown(
                "**Answer:** In time-series forecasting, observations have strict temporal autocorrelation. Shuffling data causes "
                "**lookahead bias** (data leakage), where future observations are used to predict past prices. Chronological splitting "
                "ensures the model only learns from historical data up to time $T$ and is evaluated strictly on unseen future time $T+1$."
            )

        with st.expander("Q3: Why is PCA required alongside K-Means clustering?"):
            st.markdown(
                "**Answer:** K-Means operates across 7 distinct statistical features (Price, Min, Max, Volatility CV, Spread, etc.). "
                "Humans cannot visualize a 7-dimensional hyperplane. Principal Component Analysis (PCA) performs orthogonal linear "
                "transformation to compress the maximum variance into 2 principal dimensions (PCA-1 and PCA-2) for 2D visualization."
            )

        with st.expander("Q4: How does the system handle seasonality without making false claims?"):
            st.markdown(
                "**Answer:** The application runs a statistical one-way ANOVA F-test across all 12 calendar months. If $p \ge 0.05$, "
                "it explicitly classifies the series as having 'Weak or Non-Significant Seasonality', preventing misleading agronomic conclusions."
            )

        with st.expander("Q5: What are the three major modules of this project?"):
            st.markdown(
                "**Answer:**\n"
                "1. **Module 1: Market Data Collection and ETL Processing** (Ingestion, Validation, Cleaning, SQLite Warehouse).\n"
                "2. **Module 2: Commodity Price Trend and Pattern Analysis** (Daily/Monthly Trends, Agro-Climatic Seasons, K-Means Clustering).\n"
                "3. **Module 3: Price Forecasting and Analytics Dashboard** (Statsmodels ARIMA, Scikit-learn Linear Regression, Chronological Evaluation, PDF/CSV Reports)."
            )
