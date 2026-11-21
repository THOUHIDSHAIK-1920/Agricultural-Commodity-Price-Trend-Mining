"""
AgriTrend Analytics - Main Streamlit Application Entrypoint
Agricultural Commodity Price Trend Mining, Seasonal Pattern Discovery & Forecasting
Third-Year B.Tech Information Technology - Academic Data Mining Project
"""

import streamlit as st
from pathlib import Path

# Configure Streamlit page settings
st.set_page_config(
    page_title="AgriTrend Analytics | Agricultural Price Trend Mining",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Import internal modules
try:
    from config import (
        APP_NAME, APP_TAGLINE, APP_VERSION, ACADEMIC_CREDITS,
        ASSETS_DIR, THEME_COLORS, SAMPLE_DATASET_PATH
    )
    from database.database import init_database, get_warehouse_stats
    from modules.data_collection import MarketDataCollector
    from modules.etl_processing import ETLPipeline
    from pages.dashboard import render_dashboard_page
    from pages.module1_data_etl import render_module1_page
    from pages.module2_trend_analysis import render_module2_page
    from pages.module3_forecasting import render_module3_page
    from pages.reports import render_reports_page
    from pages.about import render_about_page
except ImportError:
    from AgriTrend_Analytics.config import (
        APP_NAME, APP_TAGLINE, APP_VERSION, ACADEMIC_CREDITS,
        ASSETS_DIR, THEME_COLORS, SAMPLE_DATASET_PATH
    )
    from AgriTrend_Analytics.database.database import init_database, get_warehouse_stats
    from AgriTrend_Analytics.modules.data_collection import MarketDataCollector
    from AgriTrend_Analytics.modules.etl_processing import ETLPipeline
    from AgriTrend_Analytics.pages.dashboard import render_dashboard_page
    from AgriTrend_Analytics.pages.module1_data_etl import render_module1_page
    from AgriTrend_Analytics.pages.module2_trend_analysis import render_module2_page
    from AgriTrend_Analytics.pages.module3_forecasting import render_module3_page
    from AgriTrend_Analytics.pages.reports import render_reports_page
    from AgriTrend_Analytics.pages.about import render_about_page


# Inject Custom CSS
def load_custom_css():
    css_path = ASSETS_DIR / "styles.css"
    if css_path.exists():
        with open(css_path, "r", encoding="utf-8") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)


# Initialize Database & State
init_database()
load_custom_css()

# Auto-seed database with demonstration dataset if completely empty on cold start
stats = get_warehouse_stats()
if not stats["is_populated"] and SAMPLE_DATASET_PATH.exists():
    try:
        raw_df, meta = MarketDataCollector.load_sample_dataset()
        pipeline = ETLPipeline()
        pipeline.run_full_pipeline(
            raw_df=raw_df,
            filename=meta["filename"],
            source_type=meta["source_type"],
            is_synthetic=True
        )
        stats = get_warehouse_stats()
    except Exception as e:
        print(f"Cold-start auto-seeding notice: {e}")

# Sidebar Navigation Shell
with st.sidebar:
    # Logo & Branding
    logo_path = ASSETS_DIR / "logo.png"
    if logo_path.exists():
        st.image(str(logo_path), width=90)
    else:
        st.markdown("### 🌾")

    st.markdown(
        f"""
        <div style="margin-bottom: 20px;">
            <div style="font-size: 20px; font-weight: 800; color: #1B4332; letter-spacing: -0.5px;">
                {APP_NAME}
            </div>
            <div style="font-size: 11.5px; color: #52B788; font-weight: 600;">
                {APP_TAGLINE}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")

    # Navigation options - EXACTLY Three Major Modules + Overview, Reports, About
    nav_options = [
        "Dashboard Overview",
        "Module 1: Data Collection & ETL",
        "Module 2: Trend & Pattern Analysis",
        "Module 3: Forecasting & Analytics",
        "Reports & Export",
        "Settings / About"
    ]

    # Handle programmatic tab switches
    if "nav_selection" not in st.session_state:
        st.session_state["nav_selection"] = "Dashboard Overview"

    current_idx = nav_options.index(st.session_state["nav_selection"]) if st.session_state["nav_selection"] in nav_options else 0

    selected_nav = st.radio(
        "Navigation Menu:",
        nav_options,
        index=current_idx,
        key="main_nav_radio"
    )
    st.session_state["nav_selection"] = selected_nav

    st.markdown("---")

    # Sidebar Status Panel
    st.markdown("##### 🏛️ Warehouse Status")
    stats = get_warehouse_stats()
    st.markdown(
        f"""
        <div style="font-size: 12.5px; color: #475569; line-height: 1.6;">
            • <b>Database:</b> <span style="color: #16A34A;">● Connected (SQLite)</span><br/>
            • <b>Stored Records:</b> {stats['total_records']:,}<br/>
            • <b>Commodities:</b> {stats['total_commodities']}<br/>
            • <b>Mandis / Markets:</b> {stats['total_markets']}<br/>
            • <b>Source Type:</b> <span class="badge-tag {'badge-synthetic' if stats['synthetic_count'] > 0 else 'badge-actual'}">{'DEMO DATA' if stats['synthetic_count'] > 0 else 'ACTUAL'}</span>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.markdown("---")
    st.caption(f"{ACADEMIC_CREDITS} • v{APP_VERSION}")


# Top Header Banner
header_col1, header_col2 = st.columns([3, 2])
with header_col1:
    st.markdown(
        f"""
        <div style="display: flex; align-items: center; gap: 12px; margin-bottom: 8px;">
            <h2 style="margin: 0; color: #1B4332; font-weight: 800; letter-spacing: -0.5px;">
                {APP_NAME}
            </h2>
            <span class="badge-tag badge-primary" style="font-size: 11px;">Production Build</span>
        </div>
        <p style="margin: 0 0 16px 0; font-size: 13.5px; color: #475569;">
            {APP_TAGLINE}
        </p>
        """,
        unsafe_allow_html=True
    )

with header_col2:
    status_label = "SYNTHETIC DEMONSTRATION DATA (AGMARKNET)" if stats.get("synthetic_count", 0) > 0 else "ACTUAL MARKET DATA"
    badge_type = "badge-synthetic" if stats.get("synthetic_count", 0) > 0 else "badge-actual"
    st.markdown(
        f"""
        <div style="text-align: right; margin-top: 4px;">
            <span class="badge-tag {badge_type}">{status_label}</span>
            <div style="font-size: 11.5px; color: #64748B; margin-top: 6px;">
                Storage: <code>agritrend.db</code> | Records: <b>{stats['total_records']:,}</b>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


# Page Routing
if selected_nav == "Dashboard Overview":
    render_dashboard_page()
elif selected_nav == "Module 1: Data Collection & ETL":
    render_module1_page()
elif selected_nav == "Module 2: Trend & Pattern Analysis":
    render_module2_page()
elif selected_nav == "Module 3: Forecasting & Analytics":
    render_module3_page()
elif selected_nav == "Reports & Export":
    render_reports_page()
elif selected_nav == "Settings / About":
    render_about_page()
