"""
AgriTrend Analytics - Page: Module 1 - Market Data Collection and ETL Processing
Integrates:
1. Market Data Collection (Upload & Sample Selection)
2. ETL Processing (Extract, Transform, Feature Engineering & Load)
3. Commodity Data Warehouse (SQLite Persistence & Exploration)
"""

import streamlit as st
import pandas as pd
from typing import Dict, Any

try:
    from modules.data_collection import MarketDataCollector
    from modules.etl_processing import ETLPipeline
    from modules.data_warehouse import CommodityDataWarehouse
    from database.database import init_database
    from utils.helpers import render_alert, render_badge, format_number
except ImportError:
    from AgriTrend_Analytics.modules.data_collection import MarketDataCollector
    from AgriTrend_Analytics.modules.etl_processing import ETLPipeline
    from AgriTrend_Analytics.modules.data_warehouse import CommodityDataWarehouse
    from AgriTrend_Analytics.database.database import init_database
    from AgriTrend_Analytics.utils.helpers import render_alert, render_badge, format_number


def render_module1_page():
    """Renders Module 1 combining Collection, ETL, and Warehouse."""
    st.markdown("## 📦 MODULE 1: MARKET DATA COLLECTION AND ETL PROCESSING")
    st.markdown(
        "A complete data engineering pipeline designed to ingest, clean, validate, "
        "and warehouse multi-state agricultural commodity spot prices."
    )

    tab_collect, tab_etl, tab_warehouse = st.tabs([
        "📥 1. Market Data Collection",
        "⚙️ 2. ETL Processing Pipeline",
        "🏛️ 3. Commodity Data Warehouse"
    ])

    # =========================================================================
    # TAB 1: MARKET DATA COLLECTION
    # =========================================================================
    with tab_collect:
        st.markdown("### 📥 Agricultural Market Data Collection")
        st.info(
            "Import agricultural commodity price datasets in AGMARKNET format. "
            "You can upload your own custom AGMARKNET CSV or load the pre-configured "
            "demonstration dataset covering 8 major commodities across 15 wholesale mandis."
        )

        col_left, col_right = st.columns([1, 1])

        with col_left:
            st.markdown("#### Option A: Load Demonstration Dataset")
            st.caption("Standardized historical dataset (2023–2026) labeled for academic testing.")
            st.markdown(
                '<span class="badge-tag badge-synthetic">SYNTHETIC DEMONSTRATION DATA</span> '
                '<span style="font-size:12px; color:#64748B;">Based on AGMARKNET Standards</span>',
                unsafe_allow_html=True
            )
            st.write("")
            if st.button("📥 Load Sample Demonstration Dataset", key="btn_load_sample"):
                try:
                    raw_df, meta = MarketDataCollector.load_sample_dataset()
                    st.session_state["raw_df"] = raw_df
                    st.session_state["dataset_metadata"] = meta
                    st.session_state["current_dataset_name"] = meta["filename"]
                    st.session_state["is_synthetic"] = True
                    st.success(f"Successfully loaded {len(raw_df):,} records from `{meta['filename']}`!")
                except Exception as e:
                    st.error(f"Failed to load sample dataset: {e}")

        with col_right:
            st.markdown("#### Option B: Upload Custom AGMARKNET CSV")
            st.caption("Upload raw CSV downloaded from agmarknet.gov.in or custom mandi exports.")
            uploaded_file = st.file_uploader(
                "Choose CSV File",
                type=["csv"],
                help="Accepts CSV with columns: Arrival_Date, State, District, Market, Commodity, Min_Price, Max_Price, Modal_Price"
            )
            if uploaded_file is not None:
                try:
                    raw_df, meta = MarketDataCollector.load_uploaded_csv(uploaded_file, uploaded_file.name)
                    st.session_state["raw_df"] = raw_df
                    st.session_state["dataset_metadata"] = meta
                    st.session_state["current_dataset_name"] = uploaded_file.name
                    st.session_state["is_synthetic"] = meta["is_synthetic"]
                    st.success(f"Uploaded `{uploaded_file.name}` ({len(raw_df):,} rows parsed)!")
                except Exception as e:
                    st.error(f"Error reading uploaded CSV: {e}")

        st.markdown("---")

        # Display Dataset Preview & Profiling if loaded
        if "raw_df" in st.session_state and st.session_state["raw_df"] is not None:
            raw_df = st.session_state["raw_df"]
            meta = st.session_state.get("dataset_metadata", {})

            st.markdown("#### 📋 Ingested Dataset Summary & Schema Profiling")
            
            p_col1, p_col2, p_col3, p_col4 = st.columns(4)
            with p_col1:
                st.metric("Total Rows", f"{len(raw_df):,}")
            with p_col2:
                st.metric("Total Columns", str(len(raw_df.columns)))
            with p_col3:
                st.metric("Missing Cells", f"{int(raw_df.isna().sum().sum()):,}")
            with p_col4:
                st.metric("Duplicate Rows", f"{int(raw_df.duplicated().sum()):,}")

            # Badge Indicator
            is_syn = st.session_state.get("is_synthetic", True)
            badge_html = (
                '<div style="margin: 8px 0 16px 0;">'
                '<span class="badge-tag ' + ('badge-synthetic' if is_syn else 'badge-actual') + '">'
                + ('SYNTHETIC DEMONSTRATION DATA' if is_syn else 'AGMARKNET ACTUAL MARKET DATA') +
                '</span> &nbsp; <span style="font-size: 13px; color: #475569;"><b>Source:</b> '
                + meta.get("filename", "Active Dataset") + '</span></div>'
            )
            st.markdown(badge_html, unsafe_allow_html=True)

            # Metadata expandable details
            with st.expander("🔍 View Detected Commodities & Mandis List", expanded=False):
                st.write(f"**Commodities ({len(meta.get('commodities', []))}):** {', '.join(meta.get('commodities', []))}")
                st.write(f"**Wholesale Markets ({len(meta.get('markets', []))}):** {', '.join(meta.get('markets', []))}")
                st.write(f"**States ({len(meta.get('states', []))}):** {', '.join(meta.get('states', []))}")

            # Raw Data Preview Table
            st.markdown("##### Raw Dataset First 10 Records:")
            st.dataframe(raw_df.head(10), use_container_width=True)

            st.write("")
            col_proc_btn, _ = st.columns([2, 3])
            with col_proc_btn:
                if st.button("⚡ Proceed to ETL Pipeline Transformation", type="primary"):
                    st.session_state["trigger_etl"] = True
                    # Switch focus to Tab 2
                    st.info("Dataset staged. Switch to Tab 2 to execute transformations.")
        else:
            st.warning("No dataset loaded yet. Please click 'Load Sample Demonstration Dataset' or upload a CSV above.")

    # =========================================================================
    # TAB 2: ETL PROCESSING PIPELINE
    # =========================================================================
    with tab_etl:
        st.markdown("### ⚙️ Extract, Transform, and Load (ETL) Pipeline")
        st.caption("Validates schema, cleans anomalies, handles nulls, and engineers temporal features.")

        if "raw_df" not in st.session_state or st.session_state["raw_df"] is None:
            st.warning("⚠️ Please stage a dataset in **Tab 1: Market Data Collection** before running ETL.")
        else:
            raw_df = st.session_state["raw_df"]
            current_file = st.session_state.get("current_dataset_name", "dataset.csv")
            is_syn = st.session_state.get("is_synthetic", True)

            st.write(f"Ready to process staged dataset: **{current_file}** ({len(raw_df):,} raw records)")

            if st.button("🚀 Execute Full ETL Pipeline", type="primary", key="btn_run_etl"):
                with st.spinner("Executing Extract, Transform, and Load steps..."):
                    pipeline = ETLPipeline()
                    ok, clean_df, metrics, status_msg = pipeline.run_full_pipeline(
                        raw_df=raw_df,
                        filename=current_file,
                        source_type="SYNTHETIC DEMONSTRATION DATA" if is_syn else "AGMARKNET ACTUAL MARKET DATA",
                        is_synthetic=is_syn
                    )

                    if ok:
                        st.session_state["clean_df"] = clean_df
                        st.session_state["etl_metrics"] = metrics
                        st.session_state["etl_completed"] = True
                        st.success(f"✅ {status_msg}")
                    else:
                        st.error(f"❌ ETL Pipeline Failed: {status_msg}")

            # If ETL has been run, display before-and-after comparison
            if st.session_state.get("etl_completed") and "clean_df" in st.session_state:
                clean_df = st.session_state["clean_df"]
                metrics = st.session_state.get("etl_metrics", {})

                st.markdown("---")
                st.markdown("#### 📊 Before-and-After ETL Comparison Audit")
                st.markdown(
                    "Transparent audit trail verifying the data cleaning and transformation impacts."
                )

                # Metrics cards row
                m1, m2, m3, m4, m5 = st.columns(5)
                with m1:
                    st.metric("Raw Rows", f"{metrics.get('initial_rows', len(raw_df)):,}")
                with m2:
                    st.metric("Clean Rows Stored", f"{len(clean_df):,}")
                with m3:
                    st.metric("Duplicates Dropped", f"{metrics.get('duplicates_removed', 0):,}")
                with m4:
                    st.metric("Invalid Prices Removed", f"{metrics.get('invalid_prices_dropped', 0):,}")
                with m5:
                    st.metric("Pipeline Duration", f"{metrics.get('execution_time_sec', 0)}s")

                # Comparison Table
                comp_df = CommodityDataWarehouse.generate_before_after_comparison(raw_df, clean_df, metrics)
                st.table(comp_df)

                # Transformed Data Preview
                st.markdown("#### 🌟 Clean Transformed Dataset (Warehouse Stored)")
                st.dataframe(clean_df.head(10), use_container_width=True)

                st.caption(
                    f"**Engineered Features Added:** {', '.join(metrics.get('features_engineered', []))}. "
                    f"Temporal span: {metrics.get('date_range_start')} to {metrics.get('date_range_end')}."
                )

    # =========================================================================
    # TAB 3: COMMODITY DATA WAREHOUSE
    # =========================================================================
    with tab_warehouse:
        st.markdown("### 🏛️ Commodity Data Warehouse (SQLite Persistence)")
        st.caption("Persistent relational storage with indexed querying and dataset audit logs.")

        stats = CommodityDataWarehouse.get_status()

        # Database health card
        w1, w2, w3, w4 = st.columns(4)
        with w1:
            st.metric("Total Warehouse Records", f"{stats['total_records']:,}")
        with w2:
            st.metric("Unique Commodities", str(stats["total_commodities"]))
        with w3:
            st.metric("Markets Represented", str(stats["total_markets"]))
        with w4:
            st.metric("Ingested Datasets", str(stats["datasets_count"]))

        st.markdown("---")
        st.markdown("#### 🔎 Interactive Warehouse Explorer")

        # Multi-dimensional filter controls
        f_choices = CommodityDataWarehouse.get_filter_choices()
        
        c_filter1, c_filter2, c_filter3 = st.columns(3)
        with c_filter1:
            filter_comm = st.multiselect("Filter Commodity:", f_choices["commodities"], default=[])
        with c_filter2:
            filter_state = st.multiselect("Filter State:", f_choices["states"], default=[])
        with c_filter3:
            filter_market = st.multiselect("Filter Market:", f_choices["markets"], default=[])

        # Query warehouse with filters
        filtered_warehouse_df = CommodityDataWarehouse.query(
            commodities=filter_comm if filter_comm else None,
            states=filter_state if filter_state else None,
            markets=filter_market if filter_market else None,
            limit=200
        )

        st.write(f"Displaying **{len(filtered_warehouse_df):,}** records (Limit 200 for preview):")
        if not filtered_warehouse_df.empty:
            st.dataframe(filtered_warehouse_df, use_container_width=True)
            
            # Export CSV button
            csv_bytes = filtered_warehouse_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Filtered Warehouse Records (CSV)",
                data=csv_bytes,
                file_name="agritrend_warehouse_records.csv",
                mime="text/csv"
            )
        else:
            st.info("No records found for the applied warehouse filters.")

        st.markdown("---")
        st.markdown("#### 📜 Dataset Ingestion History & Processing Logs")
        
        hist_df = CommodityDataWarehouse.get_audit_history()
        if not hist_df.empty:
            st.dataframe(hist_df, use_container_width=True)
        else:
            st.caption("No historical dataset ingestion records logged yet.")

        with st.expander("🔍 View Detailed Step-by-Step Processing Logs"):
            logs_df = CommodityDataWarehouse.get_recent_logs(limit=25)
            if not logs_df.empty:
                st.dataframe(logs_df, use_container_width=True)
            else:
                st.caption("No execution logs recorded yet.")
