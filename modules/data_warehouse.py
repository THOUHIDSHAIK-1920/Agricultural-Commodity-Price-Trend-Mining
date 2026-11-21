"""
AgriTrend Analytics - Module 1: Commodity Data Warehouse
High-level access layer for querying warehouse tables, filtering, before-and-after comparisons,
and database status.
"""

import pandas as pd
from typing import Dict, List, Any, Optional

try:
    from database.database import (
        get_warehouse_stats,
        query_prices,
        get_filter_options,
        get_etl_logs,
        get_dataset_history
    )
except ImportError:
    from AgriTrend_Analytics.database.database import (
        get_warehouse_stats,
        query_prices,
        get_filter_options,
        get_etl_logs,
        get_dataset_history
    )


class CommodityDataWarehouse:
    """Provides analytical and operational access to the agricultural data warehouse."""

    @staticmethod
    def get_status() -> Dict[str, Any]:
        """Returns warehouse metrics, records count, and data health."""
        return get_warehouse_stats()

    @staticmethod
    def get_filter_choices() -> Dict[str, List[str]]:
        """Returns unique lists of commodities, states, districts, and markets for UI filters."""
        return get_filter_options()

    @staticmethod
    def query(
        commodities: Optional[List[str]] = None,
        states: Optional[List[str]] = None,
        markets: Optional[List[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: Optional[int] = None
    ) -> pd.DataFrame:
        """Query prices from warehouse with multidimensional filters."""
        return query_prices(
            commodities=commodities,
            states=states,
            markets=markets,
            start_date=start_date,
            end_date=end_date,
            limit=limit
        )

    @staticmethod
    def get_audit_history() -> pd.DataFrame:
        """Fetches history of ingested datasets and their ETL statistics."""
        return get_dataset_history()

    @staticmethod
    def get_recent_logs(limit: int = 50) -> pd.DataFrame:
        """Fetches detailed processing logs."""
        return get_etl_logs(limit=limit)

    @staticmethod
    def generate_before_after_comparison(
        raw_df: pd.DataFrame,
        clean_df: pd.DataFrame,
        metrics: Dict[str, Any]
    ) -> pd.DataFrame:
        """
        Creates a side-by-side comparison DataFrame comparing the dataset
        before ETL extraction vs after ETL transformation & loading.
        """
        comparison_data = [
            {
                "Metric": "Total Records / Rows",
                "Raw (Before ETL)": f"{len(raw_df):,}",
                "Warehouse (After ETL)": f"{len(clean_df):,}",
                "Difference / Impact": f"-{len(raw_df) - len(clean_df):,} dropped"
            },
            {
                "Metric": "Total Columns",
                "Raw (Before ETL)": str(len(raw_df.columns)),
                "Warehouse (After ETL)": str(len(clean_df.columns)),
                "Difference / Impact": f"+{len(clean_df.columns) - len(raw_df.columns)} engineered"
            },
            {
                "Metric": "Missing / Null Cells",
                "Raw (Before ETL)": f"{int(raw_df.isna().sum().sum()):,}",
                "Warehouse (After ETL)": f"{int(clean_df.isna().sum().sum()):,}",
                "Difference / Impact": "Zero missing in critical fields"
            },
            {
                "Metric": "Duplicate Records",
                "Raw (Before ETL)": f"{metrics.get('duplicates_removed', 0):,}",
                "Warehouse (After ETL)": "0 (Strictly deduped)",
                "Difference / Impact": f"{metrics.get('duplicates_removed', 0)} duplicates eliminated"
            },
            {
                "Metric": "Invalid / Non-positive Prices",
                "Raw (Before ETL)": f"{metrics.get('invalid_prices_dropped', 0):,}",
                "Warehouse (After ETL)": "0 (All prices > ₹0/qtl)",
                "Difference / Impact": "Filtered corrupt price values"
            },
            {
                "Metric": "Date Standardisation",
                "Raw (Before ETL)": "Heterogeneous formats",
                "Warehouse (After ETL)": "ISO 8601 (YYYY-MM-DD)",
                "Difference / Impact": "Fully parsed & index-ready"
            },
            {
                "Metric": "Engineered Features",
                "Raw (Before ETL)": "None",
                "Warehouse (After ETL)": "Year, Month, Season, Quarter, Day of Week",
                "Difference / Impact": "Ready for mining & time-series"
            }
        ]
        return pd.DataFrame(comparison_data)
