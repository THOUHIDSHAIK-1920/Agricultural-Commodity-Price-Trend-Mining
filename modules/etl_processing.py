"""
AgriTrend Analytics - Module 1: ETL Processing Pipeline
Robust Extract, Transform, and Load engine with audit logging and before/after comparisons.
"""

import time
import re
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, Optional
from datetime import datetime

try:
    from config import EXPECTED_COLUMNS, COLUMN_MAPPING_VARIANTS
    from database.database import (
        init_database, record_dataset_metadata, log_etl_step, insert_clean_prices
    )
except ImportError:
    from AgriTrend_Analytics.config import EXPECTED_COLUMNS, COLUMN_MAPPING_VARIANTS
    from AgriTrend_Analytics.database.database import (
        init_database, record_dataset_metadata, log_etl_step, insert_clean_prices
    )


class ETLPipeline:
    """Production-grade ETL pipeline for agricultural commodity market data."""

    def __init__(self):
        self.audit_log: Dict[str, Any] = {}

    def extract(self, raw_df: pd.DataFrame, source_name: str) -> Tuple[bool, pd.DataFrame, str]:
        """
        Step 1: Extract & Validate Dataset Structure.
        Verifies presence of minimum required market price attributes.
        """
        if raw_df is None or raw_df.empty:
            return False, raw_df, "Dataset is empty or could not be read."

        cols = [str(c).strip() for c in raw_df.columns]
        raw_df.columns = cols

        # Check column mappings
        mapped_cols = {}
        for col in cols:
            normalized = col.lower().strip()
            if normalized in COLUMN_MAPPING_VARIANTS:
                mapped_cols[col] = COLUMN_MAPPING_VARIANTS[normalized]
            else:
                # Fuzzy check
                for variant, target in COLUMN_MAPPING_VARIANTS.items():
                    if variant in normalized:
                        mapped_cols[col] = target
                        break

        # Check whether essential dimensions exist
        required_dimensions = ["Arrival_Date", "Commodity", "Market"]
        found_targets = set(mapped_cols.values())

        # If price columns aren't individually mapped, look for price in name
        price_found = any("price" in str(c).lower() for c in cols)

        missing_req = [req for req in required_dimensions if req not in found_targets]
        if missing_req and not price_found:
            return False, raw_df, f"Dataset is missing critical agricultural columns: {missing_req}"

        return True, raw_df, "Extraction and structural validation successful."

    def transform(self, raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Step 2: Transform Data.
        Cleans strings, parses dates, removes duplicates, validates numeric prices,
        detects anomalies, and engineers temporal features.
        """
        start_time = time.time()
        initial_rows = len(raw_df)
        initial_missing = int(raw_df.isna().sum().sum())
        initial_duplicates = int(raw_df.duplicated().sum())

        df = raw_df.copy()

        # 1. Standardise column names using mapping
        renamed = {}
        for col in df.columns:
            normalized = str(col).lower().strip()
            if normalized in COLUMN_MAPPING_VARIANTS:
                renamed[col] = COLUMN_MAPPING_VARIANTS[normalized]
            else:
                for variant, target in COLUMN_MAPPING_VARIANTS.items():
                    if variant in normalized:
                        renamed[col] = target
                        break
        df.rename(columns=renamed, inplace=True)

        # Ensure required columns exist, default if missing
        if "State" not in df.columns:
            df["State"] = "Unspecified State"
        if "District" not in df.columns:
            df["District"] = "Unspecified District"
        if "Market" not in df.columns:
            df["Market"] = "General Mandi"
        if "Variety" not in df.columns:
            df["Variety"] = "Standard Variety"

        # 2. String Cleaning & Inconsistent Commodity/Market Names
        for col in ["Commodity", "State", "District", "Market", "Variety"]:
            if col in df.columns:
                df[col] = df[col].astype(str).str.strip().str.title()
                # Clean multiple spaces or weird characters
                df[col] = df[col].apply(lambda x: re.sub(r"\s+", " ", str(x)))

        # Standardize common commodity naming variants
        if "Commodity" in df.columns:
            commodity_replacements = {
                "Tomato (Local)": "Tomato",
                "Tomato Hybrid": "Tomato",
                "Tomatoes": "Tomato",
                "Onion Red": "Onion",
                "Onion White": "Onion",
                "Onions": "Onion",
                "Potato Jyoti": "Potato",
                "Potato Local": "Potato",
                "Potatoes": "Potato",
                "Wheat (Dara)": "Wheat",
                "Wheat Sharbati": "Wheat",
                "Paddy (Dhan)": "Rice",
                "Paddy": "Rice",
            }
            for k, v in commodity_replacements.items():
                df["Commodity"] = df["Commodity"].replace(k, v)

        # 3. Handle Dates
        if "Arrival_Date" in df.columns:
            # Parse dates flexibly (dayfirst=True is common in India AGMARKNET)
            df["Arrival_Date"] = pd.to_datetime(df["Arrival_Date"], errors="coerce", dayfirst=True)
            # Drop invalid dates
            invalid_dates = df["Arrival_Date"].isna().sum()
            df = df.dropna(subset=["Arrival_Date"])
        else:
            invalid_dates = 0

        # 4. Clean and Validate Numeric Price Fields
        price_cols = [c for c in ["Min_Price", "Max_Price", "Modal_Price"] if c in df.columns]
        
        # If Modal_Price not found, try to derive from Min/Max or any price column
        if "Modal_Price" not in df.columns:
            if "Min_Price" in df.columns and "Max_Price" in df.columns:
                df["Modal_Price"] = (df["Min_Price"] + df["Max_Price"]) / 2
                price_cols.append("Modal_Price")
            elif len(price_cols) > 0:
                df["Modal_Price"] = df[price_cols[0]]
                price_cols.append("Modal_Price")
            else:
                # Look for fallback price column
                fallback = next((c for c in df.columns if "price" in c.lower()), None)
                if fallback:
                    df["Modal_Price"] = df[fallback]
                    price_cols.append("Modal_Price")

        for p_col in price_cols:
            # Remove currency symbols, commas, spaces
            df[p_col] = (
                df[p_col]
                .astype(str)
                .str.replace("₹", "", regex=False)
                .str.replace("Rs.", "", regex=False)
                .str.replace(",", "", regex=False)
                .str.strip()
            )
            df[p_col] = pd.to_numeric(df[p_col], errors="coerce")

        # Fill missing min/max prices if modal price is present
        if "Modal_Price" in df.columns:
            if "Min_Price" in df.columns:
                df["Min_Price"] = df["Min_Price"].fillna(df["Modal_Price"] * 0.95)
            else:
                df["Min_Price"] = df["Modal_Price"] * 0.95
                price_cols.append("Min_Price")

            if "Max_Price" in df.columns:
                df["Max_Price"] = df["Max_Price"].fillna(df["Modal_Price"] * 1.05)
            else:
                df["Max_Price"] = df["Modal_Price"] * 1.05
                price_cols.append("Max_Price")

        # 5. Detect and Drop Invalid/Negative/Zero Prices
        before_price_filter = len(df)
        df = df[
            (df["Modal_Price"] > 0)
            & (df["Min_Price"] > 0)
            & (df["Max_Price"] > 0)
            & (df["Modal_Price"] <= 150000)  # Filter extreme non-agricultural outliers (> ₹1.5L/qtl)
        ]
        
        # Ensure Min_Price <= Modal_Price <= Max_Price (swap if inverted in source error)
        corrected_min = df[["Min_Price", "Modal_Price", "Max_Price"]].min(axis=1)
        corrected_max = df[["Min_Price", "Modal_Price", "Max_Price"]].max(axis=1)
        # Re-bound
        df["Min_Price"] = corrected_min
        df["Max_Price"] = corrected_max
        invalid_prices_dropped = before_price_filter - len(df)

        # 6. Remove Duplicate Records
        before_dedup = len(df)
        # Drop exact duplicates
        df = df.drop_duplicates()
        # Drop duplicates on key grain: Arrival_Date, Commodity, Market, Variety
        df = df.drop_duplicates(subset=["Arrival_Date", "Commodity", "Market", "Variety"], keep="last")
        duplicates_removed = before_dedup - len(df)

        # 7. Generate Useful Date-Based Features
        df["Year"] = df["Arrival_Date"].dt.year
        df["Month"] = df["Arrival_Date"].dt.month
        df["Day"] = df["Arrival_Date"].dt.day
        df["Quarter"] = df["Arrival_Date"].dt.quarter
        df["Day_Of_Week"] = df["Arrival_Date"].dt.dayofweek
        df["Day_Name"] = df["Arrival_Date"].dt.day_name()
        df["Month_Name"] = df["Arrival_Date"].dt.month_name()
        df["Is_Weekend"] = df["Day_Of_Week"].apply(lambda d: 1 if d >= 5 else 0)

        # Indian Agricultural Crop Seasons:
        # Kharif (Monsoon crops): July to October
        # Rabi (Winter crops): November to March
        # Zaid (Summer crops): April to June
        def get_season(month: int) -> str:
            if month in [7, 8, 9, 10]:
                return "Kharif (Monsoon)"
            elif month in [11, 12, 1, 2, 3]:
                return "Rabi (Winter)"
            else:
                return "Zaid (Summer)"

        df["Season"] = df["Month"].apply(get_season)

        # Sort chronologically
        df = df.sort_values(by=["Arrival_Date", "Commodity", "Market"]).reset_index(drop=True)

        elapsed_time = round(time.time() - start_time, 3)
        final_rows = len(df)
        final_missing = int(df.isna().sum().sum())

        audit_metrics = {
            "initial_rows": initial_rows,
            "final_rows": final_rows,
            "rows_removed": initial_rows - final_rows,
            "initial_missing_cells": initial_missing,
            "final_missing_cells": final_missing,
            "duplicates_removed": duplicates_removed,
            "invalid_prices_dropped": invalid_prices_dropped,
            "invalid_dates_dropped": int(invalid_dates),
            "date_range_start": df["Arrival_Date"].min().strftime("%Y-%m-%d") if not df.empty else "N/A",
            "date_range_end": df["Arrival_Date"].max().strftime("%Y-%m-%d") if not df.empty else "N/A",
            "features_engineered": [
                "Year", "Month", "Day", "Quarter", "Day_Of_Week",
                "Day_Name", "Month_Name", "Is_Weekend", "Season"
            ],
            "execution_time_sec": elapsed_time
        }
        self.audit_log = audit_metrics
        return df, audit_metrics

    def load(
        self,
        clean_df: pd.DataFrame,
        filename: str,
        source_type: str,
        is_synthetic: bool = True
    ) -> Tuple[int, int]:
        """
        Step 3: Load into SQLite Commodity Data Warehouse.
        Inserts metadata, processing logs, and commodity market prices.
        Returns (dataset_id, newly_inserted_count).
        """
        init_database()

        # Record dataset metadata
        dataset_id = record_dataset_metadata(
            filename=filename,
            source_type=source_type,
            total_raw=self.audit_log.get("initial_rows", len(clean_df)),
            clean_count=len(clean_df),
            duplicate_count=self.audit_log.get("duplicates_removed", 0),
            invalid_count=self.audit_log.get("invalid_prices_dropped", 0),
            start_date=self.audit_log.get("date_range_start", "N/A"),
            end_date=self.audit_log.get("date_range_end", "N/A")
        )

        # Log ETL execution steps
        log_etl_step(
            dataset_id, "Extraction", "SUCCESS",
            f"Extracted {self.audit_log.get('initial_rows', len(clean_df))} raw records from {filename}."
        )
        log_etl_step(
            dataset_id, "Transformation", "SUCCESS",
            f"Transformed data. Dropped {self.audit_log.get('duplicates_removed', 0)} duplicates, "
            f"cleaned {self.audit_log.get('invalid_prices_dropped', 0)} invalid price rows. "
            f"Engineered {len(self.audit_log.get('features_engineered', []))} temporal features."
        )

        # Bulk insert clean prices into warehouse
        inserted = insert_clean_prices(
            clean_df,
            dataset_id=dataset_id,
            is_synthetic=1 if is_synthetic else 0
        )

        log_etl_step(
            dataset_id, "Load", "SUCCESS",
            f"Loaded {inserted} new price observations into SQLite warehouse (duplicates skipped)."
        )

        return dataset_id, inserted

    def run_full_pipeline(
        self,
        raw_df: pd.DataFrame,
        filename: str,
        source_type: str,
        is_synthetic: bool = True
    ) -> Tuple[bool, pd.DataFrame, Dict[str, Any], str]:
        """Runs end-to-end ETL: Extract -> Transform -> Load."""
        ok, df_ext, msg = self.extract(raw_df, filename)
        if not ok:
            return False, raw_df, {}, msg

        clean_df, metrics = self.transform(df_ext)
        if clean_df.empty:
            return False, clean_df, metrics, "Transformation produced 0 valid rows."

        dataset_id, inserted_count = self.load(
            clean_df=clean_df,
            filename=filename,
            source_type=source_type,
            is_synthetic=is_synthetic
        )
        metrics["dataset_id"] = dataset_id
        metrics["newly_inserted_count"] = inserted_count

        return True, clean_df, metrics, f"ETL Pipeline successfully processed {len(clean_df)} records ({inserted_count} new)."
