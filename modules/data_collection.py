"""
AgriTrend Analytics - Module 1: Market Data Collection
Handles importing CSV datasets, AGMARKNET file parsing, sample dataset loading,
and raw data profiling.
"""

import io
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Tuple, Optional

try:
    from config import SAMPLE_DATASET_PATH, EXPECTED_COLUMNS
except ImportError:
    from AgriTrend_Analytics.config import SAMPLE_DATASET_PATH, EXPECTED_COLUMNS


class MarketDataCollector:
    """Manages agricultural market data ingestion and initial validation."""

    @staticmethod
    def load_sample_dataset() -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Loads the pre-packaged synthetic demonstration dataset.
        Clearly labeled as SYNTHETIC DEMONSTRATION DATA.
        """
        if not SAMPLE_DATASET_PATH.exists():
            raise FileNotFoundError(f"Sample dataset not found at {SAMPLE_DATASET_PATH}")

        df = pd.read_csv(SAMPLE_DATASET_PATH)
        metadata = {
            "source_name": "AgriTrend Demonstration Dataset",
            "source_type": "SYNTHETIC DEMONSTRATION DATA",
            "is_synthetic": True,
            "filename": SAMPLE_DATASET_PATH.name,
            "record_count": len(df),
            "columns": list(df.columns),
            "commodities": sorted(df["Commodity"].dropna().unique().tolist()) if "Commodity" in df.columns else [],
            "markets": sorted(df["Market"].dropna().unique().tolist()) if "Market" in df.columns else [],
            "states": sorted(df["State"].dropna().unique().tolist()) if "State" in df.columns else [],
            "disclaimer": "SYNTHETIC DEMONSTRATION DATA generated for academic data mining testing based on AGMARKNET standards."
        }
        return df, metadata

    @staticmethod
    def load_uploaded_csv(file_obj, filename: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """
        Loads user-provided CSV dataset (e.g. AGMARKNET export).
        Handles encoding issues (UTF-8, Latin-1) and delimiter variations.
        """
        # Read content bytes
        if hasattr(file_obj, "read"):
            content = file_obj.read()
            if isinstance(content, str):
                content = content.encode("utf-8")
        else:
            with open(file_obj, "rb") as f:
                content = f.read()

        # Try utf-8, fallback to latin-1
        try:
            df = pd.read_csv(io.BytesIO(content), encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(io.BytesIO(content), encoding="latin-1")

        # Determine if it's actual market data or synthetic
        is_synthetic = "synthetic" in filename.lower() or "demo" in filename.lower()
        source_type = "SYNTHETIC DEMONSTRATION DATA" if is_synthetic else "AGMARKNET ACTUAL MARKET DATA"

        # Check existing columns
        cols = list(df.columns)
        comm_col = next((c for c in cols if "commodity" in c.lower()), None)
        market_col = next((c for c in cols if "market" in c.lower() or "mandi" in c.lower()), None)
        state_col = next((c for c in cols if "state" in c.lower()), None)

        commodities = sorted(df[comm_col].dropna().unique().tolist()) if comm_col else []
        markets = sorted(df[market_col].dropna().unique().tolist()) if market_col else []
        states = sorted(df[state_col].dropna().unique().tolist()) if state_col else []

        metadata = {
            "source_name": filename,
            "source_type": source_type,
            "is_synthetic": is_synthetic,
            "filename": filename,
            "record_count": len(df),
            "columns": cols,
            "commodities": commodities,
            "markets": markets,
            "states": states,
            "disclaimer": "User-supplied dataset parsed for AGMARKNET structure."
        }
        return df, metadata

    @staticmethod
    def profile_raw_data(df: pd.DataFrame) -> Dict[str, Any]:
        """Calculates basic profiling stats for the raw dataset."""
        return {
            "rows": len(df),
            "columns": len(df.columns),
            "missing_cells": int(df.isna().sum().sum()),
            "missing_by_column": df.isna().sum().to_dict(),
            "duplicate_rows": int(df.duplicated().sum()),
            "memory_usage_kb": round(df.memory_usage(deep=True).sum() / 1024, 2),
            "sample_head": df.head(5).to_dict(orient="records")
        }
