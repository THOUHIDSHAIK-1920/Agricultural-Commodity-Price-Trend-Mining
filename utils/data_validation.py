"""
AgriTrend Analytics - Utility: Data Validation
Provides schema checks, data sanity validation, and diagnostic checks.
"""

import pandas as pd
from typing import Dict, List, Tuple, Any

try:
    from config import EXPECTED_COLUMNS, COLUMN_MAPPING_VARIANTS
except ImportError:
    from AgriTrend_Analytics.config import EXPECTED_COLUMNS, COLUMN_MAPPING_VARIANTS


def validate_csv_structure(df: pd.DataFrame) -> Tuple[bool, List[str], List[str]]:
    """
    Checks if a DataFrame matches the expected AGMARKNET fields or can be mapped.
    Returns (is_valid, matched_columns, missing_critical_columns).
    """
    cols = [str(c).strip().lower() for c in df.columns]
    matched = []
    
    # Check mappings
    for col in cols:
        if col in COLUMN_MAPPING_VARIANTS:
            matched.append(COLUMN_MAPPING_VARIANTS[col])

    critical_fields = ["Arrival_Date", "Commodity", "Modal_Price"]
    # Check if alternative price columns are present
    has_any_price = any("price" in c for c in cols)
    has_date = any("date" in c for c in cols)
    has_commodity = any(c in cols for c in ["commodity", "crop", "item"])

    missing = []
    if not has_date:
        missing.append("Arrival_Date")
    if not has_commodity:
        missing.append("Commodity")
    if not has_any_price:
        missing.append("Modal_Price")

    is_valid = len(missing) == 0
    return is_valid, list(set(matched)), missing


def check_data_quality(df: pd.DataFrame) -> Dict[str, Any]:
    """Inspects dataset quality, missing percentages, and outliers."""
    total_cells = df.size
    missing_cells = int(df.isna().sum().sum())
    missing_pct = round((missing_cells / total_cells * 100), 2) if total_cells > 0 else 0.0

    duplicate_rows = int(df.duplicated().sum())

    negative_prices = 0
    if "Modal_Price" in df.columns:
        numeric_prices = pd.to_numeric(df["Modal_Price"], errors="coerce")
        negative_prices = int((numeric_prices <= 0).sum())

    return {
        "total_rows": len(df),
        "total_columns": len(df.columns),
        "missing_pct": missing_pct,
        "duplicate_rows": duplicate_rows,
        "negative_or_zero_prices": negative_prices,
        "is_acceptable": missing_pct < 25.0 and len(df) >= 10
    }
