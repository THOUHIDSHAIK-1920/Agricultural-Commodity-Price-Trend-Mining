"""
Unit and Integration Tests for Module 1: ETL Pipeline & Validation
"""

import pytest
import pandas as pd
import numpy as np
import io
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.data_collection import MarketDataCollector
from modules.etl_processing import ETLPipeline
from utils.data_validation import validate_csv_structure, check_data_quality


def test_data_collector_sample_load():
    """Test loading the pre-packaged synthetic demonstration dataset."""
    df, meta = MarketDataCollector.load_sample_dataset()
    assert not df.empty
    assert len(df) > 500
    assert "Commodity" in df.columns
    assert meta["is_synthetic"] is True
    assert "Tomato" in meta["commodities"]


def test_csv_structure_validation_valid():
    """Test structural validation with standard AGMARKNET headers."""
    sample_data = {
        "Arrival_Date": ["01/01/2024", "02/01/2024"],
        "Commodity": ["Tomato", "Onion"],
        "Market": ["Kolar", "Lasalgaon"],
        "Modal_Price": [2100, 1850]
    }
    df = pd.DataFrame(sample_data)
    is_valid, matched, missing = validate_csv_structure(df)
    assert is_valid is True
    assert len(missing) == 0


def test_csv_structure_validation_invalid():
    """Test structural validation when critical columns are missing."""
    invalid_data = {
        "Student_ID": [101, 102],
        "Marks": [85, 92]
    }
    df = pd.DataFrame(invalid_data)
    is_valid, matched, missing = validate_csv_structure(df)
    assert is_valid is False
    assert "Commodity" in missing or "Arrival_Date" in missing


def test_etl_transformation_deduplication_and_cleaning():
    """Test deduplication, date parsing, and price sanitization."""
    dirty_data = {
        "arrival_date": ["01/01/2024", "01/01/2024", "02/01/2024", "invalid_date"],
        "commodity": ["Tomato ", "Tomato", " Onion", "Wheat"],
        "market": ["Kolar", "Kolar", "Lasalgaon", "Khanna"],
        "modal_price": ["₹ 2,400", "2400", "-500", "0"],  # Includes duplicate, currency symbol, negative and zero
        "min_price": ["2200", "2200", "100", "0"],
        "max_price": ["2600", "2600", "200", "0"]
    }
    raw_df = pd.DataFrame(dirty_data)
    pipeline = ETLPipeline()
    clean_df, metrics = pipeline.transform(raw_df)

    # Negative price (-500), zero price (0), and invalid date must be dropped
    assert len(clean_df) == 1  # Only 1 unique, valid record should survive
    assert clean_df.iloc[0]["Commodity"] == "Tomato"
    assert clean_df.iloc[0]["Modal_Price"] == 2400.0
    assert metrics["duplicates_removed"] >= 1
    assert "Season" in clean_df.columns
    assert "Year" in clean_df.columns
    assert "Quarter" in clean_df.columns


def test_etl_feature_engineering():
    """Test temporal feature derivation (Day, Month, Quarter, Day of Week, Season)."""
    data = {
        "Arrival_Date": ["15/08/2024", "15/12/2024", "15/05/2024"],
        "Commodity": ["Tomato", "Wheat", "Potato"],
        "Market": ["Mandi A", "Mandi B", "Mandi C"],
        "Modal_Price": [2000, 2500, 1200]
    }
    df = pd.DataFrame(data)
    pipeline = ETLPipeline()
    clean_df, _ = pipeline.transform(df)

    assert len(clean_df) == 3
    # August is Kharif (Monsoon)
    aug_row = clean_df[clean_df["Month"] == 8].iloc[0]
    assert aug_row["Season"] == "Kharif (Monsoon)"
    # December is Rabi (Winter)
    dec_row = clean_df[clean_df["Month"] == 12].iloc[0]
    assert dec_row["Season"] == "Rabi (Winter)"
    # May is Zaid (Summer)
    may_row = clean_df[clean_df["Month"] == 5].iloc[0]
    assert may_row["Season"] == "Zaid (Summer)"
