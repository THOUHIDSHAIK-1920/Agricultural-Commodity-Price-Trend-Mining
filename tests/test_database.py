"""
Unit and Integration Tests for SQLite Commodity Data Warehouse
"""

import pytest
import pandas as pd
import sqlite3
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from database.database import (
    init_database, insert_clean_prices, query_prices, get_warehouse_stats,
    record_dataset_metadata, log_etl_step
)


@pytest.fixture
def temp_db(tmp_path):
    """Provides an isolated temporary SQLite database path."""
    test_db = tmp_path / "test_agritrend.db"
    init_database(test_db)
    return test_db


def test_database_init(temp_db):
    """Verify tables and indices are created."""
    conn = sqlite3.connect(str(temp_db))
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
    tables = [r[0] for r in cursor.fetchall()]
    conn.close()

    assert "commodities" in tables
    assert "markets" in tables
    assert "historical_prices" in tables
    assert "dataset_metadata" in tables
    assert "etl_processing_logs" in tables


def test_insert_and_duplicate_prevention(temp_db):
    """Test price record insertion and duplicate prevention."""
    data = {
        "Arrival_Date": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "Commodity": ["Tomato", "Tomato"],
        "State": ["Karnataka", "Karnataka"],
        "District": ["Kolar", "Kolar"],
        "Market": ["Kolar Mandi", "Kolar Mandi"],
        "Variety": ["Hybrid", "Hybrid"],
        "Min_Price": [1800.0, 1900.0],
        "Max_Price": [2200.0, 2300.0],
        "Modal_Price": [2000.0, 2100.0],
        "Season": ["Rabi (Winter)", "Rabi (Winter)"]
    }
    df = pd.DataFrame(data)

    dataset_id = record_dataset_metadata("test.csv", "DEMO", 2, 2, 0, 0, "2024-01-01", "2024-01-02", db_path=temp_db)
    inserted1 = insert_clean_prices(df, dataset_id=dataset_id, db_path=temp_db)
    assert inserted1 == 2

    # Attempting to insert identical records again must insert 0 new rows (INSERT OR IGNORE)
    inserted2 = insert_clean_prices(df, dataset_id=dataset_id, db_path=temp_db)
    assert inserted2 == 0

    stats = get_warehouse_stats(db_path=temp_db)
    assert stats["total_records"] == 2
    assert stats["total_commodities"] == 1
    assert stats["total_markets"] == 1


def test_filtered_queries(temp_db):
    """Test querying warehouse with multi-attribute filtering."""
    data = {
        "Arrival_Date": pd.to_datetime(["2024-01-01", "2024-01-02", "2024-01-03"]),
        "Commodity": ["Tomato", "Onion", "Potato"],
        "State": ["Karnataka", "Maharashtra", "Uttar Pradesh"],
        "District": ["Kolar", "Nashik", "Agra"],
        "Market": ["Kolar Mandi", "Lasalgaon", "Agra Mandi"],
        "Variety": ["Hybrid", "Nasik Red", "Jyoti"],
        "Min_Price": [1800, 1500, 1100],
        "Max_Price": [2200, 1900, 1300],
        "Modal_Price": [2000, 1700, 1200],
        "Season": ["Rabi (Winter)", "Rabi (Winter)", "Rabi (Winter)"]
    }
    df = pd.DataFrame(data)
    dataset_id = record_dataset_metadata("filter_test.csv", "DEMO", 3, 3, 0, 0, "2024-01-01", "2024-01-03", db_path=temp_db)
    insert_clean_prices(df, dataset_id=dataset_id, db_path=temp_db)

    # Filter by single commodity
    res_comm = query_prices(commodities=["Onion"], db_path=temp_db)
    assert len(res_comm) == 1
    assert res_comm.iloc[0]["Commodity"] == "Onion"
    assert res_comm.iloc[0]["Market"] == "Lasalgaon"

    # Filter by date range
    res_date = query_prices(start_date="2024-01-02", end_date="2024-01-03", db_path=temp_db)
    assert len(res_date) == 2
