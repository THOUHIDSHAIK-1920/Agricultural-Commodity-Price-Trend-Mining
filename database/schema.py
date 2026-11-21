"""
AgriTrend Analytics - Database Schema Definitions
SQLite Schema for Agricultural Commodity Data Warehouse
"""

CREATE_TABLES_SQL = """
-- Commodities Lookup Table
CREATE TABLE IF NOT EXISTS commodities (
    commodity_id INTEGER PRIMARY KEY AUTOINCREMENT,
    commodity_name TEXT UNIQUE NOT NULL,
    category TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Markets Lookup Table
CREATE TABLE IF NOT EXISTS markets (
    market_id INTEGER PRIMARY KEY AUTOINCREMENT,
    market_name TEXT NOT NULL,
    district TEXT NOT NULL,
    state TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(market_name, district, state)
);

-- Dataset Metadata
CREATE TABLE IF NOT EXISTS dataset_metadata (
    dataset_id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    source_type TEXT NOT NULL,
    total_raw_records INTEGER DEFAULT 0,
    clean_records INTEGER DEFAULT 0,
    duplicate_records INTEGER DEFAULT 0,
    invalid_records INTEGER DEFAULT 0,
    date_range_start TEXT,
    date_range_end TEXT,
    uploaded_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- ETL Processing Logs
CREATE TABLE IF NOT EXISTS etl_processing_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER,
    step_name TEXT NOT NULL,
    status TEXT NOT NULL,
    details TEXT,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (dataset_id) REFERENCES dataset_metadata (dataset_id)
);

-- Historical Commodity Market Prices
CREATE TABLE IF NOT EXISTS historical_prices (
    price_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset_id INTEGER,
    commodity_id INTEGER NOT NULL,
    market_id INTEGER NOT NULL,
    arrival_date TEXT NOT NULL,
    variety TEXT,
    min_price REAL NOT NULL,
    max_price REAL NOT NULL,
    modal_price REAL NOT NULL,
    year INTEGER,
    month INTEGER,
    day INTEGER,
    quarter INTEGER,
    day_of_week INTEGER,
    day_name TEXT,
    month_name TEXT,
    season TEXT,
    is_weekend INTEGER,
    is_synthetic INTEGER DEFAULT 1,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(commodity_id, market_id, arrival_date, variety),
    FOREIGN KEY (commodity_id) REFERENCES commodities (commodity_id),
    FOREIGN KEY (market_id) REFERENCES markets (market_id),
    FOREIGN KEY (dataset_id) REFERENCES dataset_metadata (dataset_id)
);

-- Indexing for fast analytics & forecasting queries
CREATE INDEX IF NOT EXISTS idx_prices_commodity ON historical_prices(commodity_id);
CREATE INDEX IF NOT EXISTS idx_prices_market ON historical_prices(market_id);
CREATE INDEX IF NOT EXISTS idx_prices_date ON historical_prices(arrival_date);
CREATE INDEX IF NOT EXISTS idx_prices_comm_market_date ON historical_prices(commodity_id, market_id, arrival_date);
"""
