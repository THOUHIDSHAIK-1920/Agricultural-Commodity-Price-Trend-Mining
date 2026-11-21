"""
AgriTrend Analytics - Database Management Module
Handles SQLite connection, migrations, queries, and ETL warehouse persistence.
"""

import sqlite3
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from contextlib import contextmanager

try:
    from config import DB_PATH
except ImportError:
    from AgriTrend_Analytics.config import DB_PATH

from database.schema import CREATE_TABLES_SQL


@contextmanager
def get_db_connection(db_path: Path = DB_PATH):
    """Context manager for SQLite connections with thread-safety and row factory."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    # Enable WAL mode for high performance and foreign keys
    conn.execute("PRAGMA journal_mode = WAL;")
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
    finally:
        conn.close()


def init_database(db_path: Path = DB_PATH) -> bool:
    """Initialize database tables and indexes."""
    try:
        with get_db_connection(db_path) as conn:
            conn.executescript(CREATE_TABLES_SQL)
            conn.commit()
        return True
    except Exception as e:
        print(f"Database initialization error: {e}")
        return False


def get_or_create_commodity(conn: sqlite3.Connection, commodity_name: str, category: Optional[str] = None) -> int:
    """Get commodity_id or insert if new."""
    cursor = conn.cursor()
    cursor.execute("SELECT commodity_id FROM commodities WHERE commodity_name = ?", (commodity_name,))
    row = cursor.fetchone()
    if row:
        return row["commodity_id"]
    
    # Auto-assign category if not provided
    if not category:
        c_lower = commodity_name.lower()
        if any(v in c_lower for v in ["tomato", "onion", "potato", "cabbage", "cauliflower", "brinjal"]):
            category = "Vegetable"
        elif any(v in c_lower for v in ["rice", "wheat", "maize", "barley"]):
            category = "Cereal"
        elif any(v in c_lower for v in ["mustard", "soyabean", "groundnut", "sunflower"]):
            category = "Oilseed"
        elif any(v in c_lower for v in ["cotton", "sugarcane", "jute"]):
            category = "Cash Crop"
        else:
            category = "Agricultural Staple"

    cursor.execute(
        "INSERT INTO commodities (commodity_name, category) VALUES (?, ?)",
        (commodity_name, category)
    )
    return cursor.lastrowid


def get_or_create_market(conn: sqlite3.Connection, market_name: str, district: str, state: str) -> int:
    """Get market_id or insert if new."""
    cursor = conn.cursor()
    cursor.execute(
        "SELECT market_id FROM markets WHERE market_name = ? AND district = ? AND state = ?",
        (market_name, district, state)
    )
    row = cursor.fetchone()
    if row:
        return row["market_id"]

    cursor.execute(
        "INSERT INTO markets (market_name, district, state) VALUES (?, ?, ?)",
        (market_name, district, state)
    )
    return cursor.lastrowid


def record_dataset_metadata(
    filename: str,
    source_type: str,
    total_raw: int,
    clean_count: int,
    duplicate_count: int,
    invalid_count: int,
    start_date: str,
    end_date: str,
    db_path: Path = DB_PATH
) -> int:
    """Record metadata about an ingested dataset."""
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO dataset_metadata (
                filename, source_type, total_raw_records, clean_records,
                duplicate_records, invalid_records, date_range_start, date_range_end
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (filename, source_type, total_raw, clean_count, duplicate_count, invalid_count, start_date, end_date)
        )
        conn.commit()
        return cursor.lastrowid


def log_etl_step(dataset_id: Optional[int], step_name: str, status: str, details: str, db_path: Path = DB_PATH):
    """Log an ETL processing step."""
    try:
        with get_db_connection(db_path) as conn:
            conn.execute(
                "INSERT INTO etl_processing_logs (dataset_id, step_name, status, details) VALUES (?, ?, ?, ?)",
                (dataset_id, step_name, status, details)
            )
            conn.commit()
    except Exception as e:
        print(f"Error logging ETL step: {e}")


def insert_clean_prices(df: pd.DataFrame, dataset_id: int, is_synthetic: int = 1, db_path: Path = DB_PATH) -> int:
    """
    Bulk insert transformed records into historical_prices warehouse.
    Uses INSERT OR IGNORE to prevent duplicate records.
    Returns number of newly inserted rows.
    """
    if df.empty:
        return 0

    init_database(db_path)
    inserted_count = 0

    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()

        # Verify dataset_id exists in dataset_metadata, otherwise auto-create or set to None
        if dataset_id is not None:
            chk = cursor.execute("SELECT dataset_id FROM dataset_metadata WHERE dataset_id = ?", (dataset_id,)).fetchone()
            if not chk:
                cursor.execute(
                    "INSERT INTO dataset_metadata (dataset_id, filename, source_type) VALUES (?, ?, ?)",
                    (dataset_id, "dataset.csv", "DEMONSTRATION")
                )
                conn.commit()

        # Cache commodity and market lookups to optimize performance
        comm_cache: Dict[str, int] = {}
        market_cache: Dict[Tuple[str, str, str], int] = {}

        # Prepopulate existing
        for row in cursor.execute("SELECT commodity_id, commodity_name FROM commodities"):
            comm_cache[row["commodity_name"]] = row["commodity_id"]

        for row in cursor.execute("SELECT market_id, market_name, district, state FROM markets"):
            market_cache[(row["market_name"], row["district"], row["state"])] = row["market_id"]

        insert_rows = []
        for _, row in df.iterrows():
            comm_name = str(row["Commodity"]).strip()
            if comm_name not in comm_cache:
                comm_id = get_or_create_commodity(conn, comm_name)
                comm_cache[comm_name] = comm_id
            else:
                comm_id = comm_cache[comm_name]

            m_key = (str(row["Market"]).strip(), str(row["District"]).strip(), str(row["State"]).strip())
            if m_key not in market_cache:
                m_id = get_or_create_market(conn, m_key[0], m_key[1], m_key[2])
                market_cache[m_key] = m_id
            else:
                m_id = market_cache[m_key]

            # Format arrival date standard ISO string: YYYY-MM-DD
            dt = pd.to_datetime(row["Arrival_Date"])
            iso_date = dt.strftime("%Y-%m-%d")

            insert_rows.append((
                dataset_id,
                comm_id,
                m_id,
                iso_date,
                str(row.get("Variety", "General")),
                float(row["Min_Price"]),
                float(row["Max_Price"]),
                float(row["Modal_Price"]),
                int(dt.year),
                int(dt.month),
                int(dt.day),
                int(dt.quarter),
                int(dt.dayofweek),
                dt.strftime("%A"),
                dt.strftime("%B"),
                str(row.get("Season", "General")),
                int(1 if dt.dayofweek >= 5 else 0),
                int(is_synthetic)
            ))

        sql = """
            INSERT OR IGNORE INTO historical_prices (
                dataset_id, commodity_id, market_id, arrival_date, variety,
                min_price, max_price, modal_price, year, month, day,
                quarter, day_of_week, day_name, month_name, season, is_weekend, is_synthetic
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        initial_count = cursor.execute("SELECT COUNT(*) FROM historical_prices").fetchone()[0]
        cursor.executemany(sql, insert_rows)
        conn.commit()
        final_count = cursor.execute("SELECT COUNT(*) FROM historical_prices").fetchone()[0]
        inserted_count = final_count - initial_count

    return inserted_count


def get_warehouse_stats(db_path: Path = DB_PATH) -> Dict[str, Any]:
    """Retrieve key performance indicators and warehouse health metrics."""
    init_database(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        
        total_records = cursor.execute("SELECT COUNT(*) FROM historical_prices").fetchone()[0]
        total_commodities = cursor.execute("SELECT COUNT(DISTINCT commodity_id) FROM historical_prices").fetchone()[0]
        total_markets = cursor.execute("SELECT COUNT(DISTINCT market_id) FROM historical_prices").fetchone()[0]
        total_states = cursor.execute("SELECT COUNT(DISTINCT state) FROM markets").fetchone()[0]
        
        avg_price = cursor.execute("SELECT AVG(modal_price) FROM historical_prices").fetchone()[0]
        avg_price = round(avg_price, 2) if avg_price else 0.0

        min_date = cursor.execute("SELECT MIN(arrival_date) FROM historical_prices").fetchone()[0]
        max_date = cursor.execute("SELECT MAX(arrival_date) FROM historical_prices").fetchone()[0]

        synthetic_count = cursor.execute("SELECT COUNT(*) FROM historical_prices WHERE is_synthetic = 1").fetchone()[0]
        actual_count = cursor.execute("SELECT COUNT(*) FROM historical_prices WHERE is_synthetic = 0").fetchone()[0]

        datasets_count = cursor.execute("SELECT COUNT(*) FROM dataset_metadata").fetchone()[0]

        return {
            "total_records": total_records,
            "total_commodities": total_commodities,
            "total_markets": total_markets,
            "total_states": total_states,
            "avg_modal_price": avg_price,
            "date_range": (min_date, max_date),
            "synthetic_count": synthetic_count,
            "actual_count": actual_count,
            "datasets_count": datasets_count,
            "is_populated": total_records > 0
        }


def query_prices(
    commodities: Optional[List[str]] = None,
    states: Optional[List[str]] = None,
    markets: Optional[List[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    limit: Optional[int] = None,
    db_path: Path = DB_PATH
) -> pd.DataFrame:
    """
    Flexible query engine returning Pandas DataFrame with denormalized joins.
    """
    init_database(db_path)
    query = """
        SELECT 
            p.price_id,
            p.arrival_date,
            c.commodity_name AS Commodity,
            c.category AS Category,
            m.market_name AS Market,
            m.district AS District,
            m.state AS State,
            p.variety AS Variety,
            p.min_price AS Min_Price,
            p.max_price AS Max_Price,
            p.modal_price AS Modal_Price,
            p.year AS Year,
            p.month AS Month,
            p.day AS Day,
            p.quarter AS Quarter,
            p.day_name AS Day_Name,
            p.month_name AS Month_Name,
            p.season AS Season,
            p.is_weekend AS Is_Weekend,
            p.is_synthetic AS Is_Synthetic
        FROM historical_prices p
        JOIN commodities c ON p.commodity_id = c.commodity_id
        JOIN markets m ON p.market_id = m.market_id
        WHERE 1=1
    """
    params: List[Any] = []

    if commodities:
        placeholders = ",".join("?" for _ in commodities)
        query += f" AND c.commodity_name IN ({placeholders})"
        params.extend(commodities)

    if states:
        placeholders = ",".join("?" for _ in states)
        query += f" AND m.state IN ({placeholders})"
        params.extend(states)

    if markets:
        placeholders = ",".join("?" for _ in markets)
        query += f" AND m.market_name IN ({placeholders})"
        params.extend(markets)

    if start_date:
        query += " AND p.arrival_date >= ?"
        params.append(start_date)

    if end_date:
        query += " AND p.arrival_date <= ?"
        params.append(end_date)

    query += " ORDER BY p.arrival_date ASC"

    if limit:
        query += f" LIMIT {int(limit)}"

    with get_db_connection(db_path) as conn:
        df = pd.read_sql_query(query, conn, params=params)

    if not df.empty:
        df["Arrival_Date"] = pd.to_datetime(df["arrival_date"])

    return df


def get_filter_options(db_path: Path = DB_PATH) -> Dict[str, List[str]]:
    """Retrieve available unique values for filter dropdowns."""
    init_database(db_path)
    with get_db_connection(db_path) as conn:
        cursor = conn.cursor()
        commodities = [r[0] for r in cursor.execute("SELECT DISTINCT commodity_name FROM commodities ORDER BY commodity_name").fetchall()]
        states = [r[0] for r in cursor.execute("SELECT DISTINCT state FROM markets ORDER BY state").fetchall()]
        districts = [r[0] for r in cursor.execute("SELECT DISTINCT district FROM markets ORDER BY district").fetchall()]
        markets = [r[0] for r in cursor.execute("SELECT DISTINCT market_name FROM markets ORDER BY market_name").fetchall()]
        return {
            "commodities": commodities,
            "states": states,
            "districts": districts,
            "markets": markets
        }


def get_etl_logs(limit: int = 50, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Fetch latest ETL execution logs."""
    init_database(db_path)
    query = """
        SELECT 
            l.log_id,
            l.dataset_id,
            d.filename,
            l.step_name,
            l.status,
            l.details,
            l.timestamp
        FROM etl_processing_logs l
        LEFT JOIN dataset_metadata d ON l.dataset_id = d.dataset_id
        ORDER BY l.log_id DESC
        LIMIT ?
    """
    with get_db_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=[limit])


def get_dataset_history(db_path: Path = DB_PATH) -> pd.DataFrame:
    """Fetch history of ingested datasets."""
    init_database(db_path)
    query = """
        SELECT 
            dataset_id,
            filename,
            source_type,
            total_raw_records,
            clean_records,
            duplicate_records,
            invalid_records,
            date_range_start,
            date_range_end,
            uploaded_at
        FROM dataset_metadata
        ORDER BY dataset_id DESC
    """
    with get_db_connection(db_path) as conn:
        return pd.read_sql_query(query, conn)
