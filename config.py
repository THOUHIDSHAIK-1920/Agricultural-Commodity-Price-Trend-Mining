"""
AgriTrend Analytics - Configuration Module
Academic Data Mining Project: Agricultural Commodity Price Trend Mining
B.Tech Information Technology
"""

from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATABASE_DIR = BASE_DIR / "database"
DB_PATH = DATABASE_DIR / "agritrend.db"
ASSETS_DIR = BASE_DIR / "assets"
SCREENSHOTS_DIR = BASE_DIR / "screenshots"
SAMPLE_DATASET_PATH = DATA_DIR / "sample_commodity_prices.csv"

# App Branding & Metadata
APP_NAME = "AgriTrend Analytics"
APP_TAGLINE = "Intelligent Agricultural Market Insights, Price Pattern Mining and Forecasting"
APP_VERSION = "1.0.0"
ACADEMIC_CREDITS = "Third-Year B.Tech Information Technology - Academic Data Mining Project"

# Visual Palette (Forest & Emerald Agriculture Theme)
THEME_COLORS = {
    "primary": "#1B4332",       # Deep Forest Green
    "secondary": "#2D6A4F",     # Emerald Green
    "accent": "#40916C",        # Medium Sea Green
    "highlight": "#52B788",     # Mint Accent
    "soft_sage": "#D8F3DC",     # Soft Sage Highlight
    "bg_light": "#F8FAF8",      # Crisp Off-White Background
    "surface": "#FFFFFF",       # Card White
    "charcoal": "#1E293B",      # Text Charcoal
    "text_muted": "#64748B",    # Muted Slate Gray
    "border": "#E2E8F0",        # Clean Card Border
    "warning": "#D97706",       # Amber warning
    "danger": "#DC2626",        # Red alert
    "success": "#16A34A",       # Success Green
}

# Plotly Color Palette for Multi-commodity charts
CHART_COLOR_SEQUENCE = [
    "#1B4332", "#2D6A4F", "#40916C", "#52B788", 
    "#74C69D", "#B7E4C7", "#D97706", "#2563EB", 
    "#7C3AED", "#DB2777"
]

# AGMARKNET Column Standard Specifications
EXPECTED_COLUMNS = [
    "Arrival_Date",
    "State",
    "District",
    "Market",
    "Commodity",
    "Variety",
    "Min_Price",
    "Max_Price",
    "Modal_Price"
]

# Flexible Mapping for CSV Import variations
COLUMN_MAPPING_VARIANTS = {
    # Date
    "arrival_date": "Arrival_Date",
    "arrivaldate": "Arrival_Date",
    "date": "Arrival_Date",
    "price_date": "Arrival_Date",
    "pricedate": "Arrival_Date",
    "record_date": "Arrival_Date",
    
    # State
    "state": "State",
    "state_name": "State",
    "statename": "State",
    "state name": "State",
    
    # District
    "district": "District",
    "district_name": "District",
    "districtname": "District",
    "district name": "District",
    
    # Market
    "market": "Market",
    "market_name": "Market",
    "marketname": "Market",
    "market name": "Market",
    "mandi": "Market",
    "mandi_name": "Market",
    
    # Commodity
    "commodity": "Commodity",
    "commodity_name": "Commodity",
    "commodityname": "Commodity",
    "commodity name": "Commodity",
    "crop": "Commodity",
    "crop_name": "Commodity",
    
    # Variety
    "variety": "Variety",
    "variety_name": "Variety",
    "grade": "Variety",
    "variety/grade": "Variety",
    
    # Minimum Price
    "min_price": "Min_Price",
    "minprice": "Min_Price",
    "min_price(rs./quintal)": "Min_Price",
    "min price (rs./quintal)": "Min_Price",
    "minimum_price": "Min_Price",
    "min price": "Min_Price",
    
    # Maximum Price
    "max_price": "Max_Price",
    "maxprice": "Max_Price",
    "max_price(rs./quintal)": "Max_Price",
    "max price (rs./quintal)": "Max_Price",
    "maximum_price": "Max_Price",
    "max price": "Max_Price",
    
    # Modal Price
    "modal_price": "Modal_Price",
    "modalprice": "Modal_Price",
    "modal_price(rs./quintal)": "Modal_Price",
    "modal price (rs./quintal)": "Modal_Price",
    "modal price": "Modal_Price",
    "avg_price": "Modal_Price",
    "average_price": "Modal_Price"
}

# Default Target Commodities
INITIAL_COMMODITIES = [
    "Tomato",
    "Onion",
    "Potato",
    "Rice",
    "Wheat",
    "Cotton",
    "Mustard",
    "Soyabean"
]

# Forecast Options
FORECAST_HORIZONS = [7, 15, 30]

# K-Means Mining Defaults
DEFAULT_CLUSTERS = 3
CLUSTERING_FEATURES = [
    "avg_price",
    "min_price",
    "max_price",
    "price_spread",
    "std_price",
    "volatility_cv",
    "monthly_change_pct"
]
