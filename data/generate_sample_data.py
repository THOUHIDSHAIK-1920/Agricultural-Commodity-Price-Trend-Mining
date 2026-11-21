"""
Generate realistic AGMARKNET format sample dataset for AgriTrend Analytics.
Labeled explicitly as SYNTHETIC DEMONSTRATION DATA (Based on AGMARKNET Standards).
"""

from datetime import datetime
import numpy as np
import pandas as pd
from pathlib import Path

np.random.seed(42)

start_date = datetime(2023, 1, 1)
end_date = datetime(2026, 10, 31)
date_range = pd.date_range(start=start_date, end=end_date, freq="3D")

commodities_info = {
    "Tomato": {
        "base": 1800,
        "trend": 15,
        "volatility": 350,
        "seasonality": lambda m: (
            1800 * np.sin(2 * np.pi * (m - 4) / 12)
            if m in [6, 7, 8, 9]
            else -300 * np.cos(2 * np.pi * m / 12)
        ),
        "markets": [
            ("Karnataka", "Kolar", "Kolar Mandi", "Hybrid"),
            ("Maharashtra", "Nashik", "Pimpalgaon", "Deshi"),
            ("Uttar Pradesh", "Agra", "Agra Mandi", "Local"),
        ],
    },
    "Onion": {
        "base": 1900,
        "trend": 12,
        "volatility": 220,
        "seasonality": lambda m: (
            1200 * np.sin(2 * np.pi * (m - 7) / 12)
            if m in [9, 10, 11]
            else -400 * np.sin(2 * np.pi * m / 12)
        ),
        "markets": [
            ("Maharashtra", "Nashik", "Lasalgaon", "Nasik Red"),
            ("Maharashtra", "Pune", "Pune Mandi", "White"),
            ("Madhya Pradesh", "Indore", "Indore Mandi", "Local"),
        ],
    },
    "Potato": {
        "base": 1350,
        "trend": 8,
        "volatility": 90,
        "seasonality": lambda m: 450 * np.sin(2 * np.pi * (m - 8) / 12),
        "markets": [
            ("Uttar Pradesh", "Agra", "Agra Mandi", "Jyoti"),
            ("West Bengal", "Hooghly", "Sheoraphuli", "Kufri Bahar"),
            ("Punjab", "Ludhiana", "Ludhiana Mandi", "Local"),
        ],
    },
    "Rice": {
        "base": 3100,
        "trend": 10,
        "volatility": 70,
        "seasonality": lambda m: 150 * np.sin(2 * np.pi * (m - 9) / 12),
        "markets": [
            ("Punjab", "Khanna", "Khanna Mandi", "Basmati"),
            ("West Bengal", "Burdwan", "Memari", "Common"),
            ("Karnataka", "Bangalore Urban", "Yeshwanthpur", "Sona Masuri"),
        ],
    },
    "Wheat": {
        "base": 2350,
        "trend": 14,
        "volatility": 80,
        "seasonality": lambda m: (
            -250 if m in [4, 5] else 180 * np.cos(2 * np.pi * (m - 1) / 12)
        ),
        "markets": [
            ("Punjab", "Khanna", "Khanna Mandi", "Dara"),
            ("Uttar Pradesh", "Hapur", "Hapur Mandi", "Sharbati"),
            ("Madhya Pradesh", "Ujjain", "Ujjain Mandi", "Kalyan Sona"),
        ],
    },
    "Cotton": {
        "base": 6800,
        "trend": 25,
        "volatility": 300,
        "seasonality": lambda m: 600 * np.sin(2 * np.pi * (m - 10) / 12),
        "markets": [
            ("Gujarat", "Rajkot", "Rajkot Mandi", "Bunny"),
            ("Maharashtra", "Ahmednagar", "Rahuri", "Medium Staple"),
        ],
    },
    "Mustard": {
        "base": 5200,
        "trend": 18,
        "volatility": 160,
        "seasonality": lambda m: (
            -400 if m in [3, 4] else 250 * np.sin(2 * np.pi * (m - 11) / 12)
        ),
        "markets": [
            ("Uttar Pradesh", "Agra", "Agra Mandi", "Black Mustard"),
            ("Gujarat", "Rajkot", "Rajkot Mandi", "Yellow Mustard"),
        ],
    },
    "Soyabean": {
        "base": 4600,
        "trend": 20,
        "volatility": 180,
        "seasonality": lambda m: (
            -350 if m in [10, 11] else 300 * np.cos(2 * np.pi * (m - 6) / 12)
        ),
        "markets": [
            ("Madhya Pradesh", "Indore", "Indore Mandi", "Yellow"),
            ("Maharashtra", "Ahmednagar", "Rahuri", "Yellow"),
        ],
    },
}

records = []
for comm, config in commodities_info.items():
    for dt in date_range:
        day_idx = (dt - start_date).days
        m = dt.month
        trend_val = (day_idx / 365.25) * config["trend"] * 12
        seasonal_val = config["seasonality"](m)

        for state, district, market, variety in config["markets"]:
            market_offset = np.random.normal(0, config["volatility"] * 0.4)
            random_noise = np.random.normal(0, config["volatility"] * 0.6)

            modal_price = (
                config["base"]
                + trend_val
                + seasonal_val
                + market_offset
                + random_noise
            )
            modal_price = max(modal_price, config["base"] * 0.45)
            modal_price = round(modal_price, 0)

            spread_pct = np.random.uniform(0.04, 0.10)
            min_price = round(modal_price * (1 - spread_pct), 0)
            max_price = round(modal_price * (1 + spread_pct), 0)

            records.append(
                {
                    "Arrival_Date": dt.strftime("%d/%m/%Y"),
                    "State": state,
                    "District": district,
                    "Market": market,
                    "Commodity": comm,
                    "Variety": variety,
                    "Min_Price": min_price,
                    "Max_Price": max_price,
                    "Modal_Price": modal_price,
                }
            )

df = pd.DataFrame(records)

# Let's add a few realistic dirty rows (a couple duplicates, a missing variety) to prove ETL cleaning!
# Duplicate a few rows:
duplicates = df.sample(n=12, random_state=42)
df_with_noise = pd.concat([df, duplicates], ignore_index=True)

out_file = Path("AgriTrend-Analytics/data/sample_commodity_prices.csv")
df_with_noise.to_csv(out_file, index=False)
print(f"Generated {len(df_with_noise)} rows into {out_file}")
print(f"Commodities: {df_with_noise['Commodity'].unique().tolist()}")
print(f"Markets count: {df_with_noise['Market'].nunique()}")
