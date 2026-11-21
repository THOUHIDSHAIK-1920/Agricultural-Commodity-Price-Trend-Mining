"""
AgriTrend Analytics - Module 2: Commodity Price Trend Analysis
Computes daily trends, monthly/yearly aggregations, volatility metrics, price spreads,
and cross-market comparisons.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple


class PriceTrendAnalyzer:
    """Performs descriptive, temporal, and comparative price trend mining."""

    def __init__(self, df: pd.DataFrame):
        """
        Initializes with warehouse DataFrame containing:
        Arrival_Date, Commodity, Market, District, State, Min_Price, Max_Price, Modal_Price
        """
        self.df = df.copy()
        if not self.df.empty and "Arrival_Date" in self.df.columns:
            self.df["Arrival_Date"] = pd.to_datetime(self.df["Arrival_Date"])
            self.df = self.df.sort_values(by="Arrival_Date").reset_index(drop=True)

    def calculate_summary_metrics(self) -> Dict[str, Any]:
        """Calculates overarching price metrics across the filtered selection."""
        if self.df.empty:
            return {
                "records_count": 0, "avg_modal": 0.0, "min_price": 0.0,
                "max_price": 0.0, "overall_change_pct": 0.0, "volatility_cv": 0.0
            }

        avg_modal = self.df["Modal_Price"].mean()
        min_p = self.df["Min_Price"].min()
        max_p = self.df["Max_Price"].max()
        std_p = self.df["Modal_Price"].std()
        cv = (std_p / avg_modal * 100) if avg_modal > 0 else 0.0

        # Calculate percentage price change from first 30 days to last 30 days
        first_date = self.df["Arrival_Date"].min()
        last_date = self.df["Arrival_Date"].max()
        start_period_p = self.df[self.df["Arrival_Date"] <= first_date + pd.Timedelta(days=30)]["Modal_Price"].mean()
        end_period_p = self.df[self.df["Arrival_Date"] >= last_date - pd.Timedelta(days=30)]["Modal_Price"].mean()

        if pd.notna(start_period_p) and start_period_p > 0 and pd.notna(end_period_p):
            pct_change = ((end_period_p - start_period_p) / start_period_p) * 100
        else:
            pct_change = 0.0

        return {
            "records_count": len(self.df),
            "avg_modal": round(avg_modal, 2),
            "min_price": round(min_p, 2),
            "max_price": round(max_p, 2),
            "overall_change_pct": round(pct_change, 2),
            "volatility_cv": round(cv, 2),
            "std_dev": round(std_p, 2)
        }

    def get_daily_trend(self, commodity: Optional[str] = None) -> pd.DataFrame:
        """
        Computes daily aggregated prices (Min, Max, Modal) with moving averages.
        """
        data = self.df
        if commodity and commodity != "All Commodities":
            data = data[data["Commodity"] == commodity]

        if data.empty:
            return pd.DataFrame()

        daily = data.groupby("Arrival_Date").agg(
            Min_Price=("Min_Price", "min"),
            Max_Price=("Max_Price", "max"),
            Modal_Price=("Modal_Price", "mean")
        ).reset_index()

        daily["Modal_Price"] = daily["Modal_Price"].round(2)
        daily["Min_Price"] = daily["Min_Price"].round(2)
        daily["Max_Price"] = daily["Max_Price"].round(2)
        daily["Price_Spread"] = (daily["Max_Price"] - daily["Min_Price"]).round(2)

        # 7-day and 30-day Rolling Moving Averages
        daily["MA_7"] = daily["Modal_Price"].rolling(window=7, min_periods=1).mean().round(2)
        daily["MA_30"] = daily["Modal_Price"].rolling(window=30, min_periods=1).mean().round(2)

        # Price percentage changes
        daily["Daily_Change_Pct"] = daily["Modal_Price"].pct_change().fillna(0).round(4) * 100

        return daily

    def get_monthly_average_prices(self, commodity: Optional[str] = None) -> pd.DataFrame:
        """
        Aggregates price trends by Year-Month.
        Calculates Month-over-Month (MoM) growth percentage.
        """
        data = self.df
        if commodity and commodity != "All Commodities":
            data = data[data["Commodity"] == commodity]

        if data.empty:
            return pd.DataFrame()

        data["YearMonth"] = data["Arrival_Date"].dt.to_period("M").dt.to_timestamp()
        monthly = data.groupby("YearMonth").agg(
            Avg_Modal=("Modal_Price", "mean"),
            Min_Price=("Min_Price", "min"),
            Max_Price=("Max_Price", "max"),
            Std_Dev=("Modal_Price", "std"),
            Record_Count=("Modal_Price", "count")
        ).reset_index()

        monthly["Avg_Modal"] = monthly["Avg_Modal"].round(2)
        monthly["Min_Price"] = monthly["Min_Price"].round(2)
        monthly["Max_Price"] = monthly["Max_Price"].round(2)
        monthly["Std_Dev"] = monthly["Std_Dev"].fillna(0).round(2)
        monthly["MoM_Change_Pct"] = (monthly["Avg_Modal"].pct_change().fillna(0) * 100).round(2)
        monthly["Period"] = monthly["YearMonth"].dt.strftime("%b %Y")

        return monthly

    def get_yearly_average_prices(self, commodity: Optional[str] = None) -> pd.DataFrame:
        """
        Aggregates price trends by Calendar Year.
        Calculates Year-over-Year (YoY) growth percentage.
        """
        data = self.df
        if commodity and commodity != "All Commodities":
            data = data[data["Commodity"] == commodity]

        if data.empty:
            return pd.DataFrame()

        data["Year"] = data["Arrival_Date"].dt.year
        yearly = data.groupby("Year").agg(
            Avg_Modal=("Modal_Price", "mean"),
            Min_Price=("Min_Price", "min"),
            Max_Price=("Max_Price", "max"),
            Std_Dev=("Modal_Price", "std"),
            Record_Count=("Modal_Price", "count")
        ).reset_index()

        yearly["Avg_Modal"] = yearly["Avg_Modal"].round(2)
        yearly["Min_Price"] = yearly["Min_Price"].round(2)
        yearly["Max_Price"] = yearly["Max_Price"].round(2)
        yearly["Std_Dev"] = yearly["Std_Dev"].fillna(0).round(2)
        yearly["YoY_Change_Pct"] = (yearly["Avg_Modal"].pct_change().fillna(0) * 100).round(2)

        return yearly

    def get_commodity_comparison(self, top_n: int = 8) -> pd.DataFrame:
        """
        Compares average modal prices and volatilities across commodities.
        """
        if self.df.empty:
            return pd.DataFrame()

        comp = self.df.groupby("Commodity").agg(
            Avg_Price=("Modal_Price", "mean"),
            Min_Observed=("Min_Price", "min"),
            Max_Observed=("Max_Price", "max"),
            Std_Dev=("Modal_Price", "std"),
            Total_Volume_Obs=("Modal_Price", "count")
        ).reset_index()

        comp["Avg_Price"] = comp["Avg_Price"].round(2)
        comp["Min_Observed"] = comp["Min_Observed"].round(2)
        comp["Max_Observed"] = comp["Max_Observed"].round(2)
        comp["Std_Dev"] = comp["Std_Dev"].fillna(0).round(2)
        comp["Volatility_CV"] = ((comp["Std_Dev"] / comp["Avg_Price"]) * 100).round(2)
        comp["Spread"] = (comp["Max_Observed"] - comp["Min_Observed"]).round(2)

        comp = comp.sort_values(by="Avg_Price", ascending=False).head(top_n).reset_index(drop=True)
        return comp

    def get_market_comparison(self, commodity: str) -> pd.DataFrame:
        """
        Compares prices for a specific commodity across different mandis/markets.
        """
        data = self.df[self.df["Commodity"] == commodity]
        if data.empty:
            return pd.DataFrame()

        m_comp = data.groupby(["State", "District", "Market"]).agg(
            Avg_Price=("Modal_Price", "mean"),
            Min_Price=("Min_Price", "min"),
            Max_Price=("Max_Price", "max"),
            Std_Dev=("Modal_Price", "std"),
            Obs_Count=("Modal_Price", "count")
        ).reset_index()

        m_comp["Avg_Price"] = m_comp["Avg_Price"].round(2)
        m_comp["Min_Price"] = m_comp["Min_Price"].round(2)
        m_comp["Max_Price"] = m_comp["Max_Price"].round(2)
        m_comp["Std_Dev"] = m_comp["Std_Dev"].fillna(0).round(2)
        m_comp["Volatility_CV"] = ((m_comp["Std_Dev"] / m_comp["Avg_Price"]) * 100).round(2)

        m_comp = m_comp.sort_values(by="Avg_Price", ascending=False).reset_index(drop=True)
        return m_comp
