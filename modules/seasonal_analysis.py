"""
AgriTrend Analytics - Module 2: Seasonal Analysis Engine
Discovers seasonal price rhythms, monthly/quarterly patterns, agricultural seasons
(Kharif, Rabi, Zaid), peak/trough calendar months, and statistical seasonality tests.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from scipy import stats


class SeasonalPriceAnalyzer:
    """Performs calendar, quarterly, and agro-climatic seasonal pattern discovery."""

    MONTH_NAMES = [
        "January", "February", "March", "April", "May", "June",
        "July", "August", "September", "October", "November", "December"
    ]

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        if not self.df.empty and "Arrival_Date" in self.df.columns:
            self.df["Arrival_Date"] = pd.to_datetime(self.df["Arrival_Date"])
            if "Month" not in self.df.columns:
                self.df["Month"] = self.df["Arrival_Date"].dt.month
            if "Month_Name" not in self.df.columns:
                self.df["Month_Name"] = self.df["Arrival_Date"].dt.month_name()
            if "Quarter" not in self.df.columns:
                self.df["Quarter"] = self.df["Arrival_Date"].dt.quarter
            if "Season" not in self.df.columns:
                self.df["Season"] = self.df["Month"].apply(self._assign_season)

    @staticmethod
    def _assign_season(month: int) -> str:
        """Indian Agricultural Seasons classification."""
        if month in [7, 8, 9, 10]:
            return "Kharif (Monsoon)"
        elif month in [11, 12, 1, 2, 3]:
            return "Rabi (Winter)"
        else:
            return "Zaid (Summer)"

    def get_monthly_distribution(self, commodity: Optional[str] = None) -> pd.DataFrame:
        """
        Calculates price statistics across calendar months (Jan to Dec).
        Identifies highest and lowest price months.
        """
        data = self.df
        if commodity and commodity != "All Commodities":
            data = data[data["Commodity"] == commodity]

        if data.empty:
            return pd.DataFrame()

        m_stats = data.groupby("Month").agg(
            Month_Name=("Month_Name", "first"),
            Avg_Price=("Modal_Price", "mean"),
            Median_Price=("Modal_Price", "median"),
            Min_Price=("Min_Price", "min"),
            Max_Price=("Max_Price", "max"),
            Std_Dev=("Modal_Price", "std"),
            Sample_Count=("Modal_Price", "count")
        ).reset_index()

        m_stats["Avg_Price"] = m_stats["Avg_Price"].round(2)
        m_stats["Median_Price"] = m_stats["Median_Price"].round(2)
        m_stats["Min_Price"] = m_stats["Min_Price"].round(2)
        m_stats["Max_Price"] = m_stats["Max_Price"].round(2)
        m_stats["Std_Dev"] = m_stats["Std_Dev"].fillna(0).round(2)

        # Re-index to ensure all 12 months present in order
        m_stats = m_stats.sort_values(by="Month").reset_index(drop=True)
        return m_stats

    def get_quarterly_distribution(self, commodity: Optional[str] = None) -> pd.DataFrame:
        """Calculates price statistics across financial quarters Q1, Q2, Q3, Q4."""
        data = self.df
        if commodity and commodity != "All Commodities":
            data = data[data["Commodity"] == commodity]

        if data.empty:
            return pd.DataFrame()

        q_stats = data.groupby("Quarter").agg(
            Avg_Price=("Modal_Price", "mean"),
            Min_Price=("Min_Price", "min"),
            Max_Price=("Max_Price", "max"),
            Std_Dev=("Modal_Price", "std"),
            Obs_Count=("Modal_Price", "count")
        ).reset_index()

        q_labels = {1: "Q1 (Jan-Mar)", 2: "Q2 (Apr-Jun)", 3: "Q3 (Jul-Sep)", 4: "Q4 (Oct-Dec)"}
        q_stats["Quarter_Label"] = q_stats["Quarter"].map(q_labels)
        q_stats["Avg_Price"] = q_stats["Avg_Price"].round(2)
        q_stats["Min_Price"] = q_stats["Min_Price"].round(2)
        q_stats["Max_Price"] = q_stats["Max_Price"].round(2)
        q_stats["Std_Dev"] = q_stats["Std_Dev"].fillna(0).round(2)

        return q_stats

    def get_seasonal_crops_comparison(self, commodity: Optional[str] = None) -> pd.DataFrame:
        """
        Analyzes historical averages across the three main Indian agricultural seasons:
        Kharif, Rabi, and Zaid.
        """
        data = self.df
        if commodity and commodity != "All Commodities":
            data = data[data["Commodity"] == commodity]

        if data.empty:
            return pd.DataFrame()

        s_stats = data.groupby("Season").agg(
            Avg_Price=("Modal_Price", "mean"),
            Min_Price=("Min_Price", "min"),
            Max_Price=("Max_Price", "max"),
            Std_Dev=("Modal_Price", "std"),
            Record_Count=("Modal_Price", "count")
        ).reset_index()

        s_stats["Avg_Price"] = s_stats["Avg_Price"].round(2)
        s_stats["Min_Price"] = s_stats["Min_Price"].round(2)
        s_stats["Max_Price"] = s_stats["Max_Price"].round(2)
        s_stats["Std_Dev"] = s_stats["Std_Dev"].fillna(0).round(2)
        s_stats["Volatility_CV"] = ((s_stats["Std_Dev"] / s_stats["Avg_Price"]) * 100).round(2)

        return s_stats

    def get_monthly_heatmap_matrix(self, commodity: Optional[str] = None) -> pd.DataFrame:
        """
        Produces a 2D pivot matrix of Year (rows) vs Month (columns)
        for heatmap visualization.
        """
        data = self.df
        if commodity and commodity != "All Commodities":
            data = data[data["Commodity"] == commodity]

        if data.empty:
            return pd.DataFrame()

        data["Year"] = data["Arrival_Date"].dt.year
        data["Month_Num"] = data["Arrival_Date"].dt.month

        pivot = data.pivot_table(
            index="Year",
            columns="Month_Num",
            values="Modal_Price",
            aggfunc="mean"
        ).round(2)

        # Rename column numbers to Month Names
        month_map = {i + 1: name[:3] for i, name in enumerate(self.MONTH_NAMES)}
        pivot.rename(columns=month_map, inplace=True)
        return pivot

    def evaluate_seasonality_strength(self, commodity: Optional[str] = None) -> Dict[str, Any]:
        """
        Conducts statistical one-way ANOVA across calendar months to assess
        whether seasonal variations are statistically significant or random.
        Prevents claiming false seasonal patterns.
        """
        data = self.df
        if commodity and commodity != "All Commodities":
            data = data[data["Commodity"] == commodity]

        if data.empty or len(data["Month"].unique()) < 3:
            return {
                "has_seasonality": False,
                "strength": "Insufficient Observations",
                "f_statistic": 0.0,
                "p_value": 1.0,
                "peak_month": "N/A",
                "trough_month": "N/A",
                "peak_avg_price": 0.0,
                "trough_avg_price": 0.0,
                "price_spread_pct": 0.0,
                "interpretation": "Insufficient historical data to determine seasonality."
            }

        # Monthly groups for ANOVA
        month_groups = [group["Modal_Price"].values for _, group in data.groupby("Month")]
        # Filter groups with at least 2 samples
        valid_groups = [g for g in month_groups if len(g) >= 2]

        if len(valid_groups) >= 2:
            try:
                f_stat, p_val = stats.f_oneway(*valid_groups)
                f_stat = round(float(f_stat), 2)
                p_val = round(float(p_val), 5)
            except Exception:
                f_stat, p_val = 0.0, 1.0
        else:
            f_stat, p_val = 0.0, 1.0

        # Monthly averages
        m_avg = data.groupby("Month_Name")["Modal_Price"].mean()
        peak_month = m_avg.idxmax()
        trough_month = m_avg.idxmin()
        peak_val = round(float(m_avg.max()), 2)
        trough_val = round(float(m_avg.min()), 2)
        spread_pct = round(((peak_val - trough_val) / trough_val) * 100, 2) if trough_val > 0 else 0.0

        # Determine strength
        if p_val < 0.01 and spread_pct > 20:
            strength = "Strong Seasonality"
            has_seasonality = True
            interpretation = (
                f"Statistically robust seasonal variation (p < 0.01, F={f_stat}). "
                f"Peak prices typically occur in {peak_month} (₹{peak_val:,.0f}/qtl) "
                f"and harvest troughs in {trough_month} (₹{trough_val:,.0f}/qtl), "
                f"representing a {spread_pct}% swing."
            )
        elif p_val < 0.05 and spread_pct > 10:
            strength = "Moderate Seasonality"
            has_seasonality = True
            interpretation = (
                f"Moderate seasonal fluctuations detected (p={p_val}, F={f_stat}). "
                f"Prices peak in {peak_month} and trough in {trough_month} ({spread_pct}% variation)."
            )
        else:
            strength = "Weak or Non-Significant Seasonality"
            has_seasonality = False
            interpretation = (
                f"No statistically significant seasonal pattern detected (p={p_val} >= 0.05). "
                "Price movements appear primarily driven by baseline market forces and supply shocks "
                "rather than regular seasonal cycles."
            )

        return {
            "has_seasonality": has_seasonality,
            "strength": strength,
            "f_statistic": f_stat,
            "p_value": p_val,
            "peak_month": peak_month,
            "trough_month": trough_month,
            "peak_avg_price": peak_val,
            "trough_avg_price": trough_val,
            "price_spread_pct": spread_pct,
            "interpretation": interpretation
        }
