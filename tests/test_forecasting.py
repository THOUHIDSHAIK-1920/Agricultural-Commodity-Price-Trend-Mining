"""
Unit and Integration Tests for Module 3: Time-Series Forecasting & Regression
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.forecasting import CommodityPriceForecaster


@pytest.fixture
def time_series_data():
    """Generates synthetic daily time series with clear trend and seasonality."""
    dates = pd.date_range("2023-01-01", periods=180, freq="2D")
    records = []
    base = 2200
    for i, d in enumerate(dates):
        trend = i * 2.5
        seasonal = 200 * np.sin(2 * np.pi * d.month / 12)
        noise = np.random.normal(0, 40)
        p = round(base + trend + seasonal + noise, 2)
        records.append({
            "Arrival_Date": d,
            "Commodity": "Wheat",
            "Market": "Khanna Mandi",
            "Min_Price": round(p * 0.95, 2),
            "Max_Price": round(p * 1.05, 2),
            "Modal_Price": p
        })
    return pd.DataFrame(records)


def test_chronological_split(time_series_data):
    """Test chronological split to ensure zero future data leakage."""
    forecaster = CommodityPriceForecaster(time_series_data, commodity="Wheat")
    train_df, test_df = forecaster.train_test_split_chronological(test_pct=0.15)

    assert len(train_df) + len(test_df) == len(forecaster.df)
    # The maximum training date must be strictly earlier than minimum test date
    assert train_df["Arrival_Date"].max() < test_df["Arrival_Date"].min()


def test_arima_forecasting(time_series_data):
    """Test ARIMA model fitting, evaluation metrics, and future horizon."""
    forecaster = CommodityPriceForecaster(time_series_data, commodity="Wheat")
    res = forecaster.forecast_arima(horizon_days=15, test_pct=0.15, order=(1, 1, 1))

    assert res["success"] is True
    assert "metrics" in res
    m = res["metrics"]
    assert "MAE" in m and m["MAE"] > 0
    assert "RMSE" in m and m["RMSE"] > 0
    assert "MAPE" in m and m["MAPE"] >= 0

    future_df = res["future_forecast"]
    assert len(future_df) == 15
    assert "CI_Lower_95" in future_df.columns
    assert "CI_Upper_95" in future_df.columns
    # Predictions must be non-negative
    assert (future_df["Forecast_Price"] >= 0).all()
    assert (future_df["CI_Lower_95"] <= future_df["Forecast_Price"]).all()


def test_linear_regression_forecasting(time_series_data):
    """Test Linear Regression model fitting and trend calculation."""
    forecaster = CommodityPriceForecaster(time_series_data, commodity="Wheat")
    res = forecaster.forecast_linear_regression(horizon_days=15, test_pct=0.15)

    assert res["success"] is True
    assert "metrics" in res
    assert "slope_per_day" in res
    assert res["slope_per_day"] > 0  # We synthesized an upward trend
    future_df = res["future_forecast"]
    assert len(future_df) == 15
    assert (future_df["Forecast_Price"] >= 0).all()


def test_comparative_evaluation(time_series_data):
    """Test side-by-side benchmark comparison."""
    forecaster = CommodityPriceForecaster(time_series_data, commodity="Wheat")
    comp = forecaster.compare_models(horizon_days=7)

    assert comp["arima"]["success"] is True
    assert comp["linear_regression"]["success"] is True
    assert not comp["metrics_comparison_table"].empty
    assert len(comp["metrics_comparison_table"]) == 2
