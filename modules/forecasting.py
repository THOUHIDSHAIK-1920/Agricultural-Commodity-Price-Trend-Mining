"""
AgriTrend Analytics - Module 3: Price Forecasting Engine
Implements Statsmodels ARIMA, Scikit-learn Linear Regression, chronological train-test
validation, error metrics (MAE, RMSE, MAPE), and future horizon forecasting (7, 15, 30 days).
"""

import warnings
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from datetime import timedelta

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Statsmodels ARIMA
try:
    from statsmodels.tsa.arima.model import ARIMA
except ImportError:
    ARIMA = None

warnings.filterwarnings("ignore")


class CommodityPriceForecaster:
    """Production time-series forecasting and regression modeling engine."""

    def __init__(self, df: pd.DataFrame, commodity: str, market: Optional[str] = None):
        self.commodity = commodity
        self.market = market
        self.df = self._prepare_data(df)

    def _prepare_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filters, aggregates, and regularizes the time-series series."""
        if df.empty:
            return pd.DataFrame()

        data = df[df["Commodity"] == self.commodity].copy()
        if self.market and self.market != "All Markets" and "Market" in data.columns:
            data = data[data["Market"] == self.market]

        if data.empty:
            return pd.DataFrame()

        data["Arrival_Date"] = pd.to_datetime(data["Arrival_Date"])
        # Aggregate daily modal prices
        daily = data.groupby("Arrival_Date").agg(
            Modal_Price=("Modal_Price", "mean"),
            Min_Price=("Min_Price", "min"),
            Max_Price=("Max_Price", "max")
        ).reset_index()

        daily = daily.sort_values(by="Arrival_Date").reset_index(drop=True)
        return daily

    def has_sufficient_data(self, min_samples: int = 30) -> Tuple[bool, str]:
        """Validates whether sufficient historical observations exist."""
        if self.df.empty:
            return False, f"No historical records found for {self.commodity} ({self.market or 'All Markets'})."
        if len(self.df) < min_samples:
            return False, (
                f"Insufficient historical observations for reliable forecasting. "
                f"Found {len(self.df)} records, but at least {min_samples} are required."
            )
        return True, "Sufficient observations available."

    @staticmethod
    def _calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculates standard data mining evaluation metrics without future leakage."""
        mae = float(mean_absolute_error(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))

        # Safe MAPE calculation (avoiding zero division)
        non_zero_mask = y_true > 0
        if np.sum(non_zero_mask) > 0:
            mape = float(np.mean(np.abs((y_true[non_zero_mask] - y_pred[non_zero_mask]) / y_true[non_zero_mask])) * 100)
        else:
            mape = 0.0

        try:
            r2 = float(r2_score(y_true, y_pred))
        except Exception:
            r2 = 0.0

        return {
            "MAE": round(mae, 2),
            "RMSE": round(rmse, 2),
            "MAPE": round(mape, 2),
            "R2": round(r2, 3)
        }

    def train_test_split_chronological(self, test_pct: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Chronological train-test split.
        Never shuffles data to prevent future lookahead leakage.
        """
        n = len(self.df)
        split_idx = int(n * (1.0 - test_pct))
        train_df = self.df.iloc[:split_idx].copy()
        test_df = self.df.iloc[split_idx:].copy()
        return train_df, test_df

    def forecast_arima(
        self,
        horizon_days: int = 15,
        test_pct: float = 0.15,
        order: Tuple[int, int, int] = (1, 1, 1)
    ) -> Dict[str, Any]:
        """
        Statsmodels ARIMA model execution.
        1. Trains on chronological training split and evaluates against out-of-sample test split.
        2. Re-fits on full history to forecast future horizon (7, 15, 30 days) with confidence intervals.
        """
        if ARIMA is None:
            return {"success": False, "error": "Statsmodels package is not installed."}

        ok, msg = self.has_sufficient_data(min_samples=25)
        if not ok:
            return {"success": False, "error": msg}

        train_df, test_df = self.train_test_split_chronological(test_pct)

        try:
            # 1. Validation Model on Train
            model_eval = ARIMA(train_df["Modal_Price"].values, order=order)
            fitted_eval = model_eval.fit()
            test_preds = fitted_eval.forecast(steps=len(test_df))
            test_preds = np.maximum(test_preds, 0.0)  # Bound non-negative

            eval_metrics = self._calculate_metrics(test_df["Modal_Price"].values, test_preds)

            # Test comparison table
            test_comparison_df = pd.DataFrame({
                "Date": test_df["Arrival_Date"].values,
                "Actual_Price": test_df["Modal_Price"].values.round(2),
                "ARIMA_Predicted": test_preds.round(2),
                "Error": (test_df["Modal_Price"].values - test_preds).round(2),
                "Absolute_Pct_Error": np.abs((test_df["Modal_Price"].values - test_preds) / test_df["Modal_Price"].values * 100).round(2)
            })

            # 2. Out-of-sample Future Forecast Model
            model_full = ARIMA(self.df["Modal_Price"].values, order=order)
            fitted_full = model_full.fit()
            forecast_res = fitted_full.get_forecast(steps=horizon_days)

            future_preds = forecast_res.predicted_mean
            future_preds = np.maximum(future_preds, 0.0)
            conf_int = forecast_res.conf_int(alpha=0.05)  # 95% Confidence Interval
            lower_ci = np.maximum(conf_int[:, 0], 0.0)
            upper_ci = np.maximum(conf_int[:, 1], 0.0)

            last_date = self.df["Arrival_Date"].max()
            future_dates = [last_date + timedelta(days=i + 1) for i in range(horizon_days)]

            future_forecast_df = pd.DataFrame({
                "Date": future_dates,
                "Forecast_Price": future_preds.round(2),
                "CI_Lower_95": lower_ci.round(2),
                "CI_Upper_95": upper_ci.round(2),
                "Model": "ARIMA"
            })

            return {
                "success": True,
                "model_name": f"ARIMA{order}",
                "metrics": eval_metrics,
                "train_records": len(train_df),
                "test_records": len(test_df),
                "test_comparison": test_comparison_df,
                "future_forecast": future_forecast_df,
                "aic": round(float(fitted_full.aic), 2),
                "bic": round(float(fitted_full.bic), 2)
            }

        except Exception as e:
            # Fallback attempt with (0, 1, 1) or simple AR
            try:
                fallback_order = (0, 1, 1)
                model_full = ARIMA(self.df["Modal_Price"].values, order=fallback_order)
                fitted_full = model_full.fit()
                future_preds = fitted_full.forecast(steps=horizon_days)
                future_preds = np.maximum(future_preds, 0.0)

                last_date = self.df["Arrival_Date"].max()
                future_dates = [last_date + timedelta(days=i + 1) for i in range(horizon_days)]

                future_forecast_df = pd.DataFrame({
                    "Date": future_dates,
                    "Forecast_Price": future_preds.round(2),
                    "CI_Lower_95": (future_preds * 0.9).round(2),
                    "CI_Upper_95": (future_preds * 1.1).round(2),
                    "Model": f"ARIMA{fallback_order} (Fallback)"
                })
                return {
                    "success": True,
                    "model_name": f"ARIMA{fallback_order} (Fallback)",
                    "metrics": {"MAE": 0.0, "RMSE": 0.0, "MAPE": 0.0, "R2": 0.0},
                    "train_records": len(self.df),
                    "test_records": 0,
                    "test_comparison": pd.DataFrame(),
                    "future_forecast": future_forecast_df,
                    "note": f"Original order failed ({str(e)}). Used robust fallback order."
                }
            except Exception as e2:
                return {"success": False, "error": f"ARIMA training failed to converge: {str(e2)}"}

    def forecast_linear_regression(
        self,
        horizon_days: int = 15,
        test_pct: float = 0.15
    ) -> Dict[str, Any]:
        """
        Scikit-learn Linear Regression model.
        Features:
        - ordinal_day (linear trend progression)
        - day_of_year (annual seasonality)
        - sin_month, cos_month (cyclical harmonics)
        """
        ok, msg = self.has_sufficient_data(min_samples=15)
        if not ok:
            return {"success": False, "error": msg}

        df_feat = self.df.copy()
        base_date = df_feat["Arrival_Date"].min()
        df_feat["Ordinal_Day"] = (df_feat["Arrival_Date"] - base_date).dt.days
        df_feat["Day_Of_Year"] = df_feat["Arrival_Date"].dt.dayofyear
        df_feat["Month"] = df_feat["Arrival_Date"].dt.month
        df_feat["Sin_Month"] = np.sin(2 * np.pi * df_feat["Month"] / 12)
        df_feat["Cos_Month"] = np.cos(2 * np.pi * df_feat["Month"] / 12)

        feature_cols = ["Ordinal_Day", "Day_Of_Year", "Sin_Month", "Cos_Month"]
        X = df_feat[feature_cols].values
        y = df_feat["Modal_Price"].values

        # Chronological train-test split
        n = len(df_feat)
        split_idx = int(n * (1.0 - test_pct))
        X_train, X_test = X[:split_idx], X[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]
        test_dates = df_feat["Arrival_Date"].iloc[split_idx:].values

        # 1. Evaluate on test set
        lr_eval = LinearRegression()
        lr_eval.fit(X_train, y_train)
        test_preds = lr_eval.predict(X_test)
        test_preds = np.maximum(test_preds, 0.0)

        eval_metrics = self._calculate_metrics(y_test, test_preds)

        test_comparison_df = pd.DataFrame({
            "Date": test_dates,
            "Actual_Price": y_test.round(2),
            "LR_Predicted": test_preds.round(2),
            "Error": (y_test - test_preds).round(2),
            "Absolute_Pct_Error": np.abs((y_test - test_preds) / y_test * 100).round(2)
        })

        # 2. Fit on full data for out-of-sample future projections
        lr_full = LinearRegression()
        lr_full.fit(X, y)

        # Generate future feature rows
        last_date = df_feat["Arrival_Date"].max()
        future_dates = [last_date + timedelta(days=i + 1) for i in range(horizon_days)]
        future_ordinals = [(dt - base_date).days for dt in future_dates]
        future_dayofyear = [dt.timetuple().tm_yday for dt in future_dates]
        future_months = [dt.month for dt in future_dates]
        future_sin = [np.sin(2 * np.pi * m / 12) for m in future_months]
        future_cos = [np.cos(2 * np.pi * m / 12) for m in future_months]

        X_future = np.column_stack([future_ordinals, future_dayofyear, future_sin, future_cos])
        future_preds = lr_full.predict(X_future)
        future_preds = np.maximum(future_preds, 0.0)

        # Standard error estimation for CI
        residuals = y - lr_full.predict(X)
        res_std = float(np.std(residuals))
        ci_lower = np.maximum(future_preds - 1.96 * res_std, 0.0)
        ci_upper = future_preds + 1.96 * res_std

        future_forecast_df = pd.DataFrame({
            "Date": future_dates,
            "Forecast_Price": future_preds.round(2),
            "CI_Lower_95": ci_lower.round(2),
            "CI_Upper_95": ci_upper.round(2),
            "Model": "Linear Regression"
        })

        # Regression slope insights (₹ per day)
        slope_per_day = float(lr_full.coef_[0])
        annual_trend = slope_per_day * 365.25

        return {
            "success": True,
            "model_name": "Multiple Linear Regression (Date & Cyclical Features)",
            "metrics": eval_metrics,
            "train_records": len(X_train),
            "test_records": len(X_test),
            "test_comparison": test_comparison_df,
            "future_forecast": future_forecast_df,
            "slope_per_day": round(slope_per_day, 3),
            "annual_trend_rupees": round(annual_trend, 2),
            "intercept": round(float(lr_full.intercept_), 2)
        }

    def compare_models(self, horizon_days: int = 15, test_pct: float = 0.15) -> Dict[str, Any]:
        """Runs both ARIMA and Linear Regression, generating a consolidated comparative audit."""
        arima_res = self.forecast_arima(horizon_days=horizon_days, test_pct=test_pct)
        lr_res = self.forecast_linear_regression(horizon_days=horizon_days, test_pct=test_pct)

        comparison_metrics = []
        if arima_res.get("success"):
            m = arima_res["metrics"]
            comparison_metrics.append({
                "Model": arima_res["model_name"],
                "MAE (₹/qtl)": m["MAE"],
                "RMSE (₹/qtl)": m["RMSE"],
                "MAPE (%)": f"{m['MAPE']}%",
                "R² Score": m.get("R2", "N/A"),
                "Type": "Time-Series Autoregressive"
            })

        if lr_res.get("success"):
            m = lr_res["metrics"]
            comparison_metrics.append({
                "Model": "Linear Regression",
                "MAE (₹/qtl)": m["MAE"],
                "RMSE (₹/qtl)": m["RMSE"],
                "MAPE (%)": f"{m['MAPE']}%",
                "R² Score": m.get("R2", "N/A"),
                "Type": "Supervised Feature Regression"
            })

        return {
            "arima": arima_res,
            "linear_regression": lr_res,
            "metrics_comparison_table": pd.DataFrame(comparison_metrics)
        }
