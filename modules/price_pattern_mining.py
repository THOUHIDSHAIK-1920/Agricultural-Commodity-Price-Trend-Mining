"""
AgriTrend Analytics - Module 2: Price Pattern Mining using K-Means Clustering
Extracts commodity-level price behavior features, standardizes metrics, performs K-Means
clustering, calculates PCA projections, and produces data-driven cluster interpretations.
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional, Tuple
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score


class CommodityPriceClusterMiner:
    """Discovers behavioral commodity groupings based on multi-dimensional price features."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        if not self.df.empty and "Arrival_Date" in self.df.columns:
            self.df["Arrival_Date"] = pd.to_datetime(self.df["Arrival_Date"])

    def extract_commodity_features(self) -> pd.DataFrame:
        """
        Engineers meaningful commodity-level price behaviour features:
        - avg_price: Baseline price magnitude (₹/quintal)
        - min_price: Absolute floor observed
        - max_price: Absolute ceiling observed
        - price_spread: Ceiling - Floor
        - std_price: Price dispersion (standard deviation)
        - volatility_cv: Coefficient of variation (std / mean * 100)
        - avg_monthly_pct_change: Average absolute month-over-month price change %
        """
        if self.df.empty or "Commodity" not in self.df.columns:
            return pd.DataFrame()

        records = []
        for comm, group in self.df.groupby("Commodity"):
            if len(group) < 3:
                continue

            avg_p = group["Modal_Price"].mean()
            min_p = group["Min_Price"].min()
            max_p = group["Max_Price"].max()
            std_p = group["Modal_Price"].std()
            spread = max_p - min_p
            cv = (std_p / avg_p * 100) if avg_p > 0 else 0.0

            # Compute monthly percentage changes
            group_sorted = group.sort_values(by="Arrival_Date").copy()
            group_sorted["YearMonth"] = group_sorted["Arrival_Date"].dt.to_period("M")
            monthly_means = group_sorted.groupby("YearMonth")["Modal_Price"].mean()
            if len(monthly_means) > 1:
                monthly_pcts = monthly_means.pct_change().dropna().abs() * 100
                avg_monthly_change = monthly_pcts.mean()
            else:
                avg_monthly_change = 0.0

            records.append({
                "Commodity": comm,
                "avg_price": round(avg_p, 2),
                "min_price": round(min_p, 2),
                "max_price": round(max_p, 2),
                "price_spread": round(spread, 2),
                "std_price": round(std_p, 2),
                "volatility_cv": round(cv, 2),
                "avg_monthly_pct_change": round(avg_monthly_change, 2),
                "observation_count": len(group)
            })

        return pd.DataFrame(records)

    def calculate_elbow_and_silhouette(self, max_k: int = 6) -> Dict[str, Any]:
        """Calculates inertia (Elbow) and Silhouette scores for k=2..max_k."""
        features_df = self.extract_commodity_features()
        n_samples = len(features_df)
        if n_samples < 3:
            return {"k_values": [], "inertias": [], "silhouette_scores": []}

        feature_cols = [
            "avg_price", "min_price", "max_price", "price_spread",
            "std_price", "volatility_cv", "avg_monthly_pct_change"
        ]
        X = features_df[feature_cols].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        max_allowed_k = min(max_k, n_samples - 1)
        k_values = list(range(2, max_allowed_k + 1))
        inertias = []
        silhouettes = []

        for k in k_values:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            labels = kmeans.fit_predict(X_scaled)
            inertias.append(round(float(kmeans.inertia_), 2))
            score = silhouette_score(X_scaled, labels)
            silhouettes.append(round(float(score), 3))

        return {
            "k_values": k_values,
            "inertias": inertias,
            "silhouette_scores": silhouettes
        }

    def perform_clustering(self, n_clusters: int = 3) -> Dict[str, Any]:
        """
        Executes Scikit-learn K-Means, standardizes features, applies PCA,
        and dynamically assigns cluster labels based on actual centroid properties.
        """
        features_df = self.extract_commodity_features()
        n_samples = len(features_df)

        if n_samples < 2:
            features_df["Cluster"] = 0
            features_df["Cluster_Name"] = "Single Commodity"
            features_df["PCA1"] = 0.0
            features_df["PCA2"] = 0.0
            return {
                "n_clusters": 1,
                "silhouette_score": 0.0,
                "explained_variance": [100.0, 0.0],
                "features_df": features_df,
                "cluster_stats_df": pd.DataFrame([{
                    "Cluster_ID": 0,
                    "Behavior_Label": "Single Crop Focus",
                    "Short_Tag": "Single Crop",
                    "Commodity_Count": n_samples,
                    "Commodities": ", ".join(features_df["Commodity"].tolist()),
                    "Avg_Cluster_Price": features_df["avg_price"].mean() if not features_df.empty else 0.0,
                    "Avg_Volatility_CV": features_df["volatility_cv"].mean() if not features_df.empty else 0.0,
                    "Avg_Monthly_Change_Pct": 0.0,
                    "Description": "Insufficient commodities for multi-cluster segmentation."
                }]),
                "feature_names": feature_cols
            }

        if n_samples < n_clusters:
            n_clusters = max(2, min(n_clusters, n_samples))

        feature_cols = [
            "avg_price", "min_price", "max_price", "price_spread",
            "std_price", "volatility_cv", "avg_monthly_pct_change"
        ]
        X = features_df[feature_cols].values

        # Standardize features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # Fit K-Means
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X_scaled)
        features_df["Cluster"] = cluster_labels

        # Calculate Silhouette Score
        if n_samples > n_clusters:
            sil_score = round(float(silhouette_score(X_scaled, cluster_labels)), 3)
        else:
            sil_score = 0.0

        # PCA Dimensionality Reduction for 2D Visualization
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(X_scaled)
        features_df["PCA1"] = np.round(X_pca[:, 0], 3)
        features_df["PCA2"] = np.round(X_pca[:, 1], 3)
        explained_variance = [round(float(v) * 100, 2) for v in pca.explained_variance_ratio_]

        # Calculate Cluster Centroid Statistics & Dynamic Interpretations
        cluster_stats = []
        mean_overall_volatility = features_df["volatility_cv"].mean()
        mean_overall_price = features_df["avg_price"].mean()

        for c_id in range(n_clusters):
            c_data = features_df[features_df["Cluster"] == c_id]
            if c_data.empty:
                continue

            c_avg_price = c_data["avg_price"].mean()
            c_avg_volatility = c_data["volatility_cv"].mean()
            c_avg_monthly_change = c_data["avg_monthly_pct_change"].mean()
            commodities_list = c_data["Commodity"].tolist()

            # Dynamic, data-driven interpretation based on actual centroid characteristics
            if c_avg_volatility >= mean_overall_volatility * 1.15:
                behavior = "High Price Volatility & High Market Fluctuation"
                desc = (
                    f"Exhibits pronounced price swings (Avg Volatility: {c_avg_volatility:.1f}%, "
                    f"MoM Change: {c_avg_monthly_change:.1f}%). Highly sensitive to supply shocks, "
                    f"monsoon weather, or storage shelf-life."
                )
                tag = "High Fluctuation"
            elif c_avg_volatility <= mean_overall_volatility * 0.85:
                behavior = "Relatively Stable Price Behaviour (Staple Commodities)"
                desc = (
                    f"Characterized by steady, predictable pricing and low volatility (Avg CV: {c_avg_volatility:.1f}%). "
                    f"Typically supported by steady consumer demand, MSP, or large buffer stocks."
                )
                tag = "Stable"
            else:
                if c_avg_price > mean_overall_price:
                    behavior = "Premium Value with Moderate Cyclical Movement"
                    desc = (
                        f"Higher price tier (Avg: ₹{c_avg_price:,.0f}/qtl) with balanced, "
                        f"cyclical seasonal patterns (CV: {c_avg_volatility:.1f}%)."
                    )
                    tag = "Premium Cyclical"
                else:
                    behavior = "Moderate Fluctuation & Consistent Market Turnover"
                    desc = (
                        f"Mid-range pricing (Avg: ₹{c_avg_price:,.0f}/qtl) with moderate seasonal changes "
                        f"(CV: {c_avg_volatility:.1f}%)."
                    )
                    tag = "Moderate Fluctuation"

            cluster_stats.append({
                "Cluster_ID": c_id,
                "Behavior_Label": behavior,
                "Short_Tag": tag,
                "Commodity_Count": len(c_data),
                "Commodities": ", ".join(commodities_list),
                "Avg_Cluster_Price": round(c_avg_price, 2),
                "Avg_Volatility_CV": round(c_avg_volatility, 2),
                "Avg_Monthly_Change_Pct": round(c_avg_monthly_change, 2),
                "Description": desc
            })

        cluster_stats_df = pd.DataFrame(cluster_stats)
        # Map behavioral labels to features DataFrame
        label_map = {row["Cluster_ID"]: f"Cluster {row['Cluster_ID']}: {row['Short_Tag']}" for _, row in cluster_stats_df.iterrows()}
        features_df["Cluster_Name"] = features_df["Cluster"].map(label_map)

        return {
            "n_clusters": n_clusters,
            "silhouette_score": sil_score,
            "explained_variance": explained_variance,
            "features_df": features_df,
            "cluster_stats_df": cluster_stats_df,
            "feature_names": feature_cols
        }
