"""
Unit and Integration Tests for Module 2: Price Pattern Mining (K-Means Clustering)
"""

import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.price_pattern_mining import CommodityPriceClusterMiner


@pytest.fixture
def multi_commodity_data():
    """Generates synthetic multi-commodity observations for clustering."""
    records = []
    dates = pd.date_range("2024-01-01", periods=60, freq="5D")
    
    # 1. Stable commodity (e.g. Rice)
    for d in dates:
        p = 3000 + np.random.normal(0, 30)
        records.append({"Arrival_Date": d, "Commodity": "Rice", "Min_Price": p * 0.95, "Max_Price": p * 1.05, "Modal_Price": p})

    # 2. Highly volatile commodity (e.g. Tomato)
    for d in dates:
        p = 2000 + 1000 * np.sin(d.month) + np.random.normal(0, 300)
        records.append({"Arrival_Date": d, "Commodity": "Tomato", "Min_Price": p * 0.9, "Max_Price": p * 1.1, "Modal_Price": p})

    # 3. Premium commercial commodity (e.g. Cotton)
    for d in dates:
        p = 7500 + np.random.normal(0, 150)
        records.append({"Arrival_Date": d, "Commodity": "Cotton", "Min_Price": p * 0.95, "Max_Price": p * 1.05, "Modal_Price": p})

    return pd.DataFrame(records)


def test_feature_extraction(multi_commodity_data):
    """Test extraction of 7-dimensional commodity feature vectors."""
    miner = CommodityPriceClusterMiner(multi_commodity_data)
    feat_df = miner.extract_commodity_features()

    assert not feat_df.empty
    assert len(feat_df) == 3
    assert "Commodity" in feat_df.columns
    assert "volatility_cv" in feat_df.columns
    assert "price_spread" in feat_df.columns
    assert "avg_monthly_pct_change" in feat_df.columns

    # Verify Tomato has significantly higher CV than Rice
    tomato_cv = feat_df[feat_df["Commodity"] == "Tomato"]["volatility_cv"].values[0]
    rice_cv = feat_df[feat_df["Commodity"] == "Rice"]["volatility_cv"].values[0]
    assert tomato_cv > rice_cv


def test_kmeans_clustering_execution(multi_commodity_data):
    """Test K-Means fitting, PCA 2D projections, and dynamic interpretation."""
    miner = CommodityPriceClusterMiner(multi_commodity_data)
    res = miner.perform_clustering(n_clusters=3)

    assert res["n_clusters"] == 3
    assert "PCA1" in res["features_df"].columns
    assert "PCA2" in res["features_df"].columns
    assert len(res["explained_variance"]) == 2
    assert not res["cluster_stats_df"].empty

    # Dynamic interpretation strings must be present
    for desc in res["cluster_stats_df"]["Description"]:
        assert len(desc) > 10


def test_elbow_and_silhouette(multi_commodity_data):
    """Test optimal k evaluation output structure."""
    miner = CommodityPriceClusterMiner(multi_commodity_data)
    eval_res = miner.calculate_elbow_and_silhouette(max_k=3)

    assert "k_values" in eval_res
    assert len(eval_res["k_values"]) > 0
    assert len(eval_res["inertias"]) == len(eval_res["k_values"])
    assert len(eval_res["silhouette_scores"]) == len(eval_res["k_values"])
