"""
CO-3 / Unsupervised Learning Engine: PCA + K-Means Behavioral Persona Segmentation.

Standardizes 4 core behavioral indicators, projects profiles onto 2D PCA space,
clusters into 3 financial personas via K-Means, and ranks clusters by savings rate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

CLUSTER_FEATURES: list[str] = [
    "savings_rate",
    "debt_to_income",
    "emergency_fund_months",
    "impulse_spend_score",
]

PERSONA_NAMES: list[str] = [
    "Debt-Stressed Spenders",
    "Moderate / Impulse Balancers",
    "High-Surplus Wealth Builders",
]


def fit_clustering(df: pd.DataFrame) -> dict:
    """Fit StandardScaler, 2D PCA, and KMeans(n_clusters=3) on behavioral features."""
    X_raw = df[CLUSTER_FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    raw_clusters = kmeans.fit_predict(X_scaled)

    silhouette = float(silhouette_score(X_scaled, raw_clusters))

    # Rank raw cluster IDs by ascending mean savings_rate for semantic persona mapping
    cluster_means = (
        df.assign(_raw_cluster=raw_clusters)
        .groupby("_raw_cluster")["savings_rate"]
        .mean()
        .sort_values(ascending=True)
    )
    raw_to_ordered = {
        int(raw_id): ordered_id
        for ordered_id, raw_id in enumerate(cluster_means.index.tolist())
    }
    ordered_to_persona = {idx: name for idx, name in enumerate(PERSONA_NAMES)}
    raw_to_persona = {
        raw_id: ordered_to_persona[ord_id] for raw_id, ord_id in raw_to_ordered.items()
    }

    ordered_clusters = np.array([raw_to_ordered[int(c)] for c in raw_clusters])
    persona_series = [ordered_to_persona[int(c)] for c in ordered_clusters]

    # Project 4D K-Means centroids into 2D PCA coordinates
    centroids_2d = pca.transform(kmeans.cluster_centers_)
    centroid_records = []
    for raw_id, ord_id in sorted(raw_to_ordered.items(), key=lambda kv: kv[1]):
        centroid_records.append(
            {
                "cluster_id": ord_id,
                "persona": ordered_to_persona[ord_id],
                "pca_x": float(centroids_2d[raw_id, 0]),
                "pca_y": float(centroids_2d[raw_id, 1]),
            }
        )

    clustered_df = pd.DataFrame(
        {
            "pca_x": X_pca[:, 0],
            "pca_y": X_pca[:, 1],
            "cluster_id": ordered_clusters,
            "persona": persona_series,
            "savings_rate": df["savings_rate"].values,
            "debt_to_income": df["debt_to_income"].values,
            "emergency_fund_months": df["emergency_fund_months"].values,
            "impulse_spend_score": df["impulse_spend_score"].values,
        }
    )

    summary_df = (
        clustered_df.groupby(["cluster_id", "persona"], as_index=False)
        .agg(
            Count=("persona", "count"),
            Mean_Savings_Rate=("savings_rate", "mean"),
            Mean_DTI=("debt_to_income", "mean"),
            Mean_EF_Months=("emergency_fund_months", "mean"),
            Mean_Impulse=("impulse_spend_score", "mean"),
        )
        .sort_values("cluster_id")
        .reset_index(drop=True)
    )

    return {
        "scaler": scaler,
        "pca": pca,
        "kmeans": kmeans,
        "raw_to_ordered": raw_to_ordered,
        "raw_to_persona": raw_to_persona,
        "ordered_to_persona": ordered_to_persona,
        "silhouette_score": silhouette,
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "clustered_df": clustered_df,
        "centroids_df": pd.DataFrame(centroid_records),
        "summary_df": summary_df,
    }


def assign_persona(cluster_bundle: dict, profile: dict) -> dict:
    """Assign behavioral persona and live 2D PCA coordinates for the current user."""
    point_df = pd.DataFrame(
        [{col: profile[col] for col in CLUSTER_FEATURES}], columns=CLUSTER_FEATURES
    )
    scaled = cluster_bundle["scaler"].transform(point_df)
    pca_coords = cluster_bundle["pca"].transform(scaled)[0]
    raw_cluster = int(cluster_bundle["kmeans"].predict(scaled)[0])

    ordered_cluster = cluster_bundle["raw_to_ordered"][raw_cluster]
    persona_name = cluster_bundle["ordered_to_persona"][ordered_cluster]

    return {
        "cluster_id": ordered_cluster,
        "persona_name": persona_name,
        "pca_x": float(pca_coords[0]),
        "pca_y": float(pca_coords[1]),
    }

