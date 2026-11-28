"""
CO-3 / Supervised Learning Engine: Multi-Model Classification & Inference.

Trains and benchmarks Decision Tree, KNN, Random Forest, and SVM (RBF Kernel),
storing the production scaler, confusion matrix, and classification report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from engines.data_engine import FEATURE_COLUMNS, TIER_LABELS


def train_and_evaluate_models(df: pd.DataFrame) -> dict:
    """Split dataset, train all 4 supervised models, and benchmark on hold-out test set."""
    X = df[FEATURE_COLUMNS].copy()
    y = df["decision_class"].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model_specs = [
        (
            "Decision Tree",
            DecisionTreeClassifier(max_depth=6, min_samples_leaf=10, random_state=42),
            False,
        ),
        (
            "KNN (k=9)",
            KNeighborsClassifier(n_neighbors=9, weights="distance"),
            True,
        ),
        (
            "Random Forest",
            RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42),
            False,
        ),
        (
            "SVM (RBF Kernel)",
            SVC(kernel="rbf", C=1.5, probability=True, random_state=42),
            True,
        ),
    ]

    trained_models: dict = {}
    benchmark_rows: list[dict] = []
    test_predictions: dict[str, np.ndarray] = {}
    test_probabilities: dict[str, np.ndarray] = {}
    confusion_matrices: dict[str, np.ndarray] = {}
    classification_reports: dict[str, dict] = {}

    for name, model, use_scaled in model_specs:
        X_tr = X_train_scaled if use_scaled else X_train
        X_te = X_test_scaled if use_scaled else X_test

        model.fit(X_tr, y_train)
        preds = model.predict(X_te)
        probas = model.predict_proba(X_te)

        acc = float(accuracy_score(y_test, preds))
        wf1 = float(f1_score(y_test, preds, average="weighted"))
        mf1 = float(f1_score(y_test, preds, average="macro"))

        trained_models[name] = model
        test_predictions[name] = preds
        test_probabilities[name] = probas
        confusion_matrices[name] = confusion_matrix(y_test, preds, labels=[0, 1, 2])
        classification_reports[name] = classification_report(
            y_test,
            preds,
            labels=[0, 1, 2],
            target_names=[TIER_LABELS[i] for i in (0, 1, 2)],
            output_dict=True,
        )

        benchmark_rows.append(
            {
                "Model": name,
                "Scaled": "Yes" if use_scaled else "No",
                "Accuracy": acc,
                "Weighted F1": wf1,
                "Macro F1": mf1,
                "Role": "Production Primary" if name == "SVM (RBF Kernel)" else "Benchmark",
            }
        )

    primary_name = "SVM (RBF Kernel)"
    return {
        "primary_model_name": primary_name,
        "primary_model": trained_models[primary_name],
        "models": trained_models,
        "scaler": scaler,
        "benchmark_df": pd.DataFrame(benchmark_rows),
        "confusion_matrix": confusion_matrices[primary_name],
        "confusion_matrices": confusion_matrices,
        "classification_report": classification_reports[primary_name],
        "classification_reports": classification_reports,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "test_predictions": test_predictions[primary_name],
        "test_probabilities": test_probabilities[primary_name],
        "all_test_predictions": test_predictions,
        "all_test_probabilities": test_probabilities,
    }


def predict_profile(ml_bundle: dict, feature_df: pd.DataFrame) -> dict:
    """Predict action tier and calibrated class probabilities for a single profile."""
    scaled = ml_bundle["scaler"].transform(feature_df[FEATURE_COLUMNS])
    model = ml_bundle["primary_model"]

    probas = model.predict_proba(scaled)[0]
    predicted_tier = int(np.argmax(probas))
    confidence = float(np.max(probas))

    return {
        "predicted_tier": predicted_tier,
        "predicted_label": TIER_LABELS[predicted_tier],
        "probabilities": {
            0: float(probas[0]),
            1: float(probas[1]),
            2: float(probas[2]),
        },
        "confidence": confidence,
    }

