"""
CO-3 / Supervised Learning Engine: SVM (RBF Kernel) Classification & Inference.

Trains and evaluates the production SVM (RBF Kernel) decision classifier with
StandardScaler preprocessing, storing the confusion matrix and classification report.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from engines.data_engine import FEATURE_COLUMNS, TIER_LABELS


def train_and_evaluate_model(df: pd.DataFrame) -> dict:
    """Split dataset, fit StandardScaler + SVM (RBF), and evaluate on hold-out test set."""
    X = df[FEATURE_COLUMNS].copy()
    y = df["decision_class"].astype(int).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = SVC(kernel="rbf", C=1.5, probability=True, random_state=42)
    model.fit(X_train_scaled, y_train)

    preds = model.predict(X_test_scaled)
    probas = model.predict_proba(X_test_scaled)

    acc = float(accuracy_score(y_test, preds))
    wf1 = float(f1_score(y_test, preds, average="weighted"))
    mf1 = float(f1_score(y_test, preds, average="macro"))

    cm = confusion_matrix(y_test, preds, labels=[0, 1, 2])
    report = classification_report(
        y_test,
        preds,
        labels=[0, 1, 2],
        target_names=[TIER_LABELS[i] for i in (0, 1, 2)],
        output_dict=True,
    )

    return {
        "model_name": "SVM (RBF Kernel)",
        "model": model,
        "scaler": scaler,
        "metrics": {
            "accuracy": acc,
            "weighted_f1": wf1,
            "macro_f1": mf1,
        },
        "confusion_matrix": cm,
        "classification_report": report,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "test_predictions": preds,
        "test_probabilities": probas,
    }


def predict_profile(ml_bundle: dict, feature_df: pd.DataFrame) -> dict:
    """Predict action tier and calibrated class probabilities for a single profile."""
    scaled = ml_bundle["scaler"].transform(feature_df[FEATURE_COLUMNS])
    model = ml_bundle["model"]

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
