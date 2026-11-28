"""
CO-4 / Responsible AI Engine: Income-Tercile Subgroup Fairness Audit.

Evaluates the production model across 3 equal-count monthly income terciles
to measure subgroup Accuracy, Weighted F1, 'Grow' recommendation rate, and
Max Accuracy Disparity.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


def run_fairness_audit(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    test_preds: np.ndarray,
) -> dict:
    """Partition X_test into 3 income terciles and compute subgroup fairness metrics."""
    tercile_labels = ["Low Income (T1)", "Middle Income (T2)", "High Income (T3)"]
    terciles = pd.qcut(X_test["monthly_income"], q=3, labels=tercile_labels)

    audit_df = pd.DataFrame(
        {
            "monthly_income": X_test["monthly_income"].values,
            "tercile": terciles.values,
            "y_true": np.asarray(y_test),
            "y_pred": np.asarray(test_preds),
        }
    )

    rows: list[dict] = []
    for label in tercile_labels:
        sub = audit_df[audit_df["tercile"] == label]
        acc = float(accuracy_score(sub["y_true"], sub["y_pred"]))
        wf1 = float(f1_score(sub["y_true"], sub["y_pred"], average="weighted"))
        grow_rate = float((sub["y_pred"] == 2).mean())

        rows.append(
            {
                "Income Tier": label,
                "Samples": int(len(sub)),
                "Income Range (INR)": (
                    f"₹{sub['monthly_income'].min():,.0f} – ₹{sub['monthly_income'].max():,.0f}"
                ),
                "Accuracy": acc,
                "Weighted F1": wf1,
                "Grow Rate": grow_rate,
            }
        )

    table_df = pd.DataFrame(rows)
    max_acc_disparity = float(table_df["Accuracy"].max() - table_df["Accuracy"].min())
    max_f1_disparity = float(table_df["Weighted F1"].max() - table_df["Weighted F1"].min())
    max_grow_disparity = float(table_df["Grow Rate"].max() - table_df["Grow Rate"].min())

    return {
        "audit_df": table_df,
        "max_accuracy_disparity": max_acc_disparity,
        "max_f1_disparity": max_f1_disparity,
        "max_grow_disparity": max_grow_disparity,
    }

