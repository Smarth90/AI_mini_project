from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from engines.data_engine import TIER_DESCRIPTIONS, TIER_LABELS

CONFIDENCE_THRESHOLD: float = 0.65


def apply_safety_rules(
    ml_tier: int,
    confidence: float,
    profile: dict,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> dict:
    is_confident = confidence >= threshold
    gate_status = (
        "High Confidence"
        if is_confident
        else "Uncertain — Review / Conservative Fallback"
    )

    savings_rate = float(profile["savings_rate"])
    debt_to_income = float(profile["debt_to_income"])
    emergency_fund_months = float(profile["emergency_fund_months"])
    impulse_spend_score = float(profile["impulse_spend_score"])

    final_tier = int(ml_tier)
    rule_trace: list[dict] = []

    if savings_rate < 0.0:
        final_tier = 0
        rule_trace.append(
            {
                "rule_id": "R1_NegativeCashflow",
                "title": "Negative Monthly Cashflow",
                "condition": "savings_rate < 0.0%",
                "triggered": True,
                "effect": "Forced tier to Stabilize (0)",
                "explanation": (
                    f"Savings rate is {savings_rate:.1%}, indicating monthly expenses + EMI "
                    "exceed income. Capital preservation is mandatory."
                ),
            }
        )
    else:
        rule_trace.append(
            {
                "rule_id": "R1_NegativeCashflow",
                "title": "Negative Monthly Cashflow",
                "condition": "savings_rate < 0.0%",
                "triggered": False,
                "effect": "Passed",
                "explanation": f"Savings rate ({savings_rate:.1%}) is non-negative.",
            }
        )
    if savings_rate >= 0.0 and debt_to_income > 0.45:
        final_tier = 0
        rule_trace.append(
            {
                "rule_id": "R2_HighDTI",
                "title": "Excessive Debt-to-Income Burden",
                "condition": "debt_to_income > 45.0%",
                "triggered": True,
                "effect": "Forced tier to Stabilize (0)",
                "explanation": (
                    f"DTI is {debt_to_income:.1%} (> 45% threshold), creating acute debt "
                    "servicing risk."
                ),
            }
        )
    else:
        r2_note = (
            "Skipped (R1 already triggered)"
            if savings_rate < 0.0
            else f"DTI ({debt_to_income:.1%}) is within the 45% ceiling."
        )
        rule_trace.append(
            {
                "rule_id": "R2_HighDTI",
                "title": "Excessive Debt-to-Income Burden",
                "condition": "debt_to_income > 45.0%",
                "triggered": False,
                "effect": "Passed",
                "explanation": r2_note,
            }
        )

    # R3: Low Emergency Buffer -> Downgrade Grow (2) to Optimize (1)
    if final_tier == 2 and emergency_fund_months < 3.0:
        final_tier = 1
        rule_trace.append(
            {
                "rule_id": "R3_LowEmergencyBuffer",
                "title": "Insufficient Emergency Runway",
                "condition": "final_tier == Grow & emergency_fund < 3.0 mo",
                "triggered": True,
                "effect": "Downgraded Grow (2) -> Optimize (1)",
                "explanation": (
                    f"Emergency fund covers only {emergency_fund_months:.1f} months (< 3.0). "
                    "Build liquidity before aggressive investing."
                ),
            }
        )
    else:
        rule_trace.append(
            {
                "rule_id": "R3_LowEmergencyBuffer",
                "title": "Insufficient Emergency Runway",
                "condition": "final_tier == Grow & emergency_fund < 3.0 mo",
                "triggered": False,
                "effect": "Passed",
                "explanation": (
                    f"Emergency fund ({emergency_fund_months:.1f} mo) satisfies Grow liquidity "
                    "requirement or tier is not Grow."
                ),
            }
        )

    # R4: Impulse Guard -> Downgrade Grow (2) to Optimize (1)
    if final_tier == 2 and impulse_spend_score > 7.5 and savings_rate < 0.25:
        final_tier = 1
        rule_trace.append(
            {
                "rule_id": "R4_ImpulseGuard",
                "title": "High Impulse / Moderate Surplus Guard",
                "condition": "final_tier == Grow & impulse > 7.5 & savings_rate < 25%",
                "triggered": True,
                "effect": "Downgraded Grow (2) -> Optimize (1)",
                "explanation": (
                    f"Impulse score ({impulse_spend_score:.1f}/10) is elevated while savings "
                    f"rate ({savings_rate:.1%}) is below 25%. Stabilize habits before investing."
                ),
            }
        )
    else:
        rule_trace.append(
            {
                "rule_id": "R4_ImpulseGuard",
                "title": "High Impulse / Moderate Surplus Guard",
                "condition": "final_tier == Grow & impulse > 7.5 & savings_rate < 25%",
                "triggered": False,
                "effect": "Passed",
                "explanation": "Impulse behavior and savings margin are within safe bounds.",
            }
        )

    triggered_rules = [r for r in rule_trace if r["triggered"]]
    override_applied = final_tier != int(ml_tier)

    return {
        "ml_tier": int(ml_tier),
        "ml_label": TIER_LABELS[int(ml_tier)],
        "final_tier": final_tier,
        "final_label": TIER_LABELS[final_tier],
        "final_description": TIER_DESCRIPTIONS[final_tier],
        "confidence": float(confidence),
        "threshold": float(threshold),
        "is_confident": is_confident,
        "gate_status": gate_status,
        "override_applied": override_applied,
        "triggered_rules": triggered_rules,
        "triggered_rule_ids": [r["rule_id"] for r in triggered_rules],
        "rule_trace": rule_trace,
    }


def evaluate_rules_and_gating(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    svm_preds: np.ndarray,
    svm_probas: np.ndarray,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> dict:
    """Compute confidence gate accuracy breakdown and rule override rates on X_test."""
    confidences = np.max(svm_probas, axis=1)
    high_mask = confidences >= threshold
    low_mask = ~high_mask

    y_arr = np.asarray(y_test)
    high_acc = float(accuracy_score(y_arr[high_mask], svm_preds[high_mask])) if high_mask.any() else 0.0
    low_acc = float(accuracy_score(y_arr[low_mask], svm_preds[low_mask])) if low_mask.any() else 0.0

    final_preds = []
    override_count = 0
    rule_counts = {
        "R1_NegativeCashflow": 0,
        "R2_HighDTI": 0,
        "R3_LowEmergencyBuffer": 0,
        "R4_ImpulseGuard": 0,
    }

    for idx in range(len(X_test)):
        row = X_test.iloc[idx]
        res = apply_safety_rules(
            ml_tier=int(svm_preds[idx]),
            confidence=float(confidences[idx]),
            profile={
                "savings_rate": float(row["savings_rate"]),
                "debt_to_income": float(row["debt_to_income"]),
                "emergency_fund_months": float(row["emergency_fund_months"]),
                "impulse_spend_score": float(row["impulse_spend_score"]),
            },
            threshold=threshold,
        )
        final_preds.append(res["final_tier"])
        if res["override_applied"]:
            override_count += 1
        for rule_id in res["triggered_rule_ids"]:
            rule_counts[rule_id] += 1

    final_preds_arr = np.array(final_preds, dtype=int)
    n_total = len(X_test)

    return {
        "threshold": threshold,
        "n_test": n_total,
        "high_conf_count": int(high_mask.sum()),
        "high_conf_pct": float(high_mask.mean()),
        "high_conf_accuracy": high_acc,
        "uncertain_count": int(low_mask.sum()),
        "uncertain_pct": float(low_mask.mean()),
        "uncertain_accuracy": low_acc,
        "override_count": override_count,
        "override_rate": float(override_count / n_total),
        "post_rule_accuracy": float(accuracy_score(y_arr, final_preds_arr)),
        "final_test_predictions": final_preds_arr,
        "rule_counts": rule_counts,
    }

