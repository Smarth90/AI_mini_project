"""
Standalone CLI training & evaluation script for FinDecide AI (18B1WCI772).

Demonstrates all modular AI engines (SVM-RBF classifier evaluation, confidence gating,
symbolic safety rules, PCA + K-Means clustering, Bayesian CPT, and
income-tercile fairness audit) directly in the terminal.
"""

from __future__ import annotations

import pandas as pd

from engines.data_engine import TIER_LABELS
from engines.decision_orchestrator import build_system


def _print_banner(title: str) -> None:
    print("\n" + "=" * 72)
    print(f" {title}")
    print("=" * 72)


def main() -> None:
    system = build_system(n_samples=2500, seed=42)
    df = system["dataset"]
    ml = system["ml"]
    gating = system["gating_rules_audit"]
    cluster = system["clustering"]
    bayes = system["bayesian"]
    fairness = system["fairness"]

    _print_banner("FinDecide AI — Modular Training & Evaluation Summary")
    counts = df["decision_class"].value_counts().sort_index()
    dist_str = ", ".join(
        f"{TIER_LABELS[int(k)]} ({k}): {int(v)}" for k, v in counts.items()
    )
    print(f"Dataset Size      : {len(df)} profiles (80/20 stratified split)")
    print(f"Class Distribution: {dist_str}")

    _print_banner("1. Decision Model Evaluation — SVM (RBF Kernel, CO-3)")
    m = ml["metrics"]
    print(f"Model             : {ml['model_name']} (StandardScaler, C=1.5)")
    print(f"Hold-Out Accuracy : {m['accuracy'] * 100:.2f}%")
    print(f"Weighted F1       : {m['weighted_f1']:.4f}")
    print(f"Macro F1          : {m['macro_f1']:.4f}")

    rep = ml["classification_report"]
    rep_rows = [
        {
            "Class": label,
            "Precision": f"{rep[label]['precision']:.4f}",
            "Recall": f"{rep[label]['recall']:.4f}",
            "F1-Score": f"{rep[label]['f1-score']:.4f}",
            "Support": int(rep[label]["support"]),
        }
        for label in ("Stabilize", "Optimize", "Grow")
    ]
    print("\nPer-Class Classification Report:")
    print(pd.DataFrame(rep_rows).to_string(index=False))

    _print_banner("2. Confusion Matrix & Confidence Gate (CO-4)")
    print("Confusion Matrix (rows=Actual [0,1,2], cols=Predicted [0,1,2]):")
    print(ml["confusion_matrix"])
    print(
        f"\nConfidence Gate Threshold : {gating['threshold']:.2f}\n"
        f"High Confidence (>=0.65)  : {gating['high_conf_count']}/{gating['n_test']} "
        f"({gating['high_conf_pct']*100:.2f}%) -> Accuracy: {gating['high_conf_accuracy']*100:.2f}%\n"
        f"Uncertain (<0.65)         : {gating['uncertain_count']}/{gating['n_test']} "
        f"({gating['uncertain_pct']*100:.2f}%) -> Accuracy: {gating['uncertain_accuracy']*100:.2f}%\n"
        f"Symbolic Rule Overrides   : {gating['override_count']}/{gating['n_test']} "
        f"({gating['override_rate']*100:.2f}%)\n"
        f"Rule Trigger Counts       : {gating['rule_counts']}\n"
        f"Post-Rule Test Accuracy   : {gating['post_rule_accuracy']*100:.2f}%"
    )

    _print_banner("3. Unsupervised PCA + K-Means Behavioral Clustering (CO-3)")
    ev = cluster["explained_variance_ratio"]
    print(f"Silhouette Score (4D scaled) : {cluster['silhouette_score']:.4f}")
    print(f"PCA Explained Variance Ratio : PC1={ev[0]*100:.2f}%, PC2={ev[1]*100:.2f}%")
    csum = cluster["summary_df"].copy()
    csum["Mean_Savings_Rate"] = csum["Mean_Savings_Rate"].map(lambda v: f"{v*100:.2f}%")
    csum["Mean_DTI"] = csum["Mean_DTI"].map(lambda v: f"{v*100:.2f}%")
    csum["Mean_EF_Months"] = csum["Mean_EF_Months"].map(lambda v: f"{v:.2f}")
    csum["Mean_Impulse"] = csum["Mean_Impulse"].map(lambda v: f"{v:.2f}")
    print(csum.to_string(index=False))

    _print_banner("4. Bayesian Distress CPT (Laplace-Smoothed, CO-2)")
    print(f"Prior P(Distress=1): {bayes['prior_distress']:.4f}")
    cpt = bayes["cpt_df"].copy()
    cpt["P(E=1 | Distress=1)"] = cpt["P(E=1 | Distress=1)"].map(lambda v: f"{v:.4f}")
    cpt["P(E=1 | Distress=0)"] = cpt["P(E=1 | Distress=0)"].map(lambda v: f"{v:.4f}")
    cpt["Likelihood Ratio"] = cpt["Likelihood Ratio"].map(lambda v: f"{v:.2f}x")
    print(cpt.to_string(index=False))

    _print_banner("5. Income-Tercile Fairness Audit (CO-4)")
    fair = fairness["audit_df"].copy()
    fair["Accuracy"] = fair["Accuracy"].map(lambda v: f"{v*100:.2f}%")
    fair["Weighted F1"] = fair["Weighted F1"].map(lambda v: f"{v:.4f}")
    fair["Grow Rate"] = fair["Grow Rate"].map(lambda v: f"{v*100:.2f}%")
    print(fair.to_string(index=False))
    print(
        f"\nMax Accuracy Disparity    : {fairness['max_accuracy_disparity']*100:.2f}%"
        f"\nMax Weighted F1 Disparity : {fairness['max_f1_disparity']:.4f}"
    )


if __name__ == "__main__":
    main()
