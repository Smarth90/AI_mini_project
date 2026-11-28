"""
CO-5 / Decision Orchestrator: Unified Multi-Engine Pipeline & What-If Simulator.

Builds and caches all trained engines once via build_system(), then runs
analyze_profile() and simulate_what_if() to produce a single structured output.
"""

from __future__ import annotations

import pandas as pd

from engines.bayesian_engine import compute_distress_posterior, fit_bayesian_cpt
from engines.clustering_engine import assign_persona, fit_clustering
from engines.data_engine import STABILITY_LABELS, compute_user_profile, generate_dataset
from engines.fairness_engine import run_fairness_audit
from engines.ml_engine import predict_profile, train_and_evaluate_models
from engines.rules_engine import apply_safety_rules, evaluate_rules_and_gating


def build_system(n_samples: int = 2500, seed: int = 42) -> dict:
    """Build and bundle all FinDecide AI engines from a single deterministic run."""
    df = generate_dataset(n_samples=n_samples, seed=seed)
    ml_bundle = train_and_evaluate_models(df)
    bayesian_bundle = fit_bayesian_cpt(df)
    clustering_bundle = fit_clustering(df)

    gating_rules_audit = evaluate_rules_and_gating(
        X_test=ml_bundle["X_test"],
        y_test=ml_bundle["y_test"],
        svm_preds=ml_bundle["test_predictions"],
        svm_probas=ml_bundle["test_probabilities"],
    )
    fairness_audit = run_fairness_audit(
        X_test=ml_bundle["X_test"],
        y_test=ml_bundle["y_test"],
        test_preds=ml_bundle["test_predictions"],
    )

    return {
        "dataset": df,
        "ml": ml_bundle,
        "bayesian": bayesian_bundle,
        "clustering": clustering_bundle,
        "gating_rules_audit": gating_rules_audit,
        "fairness": fairness_audit,
    }


def _build_budget_comparison(profile: dict) -> pd.DataFrame:
    """Build Actual vs. 50/30/20 Target budget comparison table."""
    fixed_pct = profile["fixed_ratio"] * 100.0
    disc_pct = profile["discretionary_ratio"] * 100.0
    savings_pct = max(profile["raw_savings_rate"] * 100.0, 0.0)
    dti_pct = profile["debt_to_income"] * 100.0

    # Combine fixed + EMI into Needs vs 50% benchmark, Wants vs 30%, Savings vs 20%
    needs_pct = fixed_pct + dti_pct
    return pd.DataFrame(
        {
            "Category": [
                "Needs (Fixed + EMI)",
                "Wants (Discretionary)",
                "Savings Surplus",
            ],
            "Actual (%)": [needs_pct, disc_pct, savings_pct],
            "50/30/20 Target (%)": [50.0, 30.0, 20.0],
        }
    )


def analyze_profile(system: dict, user_inputs: dict) -> dict:
    """Run all 4 AI decision engines on a user profile and bundle explanations."""
    profile = compute_user_profile(user_inputs)
    ml_result = predict_profile(system["ml"], profile["feature_df"])
    rules_result = apply_safety_rules(
        ml_tier=ml_result["predicted_tier"],
        confidence=ml_result["confidence"],
        profile=profile,
    )
    bayesian_result = compute_distress_posterior(system["bayesian"], profile)
    persona_result = assign_persona(system["clustering"], profile)

    stability_text = STABILITY_LABELS.get(profile["income_stability"], "Moderate")

    return {
        "profile": profile,
        "stability_text": stability_text,
        "ml": ml_result,
        "rules": rules_result,
        "bayesian": bayesian_result,
        "persona": persona_result,
        "budget_df": _build_budget_comparison(profile),
    }


def simulate_what_if(
    system: dict,
    user_inputs: dict,
    disc_cut_pct: float = 0.0,
    emi_cut_pct: float = 0.0,
    extra_ef_months: float = 0.0,
) -> dict:
    """Re-run the full AI pipeline on counterfactual spend, EMI, and buffer adjustments."""
    simulated_inputs = dict(user_inputs)
    simulated_inputs["discretionary_expenses"] = round(
        float(user_inputs["discretionary_expenses"]) * (1.0 - disc_cut_pct / 100.0), 2
    )
    simulated_inputs["monthly_debt_emi"] = round(
        float(user_inputs["monthly_debt_emi"]) * (1.0 - emi_cut_pct / 100.0), 2
    )
    simulated_inputs["emergency_fund_months"] = min(
        14.0, float(user_inputs["emergency_fund_months"]) + float(extra_ef_months)
    )

    return analyze_profile(system, simulated_inputs)

