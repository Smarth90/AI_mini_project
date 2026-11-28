"""
Decision Orchestrator: Unified Multi-Engine Pipeline & What-If Simulator.

Builds and caches all trained engines once via build_system(), then runs
analyze_profile(), simulate_what_if(), and evaluate_purchase_decision()
to produce structured decision outputs.
"""

from __future__ import annotations

import pandas as pd

from engines.bayesian_engine import compute_distress_posterior, fit_bayesian_cpt
from engines.clustering_engine import assign_persona, fit_clustering
from engines.data_engine import STABILITY_LABELS, compute_user_profile, generate_dataset
from engines.fairness_engine import run_fairness_audit
from engines.ml_engine import predict_profile, train_and_evaluate_model
from engines.rules_engine import apply_safety_rules, evaluate_rules_and_gating


def build_system(n_samples: int = 2500, seed: int = 42) -> dict:
    """Build and bundle all FinDecide AI engines from a single deterministic run."""
    df = generate_dataset(n_samples=n_samples, seed=seed)
    ml_bundle = train_and_evaluate_model(df)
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


def evaluate_purchase_decision(
    system: dict,
    user_inputs: dict,
    item_name: str,
    amount: float,
    is_recurring: bool = False,
) -> dict:
    """Evaluate a concrete spending decision (e.g., eating out today for Rs. X)."""
    spend = max(float(amount), 0.0)
    before = analyze_profile(system, user_inputs)

    after_inputs = dict(user_inputs)
    after_inputs["discretionary_expenses"] = float(user_inputs["discretionary_expenses"]) + spend
    after = analyze_profile(system, after_inputs)

    before_prof = before["profile"]
    after_prof = after["profile"]
    after_tier = after["rules"]["final_tier"]
    before_tier = before["rules"]["final_tier"]
    after_risk = after["bayesian"]["posterior"]

    remaining_surplus = after_prof["net_surplus"]
    daily_safe_spend = max(remaining_surplus, 0.0) / 30.0
    surplus_share_used = (
        (spend / before_prof["net_surplus"]) if before_prof["net_surplus"] > 0 else 1.0
    )

    freq_label = "every month" if is_recurring else "today"
    reasons: list[str] = []

    if spend == 0:
        verdict_code = "YES"
        verdict_title = "No Extra Spend Entered"
        verdict_summary = "Enter an amount above ₹0 to check if a purchase fits your budget."
    elif remaining_surplus < 0:
        verdict_code = "NO"
        verdict_title = f"Skip {item_name} (₹{spend:,.0f} {freq_label})"
        verdict_summary = (
            f"Spending ₹{spend:,.0f} leaves your monthly cashflow at -₹{abs(remaining_surplus):,.0f}. "
            "Cover fixed bills and debt EMIs first before taking on extra discretionary spend."
        )
        reasons.append(f"Net monthly balance after spend: -₹{abs(remaining_surplus):,.0f}")
    elif after_tier == 0 or after_risk >= 0.60:
        verdict_code = "NO"
        verdict_title = f"Skip {item_name} (₹{spend:,.0f} {freq_label})"
        verdict_summary = (
            f"Your profile is in high financial stress ({after_risk:.0%} distress risk, "
            f"DTI {after_prof['debt_to_income']:.0%}). Hold off on non-essential spending for now."
        )
        reasons.append(f"Distress risk after spend: {after_risk:.1%}")
        reasons.append(f"Savings rate drops to {after_prof['savings_rate']:.1%}")
    elif (
        after_tier == 1
        or after_tier < before_tier
        or after_risk >= 0.30
        or surplus_share_used > 0.25
        or (is_recurring and surplus_share_used > 0.15)
    ):
        verdict_code = "CAUTION"
        verdict_title = f"Think Twice on {item_name} (₹{spend:,.0f} {freq_label})"
        if surplus_share_used > 0.25:
            verdict_summary = (
                f"You have enough cash, but this single spend eats {surplus_share_used:.0%} of your "
                f"remaining monthly surplus (leaving ₹{remaining_surplus:,.0f}). Go ahead only if you trim another want this week."
            )
        else:
            verdict_summary = (
                f"Borderline fit: your budget is in Optimization mode (savings rate {after_prof['savings_rate']:.1%}, "
                f"emergency buffer {after_prof['emergency_fund_months']:.1f} mo). Prefer a lower-cost option or balance it later this week."
            )
        reasons.append(f"Uses {min(surplus_share_used, 1.0):.0%} of remaining monthly surplus")
        reasons.append(f"Leaves ₹{remaining_surplus:,.0f} for savings & unexpected costs")
    else:
        verdict_code = "YES"
        verdict_title = f"Go Ahead — Enjoy {item_name} (₹{spend:,.0f} {freq_label})"
        verdict_summary = (
            f"Fits comfortably inside your budget. You will still save {after_prof['savings_rate']:.1%} of your income "
            f"(₹{remaining_surplus:,.0f} left this month) with low financial risk ({after_risk:.1%})."
        )
        reasons.append(f"Leaves ₹{remaining_surplus:,.0f} monthly surplus (~₹{daily_safe_spend:,.0f}/day)")
        reasons.append(f"Maintains {after['rules']['final_label']} status & {after_prof['emergency_fund_months']:.1f} mo buffer")

    return {
        "item_name": item_name,
        "amount": spend,
        "is_recurring": is_recurring,
        "verdict_code": verdict_code,
        "verdict_title": verdict_title,
        "verdict_summary": verdict_summary,
        "reasons": reasons,
        "before": before,
        "after": after,
        "remaining_surplus": remaining_surplus,
        "daily_safe_spend": daily_safe_spend,
        "surplus_share_used": surplus_share_used,
    }

