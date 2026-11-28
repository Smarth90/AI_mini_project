"""
CO-2 / Data Layer: Synthetic Personal Finance Dataset & Feature Engineering.

Generates a deterministic 2,500-profile personal finance dataset and converts
raw rupee inputs from the UI into standardized financial health ratios.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS: list[str] = [
    "monthly_income",
    "fixed_ratio",
    "discretionary_ratio",
    "savings_rate",
    "debt_to_income",
    "emergency_fund_months",
    "impulse_spend_score",
    "income_stability",
    "dependents",
]

TIER_LABELS: dict[int, str] = {
    0: "Stabilize",
    1: "Optimize",
    2: "Grow",
}

TIER_DESCRIPTIONS: dict[int, str] = {
    0: "Cut Spending & Reduce Debt",
    1: "Rebalance Budget & Build Buffer",
    2: "Invest Surplus Capital",
}

STABILITY_LABELS: dict[int, str] = {
    0: "Volatile",
    1: "Moderate",
    2: "Stable",
}


def generate_dataset(n_samples: int = 2500, seed: int = 42) -> pd.DataFrame:
    """Generate the deterministic synthetic financial decision dataset."""
    rng = np.random.default_rng(seed)

    monthly_income = np.clip(
        rng.lognormal(mean=11.0, sigma=0.55, size=n_samples), 18000, 260000
    ).round(-2)
    fixed_ratio = np.clip(rng.normal(0.42, 0.14, size=n_samples), 0.15, 0.85)
    disc_ratio = np.clip(rng.normal(0.24, 0.12, size=n_samples), 0.04, 0.65)
    emi_ratio = np.clip(rng.beta(1.5, 4.5, size=n_samples) * 0.65, 0.0, 0.60)

    fixed_expenses = (monthly_income * fixed_ratio).round(-1)
    discretionary_expenses = (monthly_income * disc_ratio).round(-1)
    monthly_debt_emi = (monthly_income * emi_ratio).round(-1)

    savings_rate = np.clip(
        (monthly_income - (fixed_expenses + discretionary_expenses + monthly_debt_emi))
        / monthly_income,
        -0.40,
        0.70,
    )
    debt_to_income = np.clip(monthly_debt_emi / monthly_income, 0.0, 0.70)

    base_ef = np.where(
        savings_rate > 0.22,
        rng.normal(6.5, 2.5, n_samples),
        np.where(
            savings_rate > 0.08,
            rng.normal(3.2, 1.8, n_samples),
            rng.normal(1.2, 1.1, n_samples),
        ),
    )
    emergency_fund_months = np.clip(base_ef, 0.0, 14.0).round(1)
    impulse_spend_score = np.clip(
        (disc_ratio * 18) + rng.normal(0.5, 1.5, n_samples), 1, 10
    ).round(1)

    income_stability = rng.choice([0, 1, 2], size=n_samples, p=[0.20, 0.35, 0.45])
    dependents = rng.choice(
        [0, 1, 2, 3, 4], size=n_samples, p=[0.30, 0.25, 0.25, 0.13, 0.07]
    )

    health_score = (
        3.2 * savings_rate
        - 2.8 * debt_to_income
        + 0.14 * emergency_fund_months
        - 0.09 * impulse_spend_score
        + 0.22 * income_stability
        - 0.08 * dependents
        + rng.normal(0, 0.24, size=n_samples)
    )
    q1, q2 = np.percentile(health_score, [32, 68])
    decision_class = np.where(health_score < q1, 0, np.where(health_score < q2, 1, 2))

    return pd.DataFrame(
        {
            "monthly_income": monthly_income,
            "fixed_expenses": fixed_expenses,
            "discretionary_expenses": discretionary_expenses,
            "monthly_debt_emi": monthly_debt_emi,
            "fixed_ratio": fixed_ratio,
            "discretionary_ratio": disc_ratio,
            "savings_rate": savings_rate,
            "debt_to_income": debt_to_income,
            "emergency_fund_months": emergency_fund_months,
            "impulse_spend_score": impulse_spend_score,
            "income_stability": income_stability,
            "dependents": dependents,
            "health_score": health_score,
            "decision_class": decision_class,
        }
    )


def compute_user_profile(user_inputs: dict) -> dict:
    """Derive normalized financial ratios and model feature DataFrame from user inputs."""
    monthly_income = max(float(user_inputs["monthly_income"]), 1.0)
    fixed_expenses = max(float(user_inputs["fixed_expenses"]), 0.0)
    discretionary_expenses = max(float(user_inputs["discretionary_expenses"]), 0.0)
    monthly_debt_emi = max(float(user_inputs["monthly_debt_emi"]), 0.0)

    fixed_ratio = float(np.clip(fixed_expenses / monthly_income, 0.0, 1.5))
    discretionary_ratio = float(
        np.clip(discretionary_expenses / monthly_income, 0.0, 1.5)
    )
    net_surplus = monthly_income - (
        fixed_expenses + discretionary_expenses + monthly_debt_emi
    )
    raw_savings_rate = net_surplus / monthly_income
    savings_rate = float(np.clip(raw_savings_rate, -0.40, 0.70))
    debt_to_income = float(np.clip(monthly_debt_emi / monthly_income, 0.0, 0.70))

    emergency_fund_months = float(
        np.clip(user_inputs["emergency_fund_months"], 0.0, 14.0)
    )
    impulse_spend_score = float(
        np.clip(user_inputs["impulse_spend_score"], 1.0, 10.0)
    )
    income_stability = int(user_inputs["income_stability"])
    dependents = int(user_inputs["dependents"])

    profile = {
        "monthly_income": monthly_income,
        "fixed_expenses": fixed_expenses,
        "discretionary_expenses": discretionary_expenses,
        "monthly_debt_emi": monthly_debt_emi,
        "net_surplus": net_surplus,
        "raw_savings_rate": raw_savings_rate,
        "fixed_ratio": fixed_ratio,
        "discretionary_ratio": discretionary_ratio,
        "savings_rate": savings_rate,
        "debt_to_income": debt_to_income,
        "emergency_fund_months": emergency_fund_months,
        "impulse_spend_score": impulse_spend_score,
        "income_stability": income_stability,
        "dependents": dependents,
    }
    profile["feature_df"] = pd.DataFrame(
        [{col: profile[col] for col in FEATURE_COLUMNS}], columns=FEATURE_COLUMNS
    )
    return profile

