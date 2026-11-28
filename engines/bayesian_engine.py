"""
CO-2 / Probabilistic Reasoning Engine: Bayesian Financial Distress Estimator.

Learns a Laplace-smoothed Conditional Probability Table (CPT) over binary
financial risk indicators and computes the posterior probability of distress
P(Distress=1 | Evidence) via Bayes' theorem.
"""

from __future__ import annotations

import pandas as pd

EVIDENCE_DEFINITIONS: list[tuple[str, str]] = [
    ("HighDTI", "Debt-to-Income > 30%"),
    ("LowEF", "Emergency Fund < 3.0 months"),
    ("HighImpulse", "Impulse Score > 6.5"),
    ("VolatileIncome", "Income Stability == Volatile"),
]


def _extract_evidence_flags(df_or_profile) -> dict[str, int] | pd.DataFrame:
    """Convert raw financial attributes into the 4 binary Bayesian evidence indicators."""
    if isinstance(df_or_profile, pd.DataFrame):
        return pd.DataFrame(
            {
                "HighDTI": (df_or_profile["debt_to_income"] > 0.30).astype(int),
                "LowEF": (df_or_profile["emergency_fund_months"] < 3.0).astype(int),
                "HighImpulse": (df_or_profile["impulse_spend_score"] > 6.5).astype(int),
                "VolatileIncome": (df_or_profile["income_stability"] == 0).astype(int),
            }
        )

    return {
        "HighDTI": int(df_or_profile["debt_to_income"] > 0.30),
        "LowEF": int(df_or_profile["emergency_fund_months"] < 3.0),
        "HighImpulse": int(df_or_profile["impulse_spend_score"] > 6.5),
        "VolatileIncome": int(df_or_profile["income_stability"] == 0),
    }


def fit_bayesian_cpt(df: pd.DataFrame, alpha: float = 1.0) -> dict:
    """Learn prior P(Distress) and Laplace-smoothed likelihoods P(E_i | Distress)."""
    distress = (df["decision_class"] == 0).astype(int)
    evidence_df = _extract_evidence_flags(df)

    prior_distress = float(distress.mean())
    prior_safe = 1.0 - prior_distress

    n_distress = int((distress == 1).sum())
    n_safe = int((distress == 0).sum())

    cpt: dict[str, dict[int, float]] = {}
    cpt_rows: list[dict] = []

    for flag, description in EVIDENCE_DEFINITIONS:
        count_e1_d1 = int(((evidence_df[flag] == 1) & (distress == 1)).sum())
        count_e1_d0 = int(((evidence_df[flag] == 1) & (distress == 0)).sum())

        # Laplace smoothing with binary domain cardinality (k = 2)
        p_e1_given_d1 = (count_e1_d1 + alpha) / (n_distress + 2.0 * alpha)
        p_e1_given_d0 = (count_e1_d0 + alpha) / (n_safe + 2.0 * alpha)

        cpt[flag] = {
            1: float(p_e1_given_d1),
            0: float(p_e1_given_d0),
        }
        cpt_rows.append(
            {
                "Evidence": flag,
                "Condition": description,
                "P(E=1 | Distress=1)": float(p_e1_given_d1),
                "P(E=1 | Distress=0)": float(p_e1_given_d0),
                "Likelihood Ratio": float(p_e1_given_d1 / max(p_e1_given_d0, 1e-9)),
            }
        )

    return {
        "prior_distress": prior_distress,
        "prior_safe": prior_safe,
        "cpt": cpt,
        "cpt_df": pd.DataFrame(cpt_rows),
    }


def compute_distress_posterior(bayesian_bundle: dict, profile: dict) -> dict:
    """Compute posterior P(Distress=1 | Evidence) using Bayes' theorem."""
    flags = _extract_evidence_flags(profile)
    cpt = bayesian_bundle["cpt"]

    likelihood_d1 = bayesian_bundle["prior_distress"]
    likelihood_d0 = bayesian_bundle["prior_safe"]

    contributions: list[dict] = []
    for flag, description in EVIDENCE_DEFINITIONS:
        obs = flags[flag]
        p_e_d1 = cpt[flag][1] if obs == 1 else (1.0 - cpt[flag][1])
        p_e_d0 = cpt[flag][0] if obs == 1 else (1.0 - cpt[flag][0])
        likelihood_d1 *= p_e_d1
        likelihood_d0 *= p_e_d0

        contributions.append(
            {
                "flag": flag,
                "description": description,
                "observed": bool(obs),
                "p_given_distress": float(p_e_d1),
                "p_given_non_distress": float(p_e_d0),
            }
        )

    denom = likelihood_d1 + likelihood_d0
    posterior = float(likelihood_d1 / denom) if denom > 0 else bayesian_bundle["prior_distress"]
    active_flags = [item["flag"] for item in contributions if item["observed"]]

    if posterior >= 0.60:
        risk_band = "High Risk"
    elif posterior >= 0.30:
        risk_band = "Moderate Risk"
    else:
        risk_band = "Low Risk"

    return {
        "prior": float(bayesian_bundle["prior_distress"]),
        "posterior": posterior,
        "risk_band": risk_band,
        "evidence_flags": flags,
        "active_flags": active_flags,
        "contributions": contributions,
    }

