from __future__ import annotations

import pandas as pd
import streamlit as st

from engines.data_engine import STABILITY_LABELS, compute_user_profile
from engines.decision_orchestrator import analyze_profile, build_system, simulate_what_if
from ui.charts import (
    plot_budget_comparison,
    plot_class_probabilities,
    plot_confusion_matrix,
    plot_fairness_audit,
    plot_pca_clusters,
    plot_whatif_probability_shift,
)
from ui.styles import (
    TIER_STYLES,
    get_global_css,
    render_decision_banner,
    render_kpi_card,
    render_rule_row,
    render_sidebar_pills,
)

DEMO_PRESETS: dict[str, dict] = {
    "Debt-Stressed Profile": {
        "monthly_income": 45000,
        "fixed_expenses": 24000,
        "discretionary_expenses": 13500,
        "monthly_debt_emi": 21500,
        "emergency_fund_months": 0.8,
        "impulse_spend_score": 7.8,
        "income_stability": 0,
        "dependents": 3,
    },
    "Borderline / Optimizer": {
        "monthly_income": 75000,
        "fixed_expenses": 31000,
        "discretionary_expenses": 19500,
        "monthly_debt_emi": 11500,
        "emergency_fund_months": 2.4,
        "impulse_spend_score": 5.8,
        "income_stability": 1,
        "dependents": 1,
    },
    "Wealth Builder": {
        "monthly_income": 145000,
        "fixed_expenses": 44000,
        "discretionary_expenses": 22000,
        "monthly_debt_emi": 12000,
        "emergency_fund_months": 8.5,
        "impulse_spend_score": 2.6,
        "income_stability": 2,
        "dependents": 1,
    },
}


@st.cache_resource
def load_system() -> dict:
    """Train and cache all FinDecide AI engines once per app lifecycle."""
    return build_system(n_samples=2500, seed=42)


def _init_session_state() -> None:
    """Initialize sidebar input state using the Borderline / Optimizer preset."""
    if "monthly_income" not in st.session_state:
        for key, val in DEMO_PRESETS["Borderline / Optimizer"].items():
            st.session_state[key] = val


def _apply_preset(preset_name: str) -> None:
    """Update session state widgets from a one-click demo preset."""
    for key, val in DEMO_PRESETS[preset_name].items():
        st.session_state[key] = val


def main() -> None:
    st.set_page_config(
        page_title="FinDecide AI — Personal Finance DSS",
        page_icon="💠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(get_global_css(), unsafe_allow_html=True)
    _init_session_state()

    system = load_system()

    # ── Top Application Banner ────────────────────────────────────────────────
    st.markdown(
        """
        <div class="fd-header">
            <div>
                <div class="fd-title">FinDecide AI</div>
                <div class="fd-subtitle">
                    Neuro-Symbolic Personal Finance Decision Support System &bull; SVM + Bayesian Risk + K-Means + Safety Guardrails
                </div>
            </div>
            <div class="fd-course-pill">AI Lab (18B1WCI772) &bull; CO-2 to CO-5</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Sidebar: Presets, User Inputs & Live Summary Pills ────────────────────
    with st.sidebar:
        st.markdown("### One-Click Demo Presets")
        p_col1, p_col2 = st.columns(2)
        p_col1.button(
            "Debt-Stressed",
            use_container_width=True,
            on_click=_apply_preset,
            args=("Debt-Stressed Profile",),
        )
        p_col2.button(
            "Optimizer",
            use_container_width=True,
            on_click=_apply_preset,
            args=("Borderline / Optimizer",),
        )
        st.button(
            "Wealth Builder",
            use_container_width=True,
            on_click=_apply_preset,
            args=("Wealth Builder",),
        )

        st.markdown("---")
        st.markdown("### Financial Profile Inputs")

        monthly_income = st.slider(
            "Monthly Income (₹)",
            min_value=18000,
            max_value=260000,
            step=1000,
            key="monthly_income",
        )
        fixed_expenses = st.number_input(
            "Fixed Expenses (₹ / mo)",
            min_value=0,
            max_value=260000,
            step=500,
            key="fixed_expenses",
        )
        discretionary_expenses = st.number_input(
            "Discretionary Expenses (₹ / mo)",
            min_value=0,
            max_value=260000,
            step=500,
            key="discretionary_expenses",
        )
        monthly_debt_emi = st.number_input(
            "Monthly Debt / EMI (₹ / mo)",
            min_value=0,
            max_value=260000,
            step=500,
            key="monthly_debt_emi",
        )
        emergency_fund_months = st.slider(
            "Emergency Fund (Months)",
            min_value=0.0,
            max_value=14.0,
            step=0.1,
            key="emergency_fund_months",
        )
        impulse_spend_score = st.slider(
            "Impulse Spending Score (1–10)",
            min_value=1.0,
            max_value=10.0,
            step=0.1,
            key="impulse_spend_score",
        )
        income_stability = st.selectbox(
            "Income Stability",
            options=[0, 1, 2],
            format_func=lambda v: STABILITY_LABELS[v],
            key="income_stability",
        )
        dependents = st.slider(
            "Dependents",
            min_value=0,
            max_value=4,
            step=1,
            key="dependents",
        )

        user_inputs = {
            "monthly_income": monthly_income,
            "fixed_expenses": fixed_expenses,
            "discretionary_expenses": discretionary_expenses,
            "monthly_debt_emi": monthly_debt_emi,
            "emergency_fund_months": emergency_fund_months,
            "impulse_spend_score": impulse_spend_score,
            "income_stability": income_stability,
            "dependents": dependents,
        }
        live_profile = compute_user_profile(user_inputs)
        st.markdown("---")
        st.markdown("### Live Ratio Summary")
        st.markdown(
            render_sidebar_pills(
                savings_rate=live_profile["savings_rate"],
                dti=live_profile["debt_to_income"],
                net_surplus=live_profile["net_surplus"],
            ),
            unsafe_allow_html=True,
        )

    # Run full multi-engine analysis for current inputs
    analysis = analyze_profile(system, user_inputs)
    rules_res = analysis["rules"]
    ml_res = analysis["ml"]
    bayes_res = analysis["bayesian"]
    persona_res = analysis["persona"]
    prof = analysis["profile"]

    # ── Main 3-Tab Layout ─────────────────────────────────────────────────────
    tab1, tab2, tab3 = st.tabs(
        [
            "Live Decision Analyzer",
            "Interactive What-If Simulator",
            "AI Lab Evaluation & Fairness Audit",
        ]
    )

    # =========================================================================
    # TAB 1: LIVE DECISION ANALYZER
    # =========================================================================
    with tab1:
        st.markdown(
            render_decision_banner(
                final_tier=rules_res["final_tier"],
                ml_label=ml_res["predicted_label"],
                override_applied=rules_res["override_applied"],
                gate_status=rules_res["gate_status"],
                net_surplus=prof["net_surplus"],
            ),
            unsafe_allow_html=True,
        )

        tier_accent = TIER_STYLES[rules_res["final_tier"]]["accent"]
        gate_accent = "#10B981" if rules_res["is_confident"] else "#F59E0B"
        bayes_accent = (
            "#EF4444"
            if bayes_res["posterior"] >= 0.60
            else ("#F59E0B" if bayes_res["posterior"] >= 0.30 else "#10B981")
        )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                render_kpi_card(
                    "Final Action Tier",
                    f"{rules_res['final_label']} (Tier {rules_res['final_tier']})",
                    rules_res["final_description"],
                    accent=tier_accent,
                ),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                render_kpi_card(
                    "ML Confidence & Gate",
                    f"{ml_res['confidence'] * 100:.1f}%",
                    rules_res["gate_status"],
                    accent=gate_accent,
                ),
                unsafe_allow_html=True,
            )
        with k3:
            active_str = ", ".join(bayes_res["active_flags"]) if bayes_res["active_flags"] else "None active"
            st.markdown(
                render_kpi_card(
                    "Bayesian Distress Risk",
                    f"{bayes_res['posterior'] * 100:.1f}% ({bayes_res['risk_band']})",
                    f"Prior: {bayes_res['prior'] * 100:.1f}% | Flags: {active_str}",
                    accent=bayes_accent,
                ),
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                render_kpi_card(
                    "Behavioral Persona",
                    persona_res["persona_name"],
                    f"Cluster {persona_res['cluster_id'] + 1} of 3 (PCA: {persona_res['pca_x']:.2f}, {persona_res['pca_y']:.2f})",
                    accent="#38BDF8",
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.85rem;'></div>", unsafe_allow_html=True)

        c_left, c_right = st.columns(2)
        with c_left:
            st.plotly_chart(
                plot_class_probabilities(ml_res["probabilities"]),
                use_container_width=True,
            )
        with c_right:
            st.plotly_chart(
                plot_budget_comparison(analysis["budget_df"]),
                use_container_width=True,
            )

        st.markdown("#### Expert Safety Guardrails (CO-4 Forward-Chaining Rules)")
        for rule in rules_res["rule_trace"]:
            st.markdown(render_rule_row(rule), unsafe_allow_html=True)

        with st.expander("How This Decision Was Made", expanded=False):
            st.markdown(
                f"""
**1. Data & Ratio Engineering (`engines/data_engine.py`)**
- Raw inputs were normalized into **Fixed Ratio** (`{prof['fixed_ratio']:.1%}`), **Discretionary Ratio** (`{prof['discretionary_ratio']:.1%}`), **Savings Rate** (`{prof['savings_rate']:.1%}`), and **Debt-to-Income** (`{prof['debt_to_income']:.1%}`).

**2. Supervised ML Classification (`engines/ml_engine.py` — CO-3)**
- Standardized features were passed to the **SVM (RBF Kernel)** classifier trained on 2,000 profiles (`89.00%` hold-out accuracy).
- Predicted raw class: **`{ml_res['predicted_label']}`** with probabilities — Stabilize: `{ml_res['probabilities'][0]:.1%}`, Optimize: `{ml_res['probabilities'][1]:.1%}`, Grow: `{ml_res['probabilities'][2]:.1%}`.

**3. Bayesian Distress Posterior (`engines/bayesian_engine.py` — CO-2)**
- Starting from empirical distress prior `P(Distress=1) = {bayes_res['prior']:.2%}`, Bayes' theorem updated risk across 4 binary indicators (`HighDTI={bayes_res['evidence_flags']['HighDTI']}`, `LowEF={bayes_res['evidence_flags']['LowEF']}`, `HighImpulse={bayes_res['evidence_flags']['HighImpulse']}`, `VolatileIncome={bayes_res['evidence_flags']['VolatileIncome']}`) to yield posterior **`{bayes_res['posterior']:.2%}`**.

**4. Unsupervised Behavioral Clustering (`engines/clustering_engine.py` — CO-3)**
- Projected onto 2D PCA (`PC1={persona_res['pca_x']:.2f}`, `PC2={persona_res['pca_y']:.2f}`) and matched via K-Means (`k=3`) to persona **`{persona_res['persona_name']}`**.

**5. Confidence Gate & Symbolic Guardrails (`engines/rules_engine.py` — CO-4 & CO-5)**
- Confidence `{ml_res['confidence']:.1%}` vs. `65.0%` gate: **{rules_res['gate_status']}**.
- Sequential rules `R1`–`R4` evaluated: **{"Override applied -> " + rules_res['final_label'] if rules_res['override_applied'] else "No override; ML tier preserved (" + rules_res['final_label'] + ")"}**.
                """
            )

    # =========================================================================
    # TAB 2: INTERACTIVE WHAT-IF SIMULATOR
    # =========================================================================
    with tab2:
        st.markdown("#### Counterfactual Budget & Liquidity Intervention")
        st.caption(
            "Adjust discretionary spending, debt EMI, and emergency fund runway to test how your ML tier, safety guardrails, and distress probability respond."
        )

        s1, s2, s3 = st.columns(3)
        disc_cut_pct = s1.slider("Reduce Discretionary Spend (%)", 0, 50, 15, step=5)
        emi_cut_pct = s2.slider("Reduce Monthly EMI (%)", 0, 50, 10, step=5)
        extra_ef_months = s3.slider("Boost Emergency Fund (+ Months)", 0.0, 6.0, 1.5, step=0.5)

        sim = simulate_what_if(
            system=system,
            user_inputs=user_inputs,
            disc_cut_pct=disc_cut_pct,
            emi_cut_pct=emi_cut_pct,
            extra_ef_months=extra_ef_months,
        )

        sim_rules = sim["rules"]
        sim_bayes = sim["bayesian"]
        sim_prof = sim["profile"]
        sim_persona = sim["persona"]

        st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)

        col_cur, col_sim = st.columns(2)
        with col_cur:
            st.markdown("##### Current Profile")
            c_tier_color = TIER_STYLES[rules_res["final_tier"]]["accent"]
            st.markdown(
                render_kpi_card(
                    "Current Tier",
                    f"{rules_res['final_label']} (Conf: {ml_res['confidence']*100:.1f}%)",
                    f"Persona: {persona_res['persona_name']}",
                    accent=c_tier_color,
                ),
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            st.markdown(
                render_kpi_card(
                    "Current Ratios & Risk",
                    f"Savings: {prof['savings_rate']*100:.1f}% | DTI: {prof['debt_to_income']*100:.1f}%",
                    f"Bayesian Distress Risk: {bayes_res['posterior']*100:.1f}% | Surplus: ₹{prof['net_surplus']:,.0f}",
                ),
                unsafe_allow_html=True,
            )

        with col_sim:
            st.markdown("##### Simulated Profile")
            s_tier_color = TIER_STYLES[sim_rules["final_tier"]]["accent"]
            tier_changed = (
                f"Upgraded/Changed from {rules_res['final_label']}"
                if sim_rules["final_tier"] != rules_res["final_tier"]
                else "Same Final Tier"
            )
            st.markdown(
                render_kpi_card(
                    "Simulated Tier",
                    f"{sim_rules['final_label']} (Conf: {sim['ml']['confidence']*100:.1f}%)",
                    f"{tier_changed} | Persona: {sim_persona['persona_name']}",
                    accent=s_tier_color,
                ),
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            sr_delta = (sim_prof["savings_rate"] - prof["savings_rate"]) * 100.0
            dti_delta = (sim_prof["debt_to_income"] - prof["debt_to_income"]) * 100.0
            risk_delta = (sim_bayes["posterior"] - bayes_res["posterior"]) * 100.0
            surplus_delta = sim_prof["net_surplus"] - prof["net_surplus"]
            st.markdown(
                render_kpi_card(
                    "Simulated Ratios & Risk (Deltas)",
                    f"Savings: {sim_prof['savings_rate']*100:.1f}% ({sr_delta:+.1f}%) | DTI: {sim_prof['debt_to_income']*100:.1f}% ({dti_delta:+.1f}%)",
                    f"Distress Risk: {sim_bayes['posterior']*100:.1f}% ({risk_delta:+.1f}%) | Surplus Delta: +₹{surplus_delta:,.0f}/mo",
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        st.plotly_chart(
            plot_whatif_probability_shift(ml_res["probabilities"], sim["ml"]["probabilities"]),
            use_container_width=True,
        )

    # =========================================================================
    # TAB 3: AI LAB EVALUATION & FAIRNESS AUDIT
    # =========================================================================
    with tab3:
        ml_bundle = system["ml"]
        audit_rules = system["gating_rules_audit"]
        cluster_bundle = system["clustering"]
        bayes_bundle = system["bayesian"]
        fairness_bundle = system["fairness"]

        st.markdown("#### 1. Decision Model Performance — SVM (RBF Kernel, CO-3)")
        m_stats = ml_bundle["metrics"]
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.markdown(
                render_kpi_card(
                    "Decision Classifier",
                    ml_bundle["model_name"],
                    "StandardScaler + RBF (C=1.5)",
                    accent="#10B981",
                ),
                unsafe_allow_html=True,
            )
        with m2:
            st.markdown(
                render_kpi_card(
                    "Hold-Out Test Accuracy",
                    f"{m_stats['accuracy']*100:.2f}%",
                    f"Stratified 80/20 split (n = {len(ml_bundle['y_test'])})",
                    accent="#38BDF8",
                ),
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                render_kpi_card(
                    "Weighted F1 Score",
                    f"{m_stats['weighted_f1']:.4f}",
                    f"Macro F1: {m_stats['macro_f1']:.4f}",
                    accent="#A78BFA",
                ),
                unsafe_allow_html=True,
            )
        with m4:
            st.markdown(
                render_kpi_card(
                    "Training Corpus",
                    f"{len(ml_bundle['y_train']):,} Profiles",
                    "9 normalized financial features",
                ),
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
        st.markdown("#### 2. Confusion Matrix, Confidence Gate & Rule Override Audit (CO-4)")
        g1, g2, g3, g4 = st.columns(4)
        with g1:
            st.markdown(
                render_kpi_card(
                    "High-Confidence Gate (>=0.65)",
                    f"{audit_rules['high_conf_accuracy']*100:.2f}% Acc",
                    f"{audit_rules['high_conf_count']} / {audit_rules['n_test']} samples ({audit_rules['high_conf_pct']*100:.1f}%)",
                    accent="#10B981",
                ),
                unsafe_allow_html=True,
            )
        with g2:
            st.markdown(
                render_kpi_card(
                    "Uncertain / Fallback (<0.65)",
                    f"{audit_rules['uncertain_accuracy']*100:.2f}% Acc",
                    f"{audit_rules['uncertain_count']} / {audit_rules['n_test']} samples ({audit_rules['uncertain_pct']*100:.1f}%)",
                    accent="#F59E0B",
                ),
                unsafe_allow_html=True,
            )
        with g3:
            st.markdown(
                render_kpi_card(
                    "Expert Rule Overrides",
                    f"{audit_rules['override_count']} ({audit_rules['override_rate']*100:.2f}%)",
                    f"Post-rule accuracy: {audit_rules['post_rule_accuracy']*100:.2f}%",
                    accent="#38BDF8",
                ),
                unsafe_allow_html=True,
            )
        with g4:
            rc = audit_rules["rule_counts"]
            st.markdown(
                render_kpi_card(
                    "Rule Triggers (Test Set)",
                    f"R1:{rc['R1_NegativeCashflow']} R2:{rc['R2_HighDTI']} R3:{rc['R3_LowEmergencyBuffer']} R4:{rc['R4_ImpulseGuard']}",
                    "Sequential R1-R4 safety interventions",
                ),
                unsafe_allow_html=True,
            )

        cm_col, rep_col = st.columns([1.15, 1.0])
        with cm_col:
            st.plotly_chart(
                plot_confusion_matrix(ml_bundle["confusion_matrix"]),
                use_container_width=True,
            )
        with rep_col:
            st.markdown("##### Per-Class Classification Report (SVM-RBF)")
            rep_dict = ml_bundle["classification_report"]
            rep_rows = []
            for label in ["Stabilize", "Optimize", "Grow"]:
                m = rep_dict[label]
                rep_rows.append(
                    {
                        "Class": label,
                        "Precision": f"{m['precision']:.4f}",
                        "Recall": f"{m['recall']:.4f}",
                        "F1-Score": f"{m['f1-score']:.4f}",
                        "Support": int(m["support"]),
                    }
                )
            st.dataframe(pd.DataFrame(rep_rows), use_container_width=True, hide_index=True)

        st.markdown("#### 3. Unsupervised PCA + K-Means Persona Segmentation (CO-3)")
        st.caption(
            f"Silhouette Score (4D standardized behavioral space): **{cluster_bundle['silhouette_score']:.4f}** | Your live profile is highlighted as a **Gold Star**."
        )
        p_left, p_right = st.columns([1.4, 1.0])
        with p_left:
            st.plotly_chart(
                plot_pca_clusters(cluster_bundle, persona_res),
                use_container_width=True,
            )
        with p_right:
            csum = cluster_bundle["summary_df"].copy()
            csum["Mean_Savings_Rate"] = (csum["Mean_Savings_Rate"] * 100).map(lambda v: f"{v:.1f}%")
            csum["Mean_DTI"] = (csum["Mean_DTI"] * 100).map(lambda v: f"{v:.1f}%")
            csum["Mean_EF_Months"] = csum["Mean_EF_Months"].map(lambda v: f"{v:.1f} mo")
            csum["Mean_Impulse"] = csum["Mean_Impulse"].map(lambda v: f"{v:.1f}")
            csum = csum.rename(
                columns={
                    "persona": "Persona",
                    "Mean_Savings_Rate": "Avg Savings",
                    "Mean_DTI": "Avg DTI",
                    "Mean_EF_Months": "Avg EF",
                    "Mean_Impulse": "Avg Impulse",
                }
            ).drop(columns=["cluster_id"])
            st.dataframe(csum, use_container_width=True, hide_index=True)

        st.markdown("#### 4. Bayesian CPT & Income-Tercile Fairness Audit (CO-2 & CO-4)")
        f_left, f_right = st.columns(2)
        with f_left:
            st.markdown(
                f"##### Bayesian Distress CPT (Prior `P(Distress=1)` = `{bayes_bundle['prior_distress']:.4f}`)"
            )
            cpt_disp = bayes_bundle["cpt_df"].copy()
            cpt_disp["P(E=1 | Distress=1)"] = cpt_disp["P(E=1 | Distress=1)"].map(lambda v: f"{v:.4f}")
            cpt_disp["P(E=1 | Distress=0)"] = cpt_disp["P(E=1 | Distress=0)"].map(lambda v: f"{v:.4f}")
            cpt_disp["Likelihood Ratio"] = cpt_disp["Likelihood Ratio"].map(lambda v: f"{v:.2f}x")
            st.dataframe(cpt_disp, use_container_width=True, hide_index=True)

            st.markdown(
                f"##### Income-Tercile Fairness Table (Max Accuracy Disparity: `{fairness_bundle['max_accuracy_disparity']*100:.2f}%`)"
            )
            fair_disp = fairness_bundle["audit_df"].copy()
            fair_disp["Accuracy"] = (fair_disp["Accuracy"] * 100).map(lambda v: f"{v:.2f}%")
            fair_disp["Weighted F1"] = fair_disp["Weighted F1"].map(lambda v: f"{v:.4f}")
            fair_disp["Grow Rate"] = (fair_disp["Grow Rate"] * 100).map(lambda v: f"{v:.2f}%")
            st.dataframe(fair_disp, use_container_width=True, hide_index=True)

        with f_right:
            st.plotly_chart(
                plot_fairness_audit(fairness_bundle["audit_df"]),
                use_container_width=True,
            )


if __name__ == "__main__":
    main()

