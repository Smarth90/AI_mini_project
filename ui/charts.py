"""
Interactive Plotly chart builders for FinDecide AI.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

TIER_COLORS = {
    0: "#EF4444",  # Stabilize (Coral Red)
    1: "#F59E0B",  # Optimize (Amber)
    2: "#10B981",  # Grow (Emerald)
}

PERSONA_COLORS = {
    "Debt-Stressed Spenders": "#EF4444",
    "Moderate / Impulse Balancers": "#F59E0B",
    "High-Surplus Wealth Builders": "#10B981",
}


def _apply_dark_theme(fig: go.Figure, title: str, height: int = 340) -> go.Figure:
    """Apply consistent dark fintech styling to every Plotly chart."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=15, color="#F8FAFC"), x=0.01),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#111827",
        font=dict(color="#CBD5E1", size=12),
        height=height,
        margin=dict(l=16, r=16, t=46, b=18),
        legend=dict(
            bgcolor="rgba(17,24,39,0.7)",
            bordercolor="#1F2937",
            borderwidth=1,
        ),
    )
    fig.update_xaxes(gridcolor="#1F2937", zerolinecolor="#374151")
    fig.update_yaxes(gridcolor="#1F2937", zerolinecolor="#374151")
    return fig


def plot_income_allocation_after_spend(profile_before: dict, spend_amount: float, item_name: str) -> go.Figure:
    """Horizontal stacked/grouped breakdown showing where monthly income goes after this spend."""
    income = max(float(profile_before["monthly_income"]), 1.0)
    fixed = float(profile_before["fixed_expenses"])
    emi = float(profile_before["monthly_debt_emi"])
    disc = float(profile_before["discretionary_expenses"])
    remaining = income - (fixed + emi + disc + spend_amount)

    labels = [
        "Fixed Bills",
        "Debt / EMI",
        "Existing Wants",
        f"This Spend ({item_name})",
        "Savings Left" if remaining >= 0 else "Over Budget Deficit",
    ]
    values = [fixed, emi, disc, spend_amount, abs(remaining)]
    colors = [
        "#64748B",
        "#A78BFA",
        "#38BDF8",
        "#F59E0B",
        "#10B981" if remaining >= 0 else "#EF4444",
    ]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#0B1120", width=1)),
            text=[f"₹{v:,.0f} ({v / income * 100:.1f}%)" for v in values],
            textposition="outside",
            hovertemplate="%{y}: ₹%{x:,.0f}<extra></extra>",
        )
    )
    fig = _apply_dark_theme(fig, "Monthly Cashflow Breakdown (After This Spend)", height=320)
    max_x = max(values) * 1.32 if values else income
    fig.update_xaxes(range=[0, max(max_x, 1000.0)], title_text="Amount (₹)")
    fig.update_yaxes(autorange="reversed")
    return fig


def plot_class_probabilities(probabilities: dict[int, float]) -> go.Figure:
    """Horizontal bar chart of SVM predicted class probabilities."""
    tiers = [0, 1, 2]
    labels = ["Stabilize (0)", "Optimize (1)", "Grow (2)"]
    vals = [probabilities[t] * 100.0 for t in tiers]
    colors = [TIER_COLORS[t] for t in tiers]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker=dict(color=colors, line=dict(color="#0B1120", width=1)),
            text=[f"{v:.1f}%" for v in vals],
            textposition="outside",
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    fig.add_vline(
        x=65.0,
        line_dash="dash",
        line_color="#94A3B8",
        annotation_text="65% Confidence Gate",
        annotation_position="top right",
        annotation_font_color="#94A3B8",
    )
    fig = _apply_dark_theme(fig, "ML Class Probabilities (SVM-RBF)", height=310)
    fig.update_xaxes(range=[0, 112], title_text="Probability (%)")
    return fig


def plot_budget_comparison(budget_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart comparing Actual vs. 50/30/20 Target budget percentages."""
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Your Actual (%)",
            x=budget_df["Category"],
            y=budget_df["Actual (%)"],
            marker_color="#38BDF8",
            text=[f"{v:.1f}%" for v in budget_df["Actual (%)"]],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="50/30/20 Target (%)",
            x=budget_df["Category"],
            y=budget_df["50/30/20 Target (%)"],
            marker_color="#64748B",
            text=[f"{v:.0f}%" for v in budget_df["50/30/20 Target (%)"]],
            textposition="outside",
        )
    )
    fig = _apply_dark_theme(fig, "Actual Budget vs. 50/30/20 Target", height=310)
    fig.update_layout(barmode="group")
    max_y = max(float(budget_df["Actual (%)"].max()), 60.0) * 1.18
    fig.update_yaxes(range=[0, max_y], title_text="Share of Monthly Income (%)")
    return fig


def plot_whatif_probability_shift(
    current_probs: dict[int, float],
    simulated_probs: dict[int, float],
) -> go.Figure:
    """Compare Current vs. Simulated ML class probabilities."""
    categories = ["Stabilize", "Optimize", "Grow"]
    curr_vals = [current_probs[i] * 100.0 for i in (0, 1, 2)]
    sim_vals = [simulated_probs[i] * 100.0 for i in (0, 1, 2)]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Current Profile",
            x=categories,
            y=curr_vals,
            marker_color="#64748B",
            text=[f"{v:.1f}%" for v in curr_vals],
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Simulated What-If",
            x=categories,
            y=sim_vals,
            marker_color="#10B981",
            text=[f"{v:.1f}%" for v in sim_vals],
            textposition="outside",
        )
    )
    fig = _apply_dark_theme(fig, "ML Action Probability Shift (Current vs. Simulated)", height=340)
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 114], title_text="Predicted Probability (%)")
    return fig


def plot_confusion_matrix(cm: np.ndarray) -> go.Figure:
    """Plotly heatmap of the 3-class SVM confusion matrix."""
    labels = ["Stabilize (0)", "Optimize (1)", "Grow (2)"]
    text_matrix = [[str(int(val)) for val in row] for row in cm]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            text=text_matrix,
            texttemplate="%{text}",
            textfont=dict(size=15, color="#F8FAFC"),
            colorscale=[[0.0, "#111827"], [0.5, "#065F46"], [1.0, "#10B981"]],
            showscale=True,
            hovertemplate="Actual %{y}<br>Predicted %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    fig = _apply_dark_theme(fig, "SVM (RBF Kernel) Test Confusion Matrix (n = 500)", height=350)
    fig.update_xaxes(title_text="Predicted Class")
    fig.update_yaxes(title_text="Actual Class", autorange="reversed")
    return fig


def plot_pca_clusters(cluster_bundle: dict, user_persona: dict) -> go.Figure:
    """2D PCA + K-Means scatter plot with centroids and current user highlighted as gold star."""
    clustered_df = cluster_bundle["clustered_df"]
    centroids_df = cluster_bundle["centroids_df"]

    fig = go.Figure()
    for persona_name, color in PERSONA_COLORS.items():
        sub = clustered_df[clustered_df["persona"] == persona_name]
        fig.add_trace(
            go.Scatter(
                x=sub["pca_x"],
                y=sub["pca_y"],
                mode="markers",
                name=persona_name,
                marker=dict(size=5.5, color=color, opacity=0.52),
                hovertemplate=(
                    f"<b>{persona_name}</b><br>"
                    "PC1: %{x:.2f}, PC2: %{y:.2f}<extra></extra>"
                ),
            )
        )

    # Cluster centroids
    fig.add_trace(
        go.Scatter(
            x=centroids_df["pca_x"],
            y=centroids_df["pca_y"],
            mode="markers",
            name="Cluster Centroids",
            marker=dict(
                size=14,
                symbol="diamond",
                color="#F8FAFC",
                line=dict(color="#0B1120", width=2),
            ),
            text=centroids_df["persona"],
            hovertemplate="Centroid: %{text}<br>PC1: %{x:.2f}, PC2: %{y:.2f}<extra></extra>",
        )
    )

    # Live user profile gold star
    fig.add_trace(
        go.Scatter(
            x=[user_persona["pca_x"]],
            y=[user_persona["pca_y"]],
            mode="markers+text",
            name="Current User (Live)",
            text=["YOU"],
            textposition="top center",
            textfont=dict(color="#FACC15", size=12, family="sans-serif"),
            marker=dict(
                size=20,
                symbol="star",
                color="#FACC15",
                line=dict(color="#0B1120", width=1.5),
            ),
            hovertemplate=(
                f"<b>Current User ({user_persona['persona_name']})</b><br>"
                "PC1: %{x:.2f}, PC2: %{y:.2f}<extra></extra>"
            ),
        )
    )

    ev = cluster_bundle["explained_variance_ratio"]
    fig = _apply_dark_theme(
        fig,
        f"2D PCA + K-Means Behavioral Personas (Variance Explained: {(ev[0] + ev[1]) * 100:.1f}%)",
        height=430,
    )
    fig.update_xaxes(title_text=f"Principal Component 1 ({ev[0] * 100:.1f}%)")
    fig.update_yaxes(title_text=f"Principal Component 2 ({ev[1] * 100:.1f}%)")
    return fig


def plot_fairness_audit(audit_df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of Accuracy, Weighted F1, and Grow Rate by income tercile."""
    fig = go.Figure()
    series = [
        ("Accuracy", "#10B981"),
        ("Weighted F1", "#38BDF8"),
        ("Grow Rate", "#F59E0B"),
    ]
    for col, color in series:
        vals = audit_df[col] * 100.0
        fig.add_trace(
            go.Bar(
                name=col,
                x=audit_df["Income Tier"],
                y=vals,
                marker_color=color,
                text=[f"{v:.1f}%" for v in vals],
                textposition="outside",
            )
        )
    fig = _apply_dark_theme(fig, "Subgroup Performance & Grow Rate Across Income Terciles", height=340)
    fig.update_layout(barmode="group")
    fig.update_yaxes(range=[0, 112], title_text="Percentage (%)")
    return fig

