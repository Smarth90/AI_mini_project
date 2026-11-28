"""
Custom CSS theme and reusable HTML card/banner builders for FinDecide AI.
"""

from __future__ import annotations

import html

TIER_STYLES: dict[int, dict[str, str]] = {
    0: {
        "name": "Stabilize",
        "accent": "#EF4444",
        "bg_tint": "rgba(239, 68, 68, 0.12)",
        "border": "rgba(239, 68, 68, 0.45)",
        "badge": "PRIORITY ACTION REQUIRED",
        "headline": "Stabilize Cashflow & Reduce Debt Burden",
    },
    1: {
        "name": "Optimize",
        "accent": "#F59E0B",
        "bg_tint": "rgba(245, 158, 11, 0.12)",
        "border": "rgba(245, 158, 11, 0.45)",
        "badge": "REBALANCE & FORTIFY",
        "headline": "Optimize Budget Allocation & Liquidity Buffer",
    },
    2: {
        "name": "Grow",
        "accent": "#10B981",
        "bg_tint": "rgba(16, 185, 129, 0.12)",
        "border": "rgba(16, 185, 129, 0.45)",
        "badge": "WEALTH EXPANSION READY",
        "headline": "Deploy Surplus Capital Into Long-Term Growth",
    },
}


def get_global_css() -> str:
    """Return dark fintech dashboard CSS overrides for Streamlit."""
    return """
    <style>
        .stApp {
            background-color: #0B1120;
            color: #F8FAFC;
        }
        [data-testid="stSidebar"] {
            background-color: #0F172A;
            border-right: 1px solid #1F2937;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1320px;
        }
        .fd-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 1rem 1.35rem;
            background: linear-gradient(135deg, #111827 0%, #0F172A 100%);
            border: 1px solid #1F2937;
            border-radius: 14px;
            margin-bottom: 1.15rem;
        }
        .fd-title {
            font-size: 1.65rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            color: #F8FAFC;
            margin: 0;
        }
        .fd-subtitle {
            font-size: 0.88rem;
            color: #94A3B8;
            margin: 0.2rem 0 0 0;
        }
        .fd-course-pill {
            font-size: 0.78rem;
            font-weight: 600;
            color: #10B981;
            background: rgba(16, 185, 129, 0.12);
            border: 1px solid rgba(16, 185, 129, 0.35);
            padding: 0.35rem 0.75rem;
            border-radius: 999px;
            white-space: nowrap;
        }
        .fd-banner {
            padding: 1.2rem 1.4rem;
            border-radius: 14px;
            margin-bottom: 1rem;
        }
        .fd-banner-badge {
            display: inline-block;
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08em;
            padding: 0.2rem 0.6rem;
            border-radius: 6px;
            margin-bottom: 0.5rem;
        }
        .fd-banner-title {
            font-size: 1.45rem;
            font-weight: 700;
            margin: 0;
            color: #F8FAFC;
        }
        .fd-banner-sub {
            font-size: 0.92rem;
            color: #CBD5E1;
            margin: 0.35rem 0 0 0;
        }
        .fd-card {
            background-color: #111827;
            border: 1px solid #1F2937;
            border-radius: 12px;
            padding: 1rem 1.1rem;
            height: 100%;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.22);
        }
        .fd-card-label {
            font-size: 0.76rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.4rem;
        }
        .fd-card-value {
            font-size: 1.4rem;
            font-weight: 700;
            color: #F8FAFC;
            line-height: 1.25;
        }
        .fd-card-sub {
            font-size: 0.8rem;
            color: #94A3B8;
            margin-top: 0.35rem;
        }
        .fd-pill-grid {
            display: grid;
            grid-template-columns: 1fr;
            gap: 0.45rem;
            margin-top: 0.5rem;
        }
        .fd-sidebar-pill {
            background-color: #111827;
            border: 1px solid #1F2937;
            border-radius: 10px;
            padding: 0.55rem 0.75rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .fd-sidebar-pill-label {
            font-size: 0.78rem;
            color: #94A3B8;
        }
        .fd-sidebar-pill-val {
            font-size: 0.9rem;
            font-weight: 700;
        }
        .fd-rule-row {
            background-color: #111827;
            border: 1px solid #1F2937;
            border-radius: 10px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.55rem;
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 1rem;
        }
        .fd-rule-tag {
            font-size: 0.72rem;
            font-weight: 700;
            padding: 0.22rem 0.55rem;
            border-radius: 999px;
            white-space: nowrap;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background-color: #111827;
            padding: 0.35rem;
            border-radius: 12px;
            border: 1px solid #1F2937;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px;
            padding: 0.45rem 1rem;
            color: #94A3B8;
            font-weight: 600;
        }
        .stTabs [aria-selected="true"] {
            background-color: #1F2937 !important;
            color: #F8FAFC !important;
        }
    </style>
    """


VERDICT_STYLES: dict[str, dict[str, str]] = {
    "NO": {
        "badge": "SKIP TODAY",
        "accent": "#EF4444",
        "bg_tint": "rgba(239, 68, 68, 0.12)",
        "border": "rgba(239, 68, 68, 0.45)",
    },
    "CAUTION": {
        "badge": "THINK TWICE / BALANCE",
        "accent": "#F59E0B",
        "bg_tint": "rgba(245, 158, 11, 0.12)",
        "border": "rgba(245, 158, 11, 0.45)",
    },
    "YES": {
        "badge": "GO AHEAD",
        "accent": "#10B981",
        "bg_tint": "rgba(16, 185, 129, 0.12)",
        "border": "rgba(16, 185, 129, 0.45)",
    },
}


def render_purchase_banner(
    verdict_code: str,
    verdict_title: str,
    verdict_summary: str,
    remaining_surplus: float,
) -> str:
    """Build the color-coded hero banner for an everyday spending decision."""
    style = VERDICT_STYLES[verdict_code]
    sign = "+" if remaining_surplus >= 0 else "-"
    surplus_fmt = f"{sign}₹{abs(remaining_surplus):,.0f}/mo"

    return f"""
    <div class="fd-banner" style="background:{style['bg_tint']}; border:1px solid {style['border']}; border-left:5px solid {style['accent']};">
        <div class="fd-banner-badge" style="color:{style['accent']}; background:rgba(15,23,42,0.75); border:1px solid {style['border']};">
            {style['badge']}
        </div>
        <div class="fd-banner-title">
            <span style="color:{style['accent']};">{html.escape(verdict_title)}</span>
        </div>
        <div class="fd-banner-sub">
            {html.escape(verdict_summary)} &nbsp;|&nbsp; Cash Left This Month: <b>{surplus_fmt}</b>
        </div>
    </div>
    """


def render_decision_banner(
    final_tier: int,
    ml_label: str,
    override_applied: bool,
    gate_status: str,
    net_surplus: float,
) -> str:
    """Build the color-coded hero decision banner HTML."""
    style = TIER_STYLES[final_tier]
    override_note = (
        f"Symbolic Safety Override Active (ML predicted <b>{html.escape(ml_label)}</b>)"
        if override_applied
        else f"Aligned with Primary SVM Model (<b>{html.escape(ml_label)}</b>)"
    )
    surplus_sign = "+" if net_surplus >= 0 else "-"
    surplus_fmt = f"{surplus_sign}₹{abs(net_surplus):,.0f}/mo"

    return f"""
    <div class="fd-banner" style="background:{style['bg_tint']}; border:1px solid {style['border']}; border-left:5px solid {style['accent']};">
        <div class="fd-banner-badge" style="color:{style['accent']}; background:rgba(15,23,42,0.75); border:1px solid {style['border']};">
            {style['badge']}
        </div>
        <div class="fd-banner-title">
            Recommended Tier: <span style="color:{style['accent']};">{style['name']}</span> — {style['headline']}
        </div>
        <div class="fd-banner-sub">
            {override_note} &nbsp;|&nbsp; Confidence Gate: <b>{html.escape(gate_status)}</b> &nbsp;|&nbsp; Net Monthly Surplus: <b>{surplus_fmt}</b>
        </div>
    </div>
    """


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str,
    accent: str = "#F8FAFC",
) -> str:
    """Build an elevated dark KPI metric card."""
    return f"""
    <div class="fd-card">
        <div class="fd-card-label">{html.escape(label)}</div>
        <div class="fd-card-value" style="color:{accent};">{html.escape(value)}</div>
        <div class="fd-card-sub">{html.escape(subtitle)}</div>
    </div>
    """


def render_sidebar_pills(savings_rate: float, dti: float, net_surplus: float) -> str:
    """Build auto-computed live sidebar summary pills."""
    sr_color = "#10B981" if savings_rate >= 0.20 else ("#F59E0B" if savings_rate >= 0.0 else "#EF4444")
    dti_color = "#10B981" if dti <= 0.25 else ("#F59E0B" if dti <= 0.45 else "#EF4444")
    surplus_color = "#10B981" if net_surplus >= 0 else "#EF4444"
    sign = "+" if net_surplus >= 0 else "-"

    return f"""
    <div class="fd-pill-grid">
        <div class="fd-sidebar-pill">
            <span class="fd-sidebar-pill-label">Savings Rate</span>
            <span class="fd-sidebar-pill-val" style="color:{sr_color};">{savings_rate * 100:.1f}%</span>
        </div>
        <div class="fd-sidebar-pill">
            <span class="fd-sidebar-pill-label">Debt-to-Income (DTI)</span>
            <span class="fd-sidebar-pill-val" style="color:{dti_color};">{dti * 100:.1f}%</span>
        </div>
        <div class="fd-sidebar-pill">
            <span class="fd-sidebar-pill-label">Net Monthly Surplus</span>
            <span class="fd-sidebar-pill-val" style="color:{surplus_color};">{sign}₹{abs(net_surplus):,.0f}</span>
        </div>
    </div>
    """


def render_rule_row(rule: dict) -> str:
    """Build a crisp guardrail row for R1-R4 status display."""
    triggered = rule["triggered"]
    badge_color = "#EF4444" if triggered else "#10B981"
    badge_bg = "rgba(239, 68, 68, 0.14)" if triggered else "rgba(16, 185, 129, 0.12)"
    badge_text = "TRIGGERED" if triggered else "CLEAR"

    return f"""
    <div class="fd-rule-row">
        <div>
            <div style="font-weight:600; font-size:0.92rem; color:#F8FAFC;">
                {html.escape(rule['rule_id'])} &mdash; {html.escape(rule['title'])}
            </div>
            <div style="font-size:0.82rem; color:#94A3B8; margin-top:0.2rem;">
                Condition: <code>{html.escape(rule['condition'])}</code> &bull; {html.escape(rule['explanation'])}
            </div>
        </div>
        <span class="fd-rule-tag" style="color:{badge_color}; background:{badge_bg}; border:1px solid {badge_color}55;">
            {badge_text}
        </span>
    </div>
    """

