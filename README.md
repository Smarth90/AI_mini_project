# FinDecide AI — Personal Finance & Spending Decision Support System

**Status:** Pre-Production / Tested Staging Build  
**Architecture:** Hybrid Neuro-Symbolic Multi-Engine Decision Support System  
**Tech Stack:** Python, scikit-learn, NumPy, Pandas, Plotly, Streamlit

FinDecide AI helps users evaluate everyday spending choices (*"Should I spend ₹1,200 on dining out today?"*), simulate counterfactual budget adjustments, and monitor model calibration and subgroup fairness across income tiers.

---

## System Architecture

FinDecide AI isolates each modeling responsibility into a dedicated module under `engines/`, while keeping styling, Plotly visualizations, and presentation inside `ui/` and `app.py`.

```text
User Inputs & Spending Queries (app.py)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│                engines/data_engine.py                     │
│  • 2,500-profile synthetic corpus (seed=42)               │
│  • Ratio normalization (fixed, disc, savings_rate, DTI)   │
└───────┬───────────────────┬───────────────────┬───────────┘
        │                   │                   │
        ▼                   ▼                   ▼
┌───────────────┐   ┌───────────────┐   ┌───────────────────┐
│  ml_engine.py │   │ bayesian_     │   │ clustering_       │
│  SVM (RBF)    │   │ engine.py     │   │ engine.py         │
│  Classifier   │   │ Laplace CPT   │   │ PCA (2D) +        │
│  (C=1.5)      │   │ Distress Risk │   │ K-Means (k=3)     │
└───────┬───────┘   └───────┬───────┘   └─────────┬─────────┘
        │                   │                     │
        ▼                   │                     │
┌───────────────────────┐   │                     │
│   rules_engine.py     │   │                     │
│  • 0.65 Conf. Gate    │   │                     │
│  • Guardrails R1–R4   │   │                     │
└───────┬───────────────┘   │                     │
        │                   │                     │
        ▼                   ▼                     ▼
┌───────────────────────────────────────────────────────────┐
│             engines/decision_orchestrator.py              │
│  • build_system(), analyze_profile(), simulate_what_if()  │
│  • evaluate_purchase_decision() + fairness_engine.py      │
└───────────────────────────┬───────────────────────────────┘
                            │
                            ▼
        Streamlit 3-Tab Dark Fintech UI (app.py + ui/)
```

---

## Module Overview

| File | Layer | Responsibility |
| :--- | :--- | :--- |
| `engines/data_engine.py` | Data & Feature Engineering | Deterministic 2,500-sample dataset generator (`seed=42`) and live user ratio calculator (`fixed_ratio`, `discretionary_ratio`, `savings_rate`, `debt_to_income`). |
| `engines/ml_engine.py` | Supervised Classification | Trains and evaluates the production `SVM (RBF Kernel)` classifier (`StandardScaler`, `C=1.5`, confusion matrix, classification report). |
| `engines/bayesian_engine.py` | Probabilistic Risk | Learns a Laplace-smoothed Conditional Probability Table `P(Evidence | Distress)` over `HighDTI`, `LowEF`, `HighImpulse`, `VolatileIncome` and computes posterior `P(Distress=1 | E)`. |
| `engines/clustering_engine.py` | Behavioral Segmentation | Standardizes 4 behavioral indicators, fits 2D `PCA` + `KMeans(n_clusters=3)`, ranks personas by ascending mean `savings_rate`, and returns live PCA coordinates. |
| `engines/rules_engine.py` | Symbolic Safety Layer | Enforces the `0.65` confidence gate and sequential forward-chaining guardrails (`R1_NegativeCashflow`, `R2_HighDTI`, `R3_LowEmergencyBuffer`, `R4_ImpulseGuard`). |
| `engines/fairness_engine.py` | Fairness Auditing | Partitions hold-out test profiles into 3 income terciles and audits subgroup Accuracy, Weighted F1, `'Grow'` rate, and Max Accuracy Disparity. |
| `engines/decision_orchestrator.py` | Decision Orchestration | Bundles all engines via `build_system()` and exposes `analyze_profile()`, `simulate_what_if()`, and `evaluate_purchase_decision()`. |
| `ui/styles.py` | Presentation Styling | Dark fintech CSS theme (`#0B1120` slate / `#111827` cards) and color-coded verdict/KPI card builders. |
| `ui/charts.py` | Interactive Visuals | Plotly figures for post-spend cashflow breakdown, 50/30/20 budget target comparison, What-If shift, confusion matrix, 2D PCA clusters, and fairness bars. |
| `train_eval.py` | CLI Verification | Standalone terminal script printing model metrics, gating stats, clustering summary, Bayesian CPT, and fairness audit. |
| `app.py` | Application Entry Point | 3-tab Streamlit UI featuring an everyday *"Should I Spend This Today?"* decision advisor, Budget What-If Planner, and Model & Fairness Analytics. |

---

## Staging Verification Metrics (`n = 2500`, 80/20 Stratified Split, `seed = 42`)

### Production Decision Model (`engines/ml_engine.py`)
- **Classifier:** `SVC(kernel='rbf', C=1.5, probability=True, random_state=42)` with `StandardScaler`
- **Hold-Out Test Accuracy:** `89.00%`
- **Weighted F1 Score:** `0.8890`
- **Macro F1 Score:** `0.8910`

### Confidence Gate, Safety Rules, Clustering, Bayesian Risk & Fairness
- **Confidence Gate (`threshold = 0.65`):**
  - High Confidence (`>= 0.65`): `454 / 500` (`90.80%`) -> **`92.29%` Accuracy**
  - Uncertain / Conservative Fallback (`< 0.65`): `46 / 500` (`9.20%`) -> **`56.52%` Accuracy**
- **Symbolic Safety Overrides (`R1`–`R4`):** `9 / 500` test overrides (`1.80%`), `88.40%` post-rule test accuracy.
- **Unsupervised Behavioral Personas (`PCA + K-Means`):** Silhouette Score `0.2907` across:
  1. `Debt-Stressed Spenders` (`597` profiles, avg savings `-2.14%`)
  2. `Moderate / Impulse Balancers` (`854` profiles, avg savings `9.23%`)
  3. `High-Surplus Wealth Builders` (`1049` profiles, avg savings `34.67%`)
- **Bayesian Distress Estimator:** Prior `P(Distress=1) = 0.3200`; strongest likelihood ratio is `HighDTI` (`9.35x`), followed by `LowEF` (`4.33x`).
- **Income-Tercile Fairness Audit:**
  - Low Income (`T1`, `₹18,000 – ₹45,700`): `91.62%` Accuracy, `0.9158` Weighted F1, `29.94%` Grow Rate
  - Middle Income (`T2`, `₹45,800 – ₹73,200`): `87.43%` Accuracy, `0.8732` Weighted F1, `38.92%` Grow Rate
  - High Income (`T3`, `₹74,900 – ₹260,000`): `87.95%` Accuracy, `0.8777` Weighted F1, `31.93%` Grow Rate
  - **Max Accuracy Disparity:** `4.19%`

---

## Quick Start

### 1. Create Virtual Environment & Install Dependencies
```bash
python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run Pre-Production Verification Suite
```bash
python train_eval.py
```

### 3. Launch the Interactive Dashboard
```bash
streamlit run app.py
```
