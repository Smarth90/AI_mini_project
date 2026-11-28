# FinDecide AI — Modular Personal Finance Decision Support System

**Course:** Artificial Intelligence Lab (`18B1WCI772`) Mini Project  
**Architecture:** Neuro-Symbolic Multi-Engine Decision Support System (`CO-2` to `CO-5`)  
**Tech Stack:** Python, scikit-learn, NumPy, Pandas, Plotly, Streamlit

---

## System Architecture

FinDecide AI separates every AI responsibility into a clean, single-purpose module inside `engines/`, keeping presentation and Plotly visualizations isolated inside `ui/` and `app.py`.

```text
User Inputs / Demo Presets (app.py)
        │
        ▼
┌───────────────────────────────────────────────────────────┐
│                engines/data_engine.py                     │
│  • 2,500-profile synthetic dataset (seed=42)              │
│  • Ratio normalization (fixed, disc, savings_rate, DTI)   │
└───────┬───────────────────┬───────────────────┬───────────┘
        │                   │                   │
        ▼                   ▼                   ▼
┌───────────────┐   ┌───────────────┐   ┌───────────────────┐
│  ml_engine.py │   │ bayesian_     │   │ clustering_       │
│  (CO-3)       │   │ engine.py     │   │ engine.py (CO-3)  │
│  SVM-RBF +    │   │ (CO-2)        │   │ PCA (2D) +        │
│  DT/KNN/RF    │   │ Laplace CPT   │   │ K-Means (k=3)     │
└───────┬───────┘   └───────┬───────┘   └─────────┬─────────┘
        │                   │                     │
        ▼                   │                     │
┌───────────────────────┐   │                     │
│   rules_engine.py     │   │                     │
│   (CO-4)              │   │                     │
│  • 0.65 Conf. Gate    │   │                     │
│  • Guardrails R1–R4   │   │                     │
└───────┬───────────────┘   │                     │
        │                   │                     │
        ▼                   ▼                     ▼
┌───────────────────────────────────────────────────────────┐
│             engines/decision_orchestrator.py (CO-5)       │
│  • build_system(), analyze_profile(), simulate_what_if()  │
│  • + fairness_engine.py (CO-4 income-tercile audit)       │
└───────────────────────────┬───────────────────────────────┘
                            │
                            ▼
        Streamlit 3-Tab Dark Fintech UI (app.py + ui/)
```

---

## Folder Map & Module Responsibilities

| File | Syllabus Mapping | Responsibility |
| :--- | :--- | :--- |
| `engines/data_engine.py` | Data & Feature Layer | Deterministic 2,500-sample dataset generator (`seed=42`) and live user ratio calculator (`fixed_ratio`, `discretionary_ratio`, `savings_rate`, `debt_to_income`). |
| `engines/ml_engine.py` | **CO-3** (Supervised ML) | Trains & benchmarks `Decision Tree`, `KNN (k=9)`, `Random Forest`, and production `SVM (RBF Kernel)` (`StandardScaler`, confusion matrix, classification report). |
| `engines/bayesian_engine.py` | **CO-2** (Probabilistic AI) | Learns Laplace-smoothed Conditional Probability Table `P(Evidence | Distress)` over `HighDTI`, `LowEF`, `HighImpulse`, `VolatileIncome` and computes posterior `P(Distress=1 | E)`. |
| `engines/clustering_engine.py` | **CO-3** (Unsupervised ML) | Standardizes 4 behavioral features, fits 2D `PCA` + `KMeans(n_clusters=3)`, ranks personas by ascending mean `savings_rate`, and returns live user PCA coordinates. |
| `engines/rules_engine.py` | **CO-4** (Symbolic Reasoning) | Enforces the `0.65` confidence gate and sequential forward-chaining guardrails (`R1_NegativeCashflow`, `R2_HighDTI`, `R3_LowEmergencyBuffer`, `R4_ImpulseGuard`). |
| `engines/fairness_engine.py` | **CO-4** (Responsible AI) | Partitions hold-out test profiles into 3 income terciles and audits subgroup Accuracy, Weighted F1, `'Grow'` rate, and Max Accuracy Disparity. |
| `engines/decision_orchestrator.py` | **CO-5** (Hybrid Integration) | Bundles all engines via `build_system()` and exposes `analyze_profile()` + `simulate_what_if()`. |
| `ui/styles.py` | Presentation Layer | Dark fintech CSS theme (`#0B1120` slate / `#111827` cards) and color-coded decision banner/card builders. |
| `ui/charts.py` | Visualization Layer | 7 interactive Plotly figures (probabilities, 50/30/20 budget comparison, What-If shift, model benchmark, confusion matrix, 2D PCA clusters, fairness bars). |
| `train_eval.py` | CLI Verification | Standalone terminal script printing all benchmarks, gating stats, clustering summary, CPT, and fairness audit. |
| `app.py` | Frontend Entry Point | 3-tab Streamlit UI with 3 one-click demo presets, live ratio pills, and expandable Viva Quick-Explain panel. |

---

## Verified Benchmark Metrics (`n = 2500`, 80/20 Stratified Split, `seed = 42`)

### Supervised Models (`engines/ml_engine.py`)
| Model | Feature Scaling | Hold-Out Accuracy | Weighted F1 | Macro F1 | Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| Decision Tree (`max_depth=6`, `min_samples_leaf=10`) | No | `82.20%` | `0.8208` | `0.8240` | Benchmark |
| KNN (`n_neighbors=9`, `weights='distance'`) | Yes | `84.20%` | `0.8408` | `0.8435` | Benchmark |
| Random Forest (`n_estimators=150`, `max_depth=10`) | No | `87.00%` | `0.8695` | `0.8717` | Benchmark |
| **SVM (`kernel='rbf'`, `C=1.5`, `probability=True`)** | **Yes** | **`89.00%`** | **`0.8890`** | **`0.8910`** | **Production Primary** |

### Confidence Gate, Symbolic Rules, Clustering, Bayesian & Fairness Audit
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

### 2. Run Standalone CLI Training & Evaluation
```bash
python train_eval.py
```

### 3. Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```
