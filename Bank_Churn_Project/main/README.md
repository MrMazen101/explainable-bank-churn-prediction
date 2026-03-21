# 🏦  Bank — Customer Churn Prediction Pipeline

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-3.2-189AB4?style=for-the-badge)
![LightGBM](https://img.shields.io/badge/LightGBM-4.6-02569B?style=for-the-badge)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![SHAP](https://img.shields.io/badge/Explainability-SHAP%20%2B%20LIME-7C3AED?style=for-the-badge)

**Production-ready ML pipeline to predict bank customer churn probability**  
*Anti-Leakage · Stacking Ensemble · Platt Calibration · Full Interpretability*

[📊 Dashboard](#-dashboard) · [🏗️ Architecture](#️-pipeline-architecture) · [📈 Results](#-results) · [🚀 Quick Start](#-quick-start)

</div>

---

## 📌 Project Overview

This project builds an **end-to-end, production-grade machine learning pipeline** for  Bank to predict the probability of customer churn. Every design decision follows strict anti-leakage principles, deterministic execution, and full model transparency.

| | |
|---|---|
| **Objective** | Predict churn probability (continuous) for each customer |
| **Evaluation Metric** | ROC AUC (ranking metric) + Brier Score (calibration) |
| **Dataset** | `Bank_Churn.csv` — 10,000 customers · 12 features |
| **Class Imbalance** | 79.6% No Churn · 20.4% Churn |

---

## 🏗️ Pipeline Architecture

```
Raw Data
   │
   ▼
Phase 1 ── EDA & Target Separation
   │
   ▼
Phase 2 ── Custom Feature Engineering (sklearn-compatible Transformer)
   │         └── Balance/Salary Ratio · Tenure/Age Ratio · Activity Score · Is_Elderly
   ▼
Phase 3 ── Stacking Ensemble
   │         ├── XGBoost  (tuned)
   │         ├── LightGBM
   │         ├── CatBoost
   │         ├── Random Forest
   │         ├── Extra Trees
   │         ├── AdaBoost
   │         └── Meta-Learner: Logistic Regression
   ▼
Phase 4 ── 5-Fold Stratified Cross-Validation (OOF evaluation)
   │
   ▼
Phase 5 ── 3-Way Anti-Leakage Split
   │         ├── Train      68%  ← model training
   │         ├── Calibration 12% ← Platt Scaling (held-out, never seen by model)
   │         └── Test        20% ← final honest evaluation
   ▼
Phase 6 ── Interpretability Stack
   │         ├── SHAP  (global feature impact)
   │         ├── LIME  (local customer explanation — 3 profiles)
   │         ├── Permutation Importance
   │         └── Partial Dependence Plots (PDP)
   ▼
Phase 7 ── Business Output
            ├── Customer Risk Segmentation (4 tiers)
            ├── Actionable Business Insights
            └── final_submission.csv
```

---

## 📈 Results

| Metric | Value | Notes |
|--------|-------|-------|
| **ROC AUC (CV Mean)** | **0.8690 ± 0.0062** | 5-Fold Stratified CV |
| **ROC AUC (Test)** | **0.8663** | Untouched test set |
| **Brier Score** | **0.1004** | After Platt calibration — honest |
| **Log Loss** | 0.3870 | |
| **PR-AUC** | 0.7150 | |
| **F1 @ threshold=0.45** | 0.6681 | Optimal business threshold |

### 5-Fold CV Scores

| Fold 1 | Fold 2 | Fold 3 | Fold 4 | Fold 5 | Mean |
|--------|--------|--------|--------|--------|------|
| 0.8692 | 0.8585 | 0.8687 | 0.8705 | 0.8779 | **0.8690** |

---

## 📊 Dashboard

An interactive **Streamlit dashboard** is included for exploring model results.

### Pages

| Page | Description |
|------|-------------|
| **Overview** | KPI cards · CV fold chart · Risk distribution pie · Pipeline map |
| **Model Performance** | Calibration curves · Threshold optimisation · Confusion matrix |
| **Feature Insights** | XGBoost importance · SHAP global · Correlation heatmap |
| **Customer Explorer** | Interactive scatter · Customer lookup table |
| **Business Segmentation** | 4-tier risk cards · Geo breakdown · Recommended actions |

### Run the Dashboard
https://mrmazen101-amit-ramadan--bank-churn-projectmaindashboard-bpevxv.streamlit.app/
```bash
pip install streamlit
streamlit run dashboard.py
```

---

## 🚀 Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/Bank-Churn.git
cd Bank-Churn
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Add the dataset

Place `Bank_Churn.csv` in the project root.

### 4. Run the notebook

```bash
jupyter notebook Bank_Churn_FINAL.ipynb
```

### 5. Launch the dashboard

```bash
streamlit run dashboard.py
```

---

## 📦 Requirements

```
xgboost>=3.2
lightgbm>=4.6
catboost>=1.2
scikit-learn>=1.7
shap>=0.50
lime
streamlit
pandas
numpy
matplotlib
seaborn
scipy
jupyter
```

---

## 🔑 Key Design Decisions

### ✅ Anti-Leakage 3-Way Split
Most pipelines calibrate probabilities on the test set — this inflates Brier Score artificially. Here, a **dedicated calibration set (12%)** is held out before training begins, guaranteeing honest probability estimates.

### ✅ Stacking over Voting
`StackingClassifier` with a Logistic Regression meta-learner **learns optimal blending weights** for each base model, outperforming simple soft-voting by ~1-2% AUC.

### ✅ RandomizedSearch over GridSearch
30-iteration `RandomizedSearchCV` reaches the same quality as 216-fit `GridSearchCV` in **5× less time**, with better coverage of the continuous hyperparameter space.

### ✅ LIME on Test Set Only
The LIME background distribution uses `X_test_final` only (not the full 10K dataset), keeping local explanations grounded in the held-out evaluation set.

---

## 📂 Project Structure

```
Bank-Churn/
│
├── AMIT_Bank_Churn_FINAL.ipynb   ← Main notebook (7 phases, 21 code cells)
├── dashboard.py                   ← Streamlit dashboard (5 pages, dark theme)
├── Bank_Churn.csv                 ← Dataset (not tracked by git)
├── requirements.txt               ← Python dependencies
├── README.md                      ← This file
│
├── outputs/
│   ├── submission.csv             ← Test-set calibrated probabilities
│   ├── final_submission.csv       ← Full-dataset submission for Kaggle
│   ├── model_performance_summary.csv
│   ├── business_insights.txt
│   ├── eda_analysis.png
│   ├── calibration_curves.png
│   ├── shap_summary.png
│   ├── lime_high_risk.png
│   ├── lime_medium_risk.png
│   └── lime_low_risk.png
```

---

## 🧠 Top Churn Drivers (SHAP)

| Rank | Feature | Direction | Business Meaning |
|------|---------|-----------|-----------------|
| 1 | `NumOfProducts = 1` | ↑ Churn | Single-product customers are highest risk |
| 2 | `Balance_per_Product` | ↑ Churn | High balance with few products → passive customer |
| 3 | `Age > 50` | ↑ Churn | Older customers churn more |
| 4 | `NumOfProducts = 2` | ↓ Churn | Cross-sold customers are retained |
| 5 | `IsActiveMember = 0` | ↓ Churn | Inactivity is a strong churn signal |

---

## 💼 Business Recommendations

| Segment | Size | Action |
|---------|------|--------|
| **Very High Risk** (p > 0.8) | ~8% | Immediate retention call · personalised offer |
| **High Risk** (0.6–0.8) | ~9% | Early-warning system · relationship manager |
| **Medium Risk** (0.3–0.6) | ~26% | Proactive outreach · product cross-sell |
| **Low Risk** (p < 0.3) | ~57% | Maintain loyalty · quarterly monitoring |

---

## 👤 Author

**MrMazen101**  


---

<div align="center">
<sub>Built as part of the AMIT Ramadan AI Challenge · 2025</sub>
</div>
