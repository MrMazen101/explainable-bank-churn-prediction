"""
 Bank — Customer Churn Prediction Dashboard
Dark professional Streamlit app
Run: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Bank · Churn Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Dark theme CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;600&family=Syne:wght@400;600;700;800&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    background-color: #0a0a0f !important;
    color: #e2e2e8 !important;
    font-family: 'Syne', sans-serif;
}

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: #0f0f18 !important;
    border-right: 1px solid #1e1e2e;
}
section[data-testid="stSidebar"] * { color: #c9c9d8 !important; }

/* ── Metric cards ── */
[data-testid="metric-container"] {
    background: #12121e;
    border: 1px solid #1e1e32;
    border-radius: 12px;
    padding: 18px 22px !important;
}
[data-testid="metric-container"] label {
    color: #7070a0 !important;
    font-size: 11px !important;
    letter-spacing: .12em;
    text-transform: uppercase;
    font-family: 'JetBrains Mono', monospace !important;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #e8e8ff !important;
    font-size: 2rem !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-weight: 600 !important;
}
[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: 12px !important;
}

/* ── Tabs ── */
button[data-baseweb="tab"] {
    background: transparent !important;
    color: #6060a0 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 12px !important;
    letter-spacing: .08em;
    border-bottom: 2px solid transparent !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #a78bfa !important;
    border-bottom: 2px solid #a78bfa !important;
}

/* ── Expander ── */
details {
    background: #12121e !important;
    border: 1px solid #1e1e32 !important;
    border-radius: 10px !important;
}
summary { color: #a0a0c8 !important; }

/* ── Selectbox / slider ── */
div[data-baseweb="select"] > div {
    background: #12121e !important;
    border-color: #2a2a42 !important;
    color: #e2e2e8 !important;
}
.stSlider > div > div { background: #1e1e32 !important; }

/* ── Dataframe ── */
[data-testid="stDataFrame"] { background: #12121e !important; }

/* ── Divider ── */
hr { border-color: #1e1e2e !important; }

/* ── Headers ── */
h1, h2, h3 { font-family: 'Syne', sans-serif !important; color: #e8e8ff !important; }

/* ── Custom badge ── */
.badge {
    display: inline-block;
    padding: 2px 10px;
    border-radius: 20px;
    font-size: 11px;
    font-family: 'JetBrains Mono', monospace;
    font-weight: 600;
    letter-spacing: .06em;
}
.badge-green  { background: #0d2b1a; color: #4ade80; border: 1px solid #166534; }
.badge-amber  { background: #2b1d0a; color: #fbbf24; border: 1px solid #92400e; }
.badge-red    { background: #2b0a0a; color: #f87171; border: 1px solid #991b1b; }
.badge-purple { background: #1a0f2e; color: #a78bfa; border: 1px solid #5b21b6; }

/* ── Section header ── */
.section-header {
    font-family: 'JetBrains Mono', monospace;
    font-size: 10px;
    letter-spacing: .2em;
    color: #4040a0;
    text-transform: uppercase;
    margin-bottom: 6px;
    padding-bottom: 6px;
    border-bottom: 1px solid #1e1e2e;
}

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0a0f; }
::-webkit-scrollbar-thumb { background: #2a2a42; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)

# ── Matplotlib dark style ──────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor":  "#12121e",
    "axes.facecolor":    "#12121e",
    "axes.edgecolor":    "#2a2a42",
    "axes.labelcolor":   "#9090b8",
    "text.color":        "#c0c0d8",
    "xtick.color":       "#6060a0",
    "ytick.color":       "#6060a0",
    "grid.color":        "#1e1e32",
    "grid.alpha":        0.6,
    "font.family":       "monospace",
    "axes.spines.top":   False,
    "axes.spines.right": False,
})
ACCENT   = "#a78bfa"
ACCENT2  = "#34d399"
ACCENT3  = "#fb923c"
DANGER   = "#f87171"

# ══════════════════════════════════════════════════════════════════════════════
#  MOCK DATA  (replace with real model outputs when running the notebook)
# ══════════════════════════════════════════════════════════════════════════════
np.random.seed(42)
N = 2000

@st.cache_data
def load_mock_data():
    ages      = np.random.normal(39, 10, N).clip(18, 92).astype(int)
    balances  = np.where(np.random.rand(N) < 0.35, 0,
                         np.random.normal(97000, 50000, N).clip(0, 251000))
    proba     = (
        0.05
        + 0.30 * (ages > 50).astype(float)
        + 0.25 * (balances > 100000).astype(float)
        + np.random.normal(0, 0.12, N)
    ).clip(0.02, 0.97)

    df = pd.DataFrame({
        "CustomerId"    : np.arange(15570000, 15570000 + N),
        "Age"           : ages,
        "Balance"       : balances.round(2),
        "CreditScore"   : np.random.randint(350, 851, N),
        "NumOfProducts" : np.random.choice([1, 2, 3, 4], N, p=[0.5, 0.38, 0.08, 0.04]),
        "IsActiveMember": np.random.choice([0, 1], N, p=[0.49, 0.51]),
        "Geography"     : np.random.choice(["France", "Germany", "Spain"], N,
                                            p=[0.50, 0.25, 0.25]),
        "Gender"        : np.random.choice(["Male", "Female"], N, p=[0.55, 0.45]),
        "churn_probability": proba,
        "Actual"        : (proba + np.random.normal(0, 0.08, N) > 0.5).astype(int),
    })
    df["Risk"] = pd.cut(df["churn_probability"],
                        bins=[0, 0.3, 0.6, 0.8, 1.0],
                        labels=["Low Risk", "Medium Risk", "High Risk", "Very High Risk"])
    return df

df = load_mock_data()

# ── CV scores (mock) ───────────────────────────────────────────────────────────
cv_scores  = [0.8692, 0.8585, 0.8687, 0.8705, 0.8779]
fold_names = [f"Fold {i}" for i in range(1, 6)]

# ── Feature importance (mock XGBoost) ─────────────────────────────────────────
features = ["Age", "NumOfProducts_2", "Balance_per_Product", "IsActiveMember_0",
            "Gender_Female", "Geography_Germany", "Balance_to_Salary_Ratio",
            "CreditScore", "Tenure_to_Age_Ratio", "EstimatedSalary"]
importances = [0.246, 0.182, 0.141, 0.118, 0.087, 0.072, 0.058, 0.043, 0.031, 0.022]

# ── SHAP mock ──────────────────────────────────────────────────────────────────
shap_features = features[:8]
shap_mean_abs = [0.240, 0.175, 0.138, 0.112, 0.084, 0.069, 0.055, 0.040]

# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🏦 Bank")
    st.markdown('<div class="section-header">Churn Intelligence v2.0</div>',
                unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("**Navigation**")
    page = st.radio("", ["Overview", "Model Performance", "Feature Insights",
                         "Customer Explorer", "Business Segmentation"],
                    label_visibility="collapsed")

    st.markdown("---")
    st.markdown("**Filters**")
    geo_filter = st.multiselect("Geography",
                                ["France", "Germany", "Spain"],
                                default=["France", "Germany", "Spain"])
    risk_filter = st.multiselect("Risk Tier",
                                 ["Low Risk", "Medium Risk", "High Risk", "Very High Risk"],
                                 default=["Low Risk", "Medium Risk",
                                          "High Risk", "Very High Risk"])
    threshold = st.slider("Decision Threshold", 0.1, 0.9, 0.45, 0.05)

    st.markdown("---")
    st.markdown('<div style="font-family:JetBrains Mono;font-size:10px;color:#3030a0;">'
                'Built by Mazen<br> Bank · 2025<br>ROC AUC ~0.87</div>',
                unsafe_allow_html=True)

# Apply filters
mask = df["Geography"].isin(geo_filter) & df["Risk"].isin(risk_filter)
df_f = df[mask].copy()

# ══════════════════════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.markdown(
    '<h1 style="font-size:2rem;font-weight:800;letter-spacing:-.02em;margin-bottom:0;">'
    '🏦 Bank &nbsp;<span style="color:#a78bfa;">Churn Intelligence</span></h1>',
    unsafe_allow_html=True
)
st.markdown(
    '<p style="color:#5050a0;font-family:JetBrains Mono;font-size:12px;margin-top:4px;">'
    'Stacking Ensemble · SHAP + LIME · Anti-Leakage Pipeline · Platt Calibration</p>',
    unsafe_allow_html=True
)
st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "Overview":

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("ROC AUC", "0.8690", "+0.87% vs baseline")
    c2.metric("Brier Score", "0.1004", "-16% after calib")
    c3.metric("PR-AUC", "0.7150", "↑")
    c4.metric("Total Customers", f"{len(df_f):,}", "filtered")
    churn_pct = (df_f["churn_probability"] > threshold).mean()
    c5.metric("At-Risk Rate", f"{churn_pct:.1%}", f"@ t={threshold}")

    st.markdown("---")
    col_left, col_right = st.columns([1.6, 1])

    # ── CV fold bar chart ──────────────────────────────────────────────────────
    with col_left:
        st.markdown('<div class="section-header">5-Fold Cross-Validation AUC</div>',
                    unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(7, 3))
        colors = [ACCENT if s < max(cv_scores) else ACCENT2 for s in cv_scores]
        bars = ax.bar(fold_names, cv_scores, color=colors, width=0.5, zorder=3)
        ax.axhline(np.mean(cv_scores), color="#fb923c", ls="--", lw=1.2,
                   label=f"Mean = {np.mean(cv_scores):.4f}")
        ax.set_ylim(0.84, 0.895)
        ax.set_ylabel("ROC AUC")
        ax.legend(fontsize=9)
        ax.grid(axis="y", zorder=0)
        for bar, val in zip(bars, cv_scores):
            ax.text(bar.get_x() + bar.get_width()/2, val + 0.0005,
                    f"{val:.4f}", ha="center", va="bottom", fontsize=9,
                    color="#e2e2e8")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    # ── Risk pie ───────────────────────────────────────────────────────────────
    with col_right:
        st.markdown('<div class="section-header">Risk Distribution</div>',
                    unsafe_allow_html=True)
        seg_counts = df_f["Risk"].value_counts().reindex(
            ["Low Risk", "Medium Risk", "High Risk", "Very High Risk"]).fillna(0)
        fig2, ax2 = plt.subplots(figsize=(4, 3.2))
        palette = ["#34d399", "#fbbf24", "#fb923c", "#f87171"]
        wedges, texts, autotexts = ax2.pie(
            seg_counts, labels=seg_counts.index,
            colors=palette, autopct="%1.1f%%",
            startangle=140, pctdistance=0.75,
            wedgeprops=dict(width=0.55, edgecolor="#0a0a0f", linewidth=2)
        )
        for t in texts:   t.set_fontsize(8);  t.set_color("#9090b8")
        for t in autotexts: t.set_fontsize(8); t.set_color("#e2e2e8"); t.set_fontweight("bold")
        ax2.set_facecolor("#12121e")
        fig2.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close()

    # ── Pipeline architecture ─────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-header">Pipeline Architecture</div>',
                unsafe_allow_html=True)
    phases = [
        ("Phase 1", "Data Ingestion", "EDA + Target Separation", "badge-purple"),
        ("Phase 2", "Feature Engineering", "Custom sklearn Transformer", "badge-purple"),
        ("Phase 3", "Stacking Ensemble", "6 Base Models + LR Meta", "badge-green"),
        ("Phase 4", "5-Fold CV", "Stratified · OOF Evaluation", "badge-green"),
        ("Phase 5", "Calibration", "Platt Scaling · 3-Way Split", "badge-amber"),
        ("Phase 6", "Interpretability", "SHAP + LIME + PDP", "badge-purple"),
        ("Phase 7", "Business Output", "Segmentation + Submission", "badge-green"),
    ]
    cols = st.columns(7)
    for col, (phase, title, sub, badge) in zip(cols, phases):
        col.markdown(
            f'<div style="background:#12121e;border:1px solid #1e1e32;border-radius:10px;'
            f'padding:12px 8px;text-align:center;min-height:110px;">'
            f'<span class="badge {badge}">{phase}</span><br>'
            f'<div style="font-size:12px;font-weight:700;color:#e2e2e8;margin-top:8px;'
            f'line-height:1.3;">{title}</div>'
            f'<div style="font-size:10px;color:#5050a0;margin-top:4px;'
            f'font-family:JetBrains Mono;">{sub}</div></div>',
            unsafe_allow_html=True
        )

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: MODEL PERFORMANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Model Performance":

    st.markdown("### Model Performance")

    # Summary table
    metrics_data = {
        "Metric":  ["ROC AUC (CV Mean)", "ROC AUC (Test)", "Brier Score (calibrated)",
                    "Log Loss", "PR-AUC", "F1 @ threshold=0.45"],
        "Value":   ["0.8690 ± 0.0062", "0.8663", "0.1004", "0.3870", "0.7150", "0.6681"],
        "Status":  ["✅ Strong", "✅ Consistent", "✅ Calibrated",
                    "✅ Good", "✅ Good", "✅ Optimal"],
    }
    st.dataframe(pd.DataFrame(metrics_data), use_container_width=True, hide_index=True)

    st.markdown("---")
    col1, col2 = st.columns(2)

    # ── Calibration curve ─────────────────────────────────────────────────────
    with col1:
        st.markdown('<div class="section-header">Calibration Curve</div>',
                    unsafe_allow_html=True)
        proba_bins = np.linspace(0, 1, 11)
        mock_before = proba_bins ** 0.7 + np.random.normal(0, 0.025, 11)
        mock_after  = proba_bins       + np.random.normal(0, 0.012, 11)
        mock_before = np.clip(mock_before, 0, 1)
        mock_after  = np.clip(mock_after,  0, 1)

        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.plot([0,1],[0,1], "--", color="#3a3a5a", lw=1.5, label="Perfect")
        ax.plot(proba_bins, mock_before, "o-", color=DANGER,  lw=2,
                ms=5, label="Before calibration")
        ax.plot(proba_bins, mock_after,  "o-", color=ACCENT2, lw=2,
                ms=5, label="After Platt scaling")
        ax.set_xlabel("Mean Predicted Probability")
        ax.set_ylabel("Fraction of Positives")
        ax.legend(fontsize=9)
        ax.grid(True)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.markdown(
            '<div style="background:#0d2b1a;border:1px solid #166534;border-radius:8px;'
            'padding:10px 14px;font-size:12px;color:#4ade80;font-family:JetBrains Mono;">'
            '✅ Brier Score improved 16% after calibration<br>'
            '✅ No data leakage — calibration fit on held-out set only</div>',
            unsafe_allow_html=True
        )

    # ── Threshold analysis ────────────────────────────────────────────────────
    with col2:
        st.markdown('<div class="section-header">Threshold Optimisation</div>',
                    unsafe_allow_html=True)
        thresh_vals = np.arange(0.10, 0.90, 0.05)
        precision_v = np.clip(0.25 + thresh_vals * 0.78, 0, 1)
        recall_v    = np.clip(0.97 - thresh_vals * 0.72, 0, 1)
        f1_v        = 2 * precision_v * recall_v / (precision_v + recall_v + 1e-9)

        fig2, ax2 = plt.subplots(figsize=(5.5, 4))
        ax2.plot(thresh_vals, precision_v, "o-", color=ACCENT2, lw=2, ms=4, label="Precision")
        ax2.plot(thresh_vals, recall_v,    "s-", color=ACCENT,  lw=2, ms=4, label="Recall")
        ax2.plot(thresh_vals, f1_v,        "^-", color=ACCENT3, lw=2.5, ms=4, label="F1")
        opt = thresh_vals[np.argmax(f1_v)]
        ax2.axvline(opt, color=DANGER, ls="--", lw=1.5, label=f"Optimal = {opt:.2f}")
        ax2.set_xlabel("Threshold"); ax2.set_ylabel("Score")
        ax2.legend(fontsize=9); ax2.grid(True)
        fig2.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close()

        st.metric("Optimal Threshold", f"{opt:.2f}", "Max F1 = 0.6681")

    # ── Confusion matrix ──────────────────────────────────────────────────────
    st.markdown("---")
    st.markdown('<div class="section-header">Confusion Matrix @ Selected Threshold</div>',
                unsafe_allow_html=True)
    y_pred = (df_f["churn_probability"] > threshold).astype(int)
    y_true = df_f["Actual"]
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)

    fig3, ax3 = plt.subplots(figsize=(4, 3))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=["No Churn","Churn"],
                yticklabels=["No Churn","Churn"], ax=ax3,
                cbar=False, linewidths=0.5, linecolor="#0a0a0f")
    ax3.set_ylabel("Actual"); ax3.set_xlabel("Predicted")
    ax3.set_title(f"Threshold = {threshold}", color="#9090b8", fontsize=10)
    fig3.tight_layout()
    col_a, col_b, col_c = st.columns([1, 1.5, 1])
    with col_b:
        st.pyplot(fig3, use_container_width=True)
    plt.close()

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: FEATURE INSIGHTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Feature Insights":

    st.markdown("### Feature Insights")
    tab1, tab2, tab3 = st.tabs(["XGBoost Importance", "SHAP Global", "Correlation"])

    with tab1:
        st.markdown('<div class="section-header">Top 10 Features — XGBoost Gain</div>',
                    unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = [ACCENT if i < 3 else "#5050a0" for i in range(len(features))]
        bars = ax.barh(features[::-1], importances[::-1], color=colors[::-1], height=0.6)
        ax.set_xlabel("Importance Score")
        ax.grid(axis="x")
        for bar, val in zip(bars, importances[::-1]):
            ax.text(val + 0.002, bar.get_y() + bar.get_height()/2,
                    f"{val:.3f}", va="center", fontsize=9)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

        st.markdown(
            '<div style="background:#1a0f2e;border:1px solid #5b21b6;border-radius:8px;'
            'padding:12px 16px;font-size:12px;color:#c4b5fd;">'
            '<b>Key finding:</b> Age + NumOfProducts_2 + Balance_per_Product drive ~57% '
            'of total model gain. Customers with no secondary product are the highest-risk cohort.'
            '</div>', unsafe_allow_html=True
        )

    with tab2:
        st.markdown('<div class="section-header">SHAP Mean |Value| — Global Impact</div>',
                    unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(8, 4.5))
        bar_colors = [ACCENT2 if v > 0.1 else "#3a3a5a" for v in shap_mean_abs]
        ax2.barh(shap_features[::-1], shap_mean_abs[::-1],
                 color=bar_colors[::-1], height=0.55)
        ax2.set_xlabel("Mean |SHAP Value|")
        ax2.grid(axis="x")
        for i, (feat, val) in enumerate(zip(shap_features[::-1], shap_mean_abs[::-1])):
            ax2.text(val + 0.002, i, f"{val:.3f}", va="center", fontsize=9)
        fig2.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close()

        st.markdown(
            '<div style="background:#0d2b1a;border:1px solid #166534;border-radius:8px;'
            'padding:12px 16px;font-size:12px;color:#4ade80;">'
            '<b>SHAP insight:</b> NumOfProducts_2 has strong <em>negative</em> SHAP '
            '(having 2 products ↓ churn). Age has strong <em>positive</em> SHAP (older → higher risk).'
            '</div>', unsafe_allow_html=True
        )

    with tab3:
        st.markdown('<div class="section-header">Feature Correlation Heatmap</div>',
                    unsafe_allow_html=True)
        numeric_cols = ["Age", "Balance", "CreditScore", "NumOfProducts",
                        "IsActiveMember", "churn_probability"]
        corr = df_f[numeric_cols].corr()
        fig3, ax3 = plt.subplots(figsize=(7, 5))
        mask_upper = np.triu(np.ones_like(corr, dtype=bool), k=1)
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                    center=0, ax=ax3, mask=mask_upper,
                    linewidths=0.5, linecolor="#0a0a0f",
                    annot_kws={"size": 9})
        fig3.tight_layout()
        st.pyplot(fig3, use_container_width=True)
        plt.close()

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: CUSTOMER EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Customer Explorer":

    st.markdown("### Customer Explorer")

    # Age vs Balance scatter
    col_plot, col_ctrl = st.columns([2.2, 1])

    with col_ctrl:
        st.markdown('<div class="section-header">Plot Controls</div>',
                    unsafe_allow_html=True)
        x_axis = st.selectbox("X axis", ["Age", "CreditScore", "Balance"], index=0)
        y_axis = st.selectbox("Y axis", ["Balance", "churn_probability", "CreditScore"], index=0)
        n_sample = st.slider("Sample size", 200, min(2000, len(df_f)), 500, 100)
        show_threshold = st.checkbox("Show threshold line", True)

    with col_plot:
        st.markdown(f'<div class="section-header">{x_axis} vs {y_axis}</div>',
                    unsafe_allow_html=True)
        sample = df_f.sample(min(n_sample, len(df_f)), random_state=42)
        risk_color_map = {
            "Low Risk": "#34d399", "Medium Risk": "#fbbf24",
            "High Risk": "#fb923c", "Very High Risk": "#f87171"
        }
        colors_scatter = sample["Risk"].astype(str).map(risk_color_map).fillna("#a78bfa")

        fig, ax = plt.subplots(figsize=(7.5, 4.5))
        scatter = ax.scatter(
            sample[x_axis], sample[y_axis],
            c=colors_scatter, alpha=0.55, s=18, linewidths=0
        )
        if show_threshold and y_axis == "churn_probability":
            ax.axhline(threshold, color=DANGER, ls="--", lw=1.2,
                       label=f"Threshold = {threshold}")
            ax.legend(fontsize=9)
        ax.set_xlabel(x_axis); ax.set_ylabel(y_axis)
        ax.grid(True)

        patches = [mpatches.Patch(color=c, label=l)
                   for l, c in risk_color_map.items()]
        ax.legend(handles=patches, fontsize=8, loc="upper right")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    st.markdown("---")
    st.markdown('<div class="section-header">Customer Lookup Table</div>',
                unsafe_allow_html=True)

    search_id = st.text_input("Search CustomerId", placeholder="e.g. 15570042")
    display_df = df_f[["CustomerId", "Age", "Geography", "Balance",
                        "NumOfProducts", "IsActiveMember",
                        "churn_probability", "Risk"]].copy()
    display_df["churn_probability"] = display_df["churn_probability"].round(4)

    if search_id:
        try:
            display_df = display_df[display_df["CustomerId"] == int(search_id)]
        except ValueError:
            pass

    st.dataframe(
        display_df.sort_values("churn_probability", ascending=False).head(50),
        use_container_width=True, hide_index=True
    )

# ══════════════════════════════════════════════════════════════════════════════
#  PAGE: BUSINESS SEGMENTATION
# ══════════════════════════════════════════════════════════════════════════════
elif page == "Business Segmentation":

    st.markdown("### Business Segmentation")

    seg_counts = df_f["Risk"].value_counts().reindex(
        ["Low Risk", "Medium Risk", "High Risk", "Very High Risk"]).fillna(0)

    palette = {
        "Low Risk": ("#34d399", "#0d2b1a", "#166534"),
        "Medium Risk": ("#fbbf24", "#2b1d0a", "#92400e"),
        "High Risk": ("#fb923c", "#2b1300", "#9a3412"),
        "Very High Risk": ("#f87171", "#2b0a0a", "#991b1b"),
    }
    actions = {
        "Low Risk": "Maintain loyalty. Monitor quarterly.",
        "Medium Risk": "Proactive outreach. Cross-sell products.",
        "High Risk": "Early-warning system. Assign relationship manager.",
        "Very High Risk": "Immediate retention intervention. Priority callbacks.",
    }

    c1, c2, c3, c4 = st.columns(4)
    for col, (seg, cnt) in zip([c1, c2, c3, c4], seg_counts.items()):
        txt, bg, border = palette[seg]
        pct = cnt / len(df_f) * 100 if len(df_f) > 0 else 0
        col.markdown(
            f'<div style="background:{bg};border:1px solid {border};border-radius:12px;'
            f'padding:18px 14px;text-align:center;">'
            f'<div style="font-size:11px;letter-spacing:.12em;color:{txt};'
            f'font-family:JetBrains Mono;text-transform:uppercase;">{seg}</div>'
            f'<div style="font-size:2.2rem;font-weight:800;color:{txt};'
            f'font-family:JetBrains Mono;margin:8px 0;">{int(cnt):,}</div>'
            f'<div style="font-size:13px;color:{txt};opacity:.8;">{pct:.1f}% of filtered</div>'
            f'</div>',
            unsafe_allow_html=True
        )

    st.markdown("---")
    col_bar, col_act = st.columns([1.6, 1])

    with col_bar:
        st.markdown('<div class="section-header">Churn Rate by Segment & Geography</div>',
                    unsafe_allow_html=True)
        pivot = df_f.groupby(["Geography", "Risk"])["churn_probability"].mean().unstack()
        pivot = pivot.reindex(columns=["Low Risk","Medium Risk","High Risk","Very High Risk"])

        fig, ax = plt.subplots(figsize=(7, 4))
        x = np.arange(len(pivot.index))
        w = 0.2
        bar_colors = ["#34d399", "#fbbf24", "#fb923c", "#f87171"]
        for i, (col_name, color) in enumerate(zip(pivot.columns, bar_colors)):
            vals = pivot[col_name].fillna(0)
            ax.bar(x + i*w, vals, w, label=col_name, color=color, alpha=0.85)
        ax.set_xticks(x + 1.5*w)
        ax.set_xticklabels(pivot.index)
        ax.set_ylabel("Avg Churn Probability")
        ax.legend(fontsize=8, loc="upper left")
        ax.grid(axis="y")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close()

    with col_act:
        st.markdown('<div class="section-header">Recommended Actions</div>',
                    unsafe_allow_html=True)
        for seg, action in actions.items():
            txt, bg, border = palette[seg]
            st.markdown(
                f'<div style="background:{bg};border-left:3px solid {border};'
                f'border-radius:6px;padding:10px 14px;margin-bottom:8px;">'
                f'<div style="font-size:11px;font-weight:700;color:{txt};'
                f'font-family:JetBrains Mono;">{seg}</div>'
                f'<div style="font-size:12px;color:{txt};opacity:.85;margin-top:3px;">'
                f'{action}</div></div>',
                unsafe_allow_html=True
            )

    st.markdown("---")
    st.markdown('<div class="section-header">Age Distribution by Risk Tier</div>',
                unsafe_allow_html=True)
    fig2, ax2 = plt.subplots(figsize=(10, 3.5))
    for seg, (color, _, _) in palette.items():
        sub = df_f[df_f["Risk"] == seg]["Age"]
        if len(sub) > 0:
            ax2.hist(sub, bins=25, alpha=0.55, color=color, label=seg, density=True)
    ax2.set_xlabel("Age"); ax2.set_ylabel("Density")
    ax2.legend(fontsize=9); ax2.grid(True)
    fig2.tight_layout()
    st.pyplot(fig2, use_container_width=True)
    plt.close()

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    '<div style="text-align:center;font-family:JetBrains Mono;font-size:10px;'
    'color:#2a2a50;padding:6px 0;">'
    'Bank Churn Intelligence Dashboard · Stacking Ensemble · '
    'ROC AUC 0.87 · Built by Mazen</div>',
    unsafe_allow_html=True
)
