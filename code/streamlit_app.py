"""
Visual Acuity Group Predictor — Streamlit App
AMD · Moorfields Eye Hospital Dataset (N=169,716)
Run: streamlit run streamlit_app.py
"""

import os, json, warnings
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score,
    roc_auc_score, classification_report,
)
from sklearn.preprocessing import label_binarize
warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="VA Predictor · AMD",
    page_icon="👁",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
/* ── Global ── */
#MainMenu, footer { visibility: hidden; }

section.main > div.block-container {
    max-width: 1100px;
    padding: 2rem 2rem 3rem 2rem;
}

/* ── Typography ── */
h1  { font-size: 1.55rem !important; font-weight: 700 !important; margin-bottom: 0 !important; }
h2  { font-size: 1.1rem  !important; font-weight: 600 !important; }
h3  { font-size: 0.95rem !important; font-weight: 600 !important; }

/* ── Metric cards: uniform height + left-align text ── */
[data-testid="metric-container"] {
    background: #f8f9fb;
    border: 1px solid #e5e7eb;
    border-radius: 10px;
    padding: 14px 16px !important;
    min-height: 72px;
}
[data-testid="metric-container"] label {
    font-size: 0.72rem !important;
    font-weight: 600 !important;
    color: #6b7280 !important;
    text-transform: uppercase;
    letter-spacing: 0.05em;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 1.3rem !important;
    font-weight: 700 !important;
}

/* ── Progress bars: proper spacing ── */
[data-testid="stProgress"] > div {
    margin-bottom: 2px;
}

/* ── Input fields ── */
input[type="number"], div[data-baseweb="select"] {
    font-size: 0.85rem !important;
}
label[data-testid="stWidgetLabel"] > div > p {
    font-size: 0.8rem !important;
    font-weight: 500 !important;
    color: #374151 !important;
}

/* ── Buttons ── */
.stButton > button {
    border-radius: 8px !important;
    font-weight: 600 !important;
    height: 2.6rem;
    width: 100%;
}

/* ── Divider tighter ── */
hr { margin: 1rem 0 !important; }

/* ── Sidebar ── */
[data-testid="stSidebar"] .block-container {
    padding: 1.5rem 1rem;
}
[data-testid="stSidebar"] h1 {
    font-size: 1.15rem !important;
}
</style>
""", unsafe_allow_html=True)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE  = os.path.dirname(os.path.abspath(__file__))
MODEL = os.path.join(BASE, '..', 'models')
DATA  = os.path.join(BASE, '..', 'data')
OUT   = os.path.join(BASE, '..', 'outputs')

LABEL_MAP  = {0: "0–35",  1: "36–52",  2: "53–69",  3: "≥70"}
LABEL_FULL = {0: "Poor",  1: "Low-Moderate",  2: "Moderate",  3: "Good"}
ICONS      = {0: "🔴",    1: "🟡",            2: "🔵",        3: "🟢"}
INTERPS    = {
    0: "Very poor VA. High fluid burden — urgent anti-VEGF loading therapy indicated.",
    1: "Moderate impairment. Significant fluid/fibrosis — consider adjusting treatment.",
    2: "Partial vision. Residual fluid limits acuity — continue maintenance therapy.",
    3: "Near-normal vision. Good treatment response — consider extending injection interval.",
}

# ── Loaders ────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    imp   = joblib.load(os.path.join(MODEL, 'imputer.pkl'))
    mdl   = joblib.load(os.path.join(MODEL, 'best_model.pkl'))
    mname = joblib.load(os.path.join(MODEL, 'best_model_name.pkl'))
    feat  = joblib.load(os.path.join(MODEL, 'feature_cols.pkl'))
    return imp, mdl, mname, feat

@st.cache_data
def load_data():
    return (
        pd.read_csv(os.path.join(DATA, 'Train.csv')),
        pd.read_csv(os.path.join(DATA, 'Test.csv')),
    )

@st.cache_data
def load_results():
    with open(os.path.join(OUT, 'model_results.json')) as f:
        return json.load(f)

try:
    imputer, model, model_name, feature_cols = load_model()
    MODEL_OK = True
except Exception as e:
    MODEL_OK  = False
    MODEL_ERR = str(e)

# ── Feature engineering ────────────────────────────────────────────────────────
def engineer_features(df):
    df = df.copy()
    df['TotalFluid']    = df['IRF_mm3'] + df['SRF_mm3']
    df['ExudateIndex']  = df['IRF_mm3'] + df['SRF_mm3'] + df['SHRM_mm3'] + df['TotalPED_mm3']
    df['NSR_RPE_ratio'] = df['Neurosensory_mm3'] / (df['RPE_mm3'] + 1e-8)
    df['IRF_SRF_ratio'] = df['IRF_mm3'] / (df['SRF_mm3'] + 1e-8)
    df['log_IRF']       = np.log1p(df['IRF_mm3'])
    df['log_SRF']       = np.log1p(df['SRF_mm3'])
    df['log_SHRM']      = np.log1p(df['SHRM_mm3'])
    df['log_fluid']     = np.log1p(df['TotalFluid'])
    df['log_exudate']   = np.log1p(df['ExudateIndex'])
    df['log_days']      = np.log1p(df['DaysSinceBaseline'].clip(0))
    df['NSR_x_days']    = df['Neurosensory_mm3'] * df['log_days']
    df['fluid_x_days']  = df['TotalFluid'] * df['log_days']
    df['IRF_x_NSR']     = df['IRF_mm3'] * df['Neurosensory_mm3']
    df['RPE_x_NSR']     = df['RPE_mm3'] * df['Neurosensory_mm3']
    return df

def run_predict(inp):
    df    = engineer_features(pd.DataFrame([inp]))
    X     = imputer.transform(df[feature_cols].values)
    pred  = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    return int(pred), proba

def days_to_month(d):
    if d < 0:    return -1
    if d == 0:   return 0
    if d <= 45:  return 1
    if d <= 75:  return 2
    if d <= 119: return 4
    if d <= 196: return 6
    return 12

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("👁 VA Predictor")
    st.caption("AMD · Moorfields Eye Hospital")
    st.divider()

    page = st.radio(
        "nav",
        ["🔮 Predict", "📊 Data & EDA", "📈 Model Results", "ℹ️ About"],
        label_visibility="collapsed",
    )

    st.divider()

    if MODEL_OK:
        st.caption("**Active model**")
        st.code(model_name, language=None)
        ca, cb = st.columns(2)
        ca.metric("Accuracy", "53.65%")
        cb.metric("ROC-AUC",  "0.772")
        ca.metric("F1-Score", "0.544")
        cb.metric("Classes",  "4")
    else:
        st.error("Model not loaded")

    st.divider()
    st.caption("Bahria University · ML Lab\nEngr. Kamran Khan\nN = 169,716 OCT records")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — PREDICT
# ══════════════════════════════════════════════════════════════════════════════
if page == "🔮 Predict":

    st.title("Predict Visual Acuity Group")
    st.caption("Select a preset patient or enter OCT volumes manually, then click **Predict**.")
    st.divider()

    EXAMPLES = {
        "— choose a preset —": None,
        "🔴 Poor VA (0–35)": {
            'Neurosensory_mm3': 9.80, 'RPE_mm3': 0.85, 'IRF_mm3': 0.42,
            'SRF_mm3': 0.18, 'SHRM_mm3': 0.29, 'Drusenoid_PED_mm3': 0.02,
            'Serous_PED_mm3': 0.08, 'Fibrovascular_PED_mm3': 0.55,
            'Gender_enc': 0, 'Ethnicity_enc': 0, 'Age_group_enc': 3,
            'Eye_enc': 0, 'IsFirstTreatedEye': 1, 'DaysSinceBaseline': 0,
        },
        "🟡 Low-Moderate VA (36–52)": {
            'Neurosensory_mm3': 9.10, 'RPE_mm3': 0.80, 'IRF_mm3': 0.08,
            'SRF_mm3': 0.09, 'SHRM_mm3': 0.10, 'Drusenoid_PED_mm3': 0.01,
            'Serous_PED_mm3': 0.03, 'Fibrovascular_PED_mm3': 0.25,
            'Gender_enc': 1, 'Ethnicity_enc': 0, 'Age_group_enc': 2,
            'Eye_enc': 1, 'IsFirstTreatedEye': 0, 'DaysSinceBaseline': 90,
        },
        "🔵 Moderate VA (53–69)": {
            'Neurosensory_mm3': 9.00, 'RPE_mm3': 0.78, 'IRF_mm3': 0.015,
            'SRF_mm3': 0.025, 'SHRM_mm3': 0.05, 'Drusenoid_PED_mm3': 0.005,
            'Serous_PED_mm3': 0.01, 'Fibrovascular_PED_mm3': 0.10,
            'Gender_enc': 0, 'Ethnicity_enc': 0, 'Age_group_enc': 2,
            'Eye_enc': 0, 'IsFirstTreatedEye': 1, 'DaysSinceBaseline': 180,
        },
        "🟢 Good VA (≥70)": {
            'Neurosensory_mm3': 8.80, 'RPE_mm3': 0.76, 'IRF_mm3': 0.001,
            'SRF_mm3': 0.003, 'SHRM_mm3': 0.008, 'Drusenoid_PED_mm3': 0.001,
            'Serous_PED_mm3': 0.002, 'Fibrovascular_PED_mm3': 0.03,
            'Gender_enc': 0, 'Ethnicity_enc': 0, 'Age_group_enc': 1,
            'Eye_enc': 1, 'IsFirstTreatedEye': 1, 'DaysSinceBaseline': 365,
        },
    }

    ex_key = st.selectbox("Load example patient", list(EXAMPLES.keys()),
                          label_visibility="visible")
    ex = EXAMPLES[ex_key]

    # ── Section 1: OCT Volumes ─────────────────────────────────────────────────
    st.subheader("OCT Segmentation Volumes (mm³)")

    r1c1, r1c2, r1c3 = st.columns(3)
    with r1c1:
        nsr = st.number_input("Neurosensory (NSR)", 0.0, 25.0,
              float(ex['Neurosensory_mm3']) if ex else 8.93, 0.01, format="%.3f")
    with r1c2:
        rpe = st.number_input("RPE", 0.0, 1.5,
              float(ex['RPE_mm3']) if ex else 0.77, 0.001, format="%.3f")
    with r1c3:
        irf = st.number_input("IRF", 0.0, 18.0,
              float(ex['IRF_mm3']) if ex else 0.065, 0.001, format="%.3f",
              help="Intraretinal fluid — strongest predictor of poor VA")

    r2c1, r2c2, r2c3 = st.columns(3)
    with r2c1:
        srf  = st.number_input("SRF", 0.0, 13.0,
               float(ex['SRF_mm3']) if ex else 0.081, 0.001, format="%.3f",
               help="Subretinal fluid")
    with r2c2:
        shrm = st.number_input("SHRM", 0.0, 5.0,
               float(ex['SHRM_mm3']) if ex else 0.040, 0.001, format="%.3f",
               help="Subretinal hyperreflective material")
    with r2c3:
        d_ped = st.number_input("Drusenoid PED", 0.0, 5.0,
                float(ex['Drusenoid_PED_mm3']) if ex else 0.005, 0.001, format="%.3f")

    r3c1, r3c2, r3c3 = st.columns(3)
    with r3c1:
        s_ped = st.number_input("Serous PED", 0.0, 5.0,
                float(ex['Serous_PED_mm3']) if ex else 0.001, 0.001, format="%.3f")
    with r3c2:
        f_ped = st.number_input("Fibrovascular PED", 0.0, 14.0,
                float(ex['Fibrovascular_PED_mm3']) if ex else 0.370, 0.001, format="%.3f")
    with r3c3:
        t_ped = s_ped + d_ped + f_ped
        st.metric("Total PED (auto)", f"{t_ped:.3f} mm³")

    st.divider()

    # ── Section 2: Patient & Visit ─────────────────────────────────────────────
    st.subheader("Patient & Visit Info")

    pc1, pc2, pc3, pc4 = st.columns(4)
    with pc1:
        gender = st.selectbox("Gender", ["Female", "Male"],
                 index=int(ex['Gender_enc']) if ex else 0)
    with pc2:
        eth = st.selectbox("Ethnicity", ["White", "Asian", "Black", "Other"],
              index=int(ex['Ethnicity_enc']) if ex else 0)
    with pc3:
        age_grp = st.selectbox("Age Group", ["50–59", "60–69", "70–79", "≥80"],
                  index=int(ex['Age_group_enc']) if ex else 2)
    with pc4:
        eye = st.selectbox("Eye", ["Left", "Right"],
              index=int(ex['Eye_enc']) if ex else 0)

    vc1, vc2, vc3, vc4 = st.columns(4)
    with vc1:
        days = st.number_input("Days Since Baseline", -3230, 3700,
               int(ex['DaysSinceBaseline']) if ex else 0, 1)
    with vc2:
        is_first = st.selectbox("First Treated Eye", ["No", "Yes"],
                   index=int(ex['IsFirstTreatedEye']) if ex else 1)
    is_base = 1 if days == 0 else 0
    is_pre  = 1 if days < 0  else 0
    with vc3:
        st.metric("Is Baseline",   "Yes" if is_base else "No")
    with vc4:
        st.metric("Pre-treatment", "Yes" if is_pre  else "No")

    st.divider()

    # ── Predict button + result side by side ───────────────────────────────────
    btn_col, res_col = st.columns([1, 2], gap="large")

    with btn_col:
        predict_btn = st.button("🔮 Predict VA Group", type="primary",
                                use_container_width=True)

    with res_col:
        if predict_btn or ex is not None:
            if not MODEL_OK:
                st.error(f"Model not loaded: {MODEL_ERR}")
            else:
                inp = {
                    'Neurosensory_mm3': nsr, 'RPE_mm3': rpe,
                    'IRF_mm3': irf, 'SRF_mm3': srf, 'SHRM_mm3': shrm,
                    'Drusenoid_PED_mm3': d_ped, 'Serous_PED_mm3': s_ped,
                    'Fibrovascular_PED_mm3': f_ped, 'TotalPED_mm3': t_ped,
                    'Gender_enc': 0 if gender == "Female" else 1,
                    'Ethnicity_enc': ["White", "Asian", "Black", "Other"].index(eth),
                    'Age_group_enc': ["50–59", "60–69", "70–79", "≥80"].index(age_grp),
                    'Eye_enc': 0 if eye == "Left" else 1,
                    'IsFirstTreatedEye': 1 if is_first == "Yes" else 0,
                    'DaysSinceBaseline': days,
                    'VisitMonth': days_to_month(days),
                    'IsBaseline': is_base,
                    'IsPreTreatment': is_pre,
                }
                cls, proba = run_predict(inp)

                m1, m2 = st.columns(2)
                m1.metric("Predicted Group",
                          f"{ICONS[cls]}  {LABEL_MAP[cls]} ETDRS",
                          LABEL_FULL[cls])
                m2.metric("Confidence", f"{proba[cls]*100:.1f}%")

        else:
            st.info("Choose a preset or fill the form, then click **Predict VA Group**.")

    # ── Full-width result detail (only after prediction) ───────────────────────
    if (predict_btn or ex is not None) and MODEL_OK:
        # Recalculate in case we're re-rendering
        inp = {
            'Neurosensory_mm3': nsr, 'RPE_mm3': rpe,
            'IRF_mm3': irf, 'SRF_mm3': srf, 'SHRM_mm3': shrm,
            'Drusenoid_PED_mm3': d_ped, 'Serous_PED_mm3': s_ped,
            'Fibrovascular_PED_mm3': f_ped, 'TotalPED_mm3': t_ped,
            'Gender_enc': 0 if gender == "Female" else 1,
            'Ethnicity_enc': ["White", "Asian", "Black", "Other"].index(eth),
            'Age_group_enc': ["50–59", "60–69", "70–79", "≥80"].index(age_grp),
            'Eye_enc': 0 if eye == "Left" else 1,
            'IsFirstTreatedEye': 1 if is_first == "Yes" else 0,
            'DaysSinceBaseline': days,
            'VisitMonth': days_to_month(days),
            'IsBaseline': is_base,
            'IsPreTreatment': is_pre,
        }
        cls, proba = run_predict(inp)

        st.divider()
        prob_cols = st.columns(4)
        for i in range(4):
            prob_cols[i].progress(
                float(proba[i]),
                text=f"{ICONS[i]} {LABEL_MAP[i]}\n{proba[i]*100:.1f}%",
            )

        st.divider()
        st.info(f"{ICONS[cls]} **{LABEL_FULL[cls]}** — {INTERPS[cls]}")

        with st.expander("Show engineered feature values"):
            fe = engineer_features(pd.DataFrame([inp]))
            show = ['TotalFluid', 'ExudateIndex', 'NSR_RPE_ratio',
                    'IRF_SRF_ratio', 'log_IRF', 'log_days', 'NSR_x_days']
            tbl = fe[show].T.reset_index()
            tbl.columns = ['Feature', 'Value']
            tbl['Value'] = tbl['Value'].round(5)
            st.dataframe(tbl, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — DATA & EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Data & EDA":

    st.title("Data & Exploratory Analysis")
    st.divider()

    try:
        train_df, test_df = load_data()
        all_df = pd.concat([train_df, test_df], ignore_index=True)

        dc1, dc2, dc3, dc4 = st.columns(4)
        dc1.metric("Total Records",   f"{len(all_df):,}")
        dc2.metric("Unique Patients", f"{all_df['ID'].nunique():,}")
        dc3.metric("Train Records",   f"{len(train_df):,}")
        dc4.metric("Test Records",    f"{len(test_df):,}")

        st.divider()

        img = os.path.join(OUT, 'eda_analysis.png')
        if os.path.exists(img):
            st.image(img, use_container_width=True)
        else:
            st.warning("EDA plot not found. Run train.py first.")

        st.divider()

        with st.expander("Summary statistics — OCT volumes"):
            oct_cols = [
                'Neurosensory_mm3', 'RPE_mm3', 'IRF_mm3', 'SRF_mm3',
                'SHRM_mm3', 'Drusenoid_PED_mm3', 'Serous_PED_mm3', 'Fibrovascular_PED_mm3',
            ]
            st.dataframe(all_df[oct_cols].describe().round(4), use_container_width=True)

        with st.expander("Sample rows (first 15)"):
            show_cols = [
                'ID', 'DaysSinceBaseline', 'Eye', 'Gender',
                'grouped_age', 'grouped_ethnicity',
                'IRF_mm3', 'SRF_mm3', 'grouped_VA', 'VA_target',
            ]
            existing = [c for c in show_cols if c in all_df.columns]
            st.dataframe(all_df[existing].head(15), use_container_width=True)

    except Exception as e:
        st.error(f"Could not load data: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — MODEL RESULTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Model Results":

    st.title("Model Evaluation")
    st.divider()

    try:
        res = load_results()
        rows = [
            {
                'Model':         n,
                'CV F1':         round(r['cv_f1'], 3),
                'Test Accuracy': f"{r['test_acc'] * 100:.1f}%",
                'Test F1':       round(r['test_f1'], 3),
            }
            for n, r in res.items()
        ]
        st.subheader("Classifier Comparison")
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    except Exception as e:
        st.warning(f"Could not load results: {e}")

    st.divider()

    # 2×2 plot grid
    plot_files = [
        ('model_comparison.png',  "Model Comparison"),
        ('feature_importance.png', "Feature Importances"),
        ('confusion_matrix.png',  "Confusion Matrix"),
        ('roc_curves.png',        "ROC Curves"),
    ]
    left_plots  = [(f, c) for i, (f, c) in enumerate(plot_files) if i % 2 == 0]
    right_plots = [(f, c) for i, (f, c) in enumerate(plot_files) if i % 2 == 1]

    gc1, gc2 = st.columns(2, gap="medium")
    for (fname, cap) in left_plots:
        p = os.path.join(OUT, fname)
        if os.path.exists(p):
            gc1.image(p, caption=cap, use_container_width=True)
    for (fname, cap) in right_plots:
        p = os.path.join(OUT, fname)
        if os.path.exists(p):
            gc2.image(p, caption=cap, use_container_width=True)

    vol = os.path.join(OUT, 'oct_volume_trends.png')
    if os.path.exists(vol):
        st.divider()
        st.image(vol, caption="OCT Volume Trends", use_container_width=True)

    st.divider()
    st.subheader("Live Test-Set Metrics")

    if MODEL_OK:
        try:
            _, test_df = load_data()
            tfe    = engineer_features(test_df)
            X_te   = imputer.transform(tfe[feature_cols].values)
            y_te   = tfe['VA_target'].values
            y_pred = model.predict(X_te)
            y_prob = model.predict_proba(X_te)
            y_bin  = label_binarize(y_te, classes=[0, 1, 2, 3])
            auc_v  = roc_auc_score(y_bin, y_prob, multi_class='ovr', average='weighted')

            lc1, lc2, lc3, lc4 = st.columns(4)
            lc1.metric("Accuracy",    f"{accuracy_score(y_te, y_pred) * 100:.2f}%")
            lc2.metric("F1 Weighted", f"{f1_score(y_te, y_pred, average='weighted'):.3f}")
            lc3.metric("Precision",   f"{precision_score(y_te, y_pred, average='weighted'):.3f}")
            lc4.metric("ROC-AUC",     f"{auc_v:.3f}")

            with st.expander("Per-class classification report"):
                report = classification_report(
                    y_te, y_pred,
                    target_names=["0–35", "36–52", "53–69", "≥70"],
                    output_dict=True,
                )
                st.dataframe(pd.DataFrame(report).T.round(3), use_container_width=True)

        except Exception as e:
            st.warning(f"Could not compute live metrics: {e}")
    else:
        st.error(f"Model not available: {MODEL_ERR}")


# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — ABOUT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "ℹ️ About":

    st.title("About This Project")
    st.divider()

    ac1, ac2 = st.columns(2, gap="large")

    with ac1:
        st.subheader("Project Details")
        st.markdown("""
| | |
|---|---|
| University | Bahria University, Islamabad |
| Course | Machine Learning Lab |
| Instructor | Engr. Kamran Khan |
| CLO | CLO2 |
        """)

        st.subheader("Deliverables")
        for item in [
            "Real AMD dataset — Moorfields MEH, N = 169,716",
            "Patient-wise GroupShuffleSplit (no data leakage)",
            "EDA with 9 visualizations",
            "7 classifiers compared with 3-fold CV",
            "14 engineered features (32 total)",
            "Best model saved as checkpoint",
            "Streamlit web app",
            "train.py + test.py + streamlit_app.py",
        ]:
            st.markdown(f"✅ {item}")

    with ac2:
        st.subheader("ML Pipeline")
        st.code("""
Raw CSV (169,716 rows)
  → Filter valid OCT + VA labels  →  115,332 rows
  → Voxel to mm³ conversion
  → Encode demographics
  → Feature engineering  →  32 features
  → GroupShuffleSplit 80/20 by patient ID
  → Median imputation
  → 7 classifiers, 3-fold CV
  → Best: Random Forest  (F1-W = 0.544)
  → Saved checkpoint  →  this app
        """, language="text")

        st.subheader("Dataset Fields")
        st.markdown("""
| Field | Description |
|---|---|
| Neurosensory | NSR volume (mm³) |
| RPE | Retinal pigment epithelium |
| IRF | Intraretinal fluid |
| SRF | Subretinal fluid |
| SHRM | Subretinal hyperreflective material |
| Drusenoid / Serous / Fibrovascular PED | PED subtypes |
| grouped_VA | Target label (4 classes) |
        """)

    st.divider()

    rc1, rc2 = st.columns([2, 1], gap="large")
    with rc1:
        st.subheader("Reference Paper")
        st.markdown("""
**Moraes G, et al.** *Quantifying Changes on OCT in Eyes Receiving Treatment for
Neovascular Age-Related Macular Degeneration.*
Ophthalmology Science 2024;4:100570.
[doi:10.1016/j.xops.2024.100570](https://doi.org/10.1016/j.xops.2024.100570)
        """)
    with rc2:
        st.subheader("VA Group Reference")
        st.markdown("""
| | Group | Meaning |
|--|--|--|
| 🔴 | 0–35 | Poor |
| 🟡 | 36–52 | Low-Moderate |
| 🔵 | 53–69 | Moderate |
| 🟢 | ≥70 | Good |
        """)

    st.divider()
    st.subheader("Why ~54% Accuracy?")
    st.info(
        "Adjacent VA groups (36–52 vs 53–69 ETDRS letters) have heavily overlapping OCT "
        "distributions — a difficulty the original paper acknowledges. "
        "ROC-AUC of 0.77 reflects the genuine discrimination the model achieves, "
        "which raw accuracy undersells."
    )
