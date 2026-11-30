"""
Visual Acuity Group Prediction — Test / Inference Script
Loads the best model checkpoint and evaluates on Test.csv
Run: python3 test.py
"""

import os, warnings, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.preprocessing import label_binarize

warnings.filterwarnings('ignore')
os.makedirs('../outputs', exist_ok=True)

# ── Load artifacts ──
imputer      = joblib.load('../models/imputer.pkl')
model        = joblib.load('../models/best_model.pkl')
model_name   = joblib.load('../models/best_model_name.pkl')
feature_cols = joblib.load('../models/feature_cols.pkl')

print("=" * 60)
print("  VA GROUP PREDICTION — TEST EVALUATION")
print("=" * 60)
print(f"\nModel       : {model_name}")
print(f"Features    : {len(feature_cols)}")

# ── Load & process test data ──
test_df = pd.read_csv('../data/Test.csv')
print(f"Test records: {len(test_df):,}  |  Patients: {test_df['ID'].nunique()}")

def engineer_features(df):
    df = df.copy()
    df['TotalFluid']     = df['IRF_mm3'] + df['SRF_mm3']
    df['ExudateIndex']   = df['IRF_mm3']+df['SRF_mm3']+df['SHRM_mm3']+df['TotalPED_mm3']
    df['NSR_RPE_ratio']  = df['Neurosensory_mm3'] / (df['RPE_mm3'] + 1e-8)
    df['IRF_SRF_ratio']  = df['IRF_mm3'] / (df['SRF_mm3'] + 1e-8)
    df['log_IRF']        = np.log1p(df['IRF_mm3'])
    df['log_SRF']        = np.log1p(df['SRF_mm3'])
    df['log_SHRM']       = np.log1p(df['SHRM_mm3'])
    df['log_fluid']      = np.log1p(df['TotalFluid'])
    df['log_exudate']    = np.log1p(df['ExudateIndex'])
    df['log_days']       = np.log1p(df['DaysSinceBaseline'].clip(0))
    df['NSR_x_days']     = df['Neurosensory_mm3'] * df['log_days']
    df['fluid_x_days']   = df['TotalFluid'] * df['log_days']
    df['IRF_x_NSR']      = df['IRF_mm3'] * df['Neurosensory_mm3']
    df['RPE_x_NSR']      = df['RPE_mm3'] * df['Neurosensory_mm3']
    return df

test_fe  = engineer_features(test_df)
X_test   = imputer.transform(test_fe[feature_cols].values)
y_test   = test_fe['VA_target'].values

y_pred   = model.predict(X_test)
y_proba  = model.predict_proba(X_test)

# ── Metrics ──
acc  = accuracy_score(y_test, y_pred)
f1_w = f1_score(y_test, y_pred, average='weighted')
f1_m = f1_score(y_test, y_pred, average='macro')
prec = precision_score(y_test, y_pred, average='weighted')
rec  = recall_score(y_test, y_pred, average='weighted')
y_bin = label_binarize(y_test, classes=[0,1,2,3])
auc  = roc_auc_score(y_bin, y_proba, multi_class='ovr', average='weighted')

print(f"\n{'─'*50}")
print(f"  Accuracy           : {acc:.4f}  ({acc*100:.2f}%)")
print(f"  F1-Score (Weighted): {f1_w:.4f}")
print(f"  F1-Score (Macro)   : {f1_m:.4f}")
print(f"  Precision          : {prec:.4f}")
print(f"  Recall             : {rec:.4f}")
print(f"  ROC-AUC (OvR)      : {auc:.4f}")
print(f"{'─'*50}")

LABEL_NAMES = ['0-35 (Poor)','36-52 (Low-Mod)','53-69 (Moderate)','ge70 (Good)']
print("\nDetailed Classification Report:")
print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))

# Save predictions CSV
LABEL_MAP = {0:'0-35',1:'36-52',2:'53-69',3:'ge70'}
test_df['predicted_VA_group']  = y_pred
test_df['predicted_VA_label']  = pd.Series(y_pred).map(LABEL_MAP).values
test_df['prob_0-35']           = y_proba[:,0].round(4)
test_df['prob_36-52']          = y_proba[:,1].round(4)
test_df['prob_53-69']          = y_proba[:,2].round(4)
test_df['prob_ge70']           = y_proba[:,3].round(4)
test_df.to_csv('../outputs/test_predictions.csv', index=False)
print("\n[SAVED] outputs/test_predictions.csv")
print(f"[DONE] Model: {model_name}  |  Accuracy: {acc*100:.2f}%  |  F1: {f1_w:.4f}")
