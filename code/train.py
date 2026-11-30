"""
Visual Acuity Group Prediction — Training Script
Bahria University ML Lab Project (CLO2)
Dataset : AMD_longitudinal_MEH_v4.csv (Moorfields Eye Hospital, N=169,716)
Target  : grouped_VA → 4 classes: 0-35 | 36-52 | 53-69 | ge70
Split   : Patient-wise GroupShuffleSplit — NO random row-wise split
Run     : python3 train.py
"""

import os, json, warnings, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold, cross_val_score
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score,
                             roc_curve, auc as sk_auc)
from sklearn.preprocessing import label_binarize
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

warnings.filterwarnings('ignore')
os.makedirs('../data',    exist_ok=True)
os.makedirs('../models',  exist_ok=True)
os.makedirs('../outputs', exist_ok=True)

LABEL_MAP  = {0:'0-35', 1:'36-52', 2:'53-69', 3:'ge70'}
LABEL_FULL = {0:'0-35 (Poor)', 1:'36-52 (Low-Mod)', 2:'53-69 (Moderate)', 3:'ge70 (Good)'}
COLORS4    = ['#e74c3c','#f39c12','#3498db','#27ae60']
VOXEL_MM3  = (2.60 * 11.72 * 47.24) / 1e9

print("="*65)
print("   VA GROUP PREDICTION — REAL AMD DATASET (Moorfields MEH)")
print("="*65)

# ── 1. LOAD & PREPROCESS ───────────────────────────────────
RAW = '../data/AMD_longitudinal_MEH_v4.csv'
if not os.path.exists(RAW):
    raise FileNotFoundError(f"Put AMD_longitudinal_MEH_v4.csv in data/\nExpected: {os.path.abspath(RAW)}")

df = pd.read_csv(RAW)
print(f"\n[RAW]  {df.shape[0]:,} rows | {df['ID'].nunique()} patients")

for c in ['Neurosensory','RPE','IRF','SRF','SHRM','Drusenoid_PED','Serous_PED','Fibrovascular_PED']:
    df[c+'_mm3'] = df[c] * VOXEL_MM3

df_v = df[df['grouped_VA'].notna() & df['Neurosensory'].notna()].copy()
print(f"[FILTER] {len(df_v):,} valid rows | {df_v['ID'].nunique()} patients")

df_v['Eye_enc']           = (df_v['Eye']=='Right').astype(int)
df_v['IsFirstTreatedEye'] = (df_v['Eye']==df_v['FirstTreatedEye']).astype(int)
df_v['Gender_enc']        = df_v['Gender'].map({'Female':0,'Male':1}).fillna(-1).astype(int)
df_v['Ethnicity_enc']     = df_v['grouped_ethnicity'].map({'White':0,'Asian':1,'Black':2,'Other or unknown':3}).fillna(3).astype(int)
df_v['Age_group_enc']     = df_v['grouped_age'].map({'50-59':0,'60-69':1,'70-79':2,'ge80':3}).fillna(-1).astype(int)

def d2m(d):
    if d<0:return -1
    elif d==0:return 0
    elif d<=45:return 1
    elif d<=75:return 2
    elif d<=119:return 4
    elif d<=196:return 6
    else:return 12

df_v['VisitMonth']     = df_v['DaysSinceBaseline'].apply(d2m)
df_v['IsBaseline']     = (df_v['DaysSinceBaseline']==0).astype(int)
df_v['IsPreTreatment'] = (df_v['DaysSinceBaseline']<0).astype(int)
df_v['TotalPED_mm3']   = df_v['Drusenoid_PED_mm3']+df_v['Serous_PED_mm3']+df_v['Fibrovascular_PED_mm3']
df_v['VA_target']      = df_v['grouped_VA'].map({'0-35':0,'36-52':1,'53-69':2,'ge70':3})

print(f"[TARGET]\n{df_v['grouped_VA'].value_counts().to_string()}")

# Patient-wise split — REQUIRED (multiple records per patient)
gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
tr_i, te_i = next(gss.split(df_v, df_v['VA_target'], groups=df_v['ID']))
train_df = df_v.iloc[tr_i].reset_index(drop=True)
test_df  = df_v.iloc[te_i].reset_index(drop=True)
assert len(set(train_df['ID'])&set(test_df['ID']))==0, "Patient leak!"
print(f"\n[SPLIT] Train:{len(train_df):,}({train_df['ID'].nunique()} pts) | Test:{len(test_df):,}({test_df['ID'].nunique()} pts)")
print("[SPLIT] ✓ No patient ID overlap")

train_df.to_csv('../data/Train.csv', index=False)
test_df.to_csv('../data/Test.csv',   index=False)
print("[SAVE]  Train.csv + Test.csv saved")

# ── 2. EDA ─────────────────────────────────────────────────
print("\n[EDA] Generating plots...")
all_df = pd.concat([train_df,test_df],ignore_index=True)
fig,axes=plt.subplots(3,3,figsize=(18,14))
fig.suptitle('EDA — AMD Longitudinal Dataset (Moorfields Eye Hospital, N=115,332 valid)',fontsize=13,fontweight='bold')

ax=axes[0,0]
counts=all_df['grouped_VA'].value_counts().reindex(['0-35','36-52','53-69','ge70'])
ax.bar([LABEL_MAP[i] for i in [0,1,2,3]],counts.values,color=COLORS4,edgecolor='black',lw=0.8)
ax.set_title('grouped_VA Class Distribution',fontweight='bold'); ax.set_ylabel('Count')
for i,v in enumerate(counts.values): ax.text(i,v+200,f'{v:,}',ha='center',fontweight='bold',fontsize=9)

ax=axes[0,1]
age_va=pd.crosstab(all_df['grouped_age'],all_df['grouped_VA']).reindex(['50-59','60-69','70-79','ge80'])
(age_va.div(age_va.sum(axis=1),axis=0)*100)[['0-35','36-52','53-69','ge70']].plot(kind='bar',ax=ax,color=COLORS4,edgecolor='black',lw=0.5)
ax.set_title('VA Distribution by Age Group',fontweight='bold'); ax.set_xlabel(''); ax.set_ylabel('%'); ax.tick_params(axis='x',rotation=25); ax.legend(fontsize=7)

ax=axes[0,2]
gen_va=pd.crosstab(all_df['Gender'],all_df['grouped_VA'])
(gen_va.div(gen_va.sum(axis=1),axis=0)*100)[['0-35','36-52','53-69','ge70']].plot(kind='bar',ax=ax,color=COLORS4,edgecolor='black',lw=0.5)
ax.set_title('VA by Gender',fontweight='bold'); ax.set_xlabel(''); ax.set_ylabel('%'); ax.tick_params(axis='x',rotation=0); ax.legend(fontsize=7)

for ax,(feat,title),clip in zip([axes[1,0],axes[1,1],axes[1,2]],
    [('IRF_mm3','IRF (mm³)'),('SRF_mm3','SRF (mm³)'),('Neurosensory_mm3','NSR (mm³)')],
    [0.8,0.8,12.0]):
    data_box=[all_df[all_df['grouped_VA']==g][feat].clip(0,clip).dropna().values for g in ['0-35','36-52','53-69','ge70']]
    bp=ax.boxplot(data_box,patch_artist=True,medianprops=dict(color='white',lw=2))
    for patch,color in zip(bp['boxes'],COLORS4): patch.set_facecolor(color); patch.set_alpha(0.7)
    ax.set_xticklabels([LABEL_MAP[i] for i in [0,1,2,3]]); ax.set_title(title,fontweight='bold'); ax.set_ylabel('mm³')

ax=axes[2,0]
post=all_df[all_df['DaysSinceBaseline'].between(0,365)]
dg=post.groupby('DaysSinceBaseline')['IRF_mm3'].mean().reset_index()
dg['bin']=(dg['DaysSinceBaseline']//14)*14; sm=dg.groupby('bin')['IRF_mm3'].mean().reset_index()
ax.plot(sm['bin'],sm['IRF_mm3'],color='#e74c3c',lw=2,marker='.',markersize=4)
ax.fill_between(sm['bin'],0,sm['IRF_mm3'],alpha=0.15,color='#e74c3c')
ax.set_title('Mean IRF — Year 1',fontweight='bold'); ax.set_xlabel('Days'); ax.set_ylabel('IRF mm³'); ax.grid(True,alpha=0.3)

ax=axes[2,1]
eth=all_df['grouped_ethnicity'].value_counts()
ax.bar(eth.index,eth.values,color=['#3498db','#e74c3c','#f39c12','#95a5a6'],edgecolor='black',lw=0.8)
ax.set_title('Ethnicity Distribution',fontweight='bold'); ax.set_ylabel('Count'); ax.tick_params(axis='x',rotation=20)
for i,v in enumerate(eth.values): ax.text(i,v+200,f'{v:,}',ha='center',fontsize=8)

ax=axes[2,2]
feat_c=['IRF_mm3','SRF_mm3','SHRM_mm3','Neurosensory_mm3','RPE_mm3','TotalPED_mm3','VA_target','Age_group_enc']
sns.heatmap(all_df[feat_c].corr(),ax=ax,cmap='RdBu_r',center=0,annot=True,fmt='.2f',annot_kws={'size':7},linewidths=0.5)
ax.set_title('Correlation Matrix',fontweight='bold'); ax.tick_params(axis='x',rotation=45,labelsize=7); ax.tick_params(axis='y',rotation=0,labelsize=7)

plt.tight_layout(); plt.savefig('../outputs/eda_analysis.png',dpi=150,bbox_inches='tight'); plt.close()
print("[EDA] ✓ outputs/eda_analysis.png")

# ── 3. FEATURE ENGINEERING ─────────────────────────────────
def engineer_features(df):
    df=df.copy()
    df['TotalFluid']    = df['IRF_mm3']+df['SRF_mm3']
    df['ExudateIndex']  = df['IRF_mm3']+df['SRF_mm3']+df['SHRM_mm3']+df['TotalPED_mm3']
    df['NSR_RPE_ratio'] = df['Neurosensory_mm3']/(df['RPE_mm3']+1e-8)
    df['IRF_SRF_ratio'] = df['IRF_mm3']/(df['SRF_mm3']+1e-8)
    df['log_IRF']       = np.log1p(df['IRF_mm3'])
    df['log_SRF']       = np.log1p(df['SRF_mm3'])
    df['log_SHRM']      = np.log1p(df['SHRM_mm3'])
    df['log_fluid']     = np.log1p(df['TotalFluid'])
    df['log_exudate']   = np.log1p(df['ExudateIndex'])
    df['log_days']      = np.log1p(df['DaysSinceBaseline'].clip(0))
    df['NSR_x_days']    = df['Neurosensory_mm3']*df['log_days']
    df['fluid_x_days']  = df['TotalFluid']*df['log_days']
    df['IRF_x_NSR']     = df['IRF_mm3']*df['Neurosensory_mm3']
    df['RPE_x_NSR']     = df['RPE_mm3']*df['Neurosensory_mm3']
    return df

FEAT=['Neurosensory_mm3','RPE_mm3','IRF_mm3','SRF_mm3','SHRM_mm3',
      'Drusenoid_PED_mm3','Serous_PED_mm3','Fibrovascular_PED_mm3','TotalPED_mm3',
      'Gender_enc','Ethnicity_enc','Age_group_enc','Eye_enc','IsFirstTreatedEye',
      'DaysSinceBaseline','VisitMonth','IsBaseline','IsPreTreatment',
      'TotalFluid','ExudateIndex','NSR_RPE_ratio','IRF_SRF_ratio',
      'log_IRF','log_SRF','log_SHRM','log_fluid','log_exudate',
      'log_days','NSR_x_days','fluid_x_days','IRF_x_NSR','RPE_x_NSR']

tfe=engineer_features(train_df); ffe=engineer_features(test_df)
X_tr=tfe[FEAT].values; y_tr=tfe['VA_target'].values
X_te=ffe[FEAT].values; y_te=ffe['VA_target'].values

imp=SimpleImputer(strategy='median')
X_tr=imp.fit_transform(X_tr); X_te=imp.transform(X_te)
scl=StandardScaler(); X_tr_s=scl.fit_transform(X_tr); X_te_s=scl.transform(X_te)
sw=compute_sample_weight('balanced',y_tr)

joblib.dump(imp,'../models/imputer.pkl'); joblib.dump(scl,'../models/scaler.pkl')
joblib.dump(FEAT,'../models/feature_cols.pkl')
print(f"\n[FEAT] {len(FEAT)} features | Train:{X_tr.shape} | Test:{X_te.shape}")

# ── 4. MODEL COMPARISON ────────────────────────────────────
print(f"\n[TRAIN] Comparing 7 classifiers...\n{'Model':<28} {'CV-F1':>8} {'Test-Acc':>9} {'Test-F1':>8}")
print("─"*60)

cv3=StratifiedKFold(n_splits=3,shuffle=True,random_state=42)
CLFS={
    'Logistic Regression':(LogisticRegression(max_iter=500,C=0.5,class_weight='balanced',random_state=42),True,False),
    'K-Nearest Neighbors':(KNeighborsClassifier(n_neighbors=11,n_jobs=-1),True,False),
    'SVM (RBF Kernel)':   (SVC(kernel='rbf',C=5,class_weight='balanced',probability=True,random_state=42),True,True),
    'Random Forest':      (RandomForestClassifier(n_estimators=200,max_depth=12,class_weight='balanced',random_state=42,n_jobs=-1),False,False),
    'Gradient Boosting':  (GradientBoostingClassifier(n_estimators=150,learning_rate=0.08,max_depth=5,random_state=42),False,True),
    'XGBoost':            (XGBClassifier(n_estimators=400,learning_rate=0.05,max_depth=7,subsample=0.8,colsample_bytree=0.8,eval_metric='mlogloss',random_state=42,n_jobs=-1),False,False),
    'LightGBM':           (LGBMClassifier(n_estimators=400,learning_rate=0.05,max_depth=7,num_leaves=63,class_weight='balanced',subsample=0.8,colsample_bytree=0.8,random_state=42,n_jobs=-1,verbose=-1),False,False),
}

results={}
for name,(clf,scaled,sub_cv) in CLFS.items():
    Xtr=X_tr_s if scaled else X_tr; Xte=X_te_s if scaled else X_te
    if sub_cv:
        idx=np.random.RandomState(42).choice(len(Xtr),15000,replace=False)
        cv_sc=cross_val_score(clf,Xtr[idx],y_tr[idx],cv=cv3,scoring='f1_weighted',n_jobs=1)
    else:
        cv_sc=cross_val_score(clf,Xtr,y_tr,cv=cv3,scoring='f1_weighted',n_jobs=-1)
    if name=='XGBoost': clf.fit(Xtr,y_tr,sample_weight=sw)
    else: clf.fit(Xtr,y_tr)
    yp=clf.predict(Xte)
    acc=accuracy_score(y_te,yp); f1=f1_score(y_te,yp,average='weighted')
    results[name]={'cv_f1':float(cv_sc.mean()),'cv_std':float(cv_sc.std()),
                   'test_acc':float(acc),'test_f1':float(f1),
                   'model':clf,'Xte':Xte,'y_pred':yp,'scaled':scaled}
    print(f"  {name:<26} {cv_sc.mean():>8.4f} {acc:>9.4f} {f1:>8.4f}")

# ── 5. BEST MODEL ──────────────────────────────────────────
best_name=max(results,key=lambda k:results[k]['test_f1'])
best=results[best_name]
print(f"\n[BEST] ★ {best_name} | F1-W:{best['test_f1']:.4f} | Acc:{best['test_acc']:.4f}")
print(classification_report(y_te,best['y_pred'],target_names=[LABEL_FULL[i] for i in [0,1,2,3]]))

joblib.dump(best['model'],'../models/best_model.pkl')
joblib.dump(best_name,'../models/best_model_name.pkl')
joblib.dump(best['scaled'],'../models/needs_scale.pkl')
with open('../outputs/model_results.json','w') as f:
    json.dump({n:{'cv_f1':r['cv_f1'],'cv_std':r['cv_std'],'test_acc':r['test_acc'],'test_f1':r['test_f1']} for n,r in results.items()},f,indent=2)
print("[SAVE] ✓ Checkpoint → models/best_model.pkl")

# ── 6. EVALUATION PLOTS ────────────────────────────────────
print("\n[EVAL] Generating plots...")

# Model comparison
fig,axes=plt.subplots(1,2,figsize=(16,6))
fig.suptitle('Model Comparison — 7 Classifiers on Real AMD Dataset (N=115,332)',fontsize=13,fontweight='bold')
ns=[n.replace(' Regression','').replace(' Kernel)','').replace('(RBF ','') for n in results]
x=np.arange(len(ns)); bc=['#e74c3c' if n==best_name else '#3498db' for n in results]
bars=axes[0].bar(x,[results[n]['cv_f1'] for n in results],color=bc,edgecolor='black',lw=0.8,alpha=0.85)
axes[0].set_xticks(x); axes[0].set_xticklabels(ns,rotation=38,ha='right',fontsize=9)
axes[0].set_ylabel('CV F1-Score'); axes[0].set_title('3-Fold CV F1'); axes[0].set_ylim(0.3,0.75)
for bar,val in zip(bars,[results[n]['cv_f1'] for n in results]): axes[0].text(bar.get_x()+bar.get_width()/2,bar.get_height()+0.003,f'{val:.3f}',ha='center',fontsize=8,fontweight='bold')
w=0.35
axes[1].bar(x-w/2,[results[n]['test_acc'] for n in results],w,label='Accuracy',color='#2ecc71',edgecolor='black')
axes[1].bar(x+w/2,[results[n]['test_f1'] for n in results],w,label='F1-Score',color='#9b59b6',edgecolor='black')
axes[1].set_xticks(x); axes[1].set_xticklabels(ns,rotation=38,ha='right',fontsize=9)
axes[1].set_ylabel('Score'); axes[1].set_title('Test Set Performance'); axes[1].set_ylim(0.3,0.75); axes[1].legend()
plt.tight_layout(); plt.savefig('../outputs/model_comparison.png',dpi=150,bbox_inches='tight'); plt.close()

# Confusion matrix
cm=confusion_matrix(y_te,best['y_pred']); tick_lbs=[LABEL_MAP[i] for i in [0,1,2,3]]
fig,axes=plt.subplots(1,2,figsize=(14,6)); fig.suptitle(f'Confusion Matrix — {best_name}',fontsize=13,fontweight='bold')
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',ax=axes[0],xticklabels=tick_lbs,yticklabels=tick_lbs,linewidths=0.5,annot_kws={'size':12})
axes[0].set_title('Counts'); axes[0].set_xlabel('Predicted'); axes[0].set_ylabel('True')
sns.heatmap(cm.astype(float)/cm.sum(axis=1,keepdims=True),annot=True,fmt='.3f',cmap='Greens',ax=axes[1],xticklabels=tick_lbs,yticklabels=tick_lbs,vmin=0,vmax=1,linewidths=0.5,annot_kws={'size':12})
axes[1].set_title('Normalized'); axes[1].set_xlabel('Predicted'); axes[1].set_ylabel('True')
plt.tight_layout(); plt.savefig('../outputs/confusion_matrix.png',dpi=150,bbox_inches='tight'); plt.close()

# Feature importance
if hasattr(best['model'],'feature_importances_'):
    fi_df=pd.DataFrame({'Feature':FEAT,'Importance':best['model'].feature_importances_}).sort_values('Importance',ascending=True).tail(20)
    fig,ax=plt.subplots(figsize=(10,8))
    clrs=['#e74c3c' if i>=len(fi_df)-3 else ('#f39c12' if i>=len(fi_df)-8 else '#3498db') for i in range(len(fi_df))]
    ax.barh(fi_df['Feature'],fi_df['Importance'],color=clrs,edgecolor='black',lw=0.4)
    ax.set_title(f'Top-20 Feature Importances — {best_name}',fontsize=13,fontweight='bold'); ax.set_xlabel('Importance (Gini)'); ax.grid(True,axis='x',alpha=0.3)
    plt.tight_layout(); plt.savefig('../outputs/feature_importance.png',dpi=150,bbox_inches='tight'); plt.close()

# ROC curves
y_bin=label_binarize(y_te,classes=[0,1,2,3]); y_proba=best['model'].predict_proba(best['Xte'])
fig,ax=plt.subplots(figsize=(8,7))
for i,(color,label) in enumerate(zip(COLORS4,LABEL_FULL.values())):
    fpr,tpr,_=roc_curve(y_bin[:,i],y_proba[:,i]); ax.plot(fpr,tpr,color=color,lw=2.5,label=f'{label} (AUC={sk_auc(fpr,tpr):.3f})')
ax.plot([0,1],[0,1],'k--',lw=1.5,alpha=0.5); ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
ax.set_title(f'ROC Curves (OvR) — {best_name}',fontsize=12,fontweight='bold'); ax.legend(loc='lower right',fontsize=9); ax.grid(True,alpha=0.3)
plt.tight_layout(); plt.savefig('../outputs/roc_curves.png',dpi=150,bbox_inches='tight'); plt.close()

# OCT trends
fig,axes=plt.subplots(2,3,figsize=(16,10)); fig.suptitle('OCT Biomarker Volume Trends Over Treatment',fontsize=14,fontweight='bold')
post2=all_df[all_df['DaysSinceBaseline'].between(0,400)]
for ax,(feat,title,color) in zip(axes.flat,[('IRF_mm3','IRF','#e74c3c'),('SRF_mm3','SRF','#3498db'),('SHRM_mm3','SHRM','#9b59b6'),('TotalPED_mm3','Total PED','#f39c12'),('Neurosensory_mm3','NSR','#2ecc71'),('RPE_mm3','RPE','#e67e22')]):
    dg=post2.groupby('DaysSinceBaseline')[feat].mean().reset_index(); dg['bin']=(dg['DaysSinceBaseline']//14)*14; sm=dg.groupby('bin')[feat].mean().reset_index()
    ax.plot(sm['bin'],sm[feat],color=color,lw=2); ax.fill_between(sm['bin'],0,sm[feat],alpha=0.1,color=color)
    ax.set_title(title,fontweight='bold'); ax.set_xlabel('Days'); ax.set_ylabel('mm³'); ax.grid(True,alpha=0.3)
plt.tight_layout(); plt.savefig('../outputs/oct_volume_trends.png',dpi=150,bbox_inches='tight'); plt.close()

print("[EVAL] ✓ All 5 plots saved to outputs/")
print(f"\n{'='*65}")
print(f"  BEST MODEL    : {best_name}")
print(f"  Test Accuracy : {best['test_acc']*100:.2f}%")
print(f"  Test F1-Score : {best['test_f1']:.4f}")
print(f"{'='*65}")
print("[DONE] Training complete.")
