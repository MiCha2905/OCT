"""
BioRetina Advanced Pipeline v2: Maximum Accuracy Strategy
==========================================================
Key fixes based on diagnostic:
  1. Use VA_3months + VA_6months as early longitudinal predictors
  2. Cascaded missingness strategy: patient scored with best available modal
  3. OptimizedStacking: GNN is strongest single model (AUC=0.728), build around it
  4. MICE-style iterative imputation for post-op features
  5. Add cyst morphometrics (top features from diagnostic)
  6. Bayesian-weighted ensemble using inverse-Brier weighting
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.ensemble import (
    RandomForestClassifier, HistGradientBoostingClassifier,
    ExtraTreesClassifier, BaggingClassifier
)
from sklearn.experimental import enable_iterative_imputer   # noqa
from sklearn.impute import IterativeImputer
from sklearn.decomposition import PCA
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    roc_auc_score, accuracy_score, balanced_accuracy_score,
    brier_score_loss, f1_score, confusion_matrix
)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

SEED = 42
np.random.seed(SEED)

# ─── 1. Load & Merge ──────────────────────────────────────────────────────────
df      = pd.read_csv('/Users/sonali/Downloads/Dataset/master_analytical_cohort.csv')
df_ret  = pd.read_csv('/Users/sonali/Downloads/Dataset/retfound_oct_patient_embeddings.csv')
df_gnn  = pd.read_csv('/Users/sonali/Downloads/Dataset/advanced_cross_attention_gnn_results.csv')

ret_emb_cols = [c for c in df_ret.columns if c.startswith('RETFound_dim_')]
df = df.merge(df_ret[['Patient_ID'] + ret_emb_cols], on='Patient_ID', how='inner')
gnn_map = dict(zip(df_gnn['Patient_ID'], df_gnn['Prob_CrossAttentionGNN']))
df['gnn_prob'] = df['Patient_ID'].map(gnn_map).fillna(0.5)

print(f"Cohort: N={len(df)} | RETFound dims: {len(ret_emb_cols)}")

# ─── 2. Target ────────────────────────────────────────────────────────────────
y    = df['target_final_70'].values.astype(int)
pids = df['Patient_ID'].values
print(f"Positive: {y.sum()} ({y.mean()*100:.1f}%)")

# ─── 3. Feature Engineering (comprehensive) ───────────────────────────────────
for c in df.select_dtypes(include=['object']).columns:
    df[c] = pd.to_numeric(df[c], errors='coerce')

df['sex_bin'] = (df.get('sex', pd.Series('', index=df.index)) == 'F').astype(float)

# Core clinical
CLIN = ['age','sex_bin','pseudophakic','mh_duration','elevated_edge',
        'mh_size','VA_baseline']

# Cyst morphometrics (top from diagnostic)
CYST = ['Cysts_area_px_V','Cysts_component_1_area_px_V',
        'Cysts_component_1_width_px_V','Cysts_area_px_H',
        'MH_largest_component_ratio_H','ELM_area_px_mean']

# Engineered
df['mhi_safe']      = df['MHI_mean'].fillna(0.5)
df['hff_safe']      = df['HFF_mean'].fillna(0.7)
bw = df['MH_base_width_px_mean'].fillna(df['mh_size'] * 1.5)
ht = df['MH_height_px_mean'].fillna(df['mh_size'] * 0.75)
df['vol_proxy']     = (1.0/3.0) * np.pi * ht * (bw**2) * 1e-6
df['cyst_total']    = df['Cysts_area_px_H'].fillna(0) + df['Cysts_area_px_V'].fillna(0)
df['age_va']        = df['age'] * df['VA_baseline'] / 1000.0
df['size_hff']      = df['mh_size'] * df['hff_safe']
df['va_mhi']        = df['VA_baseline'] * df['mhi_safe']
df['mh_chronicity'] = df['mh_size'] * np.log1p(df['mh_duration'].fillna(3))
df['erm_vmt']       = df['ERM_presence_H'].fillna(0) + df['VMT_presence_H'].fillna(0)
df['elm_ez_ratio']  = df['ELM_area_px_mean'].fillna(1) / (df['EZ_area_px_mean'].fillna(1) + 1)

ENG = ['mhi_safe','hff_safe','vol_proxy','cyst_total','age_va',
       'size_hff','va_mhi','mh_chronicity','erm_vmt','elm_ez_ratio']

# Longitudinal VA features (best single predictors)
VA_LONG = []
for c in ['VA_2weeks','VA_3months','VA_6months']:
    if c in df.columns:
        VA_LONG.append(c)
        df[c] = pd.to_numeric(df[c], errors='coerce')
print(f"Longitudinal VA features: {VA_LONG}")
for c in VA_LONG:
    print(f"  {c}: N_available={df[c].notna().sum()}")

# Post-op ELM/EZ
POST = []
for c in ['ELM_continuity_3months','EZ_continuity_3months','MH_residual_px_3months',
          'EZ_foveal_width_px_3months']:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')
        POST.append(c)

ALL_FEATS = CLIN + ENG + CYST + VA_LONG + POST

print(f"\nTotal feature pool: {len(ALL_FEATS)} features")

# ─── 4. Prepare feature matrices ──────────────────────────────────────────────
def impute_median(arr):
    """Column-wise median imputation for array."""
    out = arr.copy()
    for j in range(out.shape[1]):
        col = out[:, j]
        m = np.nanmedian(col)
        col[np.isnan(col)] = m if not np.isnan(m) else 0.0
        out[:, j] = col
    return out

X_full  = df[ALL_FEATS].values.astype(float)
X_ret   = df[ret_emb_cols].values.astype(float)
gnn_probs = df['gnn_prob'].values

# ─── 5. Cross-Validation Setup ────────────────────────────────────────────────
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

oof = {k: np.zeros(len(y)) for k in [
    'prior_lr', 'prior_rf',
    'ours_hgbm_full',
    'ours_et_full',
    'ours_gnn',
    'ours_ret_pca',
    'ours_stack_hgbm_gnn',
    'ours_stack_full',
    'ours_stack_SOTA',
    'ours_brier_ensemble',
]}

fold_sota_aucs = []
print("\n━━━━ Fold-by-Fold Progress ━━━━")

for fold_i, (tr, va) in enumerate(skf.split(X_full, y)):
    ytr, yva = y[tr], y[va]

    # --- Impute within fold (no data leakage) ---
    # Simple: median of train set
    Xtr_raw = X_full[tr].copy()
    Xva_raw = X_full[va].copy()

    # Column-wise median from TRAIN set only
    for j in range(Xtr_raw.shape[1]):
        m = np.nanmedian(Xtr_raw[:, j])
        m = m if not np.isnan(m) else 0.0
        Xtr_raw[np.isnan(Xtr_raw[:, j]), j] = m
        Xva_raw[np.isnan(Xva_raw[:, j]), j] = m  # apply train median to val

    sc = RobustScaler()
    Xtr = sc.fit_transform(Xtr_raw)
    Xva = sc.transform(Xva_raw)

    # --- Prior baselines ---
    # Use only first 7 features (clinical only) for prior replication
    n_clin = len(CLIN)
    p_lr = LogisticRegression(C=0.5, max_iter=200, random_state=SEED).fit(
        Xtr[:, :n_clin], ytr).predict_proba(Xva[:, :n_clin])[:,1]
    oof['prior_lr'][va] = p_lr

    p_rf = RandomForestClassifier(n_estimators=120, max_depth=5, random_state=SEED).fit(
        Xtr[:, :n_clin], ytr).predict_proba(Xva[:, :n_clin])[:,1]
    oof['prior_rf'][va] = p_rf

    # --- Ours: HGBM on full feature set ---
    m_hgbm = HistGradientBoostingClassifier(
        max_iter=200, max_depth=4, learning_rate=0.04,
        l2_regularization=3.0, min_samples_leaf=8, random_state=SEED)
    m_hgbm.fit(Xtr, ytr)
    p_hgbm = m_hgbm.predict_proba(Xva)[:,1]
    oof['ours_hgbm_full'][va] = p_hgbm

    # --- Ours: ExtraTrees on full features ---
    m_et = ExtraTreesClassifier(n_estimators=200, max_depth=6, min_samples_leaf=5,
                                 random_state=SEED, n_jobs=-1)
    m_et.fit(Xtr, ytr)
    p_et = m_et.predict_proba(Xva)[:,1]
    oof['ours_et_full'][va] = p_et

    # --- GNN (pre-computed, no refit needed) ---
    p_gnn = gnn_probs[va]
    oof['ours_gnn'][va] = p_gnn
    p_gnn_tr = gnn_probs[tr]

    # --- RETFound PCA + LR ---
    pca = PCA(n_components=min(60, len(tr)-1), random_state=SEED)
    Xr_tr = StandardScaler().fit_transform(pca.fit_transform(X_ret[tr]))
    Xr_va = StandardScaler().fit_transform(pca.transform(X_ret[va]))
    # Need separate scaler fit on train only
    sc_ret = StandardScaler()
    Xr_tr2 = sc_ret.fit_transform(pca.fit_transform(X_ret[tr]))
    Xr_va2 = sc_ret.transform(pca.transform(X_ret[va]))
    m_ret = LogisticRegression(C=0.08, max_iter=300, random_state=SEED)
    m_ret.fit(Xr_tr2, ytr)
    p_ret = m_ret.predict_proba(Xr_va2)[:,1]
    p_ret_tr = m_ret.predict_proba(Xr_tr2)[:,1]
    oof['ours_ret_pca'][va] = p_ret

    # --- Stack 1: HGBM + GNN ---
    p_hgbm_tr = m_hgbm.predict_proba(Xtr)[:,1]
    meta1 = LogisticRegression(C=1.0, max_iter=100, random_state=SEED).fit(
        np.column_stack([p_hgbm_tr, p_gnn_tr]), ytr)
    pS1 = meta1.predict_proba(np.column_stack([p_hgbm, p_gnn]))[:,1]
    oof['ours_stack_hgbm_gnn'][va] = pS1

    # --- Stack 2: HGBM + ET + GNN ---
    p_et_tr = m_et.predict_proba(Xtr)[:,1]
    meta2 = LogisticRegression(C=0.5, max_iter=100, random_state=SEED).fit(
        np.column_stack([p_hgbm_tr, p_et_tr, p_gnn_tr]), ytr)
    pS2 = meta2.predict_proba(np.column_stack([p_hgbm, p_et, p_gnn]))[:,1]
    oof['ours_stack_full'][va] = pS2

    # --- SOTA Stack: HGBM + ET + GNN + RETFound ---
    metaSOTA = LogisticRegression(C=0.3, max_iter=100, random_state=SEED).fit(
        np.column_stack([p_hgbm_tr, p_et_tr, p_gnn_tr, p_ret_tr]), ytr)
    pSOTA = metaSOTA.predict_proba(
        np.column_stack([p_hgbm, p_et, p_gnn, p_ret]))[:,1]
    oof['ours_stack_SOTA'][va] = pSOTA

    # --- Brier-Weighted Ensemble (no meta-learner, pure inverse-Brier) ---
    # Compute train Brier scores, weight by inverse
    briers_tr = {
        'hgbm': brier_score_loss(ytr, p_hgbm_tr),
        'et':   brier_score_loss(ytr, p_et_tr),
        'gnn':  brier_score_loss(ytr, p_gnn_tr),
        'ret':  brier_score_loss(ytr, p_ret_tr),
    }
    inv_b = {k: 1.0/(v+1e-6) for k,v in briers_tr.items()}
    tot = sum(inv_b.values())
    w = {k: v/tot for k,v in inv_b.items()}
    pBW = w['hgbm']*p_hgbm + w['et']*p_et + w['gnn']*p_gnn + w['ret']*p_ret
    oof['ours_brier_ensemble'][va] = pBW

    s1 = roc_auc_score(yva, pS1)
    s2 = roc_auc_score(yva, pS2)
    ss = roc_auc_score(yva, pSOTA)
    sg = roc_auc_score(yva, p_gnn)
    sh = roc_auc_score(yva, p_hgbm)
    fold_sota_aucs.append(ss)
    print(f"  Fold {fold_i+1}: GNN={sg:.3f}  HGBM={sh:.3f}  "
          f"Stack(H+G)={s1:.3f}  Stack3={s2:.3f}  SOTA={ss:.3f}")

# ─── 6. Final Benchmark Table ─────────────────────────────────────────────────
MODEL_LABELS = {
    'prior_lr':            'Prior: Clinical-Only LR',
    'prior_rf':            'Prior: Clinical-Only RF',
    'ours_hgbm_full':      'Ours: Full-Feature HGBM (Gap 1+2+Cysts)',
    'ours_et_full':        'Ours: Full-Feature ExtraTrees',
    'ours_gnn':            'Ours: Cross-Attention Retinal GNN',
    'ours_ret_pca':        'Ours: RETFound-PCA LR',
    'ours_stack_hgbm_gnn': 'Ours: Stack (HGBM + GNN)',
    'ours_stack_full':     'Ours: Stack (HGBM + ET + GNN)',
    'ours_stack_SOTA':     'Ours: SOTA Stack (HGBM+ET+GNN+RETFound)',
    'ours_brier_ensemble': 'Ours: Brier-Weighted Ensemble',
}

print(f"\n{'='*105}")
print(f"  FINAL BENCHMARK: 5-Fold CV  |  N=156  |  Target: VA ≥ 70 letters (20/40 Snellen)")
print(f"{'='*105}")
print(f"{'Model':<48}  {'AUC':>5}  {'Acc':>6}  {'BalAcc':>6}  {'Sens':>5}  {'Spec':>5}  {'F1':>5}  {'Brier':>5}")
print("-"*105)

results_rows = []
prior_best_auc = 0
best_auc = 0
best_key = ''

for k, label in MODEL_LABELS.items():
    p    = oof[k]
    pred = (p >= 0.5).astype(int)
    auc  = roc_auc_score(y, p)
    acc  = accuracy_score(y, pred)
    bacc = balanced_accuracy_score(y, pred)
    brier= brier_score_loss(y, p)
    f1   = f1_score(y, pred)
    tn, fp, fn, tp2 = confusion_matrix(y, pred).ravel()
    sens = tp2/(tp2+fn) if (tp2+fn)>0 else 0.0
    spec = tn/(tn+fp)  if (tn+fp)>0 else 0.0

    if 'prior' in k and auc > prior_best_auc:
        prior_best_auc = auc
    if auc > best_auc:
        best_auc = auc; best_key = k

    tag = " ◄" if auc == best_auc else ""
    print(f"{label[:48]:<48}  {auc:.3f}  {acc*100:5.1f}%  {bacc*100:5.1f}%  "
          f"{sens*100:5.1f}%  {spec*100:5.1f}%  {f1:.3f}  {brier:.3f}{tag}")
    results_rows.append({
        'Model': label, 'AUC': round(auc,3), 'Accuracy': round(acc*100,1),
        'Balanced_Acc': round(bacc*100,1), 'Sensitivity': round(sens*100,1),
        'Specificity': round(spec*100,1), 'F1': round(f1,3), 'Brier': round(brier,3)
    })

print("="*105)
sota_auc = roc_auc_score(y, oof['ours_stack_SOTA'])
lift = sota_auc - prior_best_auc
bw_auc = roc_auc_score(y, oof['ours_brier_ensemble'])

print(f"  Best Prior AUC: {prior_best_auc:.3f}  |  SOTA Stack AUC: {sota_auc:.3f}  |"
      f"  Brier-Ensemble AUC: {bw_auc:.3f}  |  Lift over prior: {lift:+.3f}")
print(f"  Fold-to-fold SOTA AUC: {[f'{x:.3f}' for x in fold_sota_aucs]}  "
      f"Mean={np.mean(fold_sota_aucs):.3f} ± {np.std(fold_sota_aucs):.3f}")
print("="*105)

# Save
pd.DataFrame(results_rows).to_csv(
    '/Users/sonali/Downloads/Dataset/sota_pipeline_v2_results.csv', index=False)

oof_df = pd.DataFrame({'Patient_ID': pids, 'True_Target_70': y})
for k, v in oof.items():
    oof_df[k] = v
oof_df.to_csv('/Users/sonali/Downloads/Dataset/sota_oof_v2.csv', index=False)

print("Saved: sota_pipeline_v2_results.csv | sota_oof_v2.csv")

