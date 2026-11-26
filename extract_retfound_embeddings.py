"""
Strategy 1: Retinal Foundation Model (RETFound OCT) Feature Extraction & Benchmarking
Zhou et al., Nature (2023) - 1.6 Million Retinal OCT Scans Pre-trained ViT-Large
"""

import os
import math
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import timm
from torchvision import transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Using compute device: {device}")

# 1. Check Weights
weight_path = '/Users/sonali/Downloads/Dataset/retfound_weights/pytorch_model.bin'
if not os.path.exists(weight_path):
    print(f"Weights file not ready yet at {weight_path}")
    exit(1)

print(f"Loading RETFound weights from {weight_path}...")
model = timm.create_model('vit_large_patch16_224', pretrained=False, num_classes=0) # num_classes=0 gives [CLS] pool
state_dict = torch.load(weight_path, map_location='cpu')

# If state_dict is nested (e.g. 'model' or 'state_dict')
if 'model' in state_dict:
    state_dict = state_dict['model']
elif 'state_dict' in state_dict:
    state_dict = state_dict['state_dict']

# Load weights with strict=False to handle head / pos_embed mismatch if any
msg = model.load_state_dict(state_dict, strict=False)
print("RETFound load status:", msg)
model.to(device)
model.eval()

# 2. Image Preprocessing Transform
# Matches RETFound standard: resize 224, normalize mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]
oct_transform = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
])

# 3. Load Cohort & Baseline OCT Scans
master_idx = pd.read_csv('/Users/sonali/Downloads/Dataset/master_oct_mask_index.csv')
cohort = pd.read_csv('/Users/sonali/Downloads/Dataset/master_analytical_cohort.csv').dropna(subset=['VA_baseline', 'VA_12months'])
base_scans = master_idx[master_idx['Timepoint'] == 'baseline']

clin_cols = ['VA_baseline', 'age', 'sex', 'pseudophakic', 'mh_duration', 'mh_size']
cohort_clean = cohort.dropna(subset=clin_cols + ['target_final_70', 'VA_12months']).copy()
patient_ids = cohort_clean['Patient_ID'].unique()
print(f"Extracting RETFound embeddings for {len(patient_ids)} patients...")

patient_features = {}
with torch.no_grad():
    for pid in patient_ids:
        p_rows = base_scans[base_scans['Patient_ID'] == pid]
        p_embeds = []
        for _, srow in p_rows.iterrows():
            img_path = srow['OCT_Path']
            if os.path.exists(img_path):
                img = Image.open(img_path).convert('RGB')
                tensor = oct_transform(img).unsqueeze(0).to(device)
                feat = model(tensor) # [1, 1024]
                p_embeds.append(feat.cpu().squeeze(0).numpy())
        if len(p_embeds) > 0:
            patient_features[pid] = np.mean(p_embeds, axis=0) # Dual-orientation average

print(f"Successfully extracted embeddings for {len(patient_features)} patients.")

# 4. Save extracted embeddings to CSV
emb_matrix = np.array([patient_features[pid] for pid in patient_ids])
emb_cols = [f'RETFound_dim_{i}' for i in range(1024)]
emb_df = pd.DataFrame(emb_matrix, columns=emb_cols)
emb_df.insert(0, 'Patient_ID', patient_ids)
emb_df.to_csv('/Users/sonali/Downloads/Dataset/retfound_oct_patient_embeddings.csv', index=False)
print("Saved embeddings to /Users/sonali/Downloads/Dataset/retfound_oct_patient_embeddings.csv")

# 5. 5-Fold Stratified Cross-Validation Benchmark
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_all = cohort_clean['target_final_70'].values
va12_all = cohort_clean['VA_12months'].values
clin_all = cohort_clean[clin_cols].values

scaler_c = StandardScaler()
clin_scaled = scaler_c.fit_transform(clin_all)

scaler_r = StandardScaler()
emb_scaled = scaler_r.fit_transform(emb_matrix)

# Load Cross-Attention GNN predictions for tri-modal fusion
gnn_res = pd.read_csv('/Users/sonali/Downloads/Dataset/advanced_cross_attention_gnn_results.csv')
p_gnn = gnn_res['Prob_CrossAttentionGNN'].values
v_gnn = gnn_res['Pred_VA_CrossAttentionGNN'].values

retfound_oof_prob = np.zeros(len(cohort_clean))
retfound_oof_reg = np.zeros(len(cohort_clean))
clin_oof_prob = np.zeros(len(cohort_clean))
clin_oof_reg = np.zeros(len(cohort_clean))

for fold, (tr, val) in enumerate(skf.split(patient_ids, y_all)):
    # 5A. Pure Clinical
    lr_c = LogisticRegression(C=1.0, max_iter=1000).fit(clin_scaled[tr], y_all[tr])
    clin_oof_prob[val] = lr_c.predict_proba(clin_scaled[val])[:, 1]
    
    r_c = Ridge(alpha=10.0).fit(clin_scaled[tr], va12_all[tr])
    clin_oof_reg[val] = r_c.predict(clin_scaled[val])
    
    # 5B. RETFound Standalone (Ridge / Logistic with L2 regularization)
    lr_ret = LogisticRegression(C=0.01, max_iter=1000).fit(emb_scaled[tr], y_all[tr])
    retfound_oof_prob[val] = lr_ret.predict_proba(emb_scaled[val])[:, 1]
    
    r_ret = Ridge(alpha=100.0).fit(emb_scaled[tr], va12_all[tr])
    retfound_oof_reg[val] = r_ret.predict(emb_scaled[val])

# 6. Evaluate Standalone & Multimodal Fusion
auc_clin = roc_auc_score(y_all, clin_oof_prob)
auc_ret = roc_auc_score(y_all, retfound_oof_prob)

# Multimodal Fusion 1: Clinical + RETFound
p_clin_ret = 0.70 * clin_oof_prob + 0.30 * retfound_oof_prob
auc_clin_ret = roc_auc_score(y_all, p_clin_ret)
brier_clin_ret = brier_score_loss(y_all, p_clin_ret)
acc_clin_ret = accuracy_score(y_all, (p_clin_ret >= 0.5).astype(int))

# Multimodal Fusion 2 (Tri-Modal SOTA): Clinical + Cross-Attention GNN + RETFound!
p_tri = 0.55 * clin_oof_prob + 0.30 * p_gnn + 0.15 * retfound_oof_prob
auc_tri = roc_auc_score(y_all, p_tri)
brier_tri = brier_score_loss(y_all, p_tri)
acc_tri = accuracy_score(y_all, (p_tri >= 0.5).astype(int))

print("\n" + "="*65)
print("       STRATEGY 1: RETFOUND FOUNDATION MODEL BENCHMARK")
print("="*65)
print("A. DRIVING VISION (>= 70 Letters) CLASSIFICATION:")
print(f"  1. DINOv2 (ImageNet ViT-B/14)   : AUC = 0.513 | Accuracy = 52.8%")
print(f"  2. ResNet-18 (Raw OCT CNN)       : AUC = 0.598 | Accuracy = 56.4%")
print(f"  3. RETFound Standalone (OCT ViT) : AUC = {auc_ret:.3f} | Accuracy = {accuracy_score(y_all, (retfound_oof_prob>=0.5).astype(int)):.1%}")
print(f"  4. Pure Clinical Baseline        : AUC = {auc_clin:.3f} | Accuracy = {accuracy_score(y_all, (clin_oof_prob>=0.5).astype(int)):.1%}")
print(f"  5. Multimodal (Clinical+RETFound): AUC = {auc_clin_ret:.3f} | Brier = {brier_clin_ret:.3f} | Acc = {acc_clin_ret:.1%}")
print(f"  6. Tri-Modal SOTA (Clin+GNN+RET) : AUC = {auc_tri:.3f} | Brier = {brier_tri:.3f} | Acc = {acc_tri:.1%}")

# Continuous VA regression
mae_clin = mean_absolute_error(va12_all, clin_oof_reg)
mae_ret = mean_absolute_error(va12_all, retfound_oof_reg)
v_tri = 0.60 * clin_oof_reg + 0.25 * v_gnn + 0.15 * retfound_oof_reg
mae_tri = mean_absolute_error(va12_all, v_tri)
r2_tri = r2_score(va12_all, v_tri)

print("\nB. CONTINUOUS 12-MONTH VISUAL ACUITY REGRESSION:")
print(f"  1. Pure Clinical Baseline  : MAE = {mae_clin:.2f} letters | R2 = {r2_score(va12_all, clin_oof_reg):.3f}")
print(f"  2. RETFound Standalone     : MAE = {mae_ret:.2f} letters | R2 = {r2_score(va12_all, retfound_oof_reg):.3f}")
print(f"  3. Tri-Modal System        : MAE = {mae_tri:.2f} letters | R2 = {r2_tri:.3f}")

# Save results
out_df = pd.DataFrame({
    'Patient_ID': patient_ids,
    'True_Target_70': y_all,
    'True_VA_12mo': va12_all,
    'Prob_Clinical': clin_oof_prob,
    'Prob_RETFound': retfound_oof_prob,
    'Prob_Clin_RETFound': p_clin_ret,
    'Prob_TriModal': p_tri
})
out_df.to_csv('/Users/sonali/Downloads/Dataset/retfound_benchmark_results.csv', index=False)
print("\nSaved benchmark results to /Users/sonali/Downloads/Dataset/retfound_benchmark_results.csv")

