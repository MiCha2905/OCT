"""
BioMech-RetinaNet: A Self-Created Physics-Informed Multimodal Deep Architecture
Combining:
1. Stream 1: Spatial Finite Strain Tensor Map [Exx, Eyy, J] (Continuous Mechanics)
2. Stream 2: Anatomical Retinal Tissue Graph (Discrete Topology)
3. Stream 3: Clinical Elasticity & Photoreceptor Reserve MLP (Patient Biology)
4. Physics-Biology Cross-Attention Fusion
"""

import os
import math
import cv2
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Using compute device: {device}")

# 1. Compute 3-Channel Biomechanical Strain Tensor Maps for all paired patients
master_idx = pd.read_csv('/Users/sonali/Downloads/Dataset/master_oct_mask_index.csv')
cohort = pd.read_csv('/Users/sonali/Downloads/Dataset/master_analytical_cohort.csv').dropna(subset=['VA_baseline', 'VA_12months'])
clin_cols = ['VA_baseline', 'age', 'sex', 'pseudophakic', 'mh_duration', 'mh_size']
cohort_clean = cohort.dropna(subset=clin_cols + ['target_final_70', 'VA_12months']).copy()
patient_ids = cohort_clean['Patient_ID'].unique()

print(f"Extracting 3-channel strain maps [Exx, Eyy, J] for cohort ({len(patient_ids)} patients)...")

def compute_strain_tensor_map(img_pre_path, img_post_path):
    # Standardized 224x224 grid
    img_b = cv2.imread(img_pre_path, cv2.IMREAD_GRAYSCALE)
    img_p = cv2.imread(img_post_path, cv2.IMREAD_GRAYSCALE)
    img_b = cv2.resize(img_b, (224, 224))
    img_p = cv2.resize(img_p, (224, 224))
    
    # Non-rigid deformation optical flow
    flow = cv2.calcOpticalFlowFarneback(img_b, img_p, None, pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)
    u_x, u_y = flow[:, :, 0], flow[:, :, 1]
    
    du_x_dx = cv2.Sobel(u_x, cv2.CV_64F, 1, 0, ksize=3) / 2.0
    du_x_dy = cv2.Sobel(u_x, cv2.CV_64F, 0, 1, ksize=3) / 2.0
    du_y_dx = cv2.Sobel(u_y, cv2.CV_64F, 1, 0, ksize=3) / 2.0
    du_y_dy = cv2.Sobel(u_y, cv2.CV_64F, 0, 1, ksize=3) / 2.0
    
    # 1. Jacobian Determinant J = det(I + grad(u))
    J = (1.0 + du_x_dx) * (1.0 + du_y_dy) - (du_x_dy * du_y_dx)
    # 2. Green-Lagrange Strain Tensor Components
    E_xx = du_x_dx + 0.5 * (du_x_dx**2 + du_y_dx**2)
    E_yy = du_y_dy + 0.5 * (du_x_dy**2 + du_y_dy**2)
    
    # Normalize and clip outliers for stable neural learning
    E_xx_norm = np.clip(E_xx / 5.0, -2.0, 2.0)
    E_yy_norm = np.clip(E_yy / 5.0, -2.0, 2.0)
    J_norm = np.clip((J - 1.0) / 2.0, -2.0, 2.0)
    
    strain_map = np.stack([E_xx_norm, E_yy_norm, J_norm], axis=0).astype(np.float32) # [3, 224, 224]
    return torch.tensor(strain_map, dtype=torch.float32)

strain_maps = {}
base_scans = master_idx[master_idx['Timepoint'] == 'baseline']
post_scans = master_idx[master_idx['Timepoint'].isin(['3months', '2weeks'])]

for pid in patient_ids:
    p_b = base_scans[base_scans['Patient_ID'] == pid]
    p_post = post_scans[post_scans['Patient_ID'] == pid]
    if len(p_b) > 0 and len(p_post) > 0:
        h_b = p_b[p_b['Filename'].str.contains('_H.', na=False)]
        h_p = p_post[p_post['Filename'].str.contains('_H.', na=False)]
        b_p = h_b.iloc[0]['OCT_Path'] if len(h_b) > 0 else p_b.iloc[0]['OCT_Path']
        post_p = h_p.iloc[0]['OCT_Path'] if len(h_p) > 0 else p_post.iloc[0]['OCT_Path']
        if os.path.exists(b_p) and os.path.exists(post_p):
            strain_maps[pid] = compute_strain_tensor_map(b_p, post_p)

# Filter cohort to paired patients with biomechanical strain maps
valid_pids = [pid for pid in patient_ids if pid in strain_maps]
cohort_valid = cohort_clean[cohort_clean['Patient_ID'].isin(valid_pids)].copy()
valid_pids = cohort_valid['Patient_ID'].values
print(f"Paired biomechanical cohort: {len(cohort_valid)} patients with continuous strain maps.")

# 2. Load Retinal Graph Features & Clinical Scaled Features
graphs_df = pd.read_csv('/Users/sonali/Downloads/Dataset/retinal_graph_features.csv')
merged_cohort = cohort_valid.merge(graphs_df, on='Patient_ID', how='inner')
valid_pids = merged_cohort['Patient_ID'].values

topo_cols = ['Graph_Nodes', 'Graph_Edges', 'Graph_Density', 'EZ_Defect_Span_px', 'Algebraic_Connectivity']
topo_data = merged_cohort[topo_cols].fillna(0).values

clin_data = merged_cohort[clin_cols].values
scaler_c = StandardScaler()
clin_scaled = scaler_c.fit_transform(clin_data)

scaler_t = StandardScaler()
topo_scaled = scaler_t.fit_transform(topo_data)

y_all = merged_cohort['target_final_70'].values
va12_all = merged_cohort['VA_12months'].values

# 3. Model Architecture: BioMech-RetinaNet
class StrainTensorEncoder(nn.Module):
    def __init__(self, in_channels=3, out_dim=64):
        super().__init__()
        # Continuous Mechanics Feature Extractor
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2) # 224 -> 112
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)  # 112 -> 56
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1) # 56 -> 28
        self.bn3 = nn.BatchNorm2d(128)
        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1) # 28 -> 14
        self.bn4 = nn.BatchNorm2d(128)
        
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.fc = nn.Linear(128 * 2 * 2, out_dim)
        self.fc_bn = nn.BatchNorm1d(out_dim)
        
    def forward(self, x):
        x = F.leaky_relu(self.bn1(self.conv1(x)), 0.1)
        x = F.leaky_relu(self.bn2(self.conv2(x)), 0.1)
        x = F.leaky_relu(self.bn3(self.conv3(x)), 0.1)
        x = F.leaky_relu(self.bn4(self.conv4(x)), 0.1)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return F.leaky_relu(self.fc_bn(self.fc(x)), 0.1)

class BioMechRetinaNet(nn.Module):
    def __init__(self, strain_dim=64, topo_dim=5, clin_dim=6):
        super().__init__()
        # Stream 1: Spatial Finite Strain Tensor
        self.strain_encoder = StrainTensorEncoder(in_channels=3, out_dim=strain_dim)
        
        # Stream 2: Anatomical Graph Topology MLP
        self.topo_mlp = nn.Sequential(
            nn.Linear(topo_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1)
        )
        
        # Stream 3: Clinical Photoreceptor Reserve MLP
        self.clin_mlp = nn.Sequential(
            nn.Linear(clin_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1)
        )
        
        # Physics-Biology Cross-Attention Gate
        # Strain [64], Topo [32], Clin [32]
        self.query_proj = nn.Linear(32, 64) # Clinical queries the physical strain
        self.key_proj = nn.Linear(64, 64)
        self.val_proj = nn.Linear(64, 64)
        
        fused_dim = 64 + 32 + 32 # Modulated strain + Topo + Clin = 128
        
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, 1)
        )
        
        self.regressor = nn.Sequential(
            nn.Linear(fused_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, 1)
        )
        
    def forward(self, strain_tensor, topo_vec, clin_vec):
        # 1. Extract representations
        h_strain = self.strain_encoder(strain_tensor) # [B, 64]
        h_topo = self.topo_mlp(topo_vec)              # [B, 32]
        h_clin = self.clin_mlp(clin_vec)              # [B, 32]
        
        # 2. Cross-Attention: Clinical elasticity modulates physical strain
        Q = self.query_proj(h_clin).unsqueeze(1)      # [B, 1, 64]
        K = self.key_proj(h_strain).unsqueeze(1)      # [B, 1, 64]
        V = self.val_proj(h_strain).unsqueeze(1)      # [B, 1, 64]
        
        attn = torch.sigmoid((Q * K) / 8.0)           # Elementwise compliance gating
        h_strain_modulated = (attn * V).squeeze(1)    # [B, 64]
        
        # 3. Multimodal Physical-Biological Representation [128-D]
        fused = torch.cat([h_strain_modulated, h_topo, h_clin], dim=1)
        
        logit = self.classifier(fused)
        reg = self.regressor(fused)
        return logit.squeeze(-1), reg.squeeze(-1)

# 4. 5-Fold Stratified Cross-Validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

biomech_oof_prob = np.zeros(len(merged_cohort))
biomech_oof_reg = np.zeros(len(merged_cohort))
clin_oof_prob = np.zeros(len(merged_cohort))
clin_oof_reg = np.zeros(len(merged_cohort))

print("\n--- Training BioMech-RetinaNet across 5 Stratified Folds ---")

class BioMechDataset(Dataset):
    def __init__(self, pids, strain_dict, topo_arr, clin_arr, y_arr, va_arr):
        self.pids = pids
        self.strain_dict = strain_dict
        self.topo_arr = topo_arr
        self.clin_arr = clin_arr
        self.y_arr = y_arr
        self.va_arr = va_arr
    def __len__(self):
        return len(self.pids)
    def __getitem__(self, idx):
        pid = self.pids[idx]
        strain = self.strain_dict[pid]
        topo = torch.tensor(self.topo_arr[idx], dtype=torch.float32)
        clin = torch.tensor(self.clin_arr[idx], dtype=torch.float32)
        y = torch.tensor(self.y_arr[idx], dtype=torch.float32)
        va = torch.tensor(self.va_arr[idx], dtype=torch.float32)
        return strain, topo, clin, y, va

for fold, (train_idx, val_idx) in enumerate(skf.split(valid_pids, y_all)):
    # Clinical comparison
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(clin_scaled[train_idx], y_all[train_idx])
    clin_oof_prob[val_idx] = lr.predict_proba(clin_scaled[val_idx])[:, 1]
    
    ridge = Ridge(alpha=10.0).fit(clin_scaled[train_idx], va12_all[train_idx])
    clin_oof_reg[val_idx] = ridge.predict(clin_scaled[val_idx])
    
    # BioMech-RetinaNet
    train_ds = BioMechDataset(valid_pids[train_idx], strain_maps, topo_scaled[train_idx], clin_scaled[train_idx], y_all[train_idx], va12_all[train_idx])
    val_ds = BioMechDataset(valid_pids[val_idx], strain_maps, topo_scaled[val_idx], clin_scaled[val_idx], y_all[val_idx], va12_all[val_idx])
    
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    
    model = BioMechRetinaNet(strain_dim=64, topo_dim=5, clin_dim=6).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-3)
    bce_fn = nn.BCEWithLogitsLoss()
    mse_fn = nn.MSELoss()
    
    epochs = 45
    for ep in range(epochs):
        model.train()
        for s_b, t_b, c_b, y_b, va_b in train_loader:
            s_b, t_b, c_b, y_b, va_b = s_b.to(device), t_b.to(device), c_b.to(device), y_b.to(device), va_b.to(device)
            optimizer.zero_grad()
            logit, reg = model(s_b, t_b, c_b)
            loss = bce_fn(logit, y_b) + 0.5 * mse_fn(reg, va_b / 100.0)
            loss.backward()
            optimizer.step()
            
    # Evaluation
    model.eval()
    val_probs = []
    val_regs = []
    with torch.no_grad():
        for s_b, t_b, c_b, y_b, va_b in val_loader:
            s_b, t_b, c_b = s_b.to(device), t_b.to(device), c_b.to(device)
            logit, reg = model(s_b, t_b, c_b)
            val_probs.extend(torch.sigmoid(logit).cpu().numpy().tolist())
            val_regs.extend((reg.cpu().numpy() * 100.0).tolist())
            
    biomech_oof_prob[val_idx] = val_probs
    biomech_oof_reg[val_idx] = val_regs

# 5. Benchmark Performance
auc_clin = roc_auc_score(y_all, clin_oof_prob)
auc_biomech = roc_auc_score(y_all, biomech_oof_prob)
brier_biomech = brier_score_loss(y_all, biomech_oof_prob)
acc_biomech = accuracy_score(y_all, (biomech_oof_prob >= 0.5).astype(int))

# Ensemble
p_ens = 0.50 * clin_oof_prob + 0.50 * biomech_oof_prob
auc_ens = roc_auc_score(y_all, p_ens)
brier_ens = brier_score_loss(y_all, p_ens)
acc_ens = accuracy_score(y_all, (p_ens >= 0.5).astype(int))

mae_clin = mean_absolute_error(va12_all, clin_oof_reg)
mae_biomech = mean_absolute_error(va12_all, biomech_oof_reg)
r2_biomech = r2_score(va12_all, biomech_oof_reg)

v_ens = 0.55 * clin_oof_reg + 0.45 * biomech_oof_reg
mae_ens = mean_absolute_error(va12_all, v_ens)
r2_ens = r2_score(va12_all, v_ens)

print("\n" + "="*65)
print("     BIOMECH-RETINANET: NOVEL MULTIMODAL BENCHMARK")
print("="*65)
print("A. DRIVING VISION (>= 70 Letters) CLASSIFICATION:")
print(f"  1. Pure Clinical Baseline       : AUC = {auc_clin:.3f} | Accuracy = {accuracy_score(y_all, (clin_oof_prob>=0.5).astype(int)):.1%}")
print(f"  2. BioMech-RetinaNet (Standalone): AUC = {auc_biomech:.3f} | Brier = {brier_biomech:.3f} | Accuracy = {acc_biomech:.1%}")
print(f"  3. Physics-Biology Ensemble      : AUC = {auc_ens:.3f} | Brier = {brier_ens:.3f} | Accuracy = {acc_ens:.1%}")

print("\nB. CONTINUOUS 12-MONTH VISUAL ACUITY REGRESSION:")
print(f"  1. Pure Clinical Baseline : MAE = {mae_clin:.2f} letters | R2 = {r2_score(va12_all, clin_oof_reg):.3f}")
print(f"  2. BioMech-RetinaNet      : MAE = {mae_biomech:.2f} letters | R2 = {r2_biomech:.3f}")
print(f"  3. Physics-Biology Fusion : MAE = {mae_ens:.2f} letters | R2 = {r2_ens:.3f}")

# Save results
out_df = pd.DataFrame({
    'Patient_ID': valid_pids,
    'True_Target_70': y_all,
    'True_VA_12mo': va12_all,
    'Prob_Clinical': clin_oof_prob,
    'Prob_BioMechRetinaNet': biomech_oof_prob,
    'Prob_PhysicsBiologyEnsemble': p_ens,
    'Pred_VA_Clinical': clin_oof_reg,
    'Pred_VA_BioMechRetinaNet': biomech_oof_reg,
    'Pred_VA_PhysicsBiologyEnsemble': v_ens
})
out_df.to_csv('/Users/sonali/Downloads/Dataset/biomech_retinanet_benchmark_results.csv', index=False)
print("\nSaved predictions to /Users/sonali/Downloads/Dataset/biomech_retinanet_benchmark_results.csv")

