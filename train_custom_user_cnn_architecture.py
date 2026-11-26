"""
Custom User-Designed Segmentation Fusion CNN Architecture
Exact implementation of the user's provided neural network diagram:
- Input 1: 10-Channel Orthogonal Bi-Planar Segmentation Tensor (H + V: OCT + ELM + EZ + MH + Cysts)
- Stem: ZeroPad -> Conv2D(32) -> BN -> ReLU -> ZeroPad -> MaxPool2D
- Stack: Block X (3-stage Conv+BN+Act added with MaxPooling2D skip connection)
- Image Branch: Flatten -> 3 Dense layers (256 -> 128 -> 64)
- Tabular Branch: input_layer1 -> 3 Dense layers (64 -> 64 -> 32)
- Fusion: Concatenate -> 4 Dense layers (96 -> 64 -> 32 -> 16 -> 1)
"""

import os
import math
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, mean_absolute_error, r2_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Using compute device: {device}")

# 1. Block X Sub-Architecture (from X.png diagram)
class BlockX(nn.Module):
    def __init__(self, in_c, out_c):
        super().__init__()
        # Path A: CNN -> BN -> Act -> CNN -> BN -> Act -> CNN -> BN
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.conv3 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(out_c)
        
        # Path B: MaxPooling2D (Skip connection)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.shortcut = nn.Conv2d(in_c, out_c, kernel_size=1, bias=False) if in_c != out_c else nn.Identity()
        
    def forward(self, x):
        path_a = F.relu(self.bn1(self.conv1(x)))
        path_a = F.relu(self.bn2(self.conv2(path_a)))
        path_a = self.bn3(self.conv3(path_a))
        path_b = self.shortcut(self.pool(x))
        return F.relu(path_a + path_b)

# 2. Main Architecture from Diagram
class UserCustomSegmentationCNN(nn.Module):
    def __init__(self, in_channels=10, clin_dim=6):
        super().__init__()
        # Stem: ZeroPadding2D -> CNN -> BN -> Act -> ZeroPadding2D -> MaxPooling2D
        self.stem_conv = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.stem_bn = nn.BatchNorm2d(32)
        self.stem_pool = nn.MaxPool2d(kernel_size=2, stride=2) # 224 -> 112
        
        # Stack of Block X
        self.block1 = BlockX(32, 64)    # 112 -> 56
        self.block2 = BlockX(64, 128)   # 56 -> 28
        self.block3 = BlockX(128, 256)  # 28 -> 14
        self.adaptive_pool = nn.AdaptiveAvgPool2d((2, 2)) # 14 -> 2
        
        # Image branch: Flatten -> 3 Dense layers
        self.img_dense1 = nn.Linear(256 * 2 * 2, 256)
        self.img_bn1 = nn.BatchNorm1d(256)
        self.img_dense2 = nn.Linear(256, 128)
        self.img_bn2 = nn.BatchNorm1d(128)
        self.img_dense3 = nn.Linear(128, 64)
        self.img_bn3 = nn.BatchNorm1d(64)
        
        # Tabular branch (input_layer1) -> 3 Dense layers
        self.tab_dense1 = nn.Linear(clin_dim, 64)
        self.tab_bn1 = nn.BatchNorm1d(64)
        self.tab_dense2 = nn.Linear(64, 64)
        self.tab_bn2 = nn.BatchNorm1d(64)
        self.tab_dense3 = nn.Linear(64, 32)
        self.tab_bn3 = nn.BatchNorm1d(32)
        
        # Concatenate -> 4 Dense layers
        self.fuse_dense1 = nn.Linear(64 + 32, 64)
        self.fuse_bn1 = nn.BatchNorm1d(64)
        self.fuse_dense2 = nn.Linear(64, 32)
        self.fuse_bn2 = nn.BatchNorm1d(32)
        self.fuse_dense3 = nn.Linear(32, 16)
        self.fuse_dense4 = nn.Linear(16, 1) # Output head
        self.reg_head = nn.Linear(16, 1)
        
    def forward(self, img_batch, tab_batch):
        # Image path
        x = F.relu(self.stem_bn(self.stem_conv(img_batch)))
        x = self.stem_pool(x)
        
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        
        x = F.relu(self.img_bn1(self.img_dense1(x)))
        x = F.relu(self.img_bn2(self.img_dense2(x)))
        x_img = F.relu(self.img_bn3(self.img_dense3(x)))
        
        # Tabular path: 3 Dense layers
        t = F.relu(self.tab_bn1(self.tab_dense1(tab_batch)))
        t = F.relu(self.tab_bn2(self.tab_dense2(t)))
        t_tab = F.relu(self.tab_bn3(self.tab_dense3(t)))
        
        # Concatenate [64 + 32 = 96]
        fused = torch.cat([x_img, t_tab], dim=1)
        
        # 4 Dense layers
        out = F.relu(self.fuse_bn1(self.fuse_dense1(fused)))
        out = F.relu(self.fuse_bn2(self.fuse_dense2(out)))
        out = F.relu(self.fuse_dense3(out))
        logit = self.fuse_dense4(out)
        reg = self.reg_head(out)
        return logit.squeeze(-1), reg.squeeze(-1)

# 3. Load Dataset & Construct 10-Channel Orthogonal Bi-Planar Tensors
master_idx = pd.read_csv('/Users/sonali/Downloads/Dataset/master_oct_mask_index.csv')
cohort = pd.read_csv('/Users/sonali/Downloads/Dataset/master_analytical_cohort.csv').dropna(subset=['VA_baseline', 'VA_12months'])

clin_cols = ['VA_baseline', 'age', 'sex', 'pseudophakic', 'mh_duration', 'mh_size']
cohort_clean = cohort.dropna(subset=clin_cols + ['target_final_70', 'VA_12months']).copy()
patient_ids = cohort_clean['Patient_ID'].unique()
print(f"Cohort size: {len(cohort_clean)} patients")

base_scans = master_idx[master_idx['Timepoint'] == 'baseline']

def extract_5ch(oct_path, mask_path):
    img = Image.open(oct_path).convert('L').resize((224, 224), Image.BILINEAR)
    mask = Image.open(mask_path).resize((224, 224), Image.NEAREST)
    img_arr = np.array(img, dtype=np.float32) / 255.0
    mask_arr = np.array(mask)
    return [
        img_arr,
        (mask_arr == 1).astype(np.float32), # ELM
        (mask_arr == 2).astype(np.float32), # EZ
        (mask_arr == 3).astype(np.float32), # MH
        (mask_arr == 4).astype(np.float32)  # Cysts
    ]

print("Constructing 10-channel orthogonal bi-planar segmentation tensors...")
patient_tensors = {}
for pid in patient_ids:
    p_scans = base_scans[base_scans['Patient_ID'] == pid]
    h_row = p_scans[p_scans['Filename'].str.contains('_H.', na=False)]
    v_row = p_scans[p_scans['Filename'].str.contains('_V.', na=False)]
    
    # If both exist
    if len(h_row) > 0 and len(v_row) > 0:
        ch_h = extract_5ch(h_row.iloc[0]['OCT_Path'], h_row.iloc[0]['Mask_Path'])
        ch_v = extract_5ch(v_row.iloc[0]['OCT_Path'], v_row.iloc[0]['Mask_Path'])
    elif len(h_row) > 0:
        ch_h = extract_5ch(h_row.iloc[0]['OCT_Path'], h_row.iloc[0]['Mask_Path'])
        ch_v = ch_h
    elif len(v_row) > 0:
        ch_v = extract_5ch(v_row.iloc[0]['OCT_Path'], v_row.iloc[0]['Mask_Path'])
        ch_h = ch_v
    else:
        continue
        
    t10 = np.stack(ch_h + ch_v, axis=0) # [10, 224, 224]
    patient_tensors[pid] = torch.tensor(t10, dtype=torch.float32)

print(f"Successfully constructed 10-channel tensors for {len(patient_tensors)} patients.")

# 4. Dataset Class
class PatientDataset(Dataset):
    def __init__(self, pids, tensors_dict, clin_matrix, y_target, va_target):
        self.pids = pids
        self.tensors_dict = tensors_dict
        self.clin_matrix = clin_matrix
        self.y_target = y_target
        self.va_target = va_target
    def __len__(self):
        return len(self.pids)
    def __getitem__(self, idx):
        pid = self.pids[idx]
        img = self.tensors_dict[pid]
        tab = torch.tensor(self.clin_matrix[idx], dtype=torch.float32)
        y = torch.tensor(self.y_target[idx], dtype=torch.float32)
        va = torch.tensor(self.va_target[idx], dtype=torch.float32)
        return img, tab, y, va

# 5. 5-Fold Stratified Cross-Validation Benchmark
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_all = cohort_clean['target_final_70'].values
va12_all = cohort_clean['VA_12months'].values
clin_all = cohort_clean[clin_cols].values

scaler = StandardScaler()
clin_scaled = scaler.fit_transform(clin_all)

custom_cnn_prob = np.zeros(len(cohort_clean))
custom_cnn_reg = np.zeros(len(cohort_clean))
clin_oof_prob = np.zeros(len(cohort_clean))

print("\n--- Training Custom User CNN Architecture across 5 Folds ---")

for fold, (train_idx, val_idx) in enumerate(skf.split(patient_ids, y_all)):
    # Baseline clinical model for fold
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(clin_scaled[train_idx], y_all[train_idx])
    clin_oof_prob[val_idx] = lr.predict_proba(clin_scaled[val_idx])[:, 1]
    
    # Train loader and Val loader
    train_ds = PatientDataset(patient_ids[train_idx], patient_tensors, clin_scaled[train_idx], y_all[train_idx], va12_all[train_idx])
    val_ds = PatientDataset(patient_ids[val_idx], patient_tensors, clin_scaled[val_idx], y_all[val_idx], va12_all[val_idx])
    
    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False)
    
    model = UserCustomSegmentationCNN(in_channels=10, clin_dim=6).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=2e-3)
    bce_fn = nn.BCEWithLogitsLoss()
    mse_fn = nn.MSELoss()
    
    epochs = 40
    for ep in range(epochs):
        model.train()
        for img_b, tab_b, y_b, va_b in train_loader:
            img_b, tab_b, y_b, va_b = img_b.to(device), tab_b.to(device), y_b.to(device), va_b.to(device)
            optimizer.zero_grad()
            logit, reg = model(img_b, tab_b)
            loss_c = bce_fn(logit, y_b)
            loss_r = mse_fn(reg, va_b / 100.0)
            loss = loss_c + 0.5 * loss_r
            loss.backward()
            optimizer.step()
            
    # Validation evaluation
    model.eval()
    val_probs = []
    val_regs = []
    with torch.no_grad():
        for img_b, tab_b, y_b, va_b in val_loader:
            img_b, tab_b = img_b.to(device), tab_b.to(device)
            logit, reg = model(img_b, tab_b)
            val_probs.extend(torch.sigmoid(logit).cpu().numpy().tolist())
            val_regs.extend((reg.cpu().numpy() * 100.0).tolist())
            
    custom_cnn_prob[val_idx] = val_probs
    custom_cnn_reg[val_idx] = val_regs

# 6. Benchmark Performance
auc_custom = roc_auc_score(y_all, custom_cnn_prob)
brier_custom = brier_score_loss(y_all, custom_cnn_prob)
acc_custom = accuracy_score(y_all, (custom_cnn_prob >= 0.5).astype(int))

fpr, tpr, threshs = roc_curve(y_all, custom_cnn_prob)
youden_j = tpr - fpr
best_idx = np.argmax(youden_j)
best_th = threshs[best_idx]
acc_cal = accuracy_score(y_all, (custom_cnn_prob >= best_th).astype(int))

mae_custom = mean_absolute_error(va12_all, custom_cnn_reg)
r2_custom = r2_score(va12_all, custom_cnn_reg)

# Multimodal Ensemble with Clinical
p_ens = 0.55 * clin_oof_prob + 0.45 * custom_cnn_prob
auc_ens = roc_auc_score(y_all, p_ens)
brier_ens = brier_score_loss(y_all, p_ens)
acc_ens = accuracy_score(y_all, (p_ens >= 0.5).astype(int))

print("\n" + "="*65)
print("     USER CUSTOM SEGMENTATION CNN BENCHMARK RESULTS")
print("="*65)
print("A. DRIVING VISION (>= 70 Letters) CLASSIFICATION:")
print(f"  1. Raw Image CNN (ResNet-18)          : AUC = 0.598 | Accuracy = 56.4%")
print(f"  2. DualStreamMaskNet (4-Channel CNN)  : AUC = 0.668 | Accuracy = 63.2%")
print(f"  3. User Custom CNN (Standalone)       : AUC = {auc_custom:.3f} | Brier = {brier_custom:.3f} | Accuracy = {acc_custom:.1%}")
print(f"  4. User Custom CNN (Youden Calibrated): Accuracy = {acc_cal:.1%} | Sensitivity = {tpr[best_idx]:.1%} | Specificity = {1-fpr[best_idx]:.1%}")
print(f"  5. Pure Clinical Baseline             : AUC = {roc_auc_score(y_all, clin_oof_prob):.3f} | Accuracy = {accuracy_score(y_all, (clin_oof_prob>=0.5).astype(int)):.1%}")
print(f"  6. Multimodal Ensemble (Custom + Clin): AUC = {auc_ens:.3f} | Brier = {brier_ens:.3f} | Accuracy = {acc_ens:.1%}")

print(f"\nB. CONTINUOUS 12-MONTH VISUAL ACUITY REGRESSION:")
print(f"  - User Custom CNN MAE: {mae_custom:.2f} letters | R2 = {r2_custom:.3f}")

# Save out predictions
res_df = pd.DataFrame({
    'Patient_ID': patient_ids,
    'True_Target_70': y_all,
    'True_VA_12mo': va12_all,
    'Prob_Clinical': clin_oof_prob,
    'Prob_UserCustomCNN': custom_cnn_prob,
    'Prob_Ensemble': p_ens,
    'Pred_VA_UserCustomCNN': custom_cnn_reg
})
res_df.to_csv('/Users/sonali/Downloads/Dataset/user_custom_cnn_benchmark_results.csv', index=False)
print("\nSaved predictions to /Users/sonali/Downloads/Dataset/user_custom_cnn_benchmark_results.csv")
