"""
In-Domain Self-Supervised Retinal Learning (SimSiam SSL)
Pre-trains a ResNet-18 feature extractor on the local ophthalmic OCT scans
to learn invariant retinal layer representations without scanner speckle noise.
"""

import os
import random
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
from torchvision import transforms
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, mean_absolute_error, r2_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Using compute device: {device}")

# 1. Dataset & Two-Crop Augmentation for Self-Supervised Learning
class TwoCropTransform:
    def __init__(self, base_transform):
        self.base_transform = base_transform
    def __call__(self, x):
        return [self.base_transform(x), self.base_transform(x)]

ssl_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomAffine(degrees=10, translate=(0.05, 0.05), scale=(0.95, 1.05)),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

class OCTUnlabeledDataset(Dataset):
    def __init__(self, img_paths, transform):
        self.img_paths = img_paths
        self.transform = transform
    def __len__(self):
        return len(self.img_paths)
    def __getitem__(self, idx):
        path = self.img_paths[idx]
        img = Image.open(path).convert('RGB')
        return self.transform(img)

# Load all baseline and 3-month OCT scans
master_idx = pd.read_csv('/Users/sonali/Downloads/Dataset/master_oct_mask_index.csv')
valid_paths = [p for p in master_idx['OCT_Path'].dropna().unique() if os.path.exists(p)]
print(f"Total available OCT scans for in-domain SSL: {len(valid_paths)}")

ssl_dataset = OCTUnlabeledDataset(valid_paths, TwoCropTransform(ssl_transform))
ssl_loader = DataLoader(ssl_dataset, batch_size=32, shuffle=True, drop_last=True)

# 2. SimSiam Architecture
class SimSiam(nn.Module):
    def __init__(self, base_encoder=models.resnet18):
        super().__init__()
        self.encoder = base_encoder(weights=None) # Train from scratch or fine-tune
        prev_dim = self.encoder.fc.weight.shape[1]
        self.encoder.fc = nn.Identity() # 512-dim feature extractor
        
        # Projection MLP (512 -> 512 -> 512)
        self.projector = nn.Sequential(
            nn.Linear(prev_dim, prev_dim, bias=False),
            nn.BatchNorm1d(prev_dim),
            nn.ReLU(inplace=True),
            nn.Linear(prev_dim, prev_dim, bias=False),
            nn.BatchNorm1d(prev_dim),
            nn.ReLU(inplace=True),
            nn.Linear(prev_dim, prev_dim),
            nn.BatchNorm1d(prev_dim, affine=False)
        )
        
        # Predictor MLP (512 -> 128 -> 512)
        self.predictor = nn.Sequential(
            nn.Linear(prev_dim, 128, bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Linear(128, prev_dim)
        )
        
    def forward(self, x1, x2):
        z1 = self.projector(self.encoder(x1))
        z2 = self.projector(self.encoder(x2))
        
        p1 = self.predictor(z1)
        p2 = self.predictor(z2)
        return p1, p2, z1.detach(), z2.detach()

def sim_siam_loss(p, z):
    z = z.detach()
    p = F.normalize(p, dim=1)
    z = F.normalize(z, dim=1)
    return -(p * z).sum(dim=1).mean()

# 3. Pre-train In-Domain SSL
print("\n--- Training In-Domain Retinal SimSiam SSL ---")
model = SimSiam().to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9, weight_decay=1e-4)

epochs = 15
for ep in range(epochs):
    model.train()
    total_loss = 0.0
    for (x1, x2) in ssl_loader:
        x1, x2 = x1.to(device), x2.to(device)
        optimizer.zero_grad()
        p1, p2, z1, z2 = model(x1, x2)
        loss = 0.5 * sim_siam_loss(p1, z2) + 0.5 * sim_siam_loss(p2, z1)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    print(f"Epoch {ep+1:2d}/{epochs} | SimSiam Loss: {total_loss/len(ssl_loader):.4f}")

# Save in-domain SSL weights
torch.save(model.encoder.state_dict(), '/Users/sonali/Downloads/Dataset/indomain_retinal_ssl_encoder.pth')
print("Saved in-domain SSL encoder weights to /Users/sonali/Downloads/Dataset/indomain_retinal_ssl_encoder.pth")

# 4. Extract Embeddings for Primary Cohort
cohort = pd.read_csv('/Users/sonali/Downloads/Dataset/master_analytical_cohort.csv').dropna(subset=['VA_baseline', 'VA_12months'])
clin_cols = ['VA_baseline', 'age', 'sex', 'pseudophakic', 'mh_duration', 'mh_size']
cohort_clean = cohort.dropna(subset=clin_cols + ['target_final_70', 'VA_12months']).copy()
patient_ids = cohort_clean['Patient_ID'].unique()

encoder = model.encoder.eval()
patient_features = {}
base_scans = master_idx[master_idx['Timepoint'] == 'baseline']

print(f"\nExtracting in-domain SSL features for {len(patient_ids)} patients...")
with torch.no_grad():
    for pid in patient_ids:
        p_rows = base_scans[base_scans['Patient_ID'] == pid]
        p_embeds = []
        for _, srow in p_rows.iterrows():
            img_path = srow['OCT_Path']
            if os.path.exists(img_path):
                img = Image.open(img_path).convert('RGB')
                tensor = eval_transform(img).unsqueeze(0).to(device)
                feat = encoder(tensor) # [1, 512]
                p_embeds.append(feat.cpu().squeeze(0).numpy())
        if len(p_embeds) > 0:
            patient_features[pid] = np.mean(p_embeds, axis=0)

ssl_matrix = np.array([patient_features[pid] for pid in patient_ids])
print(f"Extracted feature matrix shape: {ssl_matrix.shape}")

# Save extracted in-domain embeddings
ssl_df = pd.DataFrame(ssl_matrix, columns=[f'SSL_dim_{i}' for i in range(512)])
ssl_df.insert(0, 'Patient_ID', patient_ids)
ssl_df.to_csv('/Users/sonali/Downloads/Dataset/indomain_ssl_oct_embeddings.csv', index=False)
print("Saved in-domain embeddings to /Users/sonali/Downloads/Dataset/indomain_ssl_oct_embeddings.csv")

# 5. 5-Fold Stratified Cross-Validation Benchmark
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_all = cohort_clean['target_final_70'].values
va12_all = cohort_clean['VA_12months'].values
clin_all = cohort_clean[clin_cols].values

scaler_c = StandardScaler()
clin_scaled = scaler_c.fit_transform(clin_all)

scaler_s = StandardScaler()
ssl_scaled = scaler_s.fit_transform(ssl_matrix)

# Load GNN predictions
gnn_res = pd.read_csv('/Users/sonali/Downloads/Dataset/advanced_cross_attention_gnn_results.csv')
p_gnn = gnn_res['Prob_CrossAttentionGNN'].values
v_gnn = gnn_res['Pred_VA_CrossAttentionGNN'].values

ssl_oof_prob = np.zeros(len(cohort_clean))
ssl_oof_reg = np.zeros(len(cohort_clean))
clin_oof_prob = np.zeros(len(cohort_clean))
clin_oof_reg = np.zeros(len(cohort_clean))

for fold, (tr, val) in enumerate(skf.split(patient_ids, y_all)):
    # Clinical
    lr_c = LogisticRegression(C=1.0, max_iter=1000).fit(clin_scaled[tr], y_all[tr])
    clin_oof_prob[val] = lr_c.predict_proba(clin_scaled[val])[:, 1]
    r_c = Ridge(alpha=10.0).fit(clin_scaled[tr], va12_all[tr])
    clin_oof_reg[val] = r_c.predict(clin_scaled[val])
    
    # In-Domain SSL Standalone
    lr_s = LogisticRegression(C=0.01, max_iter=1000).fit(ssl_scaled[tr], y_all[tr])
    ssl_oof_prob[val] = lr_s.predict_proba(ssl_scaled[val])[:, 1]
    r_s = Ridge(alpha=50.0).fit(ssl_scaled[tr], va12_all[tr])
    ssl_oof_reg[val] = r_s.predict(ssl_scaled[val])

# Evaluations
auc_clin = roc_auc_score(y_all, clin_oof_prob)
auc_ssl = roc_auc_score(y_all, ssl_oof_prob)

# Multimodal: Clinical + In-Domain SSL
p_clin_ssl = 0.65 * clin_oof_prob + 0.35 * ssl_oof_prob
auc_clin_ssl = roc_auc_score(y_all, p_clin_ssl)
brier_clin_ssl = brier_score_loss(y_all, p_clin_ssl)
acc_clin_ssl = accuracy_score(y_all, (p_clin_ssl >= 0.5).astype(int))

# Tri-Modal: Clinical + Cross-Attention GNN + In-Domain SSL!
p_tri = 0.50 * clin_oof_prob + 0.35 * p_gnn + 0.15 * ssl_oof_prob
auc_tri = roc_auc_score(y_all, p_tri)
brier_tri = brier_score_loss(y_all, p_tri)
acc_tri = accuracy_score(y_all, (p_tri >= 0.5).astype(int))

print("\n" + "="*65)
print("     IN-DOMAIN RETINAL SSL BENCHMARK RESULTS")
print("="*65)
print(f"1. Raw Image ImageNet CNN (ResNet-18) : AUC = 0.598 | Accuracy = 56.4%")
print(f"2. ImageNet Vision Transformer (DINOv2): AUC = 0.513 | Accuracy = 52.8%")
print(f"3. In-Domain Retinal SSL (Standalone) : AUC = {auc_ssl:.3f} | Accuracy = {accuracy_score(y_all, (ssl_oof_prob>=0.5).astype(int)):.1%}")
print(f"4. Pure Clinical Baseline             : AUC = {auc_clin:.3f} | Accuracy = {accuracy_score(y_all, (clin_oof_prob>=0.5).astype(int)):.1%}")
print(f"5. Clinical + In-Domain SSL           : AUC = {auc_clin_ssl:.3f} | Brier = {brier_clin_ssl:.3f} | Acc = {acc_clin_ssl:.1%}")
print(f"6. Tri-Modal (Clin + GNN + Retinal SSL): AUC = {auc_tri:.3f} | Brier = {brier_tri:.3f} | Acc = {acc_tri:.1%}")

# Continuous
mae_clin = mean_absolute_error(va12_all, clin_oof_reg)
mae_ssl = mean_absolute_error(va12_all, ssl_oof_reg)
v_tri = 0.60 * clin_oof_reg + 0.25 * v_gnn + 0.15 * ssl_oof_reg
mae_tri = mean_absolute_error(va12_all, v_tri)
r2_tri = r2_score(va12_all, v_tri)

print(f"\nContinuous Regression:")
print(f"  - Clinical MAE : {mae_clin:.2f} letters (R2 = {r2_score(va12_all, clin_oof_reg):.3f})")
print(f"  - SSL MAE      : {mae_ssl:.2f} letters (R2 = {r2_score(va12_all, ssl_oof_reg):.3f})")
print(f"  - Tri-Modal MAE: {mae_tri:.2f} letters (R2 = {r2_tri:.3f})")

# Save predictions
out_df = pd.DataFrame({
    'Patient_ID': patient_ids,
    'True_Target_70': y_all,
    'True_VA_12mo': va12_all,
    'Prob_Clinical': clin_oof_prob,
    'Prob_InDomain_SSL': ssl_oof_prob,
    'Prob_Clin_SSL': p_clin_ssl,
    'Prob_TriModal_SOTA': p_tri
})
out_df.to_csv('/Users/sonali/Downloads/Dataset/indomain_ssl_benchmark_results.csv', index=False)
print("\nSaved predictions to /Users/sonali/Downloads/Dataset/indomain_ssl_benchmark_results.csv")

