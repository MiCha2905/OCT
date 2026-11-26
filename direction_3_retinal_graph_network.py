"""
Direction 3: Biomechanical Retinal Graph Networks (RetinaGNN)
for Full-Thickness Macular Hole Surgical Outcome Prediction

Converts segmented OCT scans into topological anatomical tissue graphs,
models biomechanical tissue coupling with Graph Convolutional Networks,
and benchmarks against clinical models and raw CNNs.
"""

import os
import math
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from scipy.stats import pearsonr, spearmanr, ttest_ind
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, mean_absolute_error, r2_score
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

# Device configuration (Apple Silicon MPS or CPU)
device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Using compute device: {device}")

# 1. Load Master Cohort and Mask Indices
master_idx = pd.read_csv('/Users/sonali/Downloads/Dataset/master_oct_mask_index.csv')
cohort = pd.read_csv('/Users/sonali/Downloads/Dataset/master_analytical_cohort.csv').dropna(subset=['VA_baseline', 'VA_12months'])
kinetics = pd.read_csv('/Users/sonali/Downloads/Dataset/patient_recovery_kinetics.csv')

# Clinical features
clin_cols = ['VA_baseline', 'age', 'sex', 'pseudophakic', 'mh_duration', 'mh_size']
cohort_clean = cohort.dropna(subset=clin_cols + ['target_final_70', 'VA_12months']).copy()
patient_ids = cohort_clean['Patient_ID'].unique()
print(f"Cohort size: {len(cohort_clean)} patients")

# 2. Extract Graph Representations for all baseline scans
classes = [
    (1, 'ELM'),
    (2, 'EZ'),
    (3, 'MH'),
    (4, 'Cysts'),
    (7, 'VMT'),
    (9, 'ERM'),
    (12, 'RPE')
]
class_to_idx = {cname: i for i, (cid, cname) in enumerate(classes)}
num_classes = len(classes)

def extract_graph_from_mask(mask_path):
    mask = np.array(Image.open(mask_path))
    H, W = mask.shape
    nodes = []
    
    for cid, cname in classes:
        bin_map = (mask == cid).astype(np.uint8)
        if bin_map.sum() == 0:
            continue
        labeled, num_comps = ndimage.label(bin_map)
        for c_idx in range(1, num_comps + 1):
            comp = (labeled == c_idx)
            area = float(comp.sum())
            if area < 15:
                continue
            y_idx, x_idx = np.where(comp)
            cx = float(x_idx.mean())
            cy = float(y_idx.mean())
            w = float(x_idx.max() - x_idx.min() + 1)
            h = float(y_idx.max() - y_idx.min() + 1)
            
            nodes.append({
                'id': len(nodes),
                'class_name': cname,
                'class_idx': class_to_idx[cname],
                'cx': cx, 'cy': cy,
                'norm_cx': cx / W,
                'norm_cy': cy / H,
                'norm_area': math.log1p(area) / 10.0,
                'norm_w': w / W,
                'norm_h': h / H,
                'aspect_ratio': min(w / (h + 1e-3), 20.0) / 10.0
            })
            
    num_nodes = len(nodes)
    if num_nodes == 0:
        return None, None
        
    # Build node feature matrix X [num_nodes, 13]
    X = np.zeros((num_nodes, num_classes + 6), dtype=np.float32)
    for i, n in enumerate(nodes):
        X[i, n['class_idx']] = 1.0  # One-hot class (7 dims)
        X[i, num_classes] = n['norm_cx']
        X[i, num_classes + 1] = n['norm_cy']
        X[i, num_classes + 2] = n['norm_area']
        X[i, num_classes + 3] = n['norm_w']
        X[i, num_classes + 4] = n['norm_h']
        X[i, num_classes + 5] = n['aspect_ratio']
        
    # Build Adjacency Matrix A [num_nodes, num_nodes]
    adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            n1, n2 = nodes[i], nodes[j]
            dx = abs(n1['cx'] - n2['cx'])
            dy = abs(n1['cy'] - n2['cy'])
            dist = math.sqrt(dx**2 + dy**2)
            
            # Biomechanical rules
            if dist < 120.0:  # Spatial neighborhood
                adj[i, j] = adj[j, i] = 1.0
            elif dx < 50.0 and dy < 80.0:  # Vertical column coupling
                adj[i, j] = adj[j, i] = 1.0
            elif n1['class_name'] == 'EZ' and n2['class_name'] == 'EZ':  # Surviving photoreceptor bridge
                adj[i, j] = adj[j, i] = 1.0
            elif n1['class_name'] == 'ELM' and n2['class_name'] == 'ELM':  # ELM bridge
                adj[i, j] = adj[j, i] = 1.0
            elif (n1['class_name'] == 'MH' or n2['class_name'] == 'MH') and dist < 250.0:
                adj[i, j] = adj[j, i] = 1.0
                
    # Renormalization trick: A_hat = D^{-1/2} (A + I) D^{-1/2}
    adj_tilde = adj + np.eye(num_nodes, dtype=np.float32)
    degrees = adj_tilde.sum(axis=1)
    deg_inv_sqrt = np.power(degrees, -0.5)
    deg_inv_sqrt[np.isinf(deg_inv_sqrt)] = 0.0
    D_mat = np.diag(deg_inv_sqrt)
    adj_norm = D_mat @ adj_tilde @ D_mat
    
    return torch.tensor(X, dtype=torch.float32), torch.tensor(adj_norm, dtype=torch.float32)

# Precompute patient graphs
base_masks = master_idx[master_idx['Timepoint'] == 'baseline']
patient_graphs = {}
print("Building baseline graphs for cohort...")
for pid in patient_ids:
    p_scans = base_masks[base_masks['Patient_ID'] == pid]
    p_graph_list = []
    for _, srow in p_scans.iterrows():
        X, A_norm = extract_graph_from_mask(srow['Mask_Path'])
        if X is not None:
            p_graph_list.append((X, A_norm))
    if len(p_graph_list) > 0:
        patient_graphs[pid] = p_graph_list

print(f"Successfully constructed graphs for {len(patient_graphs)} patients.")

# 3. Define Graph Neural Network Architecture (RetinaGNN)
class GraphConvLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_features))
        
    def forward(self, X, A_norm):
        # A_norm [N, N], X [N, F]
        AX = torch.mm(A_norm, X)
        out = self.linear(AX) + self.bias
        return F.leaky_relu(out, negative_slope=0.1)

class RetinaGNN(nn.Module):
    def __init__(self, node_dim=13, hidden_dim=32, clin_dim=6):
        super().__init__()
        self.gconv1 = GraphConvLayer(node_dim, hidden_dim)
        self.gconv2 = GraphConvLayer(hidden_dim, hidden_dim)
        self.gconv3 = GraphConvLayer(hidden_dim, hidden_dim)
        
        # Readout representation is [mean_pool, max_pool] -> 2 * hidden_dim
        graph_embed_dim = 2 * hidden_dim
        
        # Clinical MLP
        self.clin_mlp = nn.Sequential(
            nn.Linear(clin_dim, 16),
            nn.LeakyReLU(0.1),
            nn.Linear(16, 16),
            nn.LeakyReLU(0.1)
        )
        
        # Multimodal fusion
        fusion_dim = graph_embed_dim + 16
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 32),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
        
        self.regressor = nn.Sequential(
            nn.Linear(fusion_dim, 32),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.2),
            nn.Linear(32, 1)
        )
        
    def encode_graph(self, X, A_norm):
        h1 = self.gconv1(X, A_norm)
        h2 = self.gconv2(h1, A_norm)
        h3 = self.gconv3(h2, A_norm) + h1  # Residual connection
        
        # Global graph readout
        mean_pool = h3.mean(dim=0)
        max_pool = h3.max(dim=0)[0]
        return torch.cat([mean_pool, max_pool], dim=0)

    def forward(self, patient_scans, clin_tensor):
        # Pool graph embeddings across available scans (H and V)
        embeds = []
        for X, A in patient_scans:
            embeds.append(self.encode_graph(X, A))
        h_graph = torch.stack(embeds).mean(dim=0)
        
        h_clin = self.clin_mlp(clin_tensor)
        fused = torch.cat([h_graph, h_clin], dim=0).unsqueeze(0)
        
        logit = self.classifier(fused)
        reg = self.regressor(fused)
        return logit.squeeze(), reg.squeeze()

# 4. Rigorous 5-Fold Stratified Cross-Validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_all = cohort_clean['target_final_70'].values
va12_all = cohort_clean['VA_12months'].values
clin_all = cohort_clean[clin_cols].values

# Clinical Standardizer
scaler = StandardScaler()
clin_scaled = scaler.fit_transform(clin_all)

# Results storage
gnn_oof_preds_prob = np.zeros(len(cohort_clean))
gnn_oof_preds_reg = np.zeros(len(cohort_clean))
clin_oof_preds_prob = np.zeros(len(cohort_clean))
clin_oof_preds_reg = np.zeros(len(cohort_clean))
topo_rf_oof_prob = np.zeros(len(cohort_clean))

# Load topological features for baseline benchmark
topo_df = pd.read_csv('/Users/sonali/Downloads/Dataset/retinal_graph_features.csv')
merged_topo = cohort_clean.merge(topo_df, on='Patient_ID', how='inner')
topo_cols = ['Graph_Nodes', 'Graph_Edges', 'Graph_Density', 'EZ_Defect_Span_px', 'Algebraic_Connectivity']
topo_all = merged_topo[topo_cols].fillna(0).values

print("\nRunning 5-Fold Stratified Patient-Level Cross-Validation...")

for fold, (train_idx, val_idx) in enumerate(skf.split(patient_ids, y_all)):
    # 4A. Train Clinical Baseline Model
    lr = LogisticRegression(C=1.0, max_iter=1000)
    lr.fit(clin_scaled[train_idx], y_all[train_idx])
    clin_oof_preds_prob[val_idx] = lr.predict_proba(clin_scaled[val_idx])[:, 1]
    
    ridge = Ridge(alpha=1.0)
    ridge.fit(clin_scaled[train_idx], va12_all[train_idx])
    clin_oof_preds_reg[val_idx] = ridge.predict(clin_scaled[val_idx])
    
    # 4B. Train Classical Graph Topology + Clinical Random Forest
    combo_feat = np.hstack([clin_scaled, topo_all])
    rf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
    rf.fit(combo_feat[train_idx], y_all[train_idx])
    topo_rf_oof_prob[val_idx] = rf.predict_proba(combo_feat[val_idx])[:, 1]
    
    # 4C. Train RetinaGNN
    model = RetinaGNN(node_dim=13, hidden_dim=32, clin_dim=6).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=1e-3)
    bce_loss_fn = nn.BCEWithLogitsLoss()
    mse_loss_fn = nn.MSELoss()
    
    # Prepare training samples
    train_data = []
    for i in train_idx:
        pid = patient_ids[i]
        scans = [(x.to(device), a.to(device)) for x, a in patient_graphs[pid]]
        clin_t = torch.tensor(clin_scaled[i], dtype=torch.float32).to(device)
        y_t = torch.tensor(float(y_all[i]), dtype=torch.float32).to(device)
        v_t = torch.tensor(float(va12_all[i]), dtype=torch.float32).to(device)
        train_data.append((scans, clin_t, y_t, v_t))
        
    val_data = []
    for i in val_idx:
        pid = patient_ids[i]
        scans = [(x.to(device), a.to(device)) for x, a in patient_graphs[pid]]
        clin_t = torch.tensor(clin_scaled[i], dtype=torch.float32).to(device)
        val_data.append((i, scans, clin_t))
        
    # Epoch training loop
    model.train()
    epochs = 40
    for ep in range(epochs):
        np.random.shuffle(train_data)
        for scans, clin_t, y_t, v_t in train_data:
            optimizer.zero_grad()
            logit, reg = model(scans, clin_t)
            loss_c = bce_loss_fn(logit, y_t)
            loss_r = mse_loss_fn(reg, v_t / 100.0)  # normalized scale
            loss = loss_c + 0.5 * loss_r
            loss.backward()
            optimizer.step()
            
    # Evaluation on validation fold
    model.eval()
    with torch.no_grad():
        for i_val, scans, clin_t in val_data:
            logit, reg = model(scans, clin_t)
            prob = torch.sigmoid(logit).cpu().item()
            pred_va = (reg.cpu().item()) * 100.0
            gnn_oof_preds_prob[i_val] = prob
            gnn_oof_preds_reg[i_val] = pred_va

# 5. Evaluate and Compare All Models
print("\n" + "="*60)
print("             DIRECTION 3 BENCHMARK RESULTS")
print("="*60)

# Binary Classification: Target 70 (Driving Vision >= 70 letters)
auc_clin = roc_auc_score(y_all, clin_oof_preds_prob)
brier_clin = brier_score_loss(y_all, clin_oof_preds_prob)
acc_clin = accuracy_score(y_all, (clin_oof_preds_prob >= 0.5).astype(int))

auc_topo_rf = roc_auc_score(y_all, topo_rf_oof_prob)
brier_topo_rf = brier_score_loss(y_all, topo_rf_oof_prob)
acc_topo_rf = accuracy_score(y_all, (topo_rf_oof_prob >= 0.5).astype(int))

auc_gnn = roc_auc_score(y_all, gnn_oof_preds_prob)
brier_gnn = brier_score_loss(y_all, gnn_oof_preds_prob)
acc_gnn = accuracy_score(y_all, (gnn_oof_preds_prob >= 0.5).astype(int))

print("A. DRIVING VISION (>= 70 Letters) CLASSIFICATION:")
print(f"  1. Pure Clinical Baseline  : AUC = {auc_clin:.3f} | Brier = {brier_clin:.3f} | Accuracy = {acc_clin:.1%}")
print(f"  2. Graph Topology + RF     : AUC = {auc_topo_rf:.3f} | Brier = {brier_topo_rf:.3f} | Accuracy = {acc_topo_rf:.1%}")
print(f"  3. RetinaGNN (Biomechanical): AUC = {auc_gnn:.3f} | Brier = {brier_gnn:.3f} | Accuracy = {acc_gnn:.1%}")

# Continuous Visual Acuity Regression
mae_clin = mean_absolute_error(va12_all, clin_oof_preds_reg)
r2_clin = r2_score(va12_all, clin_oof_preds_reg)

mae_gnn = mean_absolute_error(va12_all, gnn_oof_preds_reg)
r2_gnn = r2_score(va12_all, gnn_oof_preds_reg)

print("\nB. CONTINUOUS 12-MONTH VISUAL ACUITY REGRESSION:")
print(f"  1. Pure Clinical Baseline  : MAE = {mae_clin:.2f} letters | R2 = {r2_clin:.3f}")
print(f"  2. RetinaGNN (Biomechanical): MAE = {mae_gnn:.2f} letters | R2 = {r2_gnn:.3f}")

# Save out predictions
results_df = pd.DataFrame({
    'Patient_ID': patient_ids,
    'True_Target_70': y_all,
    'True_VA_12mo': va12_all,
    'Prob_Clinical': clin_oof_preds_prob,
    'Prob_GraphTopology_RF': topo_rf_oof_prob,
    'Prob_RetinaGNN': gnn_oof_preds_prob,
    'Pred_VA_Clinical': clin_oof_preds_reg,
    'Pred_VA_RetinaGNN': gnn_oof_preds_reg
})
results_df.to_csv('/Users/sonali/Downloads/Dataset/retina_gnn_benchmark_results.csv', index=False)
print("\nSaved cross-validation predictions to: /Users/sonali/Downloads/Dataset/retina_gnn_benchmark_results.csv")
