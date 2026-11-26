"""
Advanced Retina Cross-Attention GNN with Foveal Dip Centering
& Multi-View Orthogonal Interaction
"""

import math
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, brier_score_loss, mean_absolute_error, r2_score, roc_curve
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
import torch
import torch.nn as nn
import torch.nn.functional as F

device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Using compute device: {device}")

# 1. Load Cohort
master_idx = pd.read_csv('/Users/sonali/Downloads/Dataset/master_oct_mask_index.csv')
cohort = pd.read_csv('/Users/sonali/Downloads/Dataset/master_analytical_cohort.csv').dropna(subset=['VA_baseline', 'VA_12months'])

clin_cols = ['VA_baseline', 'age', 'sex', 'pseudophakic', 'mh_duration', 'mh_size']
cohort_clean = cohort.dropna(subset=clin_cols + ['target_final_70', 'VA_12months']).copy()
patient_ids = cohort_clean['Patient_ID'].unique()
print(f"Cohort size: {len(cohort_clean)} patients")

# 2. Extract Foveal-Centered Graphs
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

def extract_foveal_centered_graph(mask_path):
    mask = np.array(Image.open(mask_path))
    H, W = mask.shape
    
    # Locate foveal center from Macular Hole (Class 3)
    mh_y, mh_x = np.where(mask == 3)
    if len(mh_x) > 0:
        fovea_x = float(mh_x.mean())
        fovea_y = float(mh_y.mean())
    else:
        fovea_x = W / 2.0
        fovea_y = H / 2.0
        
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
            
            # Foveal-relative centered coordinates
            rel_dx = (cx - fovea_x) / W
            rel_dy = (cy - fovea_y) / H
            rel_r = math.sqrt(rel_dx**2 + rel_dy**2)
            
            nodes.append({
                'id': len(nodes),
                'class_name': cname,
                'class_idx': class_to_idx[cname],
                'cx': cx, 'cy': cy,
                'rel_dx': rel_dx,
                'rel_dy': rel_dy,
                'rel_r': rel_r,
                'norm_area': math.log1p(area) / 10.0,
                'norm_w': w / W,
                'norm_h': h / H,
                'aspect_ratio': min(w / (h + 1e-3), 20.0) / 10.0
            })
            
    num_nodes = len(nodes)
    if num_nodes == 0:
        return None, None
        
    # Feature matrix X [num_nodes, 14]
    # One-hot (7) + rel_dx, rel_dy, rel_r, norm_area, norm_w, norm_h, aspect_ratio (7)
    node_feat_dim = num_classes + 7
    X = np.zeros((num_nodes, node_feat_dim), dtype=np.float32)
    for i, n in enumerate(nodes):
        X[i, n['class_idx']] = 1.0
        X[i, num_classes] = n['rel_dx']
        X[i, num_classes + 1] = n['rel_dy']
        X[i, num_classes + 2] = n['rel_r']
        X[i, num_classes + 3] = n['norm_area']
        X[i, num_classes + 4] = n['norm_w']
        X[i, num_classes + 5] = n['norm_h']
        X[i, num_classes + 6] = n['aspect_ratio']
        
    # Adjacency matrix
    adj = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    for i in range(num_nodes):
        for j in range(i + 1, num_nodes):
            n1, n2 = nodes[i], nodes[j]
            dx = abs(n1['cx'] - n2['cx'])
            dy = abs(n1['cy'] - n2['cy'])
            dist = math.sqrt(dx**2 + dy**2)
            
            if dist < 120.0:
                adj[i, j] = adj[j, i] = 1.0
            elif dx < 50.0 and dy < 80.0:
                adj[i, j] = adj[j, i] = 1.0
            elif n1['class_name'] == 'EZ' and n2['class_name'] == 'EZ':
                adj[i, j] = adj[j, i] = 1.0
            elif n1['class_name'] == 'ELM' and n2['class_name'] == 'ELM':
                adj[i, j] = adj[j, i] = 1.0
            elif (n1['class_name'] == 'MH' or n2['class_name'] == 'MH') and dist < 250.0:
                adj[i, j] = adj[j, i] = 1.0
                
    # Renormalization
    adj_tilde = adj + np.eye(num_nodes, dtype=np.float32)
    degrees = adj_tilde.sum(axis=1)
    deg_inv_sqrt = np.power(degrees, -0.5)
    deg_inv_sqrt = np.nan_to_num(deg_inv_sqrt, nan=0.0, posinf=0.0, neginf=0.0)
    D_mat = np.diag(deg_inv_sqrt)
    adj_norm = D_mat @ adj_tilde @ D_mat
    
    return torch.tensor(X, dtype=torch.float32), torch.tensor(adj_norm, dtype=torch.float32)

# Build baseline graphs
base_masks = master_idx[master_idx['Timepoint'] == 'baseline']
patient_graphs = {}
print("Building foveal-centered graphs for cohort...")
for pid in patient_ids:
    p_scans = base_masks[base_masks['Patient_ID'] == pid]
    scans_dict = {}
    for _, srow in p_scans.iterrows():
        orient = 'H' if '_H.' in srow['Filename'] else 'V'
        X, A = extract_foveal_centered_graph(srow['Mask_Path'])
        if X is not None:
            scans_dict[orient] = (X, A)
    if len(scans_dict) > 0:
        patient_graphs[pid] = scans_dict

print(f"Built graphs for {len(patient_graphs)} patients.")

# 3. Model Architecture: Cross-Attention RetinaGNN
class GraphConvLayer(nn.Module):
    def __init__(self, in_feat, out_feat):
        super().__init__()
        self.linear = nn.Linear(in_feat, out_feat, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_feat))
        
    def forward(self, X, A_norm):
        AX = torch.mm(A_norm, X)
        out = self.linear(AX) + self.bias
        return F.leaky_relu(out, negative_slope=0.1)

class RetinaCrossAttentionGNN(nn.Module):
    def __init__(self, node_dim=14, hidden_dim=32, clin_dim=6):
        super().__init__()
        self.gconv1 = GraphConvLayer(node_dim, hidden_dim)
        self.gconv2 = GraphConvLayer(hidden_dim, hidden_dim)
        self.gconv3 = GraphConvLayer(hidden_dim, hidden_dim)
        
        # Clinical Encoder
        self.clin_encoder = nn.Sequential(
            nn.Linear(clin_dim, 32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, hidden_dim)
        )
        
        # Cross-Attention Layer: Clinical Query attends to Node Keys/Values
        self.query_proj = nn.Linear(hidden_dim, hidden_dim)
        self.key_proj = nn.Linear(hidden_dim, hidden_dim)
        self.val_proj = nn.Linear(hidden_dim, hidden_dim)
        
        # Bilinear multi-view projector (H, V, H*V)
        # Dimensions: graph_readout(32*2) + cross_attended(32) + clin(32) = 128
        fusion_dim = (2 * hidden_dim) + hidden_dim + hidden_dim
        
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
        
    def encode_nodes(self, X, A_norm):
        h1 = self.gconv1(X, A_norm)
        h2 = self.gconv2(h1, A_norm)
        h3 = self.gconv3(h2, A_norm) + h1
        return h3  # [num_nodes, hidden_dim]

    def forward(self, scans_dict, clin_tensor):
        # 1. Encode all scans
        node_embeds_list = []
        for orient, (X, A) in scans_dict.items():
            node_embeds_list.append(self.encode_nodes(X, A))
            
        all_nodes = torch.cat(node_embeds_list, dim=0) # [total_nodes, hidden_dim]
        
        # Global graph pool
        mean_g = all_nodes.mean(dim=0)
        max_g = all_nodes.max(dim=0)[0]
        h_graph = torch.cat([mean_g, max_g], dim=0) # [64]
        
        # 2. Encode Clinical Features
        h_clin = self.clin_encoder(clin_tensor) # [32]
        
        # 3. Cross-Attention: Clinical attends to Retinal Nodes
        # Q [1, 32], K [total_nodes, 32], V [total_nodes, 32]
        Q = self.query_proj(h_clin).unsqueeze(0)
        K = self.key_proj(all_nodes)
        V = self.val_proj(all_nodes)
        
        d_k = Q.size(-1)
        scores = torch.mm(Q, K.t()) / math.sqrt(d_k)
        attn_weights = F.softmax(scores, dim=-1)
        context = torch.mm(attn_weights, V).squeeze(0) # [32]
        
        # 4. Fused Multimodal Representation [64 + 32 + 32 = 128]
        fused = torch.cat([h_graph, context, h_clin], dim=0).unsqueeze(0)
        
        logit = self.classifier(fused)
        reg = self.regressor(fused)
        return logit.squeeze(), reg.squeeze()

# 4. 5-Fold Stratified Cross-Validation
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
y_all = cohort_clean['target_final_70'].values
va12_all = cohort_clean['VA_12months'].values
clin_all = cohort_clean[clin_cols].values

scaler = StandardScaler()
clin_scaled = scaler.fit_transform(clin_all)

gnn_oof_prob = np.zeros(len(cohort_clean))
gnn_oof_reg = np.zeros(len(cohort_clean))
clin_oof_prob = np.zeros(len(cohort_clean))
clin_oof_reg = np.zeros(len(cohort_clean))

print("\nTraining Advanced Cross-Attention RetinaGNN across 5 folds...")

for fold, (train_idx, val_idx) in enumerate(skf.split(patient_ids, y_all)):
    # Clinical benchmark
    lr = LogisticRegression(C=1.0, max_iter=1000).fit(clin_scaled[train_idx], y_all[train_idx])
    clin_oof_prob[val_idx] = lr.predict_proba(clin_scaled[val_idx])[:, 1]
    
    ridge = Ridge(alpha=10.0).fit(clin_scaled[train_idx], va12_all[train_idx])
    clin_oof_reg[val_idx] = ridge.predict(clin_scaled[val_idx])
    
    # Train Cross-Attention RetinaGNN
    model = RetinaCrossAttentionGNN(node_dim=14, hidden_dim=32, clin_dim=6).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=2e-3)
    bce_fn = nn.BCEWithLogitsLoss()
    mse_fn = nn.MSELoss()
    
    train_data = []
    for i in train_idx:
        pid = patient_ids[i]
        s_dict = {o: (x.to(device), a.to(device)) for o, (x, a) in patient_graphs[pid].items()}
        c_t = torch.tensor(clin_scaled[i], dtype=torch.float32).to(device)
        y_t = torch.tensor(float(y_all[i]), dtype=torch.float32).to(device)
        v_t = torch.tensor(float(va12_all[i]), dtype=torch.float32).to(device)
        train_data.append((s_dict, c_t, y_t, v_t))
        
    val_data = []
    for i in val_idx:
        pid = patient_ids[i]
        s_dict = {o: (x.to(device), a.to(device)) for o, (x, a) in patient_graphs[pid].items()}
        c_t = torch.tensor(clin_scaled[i], dtype=torch.float32).to(device)
        val_data.append((i, s_dict, c_t))
        
    model.train()
    for ep in range(45):
        np.random.shuffle(train_data)
        for s_dict, c_t, y_t, v_t in train_data:
            optimizer.zero_grad()
            logit, reg = model(s_dict, c_t)
            l_c = bce_fn(logit, y_t)
            l_r = mse_fn(reg, v_t / 100.0)
            loss = l_c + 0.6 * l_r
            loss.backward()
            optimizer.step()
            
    model.eval()
    with torch.no_grad():
        for i_val, s_dict, c_t in val_data:
            logit, reg = model(s_dict, c_t)
            gnn_oof_prob[i_val] = torch.sigmoid(logit).cpu().item()
            gnn_oof_reg[i_val] = (reg.cpu().item()) * 100.0

# 5. Threshold Calibration & Evaluation
fpr, tpr, thresholds = roc_curve(y_all, gnn_oof_prob)
youden_j = tpr - fpr
best_idx = np.argmax(youden_j)
best_thresh = thresholds[best_idx]

auc_gnn = roc_auc_score(y_all, gnn_oof_prob)
brier_gnn = brier_score_loss(y_all, gnn_oof_prob)
acc_default = accuracy_score(y_all, (gnn_oof_prob >= 0.5).astype(int))
acc_calibrated = accuracy_score(y_all, (gnn_oof_prob >= best_thresh).astype(int))

sens_calibrated = tpr[best_idx]
spec_calibrated = 1.0 - fpr[best_idx]

# Ensemble with Clinical
p_ens = 0.65 * clin_oof_prob + 0.35 * gnn_oof_prob
auc_ens = roc_auc_score(y_all, p_ens)
brier_ens = brier_score_loss(y_all, p_ens)

mae_gnn = mean_absolute_error(va12_all, gnn_oof_reg)
r2_gnn = r2_score(va12_all, gnn_oof_reg)

v_ens = 0.70 * clin_oof_reg + 0.30 * gnn_oof_reg
mae_ens = mean_absolute_error(va12_all, v_ens)
r2_ens = r2_score(va12_all, v_ens)

print("\n" + "="*65)
print("     ADVANCED CROSS-ATTENTION RETINAGNN BENCHMARK RESULTS")
print("="*65)
print(f"1. Classification (>= 70 Letters Driving Vision):")
print(f"   - Pure Clinical Baseline AUC : {roc_auc_score(y_all, clin_oof_prob):.3f} (Brier = {brier_score_loss(y_all, clin_oof_prob):.3f})")
print(f"   - Cross-Attention GNN AUC    : {auc_gnn:.3f} (Brier = {brier_gnn:.3f})")
print(f"   - Multimodal Ensemble AUC    : {auc_ens:.3f} (Brier = {brier_ens:.3f})")
print(f"   - Default Threshold Acc (0.50): {acc_default:.1%}")
print(f"   - Calibrated Youden Cutoff   : {best_thresh:.3f}")
print(f"   - Calibrated Accuracy        : {acc_calibrated:.1%}")
print(f"   - Calibrated Sensitivity     : {sens_calibrated:.1%}")
print(f"   - Calibrated Specificity     : {spec_calibrated:.1%}")

print(f"\n2. Continuous 12-Month Visual Acuity Regression:")
print(f"   - Clinical Baseline MAE      : {mean_absolute_error(va12_all, clin_oof_reg):.2f} letters (R2 = {r2_score(va12_all, clin_oof_reg):.3f})")
print(f"   - Cross-Attention GNN MAE   : {mae_gnn:.2f} letters (R2 = {r2_gnn:.3f})")
print(f"   - Multimodal Ensemble MAE    : {mae_ens:.2f} letters (R2 = {r2_ens:.3f})")

# Save predictions
out_df = pd.DataFrame({
    'Patient_ID': patient_ids,
    'True_Target_70': y_all,
    'True_VA_12mo': va12_all,
    'Prob_Clinical': clin_oof_prob,
    'Prob_CrossAttentionGNN': gnn_oof_prob,
    'Prob_Ensemble': p_ens,
    'Pred_VA_Clinical': clin_oof_reg,
    'Pred_VA_CrossAttentionGNN': gnn_oof_reg,
    'Pred_VA_Ensemble': v_ens
})
out_df.to_csv('/Users/sonali/Downloads/Dataset/advanced_cross_attention_gnn_results.csv', index=False)
print("\nSaved predictions to /Users/sonali/Downloads/Dataset/advanced_cross_attention_gnn_results.csv")

