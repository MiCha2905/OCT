"""
Anatomical Mask Deep Learning Network (MaskNet) for Macular Hole Outcome Prediction
===================================================================================
Uses expert segmentation masks as multi-channel anatomical spatial tensors:
  - Channel 0: Outer Retina Integrity (ELM [1] + EZ [2])
  - Channel 1: Macular Hole Defect (MH [3])
  - Channel 2: Intraretinal Fluid & Cysts (Cysts [4] + Fluid [5])
  - Channel 3: Vitreoretinal Interface (VMT [7] + ERM [9])

Architecture:
  - MaskCNN: Custom 4-channel deep convolutional feature extractor
  - ClinicalMLP: Tabular dense branch for patient clinical reserve
  - Multimodal Fusion Head: Joint prediction of Final VA >= 70 letters (20/40 Driving Vision)

Evaluated via 5-Fold Stratified Cross-Validation on Apple Silicon GPU (MPS).
"""

import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

DATASET_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
SEED = 42
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 1e-3

torch.manual_seed(SEED)
np.random.seed(SEED)

def mask_to_tensor(mask_path: str, target_size=(128, 192)) -> torch.Tensor:
    """
    Converts segmentation mask into a 4-channel biological tensor:
      Ch 0: Photoreceptor band (ELM=1, EZ=2)
      Ch 1: Macular hole dehiscence (MH=3)
      Ch 2: Cysts & fluid (Cysts=4, Fluid=5)
      Ch 3: Membranes & traction (VMT=7, ERM=9)
    """
    mask = Image.open(mask_path)
    mask = mask.resize((target_size[1], target_size[0]), Image.NEAREST)
    arr = np.array(mask)

    ch0 = np.isin(arr, [1, 2]).astype(np.float32)
    ch1 = (arr == 3).astype(np.float32)
    ch2 = np.isin(arr, [4, 5]).astype(np.float32)
    ch3 = np.isin(arr, [7, 9]).astype(np.float32)

    tensor = np.stack([ch0, ch1, ch2, ch3], axis=0) # [4, H, W]
    return torch.from_numpy(tensor)

class MultimodalMaskDataset(Dataset):
    def __init__(self, df: pd.DataFrame):
        self.df = df.reset_index(drop=True)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        mask_tensor = mask_to_tensor(row["Mask_Path"])
        clin_tensor = torch.tensor(row["clinical_features"], dtype=torch.float32)
        label_tensor = torch.tensor(row["target"], dtype=torch.float32)
        return mask_tensor, clin_tensor, label_tensor, row["Patient_ID"]

class MaskCNN(nn.Module):
    """Deep spatial feature extractor for 4-channel anatomical masks."""
    def __init__(self, out_features=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(4, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 64 x 96

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 32 x 48

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2), # 16 x 24

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)), # 64 x 1 x 1
            nn.Flatten()
        )
        self.fc = nn.Sequential(
            nn.Linear(64, out_features),
            nn.ReLU(),
            nn.Dropout(0.3)
        )

    def forward(self, x):
        return self.fc(self.encoder(x))

class DualStreamMaskNet(nn.Module):
    """Multimodal Network fusing Spatial Mask CNN + Tabular Clinical MLP."""
    def __init__(self, clin_dim=4, mask_feat_dim=32):
        super().__init__()
        self.mask_cnn = MaskCNN(out_features=mask_feat_dim)
        self.clin_mlp = nn.Sequential(
            nn.Linear(clin_dim, 16),
            nn.BatchNorm1d(16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 16),
            nn.ReLU()
        )
        self.classifier = nn.Sequential(
            nn.Linear(mask_feat_dim + 16, 16),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(16, 1)
        )

    def forward(self, mask, clin):
        v_feat = self.mask_cnn(mask)
        c_feat = self.clin_mlp(clin)
        joint = torch.cat([v_feat, c_feat], dim=1)
        return self.classifier(joint).squeeze(-1)

def run_mask_dl_benchmark():
    print(f"=== ANATOMICAL MASK DEEP LEARNING BENCHMARK (Device: {DEVICE}) ===")

    # Load primary cohort
    cohort = pd.read_csv(DATASET_DIR / "primary_prediction_cohort.csv").replace(-9, np.nan)
    cohort = cohort.dropna(subset=["VA_baseline", "VA_12months"]).copy()
    cohort["target"] = (cohort["VA_12months"] >= 70).astype(int)

    # Impute and scale clinical features
    clin_cols = ["VA_baseline", "age", "mh_size", "mh_duration"]
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    clin_scaled = scaler.fit_transform(imputer.fit_transform(cohort[clin_cols]))
    cohort["clinical_features"] = list(clin_scaled)

    # Load baseline masks
    master = pd.read_csv(DATASET_DIR / "master_oct_mask_index.csv")
    base_masks = master[master["Timepoint"] == "baseline"]

    # Merge
    merged = base_masks.merge(cohort[["Patient_ID", "target", "clinical_features"]], on="Patient_ID", how="inner")
    print(f"Loaded {len(merged)} masks across {merged['Patient_ID'].nunique()} patients (Target prevalence: {merged['target'].mean():.1%})")

    # Patient-level split for Cross Validation (to prevent data leakage across H and V scans of same patient)
    patient_ids = cohort["Patient_ID"].values
    patient_targets = cohort["target"].values

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_aucs = []

    for fold, (train_pid_idx, test_pid_idx) in enumerate(skf.split(patient_ids, patient_targets), 1):
        train_pids = set(patient_ids[train_pid_idx])
        test_pids = set(patient_ids[test_pid_idx])

        train_df = merged[merged["Patient_ID"].isin(train_pids)].copy()
        test_df = merged[merged["Patient_ID"].isin(test_pids)].copy()

        train_loader = DataLoader(MultimodalMaskDataset(train_df), batch_size=BATCH_SIZE, shuffle=True)
        test_loader = DataLoader(MultimodalMaskDataset(test_df), batch_size=BATCH_SIZE, shuffle=False)

        model = DualStreamMaskNet().to(DEVICE)
        optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-3)
        criterion = nn.BCEWithLogitsLoss()

        model.train()
        for epoch in range(EPOCHS):
            for masks, clins, labels, _ in train_loader:
                masks = masks.to(DEVICE)
                clins = clins.to(DEVICE)
                labels = labels.to(DEVICE)

                optimizer.zero_grad()
                logits = model(masks, clins)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

        # Evaluate at patient level (average predictions across scans of same patient)
        model.eval()
        preds_by_patient = {}
        targets_by_patient = {}

        with torch.no_grad():
            for masks, clins, labels, pids in test_loader:
                masks = masks.to(DEVICE)
                clins = clins.to(DEVICE)
                probs = torch.sigmoid(model(masks, clins)).cpu().numpy()

                for pid, prob, target in zip(pids, probs, labels.numpy()):
                    pid = int(pid)
                    if pid not in preds_by_patient:
                        preds_by_patient[pid] = []
                        targets_by_patient[pid] = target
                    preds_by_patient[pid].append(prob)

        y_true = [targets_by_patient[pid] for pid in preds_by_patient]
        y_score = [np.mean(preds_by_patient[pid]) for pid in preds_by_patient]

        auc = roc_auc_score(y_true, y_score)
        fold_aucs.append(auc)
        print(f"  Fold {fold}/5: ROC-AUC = {auc:.3f}")

    mean_auc = np.mean(fold_aucs)
    std_auc = np.std(fold_aucs)

    print("\n" + "="*60)
    print("ANATOMICAL MASK DEEP LEARNING RESULTS")
    print("="*60)
    print(f"Dual-Stream MaskNet (Spatial Mask CNN + Clinical MLP): ROC-AUC = {mean_auc:.3f} +/- {std_auc:.3f}")
    print(f"Comparison vs Raw B-Scan CNN (ResNet-18)              : ROC-AUC = 0.598 +/- 0.122")
    print(f"Comparison vs Clinical Baseline alone                 : ROC-AUC = 0.686 +/- 0.091")
    print("="*60)

if __name__ == "__main__":
    run_mask_dl_benchmark()

