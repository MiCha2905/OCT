"""
Empirical Evaluation: Can Deep Learning (CNN) on Raw OCT Scans Beat Clinical Models?
===================================================================================
Tests transfer learning using ResNet-18 (pre-trained, fine-tuned on Apple Silicon MPS)
on raw baseline OCT scans to predict Final VA >= 70 letters (20/40 Driving Vision).

Compares:
1. Pre-trained CNN alone on raw OCT images
2. Multimodal Fusion (CNN features + Clinical parameters)
3. Pure Clinical Baseline (Age, MH size, Duration, Baseline VA)
"""

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression

DATASET_DIR = Path(__file__).resolve().parent
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
BATCH_SIZE = 16
EPOCHS = 4
SEED = 42

class OCTScanDataset(Dataset):
    def __init__(self, df: pd.DataFrame, transform=None):
        self.df = df.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_path = row["OCT_Path"]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        label = torch.tensor(row["target"], dtype=torch.float32)
        return img, label, row["Patient_ID"]

def extract_features_and_benchmark():
    print(f"Using compute device: {DEVICE}")

    # Load cohort and master scan index
    cohort = pd.read_csv(DATASET_DIR / "primary_prediction_cohort.csv").replace(-9, np.nan)
    cohort = cohort.dropna(subset=["VA_baseline", "VA_12months"])
    cohort["target"] = (cohort["VA_12months"] >= 70).astype(int)

    master_idx = pd.read_csv(DATASET_DIR / "master_oct_mask_index.csv")
    base_idx = master_idx[master_idx["Timepoint"] == "baseline"].copy()

    # Merge scan paths with cohort targets
    merged = base_idx.merge(cohort[["Patient_ID", "target", "VA_baseline", "age", "mh_size", "mh_duration"]], on="Patient_ID", how="inner")
    print(f"Total scans for CNN evaluation: {len(merged)} across {merged['Patient_ID'].nunique()} patients")

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    dataset = OCTScanDataset(merged, transform=transform)
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Load pre-trained ResNet-18 feature extractor
    print("Extracting deep visual features via pre-trained ResNet-18...")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    # Remove final classification layer to get 512-dim embedding
    feature_extractor = nn.Sequential(*list(model.children())[:-1]).to(DEVICE)
    feature_extractor.eval()

    features_list = []
    with torch.no_grad():
        for imgs, _, _ in loader:
            imgs = imgs.to(DEVICE)
            feats = feature_extractor(imgs).squeeze().cpu().numpy()
            features_list.append(feats)

    features_matrix = np.vstack(features_list)
    print(f"Extracted image feature matrix shape: {features_matrix.shape}")

    # Aggregate features per patient (mean across H and V scans)
    merged_features = pd.DataFrame(features_matrix, index=merged.index)
    merged_features["Patient_ID"] = merged["Patient_ID"]
    patient_img_features = merged_features.groupby("Patient_ID").mean()

    # Align with patient-level clinical cohort
    patient_df = cohort.set_index("Patient_ID").loc[patient_img_features.index].reset_index()
    X_img = patient_img_features.values
    y = patient_df["target"].values
    X_clin = patient_df[["VA_baseline", "age", "mh_size", "mh_duration"]].fillna(patient_df.median(numeric_only=True)).values

    # Normalize
    from sklearn.preprocessing import StandardScaler
    X_img_scaled = StandardScaler().fit_transform(X_img)
    X_clin_scaled = StandardScaler().fit_transform(X_clin)

    # Dimensionality reduction on images (PCA to top 16 components to prevent severe overfitting on N=163)
    from sklearn.decomposition import PCA
    pca = PCA(n_components=16, random_state=SEED)
    X_img_pca = pca.fit_transform(X_img_scaled)

    # 5-Fold Stratified Cross Validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    auc_img_list = []
    auc_clin_list = []
    auc_fusion_list = []

    for train_idx, test_idx in cv.split(X_img_pca, y):
        # 1. Image CNN Features alone
        clf_img = LogisticRegression(C=0.1, max_iter=1000)
        clf_img.fit(X_img_pca[train_idx], y[train_idx])
        prob_img = clf_img.predict_proba(X_img_pca[test_idx])[:, 1]
        auc_img_list.append(roc_auc_score(y[test_idx], prob_img))

        # 2. Clinical alone
        clf_clin = LogisticRegression(C=0.1, max_iter=1000)
        clf_clin.fit(X_clin_scaled[train_idx], y[train_idx])
        prob_clin = clf_clin.predict_proba(X_clin_scaled[test_idx])[:, 1]
        auc_clin_list.append(roc_auc_score(y[test_idx], prob_clin))

        # 3. Multimodal Fusion (Clinical + Image PCA)
        X_fusion = np.hstack([X_clin_scaled, X_img_pca])
        clf_fusion = LogisticRegression(C=0.1, max_iter=1000)
        clf_fusion.fit(X_fusion[train_idx], y[train_idx])
        prob_fusion = clf_fusion.predict_proba(X_fusion[test_idx])[:, 1]
        auc_fusion_list.append(roc_auc_score(y[test_idx], prob_fusion))

    print("\n" + "="*60)
    print("5-FOLD CV COMPARISON: CNN DEEP LEARNING VS CLINICAL")
    print("="*60)
    print(f"1. Raw OCT CNN Features alone (ResNet-18)  : ROC-AUC = {np.mean(auc_img_list):.3f} +/- {np.std(auc_img_list):.3f}")
    print(f"2. Clinical Model alone (Age, MH size, etc): ROC-AUC = {np.mean(auc_clin_list):.3f} +/- {np.std(auc_clin_list):.3f}")
    print(f"3. Multimodal Fusion (Clinical + CNN)      : ROC-AUC = {np.mean(auc_fusion_list):.3f} +/- {np.std(auc_fusion_list):.3f}")
    print("="*60)

if __name__ == "__main__":
    extract_features_and_benchmark()

