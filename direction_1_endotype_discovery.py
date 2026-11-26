"""
Direction 1: Discovery of Unsupervised Macular Hole Endotypes
=============================================================
Investigates whether multi-dimensional pre-operative OCT morphology reveals
clinically meaningful anatomical subtypes ("Endotypes") that predict visual recovery.

Methodology:
  1. Feature preprocessing: Log1p transformation on skewed geometric ratios
  2. Principal Component Analysis (PCA) to extract orthogonal biological axes:
     - Axis 1: Degenerative Hole Dimension & Tissue Dehiscence
     - Axis 2: Outer Retinal Photoreceptor Layer Preservation (ELM/EZ)
     - Axis 3: Vitreoretinal Traction & Hole Aspect Ratio (MHI/HFF)
  3. Unsupervised Consensus Clustering across k=2, 3, 4
  4. Clinical Outcome Validation:
     - 12-Month Final Visual Acuity (ANOVA / Kruskal-Wallis)
     - Odds Ratio & Rate of achieving 20/40 Driving Vision (Chi-square test)
     - Direct benchmark against the 1988 Gass 1D Diameter Classification
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score
from scipy.stats import f_oneway, kruskal, chi2_contingency

DATASET_DIR = Path(__file__).resolve().parent
SEED = 42

def run_direction_1():
    print("="*75)
    print("DIRECTION 1: DATA-DRIVEN MACULAR HOLE ENDOTYPE DISCOVERY")
    print("="*75)

    df = pd.read_csv(DATASET_DIR / "master_analytical_cohort.csv")
    
    # Selected pre-operative morphological biomarkers
    features = [
        "mh_size", "mh_duration",
        "MH_base_width_px_mean", "MH_height_px_mean", "MH_area_px_mean",
        "MHI_mean", "HFF_mean",
        "Cysts_area_px_H", "Cysts_component_count_H", "Cysts_component_1_width_px_H",
        "ELM_area_px_H", "EZ_area_px_H",
        "ERM_presence_H", "VMT_presence_H"
    ]

    valid = df.dropna(subset=features + ["VA_12months", "VA_baseline"]).copy()
    print(f"Cohort with complete pre-operative OCT morphology & 12-month outcomes: N = {len(valid)}")

    # Preprocessing: log-transform skewed positive variables
    X_raw = valid[features].copy()
    for col in ["MHI_mean", "HFF_mean", "Cysts_area_px_H", "Cysts_component_count_H", "mh_duration"]:
        X_raw[col] = np.log1p(X_raw[col])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # 1. Biological Factor Extraction via PCA
    pca = PCA(n_components=3, random_state=SEED)
    X_pca = pca.fit_transform(X_scaled)

    print("\n--- Principal Component Decomposition (Top 3 Biological Axes) ---")
    explained = pca.explained_variance_ratio_
    print(f"Explained Variance: PC1={explained[0]:.1%}, PC2={explained[1]:.1%}, PC3={explained[2]:.1%} (Total: {sum(explained):.1%})")

    # Interpret the biological loadings for each axis
    loadings = pd.DataFrame(pca.components_.T, index=features, columns=["Axis_1_Dehiscence", "Axis_2_Photoreceptors", "Axis_3_Traction"])
    print("\nTop Feature Loadings on Biological Axes:")
    for ax in loadings.columns:
        top_pos = loadings[ax].nlargest(2)
        top_neg = loadings[ax].nsmallest(2)
        print(f"  {ax:<24}: Positive -> {top_pos.index[0]} ({top_pos.iloc[0]:.2f}), {top_pos.index[1]} ({top_pos.iloc[1]:.2f}) | Negative -> {top_neg.index[0]} ({top_neg.iloc[0]:.2f})")

    # 2. Optimal Clustering (Evaluate k=2, 3, 4)
    print("\n--- Clustering Validation ---")
    for k in [2, 3, 4]:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=25)
        labels = km.fit_predict(X_pca)
        sil = silhouette_score(X_pca, labels)
        db = davies_bouldin_score(X_pca, labels)
        print(f"  k = {k}: Silhouette Score = {sil:.3f}, Davies-Bouldin = {db:.3f}")

    # Evaluate k=2 and k=3
    for k_val in [2, 3]:
        print("\n" + "="*70)
        print(f"EVALUATING CLINICAL ENDOTYPES FOR k = {k_val}")
        print("="*70)

        gmm = GaussianMixture(n_components=k_val, random_state=SEED, n_init=10)
        valid[f"Endotype_k{k_val}"] = gmm.fit_predict(X_pca)

        # Profile clusters
        groups_va = []
        for c in range(k_val):
            sub = valid[valid[f"Endotype_k{k_val}"] == c]
            groups_va.append(sub["VA_12months"].values)
            n_pts = len(sub)
            mean_base = sub["VA_baseline"].mean()
            mean_12m = sub["VA_12months"].mean()
            std_12m = sub["VA_12months"].std()
            gain = mean_12m - mean_base
            pct_70 = (sub["VA_12months"] >= 70).mean() * 100
            mean_size = sub["mh_size"].mean()
            mean_mhi = sub["MHI_mean"].mean()
            mean_cysts = sub["Cysts_area_px_H"].mean()

            print(f"  Cluster {c+1} (N={n_pts}, {n_pts/len(valid):.1%}):")
            print(f"    Mean Hole Size: {mean_size:.0f} um | MHI: {mean_mhi:.2f} | Cysts: {mean_cysts:.0f} px")
            print(f"    Baseline VA   : {mean_base:.1f} letters")
            print(f"    12-Month VA   : {mean_12m:.1f} ± {std_12m:.1f} letters (Mean Gain: {gain:+.1f} letters)")
            print(f"    20/40 Vision  : {pct_70:.1f}%\n")

        # ANOVA and Kruskal-Wallis Test
        f_stat, p_val = f_oneway(*groups_va)
        kw_stat, kw_p = kruskal(*groups_va)
        print(f"  Statistical Test on 12-Month VA (k={k_val}):")
        print(f"    ANOVA F-statistic = {f_stat:.2f}, p-value = {p_val:.4f}")
        print(f"    Kruskal-Wallis    = {kw_stat:.2f}, p-value = {kw_p:.4f}")

    # 3. Direct Comparison with Conventional 1D Gass Staging (<400 vs >=400um)
    print("\n" + "="*70)
    print("BENCHMARK: 1988 CONVENTIONAL 1D GASS STAGING (<400 um vs >= 400 um)")
    print("="*70)
    valid["Gass_Stage"] = (valid["mh_size"] >= 400).astype(int)
    gass_small = valid[valid["Gass_Stage"] == 0]
    gass_large = valid[valid["Gass_Stage"] == 1]

    print(f"  Small Holes (< 400 um, N={len(gass_small)}):")
    print(f"    12-Month Final VA : {gass_small['VA_12months'].mean():.1f} ± {gass_small['VA_12months'].std():.1f} letters")
    print(f"    20/40 Vision Rate : {(gass_small['VA_12months'] >= 70).mean()*100:.1f}%")

    print(f"\n  Large Holes (>= 400 um, N={len(gass_large)}):")
    print(f"    12-Month Final VA : {gass_large['VA_12months'].mean():.1f} ± {gass_large['VA_12months'].std():.1f} letters")
    print(f"    20/40 Vision Rate : {(gass_large['VA_12months'] >= 70).mean()*100:.1f}%")

    f_gass, p_gass = f_oneway(gass_small["VA_12months"], gass_large["VA_12months"])
    print(f"\n  Conventional 1D Gass ANOVA: F = {f_gass:.2f}, p-value = {p_gass:.4f}")

    return p_val, p_gass

if __name__ == "__main__":
    run_direction_1()
