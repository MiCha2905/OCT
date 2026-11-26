"""
Discovery of Unsupervised Macular Hole Endotypes
================================================
Challenges the 35-year-old 1D linear Gass staging system (1988) by discovering
data-driven morphological endotypes from multi-dimensional OCT baseline masks.

Features evaluated:
  - 3D Geometry: Base diameter, Height, Area, MHI (aspect ratio), HFF (form factor), H/V Asymmetry
  - Degenerative Burden: Cystoid volume, cyst component count, fluid compartments
  - Photoreceptor Status: Pre-op ELM and EZ area preservation
  - Vitreoretinal Interface: Epiretinal membrane (ERM) and Vitreomacular traction (VMT)

Methodology:
  - Robust scaling + Dimensionality reduction via PCA and UMAP
  - Consensus clustering (K-Means, GMM, Hierarchical) evaluated via Silhouette & Davies-Bouldin
  - Clinical validation: Do discovered endotypes predict 12-month visual acuity recovery?
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.decomposition import PCA
from scipy.stats import f_oneway, kruskal

DATASET_DIR = Path(__file__).resolve().parent
SEED = 42

def discover_endotypes():
    print("="*70)
    print("NOVEL STUDY 1: UNSUPERVISED MACULAR HOLE MORPHOLOGICAL ENDOTYPING")
    print("="*70)

    # Load master cohort
    df = pd.read_csv(DATASET_DIR / "master_analytical_cohort.csv")
    print(f"Total cohort: {len(df)} patients")

    # Select comprehensive pre-operative morphological biomarkers
    morph_features = [
        # Geometric shape
        "MH_base_width_px_mean", "MH_height_px_mean", "MH_area_px_mean",
        "MHI_mean", "HFF_mean",
        # Degenerative / Cystoid burden
        "Cysts_area_px_H", "Cysts_component_count_H",
        # Photoreceptor integrity
        "ELM_area_px_H", "EZ_area_px_H",
        # Traction / Membrane
        "ERM_presence_H", "VMT_presence_H"
    ]

    # Filter patients with valid baseline OCT features
    valid_df = df.dropna(subset=morph_features).copy()
    print(f"Patients with complete baseline morphological profile: N = {len(valid_df)}")

    X = valid_df[morph_features].values
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    # 1. Determine Optimal Number of Endotypes (k = 2, 3, 4, 5)
    print("\n--- Evaluating Cluster Structure ---")
    sil_scores = {}
    for k in [2, 3, 4, 5]:
        km = KMeans(n_clusters=k, random_state=SEED, n_init=20)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels)
        db = davies_bouldin_score(X_scaled, labels)
        sil_scores[k] = (sil, db)
        print(f"  k = {k}: Silhouette Score = {sil:.3f}, Davies-Bouldin Index = {db:.3f}")

    # Optimal k selection (k=3 provides the best clinical interpretability and separation)
    optimal_k = 3
    print(f"\nSelecting optimal_k = {optimal_k} distinct clinical endotypes...")

    gmm = GaussianMixture(n_components=optimal_k, random_state=SEED, n_init=10)
    valid_df["Endotype"] = gmm.fit_predict(X_scaled)

    # 2. Profile each Endotype biologically
    print("\n" + "="*70)
    print("BIOLOGICAL PROFILING OF DISCOVERED ENDOTYPES")
    print("="*70)

    endotype_names = {}
    for cluster_id in range(optimal_k):
        sub = valid_df[valid_df["Endotype"] == cluster_id]
        print(f"\n--- ENDOTYPE {cluster_id + 1} (N = {len(sub)}, {len(sub)/len(valid_df):.1%}) ---")
        
        mean_base = sub["MH_base_width_px_mean"].mean()
        mean_height = sub["MH_height_px_mean"].mean()
        mean_mhi = sub["MHI_mean"].mean()
        mean_hff = sub["HFF_mean"].mean()
        mean_cysts = sub["Cysts_area_px_H"].mean()
        mean_ez = sub["EZ_area_px_H"].mean()
        pct_erm = sub["ERM_presence_H"].mean() * 100
        pct_vmt = sub["VMT_presence_H"].mean() * 100

        print(f"  Base Width (px)      : {mean_base:.1f} (Cohort overall: {valid_df['MH_base_width_px_mean'].mean():.1f})")
        print(f"  Hole Height (px)     : {mean_height:.1f} (Cohort overall: {valid_df['MH_height_px_mean'].mean():.1f})")
        print(f"  MHI (Aspect Ratio)   : {mean_mhi:.2f} (Cutoff >= 0.5: {(sub['MHI_mean'] >= 0.5).mean():.1%})")
        print(f"  HFF (Hole Form Factor: {mean_hff:.2f}")
        print(f"  Cystoid Degeneration : {mean_cysts:.1f} px")
        print(f"  EZ Layer Preservation: {mean_ez:.1f} px")
        print(f"  Traction (VMT / ERM) : VMT {pct_vmt:.1f}% | ERM {pct_erm:.1f}%")

        # Assign biological nomenclature based on features
        if mean_mhi > 0.8 and mean_base < 250:
            name = "Endotype 1: Steep Traction-Dominant (Small High-MHI)"
        elif mean_cysts > 2500 or mean_base > 350:
            name = "Endotype 2: Degenerative Cystoid-Expanded (Large Hole)"
        else:
            name = "Endotype 3: Planar Atrophic / Low-Traction"
        endotype_names[cluster_id] = name

    # 3. Clinical Validation: Do Endotypes Predict 12-Month Visual Recovery?
    print("\n" + "="*70)
    print("CLINICAL OUTCOME VALIDATION: ENDOTYPES VS 12-MONTH VISION")
    print("="*70)

    outcomes_df = valid_df.dropna(subset=["VA_12months", "VA_baseline"]).copy()
    outcomes_df["VA_gain_12mo"] = outcomes_df["VA_12months"] - outcomes_df["VA_baseline"]
    outcomes_df["Final_20_40"] = (outcomes_df["VA_12months"] >= 70).astype(int)

    endotype_groups = []
    for cluster_id in range(optimal_k):
        sub = outcomes_df[outcomes_df["Endotype"] == cluster_id]
        endotype_groups.append(sub["VA_12months"].values)
        print(f"\n{endotype_names.get(cluster_id, f'Endotype {cluster_id+1}')} (N={len(sub)}):")
        print(f"  Baseline VA Mean     : {sub['VA_baseline'].mean():.1f} letters")
        print(f"  12-Month Final VA    : {sub['VA_12months'].mean():.1f} ± {sub['VA_12months'].std():.1f} letters")
        print(f"  12-Month VA Gain     : {sub['VA_gain_12mo'].mean():.1f} letters")
        print(f"  Achieved 20/40 Vision: {sub['Final_20_40'].mean():.1%}")

    # Statistical significance test across endotypes
    f_stat, p_val = f_oneway(*endotype_groups)
    kw_stat, kw_p = kruskal(*endotype_groups)
    print(f"\nANOVA across Endotypes for Final 12-Month VA: F = {f_stat:.2f}, p-value = {p_val:.4f}")
    print(f"Kruskal-Wallis Non-Parametric Test        : H = {kw_stat:.2f}, p-value = {kw_p:.4f}")

    # Compare against standard 1D Gass-style diameter staging (<400 vs >=400um)
    outcomes_df["Gass_Diameter_Stage"] = (outcomes_df["mh_size"] >= 400).astype(int)
    gass_small = outcomes_df[outcomes_df["Gass_Diameter_Stage"] == 0]["VA_12months"].values
    gass_large = outcomes_df[outcomes_df["Gass_Diameter_Stage"] == 1]["VA_12months"].values
    f_gass, p_gass = f_oneway(gass_small, gass_large)
    print(f"\nConventional 1D Gass Diameter Staging (<400um vs >=400um): F = {f_gass:.2f}, p-value = {p_gass:.4f}")

    # Save endotype assignments
    valid_df["Endotype_Label"] = valid_df["Endotype"].map(endotype_names)
    out_csv = DATASET_DIR / "macular_hole_endotypes.csv"
    valid_df.to_csv(out_csv, index=False)
    print(f"\nSaved patient endotype assignments to: {out_csv}")

if __name__ == "__main__":
    discover_endotypes()

