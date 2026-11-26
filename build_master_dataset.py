"""
Build Unified Master Analytical Cohort
======================================
Consolidates clinical records, baseline OCT geometry (MHI, HFF, layer areas),
and longitudinal post-operative biomarkers (2-week & 3-month ELM/EZ continuity)
into a single, clean, production-ready dataset with sentinel values (-9) handled.
"""

import pandas as pd
import numpy as np
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent

def build_master():
    print("Building unified master analytical cohort...")
    
    # 1. Base cohort
    cohort = pd.read_csv(DATASET_DIR / "primary_prediction_cohort.csv").replace(-9, np.nan)
    cohort = cohort.replace("-9", np.nan).replace("-9.0", np.nan)
    
    # 2. Add MHI / HFF features
    mhi_hff = pd.read_csv(DATASET_DIR / "mhi_hff_patient_features.csv")
    
    # 3. Add Post-op ELM/EZ features
    postop = pd.read_csv(DATASET_DIR / "postop_elm_ez_patient_features.csv")
    
    # 4. Add Baseline Enhanced OCT features
    enhanced = pd.read_csv(DATASET_DIR / "baseline_oct_enhanced_patient_features.csv")
    
    # Merge
    master = cohort.merge(mhi_hff, on="Patient_ID", how="left")
    master = master.merge(postop, on="Patient_ID", how="left")
    master = master.merge(enhanced, on="Patient_ID", how="left")
    
    # Construct standard clinical outcomes
    master["gain_12mo"] = master["VA_12months"] - master["VA_baseline"]
    master["gain_3mo"] = master["VA_3months"] - master["VA_baseline"]
    master["target_final_70"] = (master["VA_12months"] >= 70).astype(float)
    master["target_15_gain"] = (master["gain_12mo"] >= 15).astype(float)
    
    # Mark if row is missing 12mo outcome
    has_12mo = master["VA_12months"].notna()
    master.loc[~has_12mo, ["target_final_70", "target_15_gain", "gain_12mo"]] = np.nan
    
    out_path = DATASET_DIR / "master_analytical_cohort.csv"
    master.to_csv(out_path, index=False)
    print(f"Master dataset successfully created at: {out_path}")
    print(f"Total Rows (Patients): {len(master)}, Total Columns: {len(master.columns)}")
    print(f"Complete 12-month follow-up patients: {master['VA_12months'].notna().sum()}")
    print(f"Patients with 3-month OCT data: {master['EZ_continuity_3months'].notna().sum()}")

if __name__ == "__main__":
    build_master()

