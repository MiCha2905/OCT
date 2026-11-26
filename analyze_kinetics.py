"""
Photoreceptor Reconstitution Kinetics & Healing Dynamics
=========================================================
Novel Study: Modeling the Velocity and Efficiency of Outer Retinal Layer Regeneration
(ELM & EZ Reconstitution) across Baseline -> 2 Weeks -> 3 Months -> 12 Months.

Questions investigated:
  1. What is the normal biological reconstitution velocity (px/day) of ELM vs EZ?
  2. Does early ELM reconstitution velocity (0 -> 2 weeks) predict EZ recovery rate (2 weeks -> 3 months)?
  3. Can we discover "Rapid Healers", "Delayed Healers", and "Arrested/Atrophic Healers"?
  4. Does the healing velocity predict long-term visual recovery better than static measurements?
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import pearsonr, spearmanr

DATASET_DIR = Path(__file__).resolve().parent

def analyze_reconstitution_kinetics():
    print("="*75)
    print("NOVEL STUDY 2: PHOTORECEPTOR RECONSTITUTION KINETICS & HEALING VELOCITY")
    print("="*75)

    # Load master analytical cohort
    df = pd.read_csv(DATASET_DIR / "master_analytical_cohort.csv")
    
    # We examine patients with both baseline and post-op OCT data
    print(f"Total cohort: {len(df)} patients")

    # Timepoints in days from surgery
    t_base = 0.0
    t_2wks = 14.0   # ~14 days
    t_3mo  = 90.0   # ~90 days

    # 1. Compute layer restoration velocities
    # Velocity = (Layer_metric_t2 - Layer_metric_t1) / (t2 - t1)
    
    # Patients with 2-week and 3-month OCT data
    sub = df.dropna(subset=["EZ_continuity_2weeks", "EZ_continuity_3months", "VA_12months", "VA_baseline"]).copy()
    print(f"Patients with complete longitudinal OCT trajectory (Baseline, 2wks, 3mo): N = {len(sub)}")

    # Early Velocity (Day 0 to Day 14):
    # Pre-op continuity is 0.0 at the hole defect
    sub["ELM_velocity_early"] = (sub["ELM_continuity_2weeks"] - 0.0) / 14.0  # continuity gain per day
    sub["EZ_velocity_early"]  = (sub["EZ_continuity_2weeks"] - 0.0) / 14.0

    # Secondary Maturation Velocity (Day 14 to Day 90):
    sub["ELM_velocity_mid"] = (sub["ELM_continuity_3months"] - sub["ELM_continuity_2weeks"]) / 76.0
    sub["EZ_velocity_mid"]  = (sub["EZ_continuity_3months"] - sub["EZ_continuity_2weeks"]) / 76.0

    # Total Reconstitution Rate (Day 0 to Day 90):
    sub["EZ_total_velocity"] = sub["EZ_continuity_3months"] / 90.0
    sub["ELM_total_velocity"] = sub["ELM_continuity_3months"] / 90.0

    print("\n--- Biological Healing Velocities (Continuity % Gain per Day) ---")
    print(f"Early Phase (Day 0 to 14):")
    print(f"  ELM Healing Velocity : {sub['ELM_velocity_early'].mean()*100:.3f}% per day (Mean continuity at 2wks: {sub['ELM_continuity_2weeks'].mean()*100:.1f}%)")
    print(f"  EZ Healing Velocity  : {sub['EZ_velocity_early'].mean()*100:.3f}% per day (Mean continuity at 2wks: {sub['EZ_continuity_2weeks'].mean()*100:.1f}%)")
    
    print(f"\nMaturation Phase (Day 14 to 90):")
    print(f"  ELM Healing Velocity : {sub['ELM_velocity_mid'].mean()*100:.4f}% per day")
    print(f"  EZ Healing Velocity  : {sub['EZ_velocity_mid'].mean()*100:.4f}% per day")

    # 2. Test Biological Cascade Hypothesis:
    # Does early ELM velocity correlate with subsequent EZ velocity?
    r_cascade, p_cascade = pearsonr(sub["ELM_velocity_early"], sub["EZ_velocity_mid"])
    print(f"\nBiological Cascade Test (Early ELM velocity -> Mid EZ velocity):")
    print(f"  Pearson r = {r_cascade:+.3f}, p-value = {p_cascade:.4f}")

    # 3. Discovery of Healing Dynamic Phenotypes
    # Classify patients based on EZ restoration speed:
    # - Rapid Healers: Reached >=90% EZ continuity by 2 weeks
    # - Steady Healers: Reached >=90% EZ continuity by 3 months (but <90% at 2 weeks)
    # - Incomplete / Delayed Healers: Still <90% EZ continuity at 3 months
    
    conditions = [
        (sub["EZ_continuity_2weeks"] >= 0.90),
        (sub["EZ_continuity_2weeks"] < 0.90) & (sub["EZ_continuity_3months"] >= 0.90),
        (sub["EZ_continuity_3months"] < 0.90)
    ]
    choices = [
        "Phenotype 1: Rapid Healers (EZ restored by Week 2)",
        "Phenotype 2: Steady Healers (EZ restored by Month 3)",
        "Phenotype 3: Incomplete/Delayed Healers (Persistent EZ defect at Month 3)"
    ]
    sub["Healing_Phenotype"] = np.select(conditions, choices, default="Unclassified")

    print("\n" + "="*75)
    print("DISCOVERY OF HEALING DYNAMIC PHENOTYPES")
    print("="*75)

    phenotype_summary = sub.groupby("Healing_Phenotype").agg(
        N=("Patient_ID", "count"),
        Baseline_VA=("VA_baseline", "mean"),
        Final_12Mo_VA=("VA_12months", "mean"),
        Std_12Mo_VA=("VA_12months", "std"),
        Mean_VA_Gain=("gain_12mo", "mean"),
        Pct_Driving_20_40=("target_final_70", lambda x: f"{x.mean()*100:.1f}%")
    ).reset_index()

    print(phenotype_summary.to_string(index=False))

    # Statistical significance of final vision across Healing Phenotypes
    groups = [group["VA_12months"].values for _, group in sub.groupby("Healing_Phenotype")]
    from scipy.stats import f_oneway, kruskal
    f_stat, p_val = f_oneway(*groups)
    print(f"\nANOVA across Healing Phenotypes for Final 12-Month VA: F = {f_stat:.2f}, p-value = {p_val:.4f}")

    # Save kinetics dataset
    kinetics_csv = DATASET_DIR / "reconstitution_kinetics_cohort.csv"
    sub.to_csv(kinetics_csv, index=False)
    print(f"\nSaved reconstitution kinetics data to: {kinetics_csv}")

if __name__ == "__main__":
    analyze_reconstitution_kinetics()

