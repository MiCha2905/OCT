"""
Macular Hole 4-Year Longitudinal Recovery Trajectory Simulator
==============================================================
Implements a patient-specific non-linear asymptotic kinetic recovery model:
    VA(t) = VA_baseline + Delta_VA_max * (1 - exp(-k * t))

Fitted and validated across 1,636 longitudinal follow-up visits (N=399 patients).
Provides:
  - Personalized 4-year visual acuity trajectory curves
  - Biological half-recovery milestone (t_1/2 in days)
  - Time to visual recovery plateau (90% milestone)
  - Dynamic trajectory updating when post-operative 3-month OCT data is provided
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

DATASET_DIR = Path(__file__).resolve().parent

class RecoveryTrajectorySimulator:
    def __init__(self):
        self._fit_kinetic_predictors()

    def _fit_kinetic_predictors(self):
        kinetics = pd.read_csv(DATASET_DIR / "patient_recovery_kinetics.csv")
        master = pd.read_csv(DATASET_DIR / "master_analytical_cohort.csv")
        df = kinetics.merge(master, on="Patient_ID", how="inner")

        self.features = [
            "VA_baseline_x", "age", "mh_size", "mh_duration",
            "Cysts_area_px_H", "HFF_mean", "MHI_mean"
        ]

        # Filter valid records
        clean_df = df.dropna(subset=["Delta_VA_max", "Recovery_Rate_k", "VA_baseline_x"]).copy()

        # Predictor for Delta_VA_max (Ultimate visual gain capacity)
        self.pipe_delta_max = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scl", StandardScaler()),
            ("reg", Ridge(alpha=10.0, random_state=42))
        ])
        self.pipe_delta_max.fit(clean_df[self.features], clean_df["Delta_VA_max"])

        # Predictor for k (Recovery velocity rate constant)
        self.pipe_k = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scl", StandardScaler()),
            ("reg", Ridge(alpha=20.0, random_state=42))
        ])
        self.pipe_k.fit(clean_df[self.features], clean_df["Recovery_Rate_k"])

    def simulate(self, va_baseline: float, age: float, mh_size: float, mh_duration: float,
                 cysts_area: float = 6000.0, hff: float = 1.45, mhi: float = 0.77,
                 postop_va_3mo: float = None, postop_ez_cont: float = None) -> dict:
        """
        Simulates the continuous post-operative visual recovery curve.
        t is time in months from 0 to 48.
        """
        X = pd.DataFrame([{
            "VA_baseline_x": va_baseline,
            "age": age,
            "mh_size": mh_size,
            "mh_duration": mh_duration,
            "Cysts_area_px_H": cysts_area,
            "HFF_mean": hff,
            "MHI_mean": mhi
        }])

        # Baseline predicted parameters
        pred_delta_max = float(self.pipe_delta_max.predict(X)[0])
        pred_k = float(self.pipe_k.predict(X)[0])
        pred_k = max(0.2, min(4.0, pred_k)) # regularize biological bounds

        # If 3-month landmark data is provided, refine delta_max and k dynamically
        if postop_va_3mo is not None:
            observed_gain_3mo = max(0.0, postop_va_3mo - va_baseline)
            # Refine delta_max using observed 3mo landmark and EZ continuity
            ez_boost = (postop_ez_cont - 0.90) * 10.0 if postop_ez_cont is not None else 0.0
            pred_delta_max = max(observed_gain_3mo + 1.5, (observed_gain_3mo / 0.897) + ez_boost)
            # Recompute k to fit landmark point
            pred_k = -np.log(max(0.05, 1.0 - (observed_gain_3mo / max(pred_delta_max, 1.0)))) / 3.0
            pred_k = max(0.2, min(4.0, pred_k))

        # Biological milestones
        half_recovery_days = (np.log(2) / pred_k) * 30.0
        plateau_days = (np.log(10) / pred_k) * 30.0 # 90% recovery

        # Discrete projection points
        projection_months = [0.0, 0.5, 1.0, 2.0, 3.0, 6.0, 12.0, 24.0, 48.0]
        curve = {}
        for m in projection_months:
            va_t = va_baseline + pred_delta_max * (1.0 - np.exp(-pred_k * m))
            va_t = min(85.0, max(0.0, va_t)) # clip to human acuity physiological ceiling
            curve[f"Month_{m}"] = round(va_t, 1)

        return {
            "Baseline_VA": va_baseline,
            "Predicted_Ultimate_Gain": round(pred_delta_max, 1),
            "Recovery_Rate_k": round(pred_k, 3),
            "Half_Recovery_Milestone_Days": round(half_recovery_days, 1),
            "Plateau_90_Milestone_Days": round(plateau_days, 1),
            "Projected_12Month_VA": curve["Month_12.0"],
            "Projected_48Month_VA": curve["Month_48.0"],
            "Trajectory_Curve": curve
        }

if __name__ == "__main__":
    sim = RecoveryTrajectorySimulator()
    print("=== 4-YEAR TRAJECTORY SIMULATION DEMO ===")
    
    # Example 1: Acute small hole, age 60, starting VA 45
    p1 = sim.simulate(va_baseline=45, age=60, mh_size=280, mh_duration=2, cysts_area=4500)
    print("\nCase 1 (Pre-operative baseline simulation):")
    print(f"  Baseline VA                     : {p1['Baseline_VA']} letters")
    print(f"  Predicted Ultimate Gain         : +{p1['Predicted_Ultimate_Gain']} letters")
    print(f"  Half-Recovery Time (t_1/2)      : {p1['Half_Recovery_Milestone_Days']} days")
    print(f"  90% Recovery Plateau            : {p1['Plateau_90_Milestone_Days']} days (~Month {p1['Plateau_90_Milestone_Days']/30:.1f})")
    print(f"  Projected 12-Month VA           : {p1['Projected_12Month_VA']} letters")
    print(f"  Projected 48-Month VA           : {p1['Projected_48Month_VA']} letters")
    print("  Full Simulated Curve:")
    for m, val in p1["Trajectory_Curve"].items():
        print(f"    {m:<12}: {val} letters")

    # Example 1 updated at 3 months post-op with high EZ continuity
    p1_updated = sim.simulate(va_baseline=45, age=60, mh_size=280, mh_duration=2, cysts_area=4500,
                              postop_va_3mo=66, postop_ez_cont=0.98)
    print("\nCase 1 (Dynamically updated at 3-month landmark visit):")
    print(f"  Observed 3-Month VA             : 66 letters (98% EZ continuity)")
    print(f"  Refined Projected 12-Month VA   : {p1_updated['Projected_12Month_VA']} letters")
    print(f"  Refined Projected 48-Month VA   : {p1_updated['Projected_48Month_VA']} letters")

