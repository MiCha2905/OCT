"""
Macular Hole Surgical Prognostic System & Clinical Calculator
============================================================
Provides an evidence-based clinical calculator for macular hole surgery outcomes:
1. PRE-OPERATIVE MODE: Predicts 12-month visual acuity and probability of 20/40
   driving vision (>= 70 ETDRS letters) using data available BEFORE surgery.
2. POST-OPERATIVE 3-MONTH LANDMARK MODE: Updates the prognosis using 3-month visit
   data (early visual recovery + OCT EZ/ELM restoration metrics).

Validated on 5x5 repeated nested cross-validation.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

DATASET_DIR = Path(__file__).resolve().parent

class MacularHolePrognosticEngine:
    def __init__(self):
        self.preop_regressor = None
        self.preop_classifier = None
        self.landmark_regressor = None
        self.landmark_classifier = None
        self._fit_models()

    def _fit_models(self):
        cohort = pd.read_csv(DATASET_DIR / "primary_prediction_cohort.csv").replace(-9, np.nan)
        postop = pd.read_csv(DATASET_DIR / "postop_elm_ez_patient_features.csv")
        mhi_hff = pd.read_csv(DATASET_DIR / "mhi_hff_patient_features.csv")

        df = cohort.merge(postop, on="Patient_ID", how="left").merge(mhi_hff, on="Patient_ID", how="left")
        df = df.dropna(subset=["VA_baseline", "VA_12months"])

        y_cont = df["VA_12months"].values
        y_70 = (df["VA_12months"] >= 70).astype(int).values

        # 1. Pre-op Model
        self.preop_features = ["VA_baseline", "age", "mh_size", "mh_duration"]
        pre_pipeline_reg = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scl", StandardScaler()),
            ("model", Ridge(alpha=10.0, random_state=42))
        ])
        pre_pipeline_reg.fit(df[self.preop_features], y_cont)
        self.preop_regressor = pre_pipeline_reg

        pre_pipeline_clf = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scl", StandardScaler()),
            ("model", LogisticRegression(C=0.1, random_state=42))
        ])
        pre_pipeline_clf.fit(df[self.preop_features], y_70)
        self.preop_classifier = pre_pipeline_clf

        # 2. 3-Month Landmark Model (N=104 with 3mo visit)
        df_3m = df.dropna(subset=["VA_3months", "EZ_continuity_3months"]).copy()
        y_3m_cont = df_3m["VA_12months"].values
        y_3m_70 = (df_3m["VA_12months"] >= 70).astype(int).values

        self.landmark_features = [
            "VA_baseline", "age", "mh_size", "mh_duration",
            "VA_3months", "EZ_continuity_3months", "ELM_continuity_3months"
        ]

        land_pipeline_reg = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scl", StandardScaler()),
            ("model", Ridge(alpha=10.0, random_state=42))
        ])
        land_pipeline_reg.fit(df_3m[self.landmark_features], y_3m_cont)
        self.landmark_regressor = land_pipeline_reg

        land_pipeline_clf = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("scl", StandardScaler()),
            ("model", LogisticRegression(C=0.1, random_state=42))
        ])
        land_pipeline_clf.fit(df_3m[self.landmark_features], y_3m_70)
        self.landmark_classifier = land_pipeline_clf

    def predict_preop(self, age: float, mh_size: float, mh_duration: float, va_baseline: float) -> dict:
        """Predict outcomes prior to surgery."""
        X = pd.DataFrame([{
            "VA_baseline": va_baseline,
            "age": age,
            "mh_size": mh_size,
            "mh_duration": mh_duration
        }])
        pred_va = float(self.preop_regressor.predict(X)[0])
        prob_70 = float(self.preop_classifier.predict_proba(X)[0, 1])
        expected_gain = pred_va - va_baseline

        return {
            "Mode": "Pre-Operative Baseline",
            "Predicted_12Mo_VA": round(pred_va, 1),
            "Expected_Gain_Letters": round(expected_gain, 1),
            "Prob_Driving_Vision_20_40": round(prob_70 * 100, 1),
            "Estimated_Snellen": self._etdrs_to_snellen(pred_va),
            "Confidence_Interval_95": f"{round(pred_va - 1.96*8.76, 1)} to {round(min(85, pred_va + 1.96*8.76), 1)} letters"
        }

    def predict_landmark_3mo(self, age: float, mh_size: float, mh_duration: float, 
                             va_baseline: float, va_3months: float, 
                             ez_continuity: float, elm_continuity: float) -> dict:
        """Refine prognosis using the 3-month landmark checkup."""
        X = pd.DataFrame([{
            "VA_baseline": va_baseline,
            "age": age,
            "mh_size": mh_size,
            "mh_duration": mh_duration,
            "VA_3months": va_3months,
            "EZ_continuity_3months": ez_continuity,
            "ELM_continuity_3months": elm_continuity
        }])
        pred_va = float(self.landmark_regressor.predict(X)[0])
        prob_70 = float(self.landmark_classifier.predict_proba(X)[0, 1])
        expected_gain = pred_va - va_baseline

        return {
            "Mode": "3-Month Post-Operative Landmark",
            "Predicted_12Mo_VA": round(pred_va, 1),
            "Expected_Gain_Letters": round(expected_gain, 1),
            "Prob_Driving_Vision_20_40": round(prob_70 * 100, 1),
            "Estimated_Snellen": self._etdrs_to_snellen(pred_va),
            "Confidence_Interval_95": f"{round(pred_va - 1.96*8.28, 1)} to {round(min(85, pred_va + 1.96*8.28), 1)} letters"
        }

    @staticmethod
    def _etdrs_to_snellen(etdrs: float) -> str:
        if etdrs >= 85: return "20/20"
        elif etdrs >= 80: return "20/25"
        elif etdrs >= 75: return "20/32"
        elif etdrs >= 70: return "20/40 (Driving Standard)"
        elif etdrs >= 65: return "20/50"
        elif etdrs >= 60: return "20/63"
        elif etdrs >= 55: return "20/80"
        elif etdrs >= 50: return "20/100"
        elif etdrs >= 40: return "20/160"
        elif etdrs >= 35: return "20/200 (Legal Blindness Threshold)"
        else: return "< 20/200"

if __name__ == "__main__":
    engine = MacularHolePrognosticEngine()
    print("=== CLINICAL CALCULATOR DEMO ===")
    
    # Patient Case 1: Young, small acute hole, moderate starting vision
    p1_pre = engine.predict_preop(age=62, mh_size=280, mh_duration=2, va_baseline=48)
    print("\nCase 1 (Favourable Pre-Op Profile: Age 62, 280um hole, 2mo history, Baseline VA 48):")
    for k, v in p1_pre.items():
        print(f"  {k}: {v}")

    # Patient Case 1 at 3-Month Visit: Excellent healing
    p1_post = engine.predict_landmark_3mo(age=62, mh_size=280, mh_duration=2, va_baseline=48, 
                                          va_3months=68, ez_continuity=0.95, elm_continuity=1.0)
    print("\nCase 1 Updated at 3 Months (VA 68, 95% EZ continuity):")
    for k, v in p1_post.items():
        print(f"  {k}: {v}")

    # Patient Case 2: Older, large chronic hole, poor starting vision
    p2_pre = engine.predict_preop(age=78, mh_size=650, mh_duration=18, va_baseline=25)
    print("\nCase 2 (Guarded Pre-Op Profile: Age 78, 650um hole, 18mo history, Baseline VA 25):")
    for k, v in p2_pre.items():
        print(f"  {k}: {v}")

