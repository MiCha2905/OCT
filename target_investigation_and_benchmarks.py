"""
Benchmarking Clinically Relevant Targets & Non-linear Models
===========================================================
This script investigates:
1. TARGET 1: Functional Success -> Final VA >= 70 letters (Snellen 20/40 driving standard)
   - 52.1% prevalence (perfect balance)
   - Evaluates whether Clinical + Baseline OCT + 3-month EZ/ELM improves prediction.
2. TARGET 2: Clinically Meaningful Improvement -> Gain >= 15 letters (3 lines, standard FDA/ETDRS endpoint)
3. Non-linear ensemble model comparison:
   - Logistic Regression (tuned L2)
   - Random Forest Classifier
   - Gradient Boosting Classifier
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, recall_score, roc_auc_score
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATASET_DIR = Path(__file__).resolve().parent
SEED = 42
OUTER_SPLITS = 5
OUTER_REPEATS = 5
INNER_SPLITS = 4

CLINICAL_FEATURES = ["age", "sex", "pseudophakic", "mh_duration", "elevated_edge", "mh_size", "VA_baseline"]
CATEGORICAL_FEATURES = ["sex", "pseudophakic", "elevated_edge"]

def get_preprocessor(features: list[str]) -> ColumnTransformer:
    cat = [f for f in features if f in CATEGORICAL_FEATURES]
    num = [f for f in features if f not in cat]
    transformers = [
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), num)
    ]
    if cat:
        transformers.append(
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("enc", OneHotEncoder(handle_unknown="ignore"))]), cat)
        )
    return ColumnTransformer(transformers)

def evaluate_models_on_target(data: pd.DataFrame, target_col: str, feature_sets: dict[str, list[str]], target_name: str):
    print("\n" + "="*70)
    print(f"BENCHMARKING TARGET: {target_name} ({target_col})")
    print(f"Cohort N={len(data)}, Positive Rate: {data[target_col].mean():.1%} ({data[target_col].sum()}/{len(data)})")
    print("="*70)

    y = data[target_col].to_numpy()
    outer_cv = RepeatedStratifiedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS, random_state=SEED)

    fold_rows = []

    for split_num, (train_idx, test_idx) in enumerate(outer_cv.split(data, y), 1):
        x_train, x_test = data.iloc[train_idx], data.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        inner_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED + split_num)

        for feat_name, features in feature_sets.items():
            avail_cols = [c for c in features if c in data.columns]
            pre = get_preprocessor(avail_cols)

            # Model 1: Logistic Regression
            pipe_lr = Pipeline([("pre", pre), ("clf", LogisticRegression(penalty="l2", solver="liblinear", max_iter=3000, random_state=SEED))])
            gs_lr = GridSearchCV(pipe_lr, {"clf__C": [0.01, 0.1, 1.0, 10.0]}, scoring="roc_auc", cv=inner_cv, refit=True, n_jobs=-1)
            gs_lr.fit(x_train[avail_cols], y_train)
            prob_lr = gs_lr.predict_proba(x_test[avail_cols])[:, 1]

            # Model 2: Gradient Boosting
            pipe_gb = Pipeline([("pre", pre), ("clf", GradientBoostingClassifier(random_state=SEED, max_depth=3, n_estimators=50, subsample=0.8))])
            pipe_gb.fit(x_train[avail_cols], y_train)
            prob_gb = pipe_gb.predict_proba(x_test[avail_cols])[:, 1]

            # Model 3: Random Forest
            pipe_rf = Pipeline([("pre", pre), ("clf", RandomForestClassifier(random_state=SEED, max_depth=4, n_estimators=100))])
            pipe_rf.fit(x_train[avail_cols], y_train)
            prob_rf = pipe_rf.predict_proba(x_test[avail_cols])[:, 1]

            for model_type, prob in [("LogisticReg", prob_lr), ("GradientBoost", prob_gb), ("RandomForest", prob_rf)]:
                pred = (prob >= 0.5).astype(int)
                fold_rows.append({
                    "Outer_Split": split_num,
                    "Target": target_name,
                    "Feature_Set": feat_name,
                    "Model_Type": model_type,
                    "ROC_AUC": roc_auc_score(y_test, prob),
                    "PR_AUC": average_precision_score(y_test, prob),
                    "Accuracy": accuracy_score(y_test, pred),
                    "Balanced_Accuracy": balanced_accuracy_score(y_test, pred),
                    "Sensitivity": recall_score(y_test, pred, zero_division=0),
                    "Specificity": recall_score(y_test, pred, pos_label=0, zero_division=0),
                    "Brier": brier_score_loss(y_test, prob),
                })

        if split_num % 5 == 0:
            print(f"  Completed {split_num}/{OUTER_SPLITS * OUTER_REPEATS} outer evaluations...", flush=True)

    df_folds = pd.DataFrame(fold_rows)
    metrics = ["ROC_AUC", "PR_AUC", "Accuracy", "Balanced_Accuracy", "Sensitivity", "Specificity", "Brier"]
    summary = (df_folds.groupby(["Feature_Set", "Model_Type"])[metrics]
               .agg(["mean", "std"])
               .sort_values(("ROC_AUC", "mean"), ascending=False))
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary = summary.reset_index()

    print(f"\n--- TOP RESULTS FOR {target_name} ---")
    for _, row in summary.head(10).iterrows():
        print(f"  {row['Feature_Set']:<32} | {row['Model_Type']:<13} | ROC-AUC: {row['ROC_AUC_mean']:.3f} ± {row['ROC_AUC_std']:.3f} | PR-AUC: {row['PR_AUC_mean']:.3f}")

    return df_folds, summary

def main():
    cohort = pd.read_csv(DATASET_DIR / "primary_prediction_cohort.csv")
    cohort = cohort.replace(-9, np.nan).dropna(subset=["VA_baseline", "VA_12months"])

    mhi_hff = pd.read_csv(DATASET_DIR / "mhi_hff_patient_features.csv")
    postop = pd.read_csv(DATASET_DIR / "postop_elm_ez_patient_features.csv")
    oct_enhanced = pd.read_csv(DATASET_DIR / "baseline_oct_enhanced_patient_features.csv")

    df = cohort.merge(mhi_hff, on="Patient_ID", how="left")
    df = df.merge(postop, on="Patient_ID", how="left")

    # Construct clinically valid targets:
    # 1. Final VA >= 70 letters (20/40 driving standard)
    df["target_final_70"] = (df["VA_12months"] >= 70).astype(int)

    # 2. Gain >= 15 letters (FDA & standard ETDRS definition of visual recovery, 3 lines of vision)
    df["target_15_gain"] = ((df["VA_12months"] - df["VA_baseline"]) >= 15).astype(int)

    # Feature groups
    mh_geom_cols = ["MHI_mean", "HFF_mean", "MH_area_px_mean", "MH_base_width_px_mean", "MH_height_px_mean"]
    postop_3mo_cols = [c for c in postop.columns if "3months" in c and c != "Patient_ID"]
    ez_elm_key = ["EZ_continuity_3months", "ELM_continuity_3months", "EZ_area_px_3months", "ELM_area_px_3months"]

    feature_sets = {
        "VA_baseline only": ["VA_baseline"],
        "Clinical only": CLINICAL_FEATURES,
        "Clinical + Baseline MH Geom": CLINICAL_FEATURES + mh_geom_cols,
        "Clinical + 3mo EZ/ELM": CLINICAL_FEATURES + ez_elm_key,
        "Clinical + Baseline Geom + 3mo EZ/ELM": CLINICAL_FEATURES + mh_geom_cols + ez_elm_key,
        "Baseline OCT Geom only": mh_geom_cols,
        "3mo EZ/ELM only": ez_elm_key,
    }

    # Run Benchmark on Target 1: Final VA >= 70 letters
    folds_70, summary_70 = evaluate_models_on_target(df, "target_final_70", feature_sets, "Final VA >= 70 letters (20/40 Driving Vision)")
    summary_70.to_csv(DATASET_DIR / "target_final_70_benchmark_results.csv", index=False)

    # Run Benchmark on Target 2: 15-letter gain (Standard 3-line clinical recovery)
    folds_15, summary_15 = evaluate_models_on_target(df, "target_15_gain", feature_sets, "Gain >= 15 letters (3 Lines ETDRS)")
    summary_15.to_csv(DATASET_DIR / "target_15_gain_benchmark_results.csv", index=False)

if __name__ == "__main__":
    main()

