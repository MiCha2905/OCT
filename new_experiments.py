"""
New Experiments — Macular Hole OCT Dataset
==========================================
Experiment 1: Compute MHI / HFF from baseline masks + test in CV
Experiment 2: Extract post-operative ELM/EZ features (2wks, 3mo) + test in CV

Both compare against the existing clinical-only baseline (ROC-AUC ~0.764).
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image
from scipy import ndimage
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, recall_score, roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

DATASET_DIR = Path(__file__).resolve().parent
SEED = 42
OUTER_SPLITS = 5
OUTER_REPEATS = 5
INNER_SPLITS = 4
C_VALUES = [0.01, 0.1, 1.0, 10.0]

CLINICAL_FEATURES = ["age", "sex", "pseudophakic", "mh_duration", "elevated_edge", "mh_size", "VA_baseline"]
CATEGORICAL_FEATURES = ["sex", "pseudophakic", "elevated_edge"]

CLASS_MAP = {
    0: "background",
    1: "ELM",
    2: "EZ",
    3: "MH",
    4: "Cysts",
    5: "Fluid",
    7: "VMT",
    9: "ERM",
}

# ─────────────────────────────────────────────
# SHARED UTILITIES
# ─────────────────────────────────────────────

def build_pipeline(features: list[str], C: float = 0.1) -> Pipeline:
    categorical = [f for f in features if f in CATEGORICAL_FEATURES]
    numeric = [f for f in features if f not in categorical]
    transformers = [("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                                      ("scl", StandardScaler())]), numeric)]
    if categorical:
        transformers.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                              ("enc", OneHotEncoder(handle_unknown="ignore"))]), categorical))
    return Pipeline([("pre", ColumnTransformer(transformers)),
                     ("clf", LogisticRegression(C=C, penalty="l2", solver="liblinear",
                                                max_iter=3000, random_state=SEED))])


def score_metrics(y_true: np.ndarray, prob: np.ndarray) -> dict:
    pred = (prob >= 0.5).astype(int)
    return {
        "ROC_AUC": roc_auc_score(y_true, prob),
        "PR_AUC":  average_precision_score(y_true, prob),
        "Brier":   brier_score_loss(y_true, prob),
        "Accuracy": accuracy_score(y_true, pred),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, pred),
        "Sensitivity": recall_score(y_true, pred, zero_division=0),
        "Specificity": recall_score(y_true, pred, pos_label=0, zero_division=0),
    }


def run_nested_cv(data: pd.DataFrame, feature_sets: dict[str, list[str]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run 5×5 repeated nested stratified CV for all feature sets."""
    y = data["target_20_letter_gain"].to_numpy()
    outer_cv = RepeatedStratifiedKFold(n_splits=OUTER_SPLITS, n_repeats=OUTER_REPEATS, random_state=SEED)

    fold_rows = []
    for split_num, (train_idx, test_idx) in enumerate(outer_cv.split(data, y), 1):
        x_train, x_test = data.iloc[train_idx], data.iloc[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        inner_cv = StratifiedKFold(n_splits=INNER_SPLITS, shuffle=True, random_state=SEED + split_num)

        for name, features in feature_sets.items():
            avail = [f for f in features if f in data.columns]
            pipeline = build_pipeline(avail)
            gs = GridSearchCV(pipeline, {"clf__C": C_VALUES}, scoring="roc_auc",
                              cv=inner_cv, refit=True, n_jobs=-1, error_score="raise")
            gs.fit(x_train[avail], y_train)
            prob = gs.predict_proba(x_test[avail])[:, 1]
            fold_rows.append({
                "Outer_Split": split_num,
                "N_Train": len(train_idx), "N_Test": len(test_idx),
                "N_Positive_Test": int(y_test.sum()),
                "Model": name, "Best_C": gs.best_params_["clf__C"],
                **score_metrics(y_test, prob),
            })

        if split_num % OUTER_SPLITS == 0:
            print(f"  Completed {split_num}/{OUTER_SPLITS * OUTER_REPEATS} outer folds", flush=True)

    folds = pd.DataFrame(fold_rows)
    metrics = ["ROC_AUC", "PR_AUC", "Brier", "Accuracy", "Balanced_Accuracy", "Sensitivity", "Specificity"]
    summary = (folds.groupby("Model")[metrics]
               .agg(["mean", "std"])
               .sort_values(("ROC_AUC", "mean"), ascending=False))
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    return folds.reset_index(drop=True), summary.reset_index()


# ─────────────────────────────────────────────
# EXPERIMENT 1: MHI / HFF from baseline masks
# ─────────────────────────────────────────────

def compute_mhi_hff_from_mask(mask_path: str) -> dict:
    """
    Extract MH geometry from a segmentation mask and compute MHI and HFF.

    MHI = hole_height / hole_base_width
    HFF approximation: (left_arm + right_arm) / base_width
      where arms = width of ELM layer on each side of the hole centre.
    """
    mask = np.array(Image.open(mask_path))
    H, W = mask.shape
    result = {
        "MH_area_px": 0, "MH_base_width_px": 0, "MH_height_px": 0,
        "MHI": np.nan, "HFF": np.nan,
        "ELM_area_px": 0, "ELM_left_arm_px": 0, "ELM_right_arm_px": 0,
        "EZ_area_px": 0, "MH_present": 0,
    }

    # --- MH geometry (class 3) ---
    mh_mask = (mask == 3).astype(np.uint8)
    result["MH_area_px"] = int(mh_mask.sum())
    result["MH_present"] = int(result["MH_area_px"] > 0)

    if result["MH_area_px"] > 0:
        rows_with_mh = np.where(mh_mask.any(axis=1))[0]
        cols_with_mh = np.where(mh_mask.any(axis=0))[0]
        result["MH_height_px"] = int(rows_with_mh[-1] - rows_with_mh[0] + 1)

        # Base width: measure at the widest row of the MH (closest to RPE = bottom)
        # Use the bottom 30% of MH rows for base measurement
        bottom_rows = rows_with_mh[int(len(rows_with_mh) * 0.7):]
        base_widths = [int(mh_mask[r].sum()) for r in bottom_rows]
        result["MH_base_width_px"] = int(np.max(base_widths)) if base_widths else 0

        if result["MH_base_width_px"] > 0 and result["MH_height_px"] > 0:
            result["MHI"] = round(result["MH_height_px"] / result["MH_base_width_px"], 4)

        # --- HFF: use ELM arms flanking the MH centre column ---
        elm_mask = (mask == 1).astype(np.uint8)
        mh_centre_col = int(cols_with_mh.mean())
        mh_top_row = int(rows_with_mh[0])

        # ELM pixels to the LEFT of MH centre, above MH region
        elm_left = elm_mask[:mh_top_row, :mh_centre_col]
        elm_right = elm_mask[:mh_top_row, mh_centre_col:]

        # Arm = horizontal span of ELM on each side
        left_cols = np.where(elm_left.any(axis=0))[0]
        right_cols = np.where(elm_right.any(axis=0))[0]
        left_arm = int(left_cols[-1] - left_cols[0] + 1) if len(left_cols) > 0 else 0
        right_arm = int(right_cols[-1] - right_cols[0] + 1) if len(right_cols) > 0 else 0

        result["ELM_left_arm_px"] = left_arm
        result["ELM_right_arm_px"] = right_arm

        if result["MH_base_width_px"] > 0:
            result["HFF"] = round((left_arm + right_arm) / result["MH_base_width_px"], 4)

    # --- Layer areas ---
    result["ELM_area_px"] = int((mask == 1).sum())
    result["EZ_area_px"]  = int((mask == 2).sum())

    return result


def run_experiment_1():
    print("\n" + "="*60)
    print("EXPERIMENT 1: MHI / HFF from baseline masks")
    print("="*60)

    # Load primary cohort
    cohort = pd.read_csv(DATASET_DIR / "primary_prediction_cohort.csv")
    cohort = cohort.replace(-9, np.nan)
    cohort = cohort.dropna(subset=["VA_baseline", "VA_12months"])
    cohort["target_20_letter_gain"] = ((cohort["VA_12months"] - cohort["VA_baseline"]) >= 20).astype(int)

    # Load master index for baseline masks
    idx = pd.read_csv(DATASET_DIR / "master_oct_mask_index.csv")
    baseline_idx = idx[idx["Timepoint"] == "baseline"].copy()

    print(f"Computing MHI/HFF for {len(baseline_idx)} baseline scans...", flush=True)

    scan_features = []
    for _, row in baseline_idx.iterrows():
        mask_path = row["Mask_Path"]
        if not Path(mask_path).exists():
            continue
        feats = compute_mhi_hff_from_mask(mask_path)
        feats["Patient_ID"] = int(row["Patient_ID"])
        feats["Orientation"] = row["Filename"].split("_")[-1].replace(".png", "").replace(".tiff", "")
        scan_features.append(feats)

    scan_df = pd.DataFrame(scan_features)
    print(f"  Extracted features for {len(scan_df)} scans from {scan_df['Patient_ID'].nunique()} patients")

    # Aggregate per patient: mean of H and V
    numeric_cols = ["MH_area_px", "MH_base_width_px", "MH_height_px",
                    "MHI", "HFF", "ELM_area_px", "ELM_left_arm_px",
                    "ELM_right_arm_px", "EZ_area_px", "MH_present"]
    patient_feats = scan_df.groupby("Patient_ID")[numeric_cols].mean().reset_index()
    patient_feats.columns = ["Patient_ID"] + [f"{c}_mean" for c in numeric_cols]

    # Save scan-level and patient-level features
    scan_df.to_csv(DATASET_DIR / "mhi_hff_scan_features.csv", index=False)
    patient_feats.to_csv(DATASET_DIR / "mhi_hff_patient_features.csv", index=False)
    print(f"  Saved mhi_hff_scan_features.csv and mhi_hff_patient_features.csv")

    # Quick stats
    mhi_valid = scan_df["MHI"].dropna()
    hff_valid = scan_df["HFF"].dropna()
    mh_present = scan_df["MH_present"].sum()
    print(f"\n  MH present in {mh_present}/{len(scan_df)} scans ({100*mh_present/len(scan_df):.1f}%)")
    if len(mhi_valid) > 0:
        print(f"  MHI: mean={mhi_valid.mean():.3f}, median={mhi_valid.median():.3f}, "
              f"min={mhi_valid.min():.3f}, max={mhi_valid.max():.3f}")
        print(f"  MHI >= 0.5 (favourable): {(mhi_valid >= 0.5).sum()}/{len(mhi_valid)} ({100*(mhi_valid>=0.5).mean():.1f}%)")
    if len(hff_valid) > 0:
        print(f"  HFF: mean={hff_valid.mean():.3f}, median={hff_valid.median():.3f}, "
              f"min={hff_valid.min():.3f}, max={hff_valid.max():.3f}")
        print(f"  HFF >= 0.9 (favourable): {(hff_valid >= 0.9).sum()}/{len(hff_valid)} ({100*(hff_valid>=0.9).mean():.1f}%)")

    # Merge with cohort
    data = cohort.merge(patient_feats, on="Patient_ID", how="inner")
    print(f"\n  Patients with MHI/HFF data: {len(data)}")
    print(f"  Positive class (>=20 letter gain): {data['target_20_letter_gain'].sum()}/{len(data)}")

    mhi_hff_features = [c for c in patient_feats.columns if c != "Patient_ID"]

    feature_sets = {
        "Clinical only":           CLINICAL_FEATURES,
        "MHI + HFF only":          ["MHI_mean", "HFF_mean"],
        "Clinical + MHI + HFF":    CLINICAL_FEATURES + ["MHI_mean", "HFF_mean"],
        "Clinical + All MH geom":  CLINICAL_FEATURES + mhi_hff_features,
        "VA_baseline only":        ["VA_baseline"],
    }

    print(f"\n  Running 5×5 nested CV...", flush=True)
    folds, summary = run_nested_cv(data, feature_sets)

    folds.to_csv(DATASET_DIR / "exp1_mhi_hff_fold_results.csv", index=False)
    summary.to_csv(DATASET_DIR / "exp1_mhi_hff_results.csv", index=False)

    print("\n  === EXPERIMENT 1 RESULTS ===")
    for _, row in summary.iterrows():
        auc_m = row["ROC_AUC_mean"]
        auc_s = row["ROC_AUC_std"]
        pr_m  = row["PR_AUC_mean"]
        sens  = row["Sensitivity_mean"]
        spec  = row["Specificity_mean"]
        print(f"  {row['Model']:<35} ROC-AUC={auc_m:.3f}±{auc_s:.3f}  PR-AUC={pr_m:.3f}  Sens={sens:.3f}  Spec={spec:.3f}")

    return folds, summary


# ─────────────────────────────────────────────────────────────
# EXPERIMENT 2: Post-operative ELM / EZ features
# ─────────────────────────────────────────────────────────────

def extract_postop_layer_features(mask_path: str) -> dict:
    """
    Extract ELM and EZ area and continuity from a post-op mask.
    Post-op: MH should be closed (class 3 absent or tiny), ELM/EZ restoring.
    """
    mask = np.array(Image.open(mask_path))
    H, W = mask.shape

    result = {
        "ELM_area_px": 0, "EZ_area_px": 0,
        "ELM_continuity": 0.0, "EZ_continuity": 0.0,
        "ELM_foveal_width_px": 0, "EZ_foveal_width_px": 0,
        "MH_residual_px": 0, "MH_closed": 1,
        "Cysts_area_px": 0, "Fluid_area_px": 0,
    }

    # Layer areas
    result["ELM_area_px"]      = int((mask == 1).sum())
    result["EZ_area_px"]       = int((mask == 2).sum())
    result["MH_residual_px"]   = int((mask == 3).sum())
    result["Cysts_area_px"]    = int((mask == 4).sum())
    result["Fluid_area_px"]    = int((mask == 5).sum())
    result["MH_closed"]        = int(result["MH_residual_px"] == 0)

    # ELM / EZ continuity: fraction of central columns (middle 50% of image width)
    # where the layer is present in at least 1 pixel (row)
    centre_start = W // 4
    centre_end   = 3 * W // 4

    for cls, key in [(1, "ELM"), (2, "EZ")]:
        layer = (mask[:, centre_start:centre_end] == cls)
        cols_present = layer.any(axis=0).sum()
        continuity = cols_present / (centre_end - centre_start)
        result[f"{key}_continuity"] = round(float(continuity), 4)

        # Foveal width: width of the layer in the central 50% region
        result[f"{key}_foveal_width_px"] = int(cols_present)

    return result


def run_experiment_2():
    print("\n" + "="*60)
    print("EXPERIMENT 2: Post-operative ELM/EZ features (2wks + 3mo)")
    print("="*60)

    cohort = pd.read_csv(DATASET_DIR / "primary_prediction_cohort.csv")
    cohort = cohort.replace(-9, np.nan)
    cohort = cohort.dropna(subset=["VA_baseline", "VA_12months"])
    cohort["target_20_letter_gain"] = ((cohort["VA_12months"] - cohort["VA_baseline"]) >= 20).astype(int)

    idx = pd.read_csv(DATASET_DIR / "master_oct_mask_index.csv")
    cohort_ids = set(cohort["Patient_ID"].astype(int).astype(str))

    all_postop = []
    for tp in ["2weeks", "3months"]:
        tp_idx = idx[(idx["Timepoint"] == tp) & (idx["Patient_ID"].astype(str).isin(cohort_ids))]
        print(f"\nExtracting {tp} features: {len(tp_idx)} scans from {tp_idx['Patient_ID'].nunique()} patients", flush=True)

        for _, row in tp_idx.iterrows():
            mask_path = row["Mask_Path"]
            if not Path(mask_path).exists():
                continue
            feats = extract_postop_layer_features(mask_path)
            feats["Patient_ID"] = int(row["Patient_ID"])
            feats["Timepoint"]  = tp
            feats["Orientation"] = row["Filename"].split("_")[-1].replace(".png", "").replace(".tiff", "")
            all_postop.append(feats)

    postop_df = pd.DataFrame(all_postop)
    postop_df.to_csv(DATASET_DIR / "postop_elm_ez_scan_features.csv", index=False)
    print(f"\n  Total post-op scan features: {len(postop_df)} rows")

    # Aggregate per patient per timepoint, then pivot wide
    numeric_cols = ["ELM_area_px", "EZ_area_px", "ELM_continuity", "EZ_continuity",
                    "ELM_foveal_width_px", "EZ_foveal_width_px",
                    "MH_residual_px", "MH_closed", "Cysts_area_px", "Fluid_area_px"]

    patient_postop_frames = []
    for tp in ["2weeks", "3months"]:
        tp_df = postop_df[postop_df["Timepoint"] == tp]
        agg = tp_df.groupby("Patient_ID")[numeric_cols].mean().reset_index()
        agg.columns = ["Patient_ID"] + [f"{c}_{tp}" for c in numeric_cols]
        patient_postop_frames.append(agg)

    # Merge timepoints
    patient_postop = patient_postop_frames[0]
    for frame in patient_postop_frames[1:]:
        patient_postop = patient_postop.merge(frame, on="Patient_ID", how="outer")

    patient_postop.to_csv(DATASET_DIR / "postop_elm_ez_patient_features.csv", index=False)
    print(f"  Saved postop_elm_ez_patient_features.csv ({len(patient_postop)} patients)")

    # Print post-op stats
    for tp in ["2weeks", "3months"]:
        tp_data = postop_df[postop_df["Timepoint"] == tp]
        if len(tp_data) == 0:
            continue
        mh_closed = tp_data["MH_closed"].mean() * 100
        elm_cont  = tp_data["ELM_continuity"].mean()
        ez_cont   = tp_data["EZ_continuity"].mean()
        print(f"\n  {tp}: MH closed={mh_closed:.1f}%, ELM continuity={elm_cont:.3f}, EZ continuity={ez_cont:.3f}")

    # Merge with cohort and run CV
    data_base = cohort.merge(patient_postop, on="Patient_ID", how="left")
    print(f"\n  Patients with any post-op OCT data: {data_base['Patient_ID'].nunique()}")

    # Feature sets
    postop_2wk_cols    = [c for c in patient_postop.columns if "2weeks" in c]
    postop_3mo_cols    = [c for c in patient_postop.columns if "3months" in c]
    postop_all_cols    = postop_2wk_cols + postop_3mo_cols
    elm_ez_2wk         = [c for c in postop_2wk_cols if "ELM" in c or "EZ" in c or "MH_closed" in c]
    elm_ez_3mo         = [c for c in postop_3mo_cols if "ELM" in c or "EZ" in c or "MH_closed" in c]

    feature_sets = {
        "VA_baseline only":                      ["VA_baseline"],
        "Clinical only":                         CLINICAL_FEATURES,
        "Post-op ELM/EZ (2wks) only":           elm_ez_2wk,
        "Post-op ELM/EZ (3mo) only":            elm_ez_3mo,
        "Clinical + Post-op ELM/EZ (2wks)":     CLINICAL_FEATURES + elm_ez_2wk,
        "Clinical + Post-op ELM/EZ (3mo)":      CLINICAL_FEATURES + elm_ez_3mo,
        "Clinical + Post-op ELM/EZ (2wks+3mo)": CLINICAL_FEATURES + postop_all_cols,
    }

    print(f"\n  Running 5×5 nested CV for {len(feature_sets)} feature sets...", flush=True)
    folds, summary = run_nested_cv(data_base, feature_sets)

    folds.to_csv(DATASET_DIR / "exp2_postop_elm_ez_fold_results.csv", index=False)
    summary.to_csv(DATASET_DIR / "exp2_postop_elm_ez_results.csv", index=False)

    print("\n  === EXPERIMENT 2 RESULTS ===")
    for _, row in summary.iterrows():
        auc_m = row["ROC_AUC_mean"]
        auc_s = row["ROC_AUC_std"]
        pr_m  = row["PR_AUC_mean"]
        sens  = row["Sensitivity_mean"]
        spec  = row["Specificity_mean"]
        n_col = sum(1 for c in (feature_sets.get(row["Model"], [])) if c in data_base.columns)
        print(f"  {row['Model']:<45} ROC-AUC={auc_m:.3f}±{auc_s:.3f}  PR-AUC={pr_m:.3f}  Sens={sens:.3f}  Spec={spec:.3f}")

    return folds, summary


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("Starting new experiments...", flush=True)

    folds1, summary1 = run_experiment_1()
    folds2, summary2 = run_experiment_2()

    print("\n" + "="*60)
    print("COMBINED SUMMARY — Best ROC-AUC per experiment")
    print("="*60)
    print(f"{'Experiment':<50} {'Best ROC-AUC':>12}")
    print("-"*64)

    for _, row in summary1.head(3).iterrows():
        print(f"  Exp1 | {row['Model']:<44} {row['ROC_AUC_mean']:.3f} ± {row['ROC_AUC_std']:.3f}")

    for _, row in summary2.head(3).iterrows():
        print(f"  Exp2 | {row['Model']:<44} {row['ROC_AUC_mean']:.3f} ± {row['ROC_AUC_std']:.3f}")

    print("\nExisting baselines (from prior experiments):")
    print("  Clinical only (original):                  0.764 ± 0.071")
    print("  VA_baseline only (original):               0.794 ± 0.064")
    print("\nAll results saved to Dataset/ directory.")

