from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATASET_DIR = Path(__file__).resolve().parent
SEED = 42
OUTER_SPLITS = 5
OUTER_REPEATS = 5
INNER_SPLITS = 4
BASE_MODEL_C = 0.1
STACKER_C = 0.25

CLINICAL_FEATURES = [
    "age",
    "sex",
    "pseudophakic",
    "mh_duration",
    "elevated_edge",
    "mh_size",
    "VA_baseline",
]
CATEGORICAL_FEATURES = ["sex", "pseudophakic", "elevated_edge"]
OCT_FEATURE_BASES = [
    "ELM_area_px",
    "EZ_area_px",
    "RPE_area_px",
    "Cysts_area_px",
    "MH_area_px",
    "MH_component_1_width_px",
    "MH_component_1_height_px",
    "ERM_presence",
    "VMT_presence",
]


def build_pipeline(features: list[str]) -> Pipeline:
    categorical = [name for name in features if name in CATEGORICAL_FEATURES]
    numeric = [name for name in features if name not in categorical]
    transformers = [
        (
            "numeric",
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            ),
            numeric,
        )
    ]
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )
    return Pipeline(
        [
            ("preprocessing", ColumnTransformer(transformers)),
            (
                "classifier",
                LogisticRegression(
                    C=BASE_MODEL_C,
                    penalty="l2",
                    solver="liblinear",
                    max_iter=3000,
                    random_state=SEED,
                ),
            ),
        ]
    )


def probabilities_to_logits(probabilities: np.ndarray) -> np.ndarray:
    clipped = np.clip(probabilities, 1e-5, 1 - 1e-5)
    return np.log(clipped / (1 - clipped))


def classification_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict:
    prediction = (probability >= 0.5).astype(int)
    return {
        "ROC_AUC": roc_auc_score(y_true, probability),
        "PR_AUC": average_precision_score(y_true, probability),
        "Accuracy": accuracy_score(y_true, prediction),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, prediction),
        "Sensitivity": recall_score(y_true, prediction, zero_division=0),
        "Specificity": recall_score(
            y_true, prediction, pos_label=0, zero_division=0
        ),
        "Brier": brier_score_loss(y_true, probability),
    }


def make_patient_table() -> tuple[pd.DataFrame, np.ndarray]:
    clinical = pd.read_csv(DATASET_DIR / "primary_prediction_cohort.csv")
    clinical = clinical.replace(-9, np.nan)
    oct_features = pd.read_csv(
        DATASET_DIR / "baseline_oct_enhanced_patient_features.csv"
    )
    data = clinical.merge(
        oct_features,
        on="Patient_ID",
        how="inner",
        validate="one_to_one",
    )
    data = data.dropna(subset=["VA_baseline", "VA_12months"]).copy()
    data["target_20_letter_gain"] = (
        data["VA_12months"] - data["VA_baseline"] >= 20
    ).astype(int)

    for base in OCT_FEATURE_BASES:
        horizontal = f"{base}_H"
        vertical = f"{base}_V"
        if horizontal not in data or vertical not in data:
            raise ValueError(f"Missing expected orientation columns for {base}")
        values = data[[horizontal, vertical]]
        data[f"{base}_mean_HV"] = values.mean(axis=1)
        data[f"{base}_asymmetry_HV"] = (values[horizontal] - values[vertical]).abs()

    orientation_columns = [
        col
        for col in oct_features.columns
        if col.endswith(("_H", "_V"))
    ]
    horizontal_columns = [col for col in orientation_columns if col.endswith("_H")]
    vertical_columns = [col for col in orientation_columns if col.endswith("_V")]
    data["has_H_scan"] = data[horizontal_columns].notna().any(axis=1).astype(int)
    data["has_V_scan"] = data[vertical_columns].notna().any(axis=1).astype(int)

    morphology_features = [
        f"{base}_{summary}"
        for base in OCT_FEATURE_BASES
        for summary in ("mean_HV", "asymmetry_HV")
    ] + ["has_H_scan", "has_V_scan"]

    feature_columns = CLINICAL_FEATURES + morphology_features
    patient_data = data[["Patient_ID", "target_20_letter_gain"] + feature_columns]
    if patient_data["Patient_ID"].duplicated().any():
        raise ValueError("Expected one row per patient in the prediction cohort")
    return patient_data, np.asarray(morphology_features)


def out_of_fold_probabilities(
    model: Pipeline,
    features: list[str],
    x: pd.DataFrame,
    y: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    oof_probability = np.full(len(y), np.nan, dtype=float)
    for train_index, validation_index in splits:
        fold_model = clone(model)
        fold_model.fit(x.iloc[train_index][features], y[train_index])
        oof_probability[validation_index] = fold_model.predict_proba(
            x.iloc[validation_index][features]
        )[:, 1]
    if not np.isfinite(oof_probability).all():
        raise ValueError("Failed to generate complete out-of-fold probabilities")
    return oof_probability


def run_experiment() -> tuple[pd.DataFrame, pd.DataFrame]:
    data, morphology_array = make_patient_table()
    morphology_features = morphology_array.tolist()
    y = data["target_20_letter_gain"].to_numpy()
    clinical_model = build_pipeline(CLINICAL_FEATURES)
    oct_model = build_pipeline(morphology_features)
    joint_features = CLINICAL_FEATURES + morphology_features
    joint_model = build_pipeline(joint_features)
    baseline_va_model = build_pipeline(["VA_baseline"])

    outer_cv = RepeatedStratifiedKFold(
        n_splits=OUTER_SPLITS,
        n_repeats=OUTER_REPEATS,
        random_state=SEED,
    )
    fold_results = []
    split_count = outer_cv.get_n_splits(data, y)

    print(
        f"Patients: {len(data)}; positive outcomes: {int(y.sum())} "
        f"({y.mean():.1%}); outer evaluations: {split_count}",
        flush=True,
    )
    print(
        "Hybrid model: clinical anchor + compact H/V morphology + "
        "out-of-fold late fusion.",
        flush=True,
    )

    for split_number, (train_index, test_index) in enumerate(
        outer_cv.split(data, y), start=1
    ):
        x_train = data.iloc[train_index]
        x_test = data.iloc[test_index]
        y_train = y[train_index]
        y_test = y[test_index]

        model_specs = [
            ("Baseline VA only", baseline_va_model, ["VA_baseline"]),
            ("Clinical only", clinical_model, CLINICAL_FEATURES),
            ("OCT morphology only", oct_model, morphology_features),
            ("Clinical + OCT joint", joint_model, joint_features),
        ]
        test_probabilities = {}
        for name, model, features in model_specs:
            fitted = clone(model)
            fitted.fit(x_train[features], y_train)
            test_probabilities[name] = fitted.predict_proba(x_test[features])[:, 1]

        inner_cv = StratifiedKFold(
            n_splits=INNER_SPLITS,
            shuffle=True,
            random_state=SEED + split_number,
        )
        inner_splits = list(inner_cv.split(x_train, y_train))
        clinical_oof = out_of_fold_probabilities(
            clinical_model,
            CLINICAL_FEATURES,
            x_train,
            y_train,
            inner_splits,
        )
        oct_oof = out_of_fold_probabilities(
            oct_model,
            morphology_features,
            x_train,
            y_train,
            inner_splits,
        )
        stacker_train = np.column_stack(
            [
                probabilities_to_logits(clinical_oof),
                probabilities_to_logits(oct_oof),
            ]
        )
        stacker_test = np.column_stack(
            [
                probabilities_to_logits(test_probabilities["Clinical only"]),
                probabilities_to_logits(test_probabilities["OCT morphology only"]),
            ]
        )
        stacker = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=STACKER_C,
                        penalty="l2",
                        solver="liblinear",
                        max_iter=2000,
                        random_state=SEED,
                    ),
                ),
            ]
        )
        stacker.fit(stacker_train, y_train)
        test_probabilities["Clinical + OCT late fusion"] = (
            stacker.predict_proba(stacker_test)[:, 1]
        )

        for name, probability in test_probabilities.items():
            fold_results.append(
                {
                    "Outer_Split": split_number,
                    "N_Train": len(train_index),
                    "N_Test": len(test_index),
                    "N_Positive_Test": int(y_test.sum()),
                    "Model": name,
                    **classification_metrics(y_test, probability),
                }
            )
        if split_number % OUTER_SPLITS == 0:
            print(
                f"Completed {split_number}/{split_count} outer evaluations.",
                flush=True,
            )

    folds = pd.DataFrame(fold_results)
    metrics = [
        "ROC_AUC",
        "PR_AUC",
        "Accuracy",
        "Balanced_Accuracy",
        "Sensitivity",
        "Specificity",
        "Brier",
    ]
    summary = (
        folds.groupby("Model")[metrics]
        .agg(["mean", "std"])
        .sort_values(("ROC_AUC", "mean"), ascending=False)
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()

    fold_path = DATASET_DIR / "clinical_anatomy_fusion_fold_results.csv"
    summary_path = DATASET_DIR / "clinical_anatomy_fusion_results.csv"
    folds.to_csv(fold_path, index=False)
    summary.to_csv(summary_path, index=False)

    print("\nRepeated-CV results (mean +/- SD; descriptive):", flush=True)
    for row in summary.to_dict("records"):
        print(row, flush=True)
    print(f"\nSaved fold results: {fold_path}", flush=True)
    print(f"Saved summary: {summary_path}", flush=True)
    return folds, summary


if __name__ == "__main__":
    run_experiment()
