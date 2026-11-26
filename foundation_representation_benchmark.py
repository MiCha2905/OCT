from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Dataset


DATASET_DIR = Path(__file__).resolve().parent
MODEL_NAME = "vit_base_patch14_dinov2.lvd142m"
MODEL_ID = "timm/vit_base_patch14_dinov2.lvd142m"
IMAGE_SIZE = 518
BATCH_SIZE = 4
SEED = 42
OUTER_SPLITS = 5
OUTER_REPEATS = 5
INNER_SPLITS = 4
C_VALUES = [0.01, 0.1, 1.0, 10.0]
PCA_COMPONENTS = [8, 16, 32, 64]

CLINICAL_NUMERIC = ["age", "mh_duration", "mh_size", "VA_baseline"]
CLINICAL_CATEGORICAL = ["sex", "pseudophakic", "elevated_edge"]
CLINICAL_FEATURES = CLINICAL_NUMERIC + CLINICAL_CATEGORICAL
OCT_BASES = [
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def prepare_image(path: Path) -> torch.Tensor:
    with Image.open(path) as source:
        rgba = source.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (0, 0, 0, 255))
        rgb = Image.alpha_composite(background, rgba).convert("RGB")

    width, height = rgb.size
    scale = IMAGE_SIZE / max(width, height)
    resized = rgb.resize(
        (round(width * scale), round(height * scale)),
        Image.Resampling.BICUBIC,
    )
    canvas = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (0, 0, 0))
    left = (IMAGE_SIZE - resized.width) // 2
    top = (IMAGE_SIZE - resized.height) // 2
    canvas.paste(resized, (left, top))

    pixels = np.asarray(canvas, dtype=np.float32) / 255.0
    pixels = np.moveaxis(pixels, -1, 0)
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    return torch.from_numpy((pixels - mean) / std)


class OCTDataset(Dataset):
    def __init__(self, rows: pd.DataFrame) -> None:
        self.rows = rows.reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int, str]:
        row = self.rows.iloc[index]
        return (
            prepare_image(Path(row["OCT_Path"])),
            int(row["Patient_ID"]),
            str(row["Orientation"]),
        )


def extract_dino_features(index: pd.DataFrame) -> pd.DataFrame:
    cache_path = DATASET_DIR / "dinov2_baseline_patient_embeddings.csv"
    if cache_path.exists():
        cached = pd.read_csv(cache_path)
        expected = set(index["Patient_ID"].astype(int))
        cached_ids = set(cached["Patient_ID"].astype(int))
        expected_model = cached.get("Model_ID", pd.Series(dtype=str))
        if cached_ids == expected and set(expected_model.astype(str)) == {MODEL_ID}:
            print(f"Using cached embeddings: {cache_path}", flush=True)
            return cached
        print("Embedding cache does not match cohort/model; recomputing.", flush=True)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Loading frozen {MODEL_NAME} on {device}.", flush=True)
    model = timm.create_model(
        MODEL_NAME,
        pretrained=True,
        pretrained_cfg_overlay={"hf_hub_id": None},
        num_classes=0,
    )
    model.eval().to(device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    data_loader = DataLoader(
        OCTDataset(index),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    scan_features: list[dict[str, float | int | str]] = []
    with torch.inference_mode():
        for batch_number, (images, patient_ids, orientations) in enumerate(
            data_loader, start=1
        ):
            outputs = model.forward_features(images.to(device))
            if outputs.ndim != 3:
                raise ValueError(
                    f"Expected ViT token output [batch, tokens, features], "
                    f"got shape {tuple(outputs.shape)}"
                )
            cls_embedding = outputs[:, 0].float().cpu().numpy()
            for patient_id, orientation, embedding in zip(
                patient_ids.tolist(), orientations, cls_embedding
            ):
                row: dict[str, float | int | str] = {
                    "Patient_ID": int(patient_id),
                    "Orientation": orientation,
                    "Model_ID": MODEL_ID,
                }
                row.update(
                    {
                        f"embedding_{column:03d}": float(value)
                        for column, value in enumerate(embedding)
                    }
                )
                scan_features.append(row)
            if batch_number % 10 == 0 or batch_number == len(data_loader):
                print(
                    f"Embedded batch {batch_number}/{len(data_loader)}.",
                    flush=True,
                )

    scan_df = pd.DataFrame(scan_features)
    embedding_columns = [
        column for column in scan_df if column.startswith("embedding_")
    ]
    patient_rows = []
    for patient_id, group in scan_df.groupby("Patient_ID", sort=True):
        by_orientation = group.set_index("Orientation")
        if by_orientation.index.duplicated().any():
            raise ValueError(f"Duplicate orientation for patient {patient_id}")
        horizontal = (
            by_orientation.loc["H", embedding_columns].to_numpy(dtype=float)
            if "H" in by_orientation.index
            else None
        )
        vertical = (
            by_orientation.loc["V", embedding_columns].to_numpy(dtype=float)
            if "V" in by_orientation.index
            else None
        )
        available = [embedding for embedding in (horizontal, vertical) if embedding is not None]
        mean_embedding = np.mean(available, axis=0)
        asymmetry = (
            np.abs(horizontal - vertical)
            if horizontal is not None and vertical is not None
            else np.full(len(embedding_columns), np.nan)
        )
        row = {
            "Patient_ID": int(patient_id),
            "Model_ID": MODEL_ID,
            "has_H_scan": int(horizontal is not None),
            "has_V_scan": int(vertical is not None),
        }
        row.update(
            {
                f"dino_mean_{column:03d}": float(value)
                for column, value in enumerate(mean_embedding)
            }
        )
        row.update(
            {
                f"dino_asymmetry_{column:03d}": float(value)
                for column, value in enumerate(asymmetry)
            }
        )
        patient_rows.append(row)

    patient_df = pd.DataFrame(patient_rows)
    if not np.isfinite(patient_df.filter(regex="^dino_mean_").to_numpy()).all():
        raise ValueError("Non-finite DINOv2 mean embeddings were produced")
    patient_df.to_csv(cache_path, index=False)
    print(f"Saved frozen embeddings: {cache_path}", flush=True)
    return patient_df


def assemble_data() -> tuple[pd.DataFrame, list[str], list[str]]:
    cohort = pd.read_csv(DATASET_DIR / "primary_prediction_cohort.csv")
    cohort = cohort.replace([-9, -7], np.nan)
    cohort = cohort.dropna(subset=["VA_baseline", "VA_12months"]).copy()
    cohort["target_20_letter_gain"] = (
        cohort["VA_12months"] - cohort["VA_baseline"] >= 20
    ).astype(int)

    anatomy = pd.read_csv(
        DATASET_DIR / "baseline_oct_enhanced_patient_features.csv"
    )
    data = cohort.merge(
        anatomy,
        on="Patient_ID",
        how="inner",
        validate="one_to_one",
    )

    index = pd.read_csv(DATASET_DIR / "master_oct_mask_index.csv")
    index = index[
        index["Timepoint"].eq("baseline")
        & index["Patient_ID"].isin(data["Patient_ID"])
    ].copy()
    index["Orientation"] = index["Filename"].str.extract(r"_(H|V)\.")[0]
    if index["Orientation"].isna().any():
        raise ValueError("Could not parse an H/V orientation from every baseline scan")
    if index.duplicated(["Patient_ID", "Orientation"]).any():
        raise ValueError("Found duplicate patient-orientation baseline scans")
    if not index["OCT_Path"].map(lambda path: Path(path).is_file()).all():
        raise FileNotFoundError("One or more baseline OCT image paths do not exist")
    unique_patients = data["Patient_ID"].nunique()
    if unique_patients != len(data):
        raise ValueError("Expected one outcome row per patient")

    embeddings = extract_dino_features(index)
    data = data.merge(
        embeddings,
        on="Patient_ID",
        how="inner",
        validate="one_to_one",
    )

    for base in OCT_BASES:
        horizontal = f"{base}_H"
        vertical = f"{base}_V"
        if horizontal not in data or vertical not in data:
            raise ValueError(f"Missing anatomical orientation features for {base}")
        data[f"anatomy_mean_{base}"] = data[[horizontal, vertical]].mean(axis=1)
        data[f"anatomy_asymmetry_{base}"] = (
            data[horizontal] - data[vertical]
        ).abs()

    anatomy_features = [
        f"anatomy_{summary}_{base}"
        for base in OCT_BASES
        for summary in ("mean", "asymmetry")
    ] + ["has_H_scan", "has_V_scan"]
    image_features = [
        column
        for column in data
        if column.startswith(("dino_mean_", "dino_asymmetry_"))
    ] + ["has_H_scan", "has_V_scan"]
    return data, anatomy_features, image_features


def make_model(
    clinical: bool,
    anatomy: bool,
    image: bool,
    anatomy_features: list[str],
    image_features: list[str],
) -> tuple[Pipeline, dict]:
    transformers = []
    if clinical:
        transformers.extend(
            [
                (
                    "clinical_numeric",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    CLINICAL_NUMERIC,
                ),
                (
                    "clinical_categorical",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore")),
                        ]
                    ),
                    CLINICAL_CATEGORICAL,
                ),
            ]
        )
    if anatomy:
        transformers.append(
            (
                "anatomy",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                anatomy_features,
            )
        )
    if image:
        transformers.append(
            (
                "image",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        (
                            "pca",
                            PCA(svd_solver="randomized", random_state=SEED),
                        ),
                    ]
                ),
                image_features,
            )
        )
    preprocessor = ColumnTransformer(transformers, remainder="drop")
    pipeline = Pipeline(
        [
            ("preprocessing", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    penalty="l2",
                    solver="liblinear",
                    max_iter=3000,
                    random_state=SEED,
                ),
            ),
        ]
    )
    parameter_grid: dict = {"classifier__C": C_VALUES}
    if image:
        parameter_grid["preprocessing__image__pca__n_components"] = PCA_COMPONENTS
    return pipeline, parameter_grid


def score(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    predicted = (probability >= 0.5).astype(int)
    return {
        "ROC_AUC": roc_auc_score(y_true, probability),
        "PR_AUC": average_precision_score(y_true, probability),
        "Brier": brier_score_loss(y_true, probability),
        "Accuracy": accuracy_score(y_true, predicted),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, predicted),
        "Sensitivity": recall_score(y_true, predicted, zero_division=0),
        "Specificity": recall_score(
            y_true, predicted, pos_label=0, zero_division=0
        ),
    }


def run_benchmark() -> tuple[pd.DataFrame, pd.DataFrame]:
    set_seed(SEED)
    data, anatomy_features, image_features = assemble_data()
    y = data["target_20_letter_gain"].to_numpy()
    if np.unique(y).size != 2:
        raise ValueError("The outcome must contain both classes")

    experiment_specs = [
        ("Clinical only", True, False, False),
        ("Anatomy only", False, True, False),
        ("Clinical + anatomy", True, True, False),
        ("DINOv2 only", False, False, True),
        ("Clinical + DINOv2", True, False, True),
        ("Clinical + anatomy + DINOv2", True, True, True),
    ]
    outer_cv = RepeatedStratifiedKFold(
        n_splits=OUTER_SPLITS,
        n_repeats=OUTER_REPEATS,
        random_state=SEED,
    )
    fold_rows = []
    split_count = outer_cv.get_n_splits(data, y)
    print(
        f"Patients: {len(data)}; positive outcome: {int(y.sum())}/{len(y)} "
        f"({y.mean():.1%}); outer evaluations: {split_count}",
        flush=True,
    )
    print(
        "All preprocessing, PCA, and regularization selection occur inside "
        "each outer training fold.",
        flush=True,
    )

    for split_number, (train_index, test_index) in enumerate(
        outer_cv.split(data, y), start=1
    ):
        train = data.iloc[train_index]
        test = data.iloc[test_index]
        y_train = y[train_index]
        y_test = y[test_index]
        inner_cv = StratifiedKFold(
            n_splits=INNER_SPLITS,
            shuffle=True,
            random_state=SEED + split_number,
        )

        for name, clinical, anatomy, image in experiment_specs:
            model, parameter_grid = make_model(
                clinical,
                anatomy,
                image,
                anatomy_features,
                image_features,
            )
            search = GridSearchCV(
                model,
                parameter_grid,
                scoring="roc_auc",
                cv=inner_cv,
                refit=True,
                n_jobs=1,
                error_score="raise",
            )
            search.fit(train, y_train)
            probability = search.predict_proba(test)[:, 1]
            fold_rows.append(
                {
                    "Outer_Split": split_number,
                    "N_Train": len(train_index),
                    "N_Test": len(test_index),
                    "N_Positive_Test": int(y_test.sum()),
                    "Model": name,
                    "Best_Params": str(search.best_params_),
                    **score(y_test, probability),
                }
            )
        if split_number % OUTER_SPLITS == 0:
            print(
                f"Completed {split_number}/{split_count} outer evaluations.",
                flush=True,
            )

    folds = pd.DataFrame(fold_rows)
    metrics = [
        "ROC_AUC",
        "PR_AUC",
        "Brier",
        "Accuracy",
        "Balanced_Accuracy",
        "Sensitivity",
        "Specificity",
    ]
    summary = (
        folds.groupby("Model")[metrics]
        .agg(["mean", "std"])
        .sort_values(("ROC_AUC", "mean"), ascending=False)
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    summary = summary.reset_index()
    fold_path = DATASET_DIR / "dinov2_representation_fold_results.csv"
    summary_path = DATASET_DIR / "dinov2_representation_results.csv"
    folds.to_csv(fold_path, index=False)
    summary.to_csv(summary_path, index=False)
    print("\nNested repeated-CV results (mean +/- SD; descriptive):", flush=True)
    for row in summary.to_dict("records"):
        print(row, flush=True)
    print(f"\nSaved: {fold_path}", flush=True)
    print(f"Saved: {summary_path}", flush=True)
    return folds, summary


if __name__ == "__main__":
    run_benchmark()
