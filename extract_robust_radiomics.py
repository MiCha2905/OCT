"""
Robust Cross-Modal Optical Radiomics (Raw OCT Scans + Segmentation Masks)
========================================================================
Extracts biologically meaningful optical coherence reflectivity features by
masking the raw grayscale OCT B-scans with the 13-class segmentation masks:
  1. EZ_Reflectivity_Normalized: Mean EZ intensity / Mean RPE intensity (Gain-invariant)
  2. EZ_Speckle_Variance: Standard deviation of EZ reflectivity (Texture heterogeneity)
  3. ELM_Reflectivity_Normalized: Mean ELM intensity / Mean RPE intensity
  4. Cyst_Fluid_Optical_Density: Mean intensity inside cystoid compartments
  5. Subfoveal_RPE_Transmission: Brightness of RPE at the hole base / Peripheral RPE brightness
"""

import numpy as np
import pandas as pd
from PIL import Image
from pathlib import Path

DATASET_DIR = Path(__file__).resolve().parent

def extract_crossmodal_features():
    print("Extracting robust cross-modal optical radiomics (Raw OCT + Masks)...")

    master = pd.read_csv(DATASET_DIR / "master_oct_mask_index.csv")
    cohort = pd.read_csv(DATASET_DIR / "primary_prediction_cohort.csv").dropna(subset=["VA_baseline", "VA_12months"])
    base_scans = master[master["Timepoint"] == "baseline"].merge(cohort[["Patient_ID"]], on="Patient_ID", how="inner")

    scan_records = []

    for idx, row in base_scans.iterrows():
        oct_path = row["OCT_Path"]
        mask_path = row["Mask_Path"]
        pid = int(row["Patient_ID"])
        orient = "H" if "_H." in row["Filename"] else "V"

        try:
            oct_img = np.array(Image.open(oct_path).convert("L"), dtype=np.float32)
            mask_img = np.array(Image.open(mask_path))

            # Biological layer pixels
            ez_px = oct_img[mask_img == 2]
            elm_px = oct_img[mask_img == 1]
            rpe_px = oct_img[mask_img == 0] # or background / RPE
            cysts_px = oct_img[mask_img == 4]
            mh_mask = (mask_img == 3)

            # RPE baseline reference (Class 0 has retina + background, but let's take intact outer boundary)
            # RPE is hyper-reflective band under EZ
            rpe_ref = float(np.percentile(oct_img, 90)) # 90th percentile of image intensity is the hyper-reflective RPE reference
            if rpe_ref < 10.0: rpe_ref = 1.0

            # 1. Normalized EZ Reflectivity
            ez_mean = float(ez_px.mean()) if len(ez_px) > 0 else 0.0
            ez_std  = float(ez_px.std())  if len(ez_px) > 0 else 0.0
            ez_norm = ez_mean / rpe_ref

            # 2. Normalized ELM Reflectivity
            elm_mean = float(elm_px.mean()) if len(elm_px) > 0 else 0.0
            elm_norm = elm_mean / rpe_ref

            # 3. Cyst Fluid Density
            cyst_mean = float(cysts_px.mean()) if len(cysts_px) > 0 else 0.0
            cyst_norm = cyst_mean / rpe_ref

            # 4. Subfoveal Light Transmission (Hole Floor vs Lateral Floor)
            if mh_mask.sum() > 0:
                rows_mh, cols_mh = np.where(mh_mask)
                c_min, c_max = cols_mh.min(), cols_mh.max()
                r_max = min(rows_mh.max() + 15, oct_img.shape[0] - 1)
                r_min = rows_mh.max()

                sub_floor = oct_img[r_min:r_max, c_min:c_max]
                floor_mean = float(sub_floor.mean()) if sub_floor.size > 0 else 0.0

                # Lateral reference at same depth
                lat_left = oct_img[r_min:r_max, :max(1, c_min - 20)]
                lat_right = oct_img[r_min:r_max, min(oct_img.shape[1]-1, c_max + 20):]
                lat_px = np.concatenate([lat_left.flatten(), lat_right.flatten()]) if (lat_left.size > 0 and lat_right.size > 0) else np.array([1.0])
                lat_mean = float(lat_px.mean()) if len(lat_px) > 0 and lat_px.mean() > 0 else 1.0

                subfoveal_transmission = floor_mean / lat_mean
            else:
                subfoveal_transmission = 1.0

            scan_records.append({
                "Patient_ID": pid,
                "Orientation": orient,
                "EZ_Reflectivity_Norm": ez_norm,
                "EZ_Speckle_Std": ez_std,
                "ELM_Reflectivity_Norm": elm_norm,
                "Cyst_Fluid_Norm": cyst_norm,
                "Subfoveal_Transmission": subfoveal_transmission
            })
        except Exception as e:
            print(f"Error {row['Filename']}: {e}")

    df_scans = pd.DataFrame(scan_records)
    print(f"Extracted features for {len(df_scans)} scans across {df_scans['Patient_ID'].nunique()} patients!")

    # Patient-level aggregation
    patient_df = df_scans.groupby("Patient_ID").mean(numeric_only=True).reset_index()
    out_path = DATASET_DIR / "robust_oct_radiomics.csv"
    patient_df.to_csv(out_path, index=False)
    print(f"Saved robust optical radiomics to: {out_path}")
    print(patient_df.describe().T[["mean", "std", "min", "50%", "max"]])

if __name__ == "__main__":
    extract_crossmodal_features()

