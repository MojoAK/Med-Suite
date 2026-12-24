import numpy as np


def calibrate_pixels(ds) -> np.ndarray:
    if "PixelData" not in ds:
        raise ValueError("DICOM dataset has no PixelData.")

    raw = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return raw * slope + intercept


def extract_summary(ds) -> dict:
    return {
        "modality": getattr(ds, "Modality", "N/A"),
        "rows": int(getattr(ds, "Rows", 0)),
        "columns": int(getattr(ds, "Columns", 0)),
        "has_patient_id": hasattr(ds, "PatientID"),
        "has_patient_name": hasattr(ds, "PatientName"),
        "has_study_date": hasattr(ds, "StudyDate"),
    }
def deidentify_dataset(ds, keep_study_date: bool = True):
    cleaned = ds.copy()
    tags_to_remove = [
        "PatientName",
        "PatientID",
        "PatientBirthDate",
        "PatientSex",
        "ReferringPhysicianName",
    ]
    if not keep_study_date:
        tags_to_remove.append("StudyDate")

    for tag in tags_to_remove:
        if tag in cleaned:
            delattr(cleaned, tag)

    return cleaned