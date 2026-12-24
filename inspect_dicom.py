import numpy as np
import pydicom
from pydicom.data import get_testdata_file

path = get_testdata_file("CT_small.dcm")
ds = pydicom.dcmread(path)

raw = ds.pixel_array

print("=== Basic Array Info ===")
print("shape:", raw.shape)
print("dtype:", raw.dtype)
print("raw min / max:", raw.min(), raw.max())

slope = float(getattr(ds, "RescaleSlope", 1.0))
intercept = float(getattr(ds, "RescaleIntercept", 0.0))
calibrated = raw.astype(np.float32) * slope + intercept

print("\n=== Calibration ===")
print("RescaleSlope:", slope, "| RescaleIntercept:", intercept)
print("calibrated min / max:", calibrated.min(), calibrated.max())

print("\n=== Selected Tags ===")
for name in ["Modality", "Rows", "Columns", "PatientID", "PatientName", "StudyDate"]:
    print(f"{name}: {getattr(ds, name, '<missing>')}")