import pydicom
from pydicom.data import get_testdata_file

sample_path = get_testdata_file("CT_small.dcm")
ds = pydicom.dcmread(sample_path)

print("File path:", sample_path)
print("Image shape (rows, cols):", ds.pixel_array.shape)
print("Modality:", getattr(ds, "Modality", "N/A"))
print("PatientID:", getattr(ds, "PatientID", "N/A"))