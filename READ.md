# Med-Suite

Multi-module biomedical software prototype built in Python with Streamlit, PyTorch, SciPy, and PyDICOM. The main logic is split into separate `*_core.py` / `signal_utils.py` files instead of living inside `App.py`.

Not for clinical use or medical diagnosis — this is a learning and portfolio project.

## What's in it
- `dicom_core.py` (Tab 1): Opens `.dcm` slices and strips patient/identifying tags.
- `signal_utils.py` (Tab 2): Basic SciPy filtering and heart-rate estimation.
- `tissue_core.py` (Tab 3): ResNet18 classifier trained on PathMNIST.
- `retina_core.py` (Tab 4): ResNet18 classifier trained on RetinaMNIST.
- `brain_core.py` (Tab 5): 2D U-Net segmentation model (currently trained on synthetic phantoms).
- `ecg_core.py` (Tab 6): 1D CNN rhythm classifier (currently trained on synthetic waveforms).

## Screenshots
![Signal Filter](screenshots/signal_filter.png)
![Brain MRI U-Net](screenshots/brain_mri_unet.png)
![ECG Classifier](screenshots/ecg_classifier.png)

## Running it locally
```powershell
.\.venv313\Scripts\python.exe -m pip install -r requirements.txt
.\.venv313\Scripts\python.exe -m pytest -v
.\.venv313\Scripts\python.exe -m streamlit run App.py

## Model weights
Included in `Models/` (`ecg_cnn.pt`, `brain_unet.pt`, `retina_resnet.pt`, `tissue_resnet.pt`).