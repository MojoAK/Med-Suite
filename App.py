import io
from pathlib import Path
import numpy as np
from PIL import Image
import pydicom
from pydicom.data import get_testdata_file
import streamlit as st
import dicom_core
import signal_utils
from tissue_core import load_tissue_model, predict_tissue
from retina_core import load_retina_model, predict_retina
from brain_core import load_brain_unet, predict_brain_mask

st.set_page_config(page_title="Med Suite", layout="wide")
st.title("Pre-BME Medical Software Suite")
st.warning("Research & learning prototype only — not for clinical use.")

tabs = st.tabs([
    "1. DICOM Viewer",
    "2. Signal Filter",
    "3. Tissue Cancer",
    "4. Retina Grading",
    "5. Brain MRI U-Net",
    "6. ECG Classifier",
])


@st.cache_resource
def get_tissue_model():
    base = Path(__file__).parent
    for folder in ("Models", "models"):
        weights = base / folder / "tissue_resnet.pt"
        if weights.exists():
            return load_tissue_model(weights)
    return None


@st.cache_resource
def get_retina_model():
    base = Path(__file__).parent
    for folder in ("Models", "models"):
        weights = base / folder / "retina_resnet.pt"
        if weights.exists():
            return load_retina_model(weights)
    return None


@st.cache_resource
def get_brain_model():
    base = Path(__file__).parent
    for folder in ("Models", "models"):
        weights = base / folder / "brain_unet.pt"
        if weights.exists():
            return load_brain_unet(weights)
    return None
from ecg_core import load_ecg_model, predict_ecg

@st.cache_resource
def get_ecg_model():
    base= Path(__file__).parent
    for folder in ("Models", "models"):
        weights = base / folder / "ecg_cnn.pt"
        if weights.exists():
            return load_ecg_model(weights)
    return None

with tabs[0]:
    st.header("DICOM Viewer & De-Identifier")

    use_sample = st.checkbox("Use built-in sample (CT_small.dcm)", value=True)
    uploaded = st.file_uploader("Or upload a .dcm file", type=["dcm"])

    ds = None
    if uploaded is not None:
        ds = pydicom.dcmread(uploaded)
    elif use_sample:
        ds = pydicom.dcmread(get_testdata_file("CT_small.dcm"))

    if ds is not None:
        summary = dicom_core.extract_summary(ds)
        arr = dicom_core.calibrate_pixels(ds)

        col1, col2 = st.columns([1, 2])
        with col1:
            st.subheader("Summary")
            st.json(summary)

        with col2:
            low, high = st.slider(
                "Window range (calibrated units)",
                min_value=float(arr.min()),
                max_value=float(arr.max()),
                value=(float(arr.min()), float(arr.max())),
            )
            windowed = np.clip((arr - low) / (high - low + 1e-8), 0.0, 1.0)
            st.image(windowed, clamp=True, use_container_width=True)

        keep_date = st.checkbox("Keep StudyDate in exported file", value=True)
        if st.button("Prepare De-Identified Copy"):
            clean = dicom_core.deidentify_dataset(ds, keep_study_date=keep_date)
            buf = io.BytesIO()
            clean.save_as(buf)
            st.download_button(
                "Download deidentified.dcm",
                data=buf.getvalue(),
                file_name="deidentified.dcm",
                mime="application/dicom",
            )

with tabs[1]:
    st.header("Signal Filter & Alarm Simulator")

    fs = st.slider("Sampling rate (Hz)", min_value=100, max_value=1000, value=250, step=50)
    duration = st.slider("Duration (s)", min_value=2.0, max_value=10.0, value=5.0, step=1.0)
    hr_bpm = st.slider("Simulated HR (BPM)", min_value=40, max_value=180, value=75, step=5)
    noise_amp = st.slider("Noise amplitude", min_value=0.0, max_value=1.0, value=0.25, step=0.05)
    cutoff_hz = st.slider("Low-pass cutoff (Hz)", min_value=5.0, max_value=60.0, value=25.0, step=1.0)

    t = np.linspace(0.0, duration, int(fs * duration), endpoint=False)
    freq_hz = hr_bpm / 60.0
    clean = np.sin(2.0 * np.pi * freq_hz * t)
    rng = np.random.default_rng(42)
    noisy = clean + rng.normal(0.0, noise_amp, size=t.shape)

    if hasattr(signal_utils, "lowpass_filter"):
        filtered = signal_utils.lowpass_filter(noisy, fs=fs, cutoff_hz=cutoff_hz)
    else:
        st.warning("Add `lowpass_filter(signal, fs, cutoff_hz)` to `signal_utils.py` for real filtering.")
        filtered = noisy

    if hasattr(signal_utils, "check_hr_alarm"):
        alarm, peak_bpm = signal_utils.check_hr_alarm(filtered, fs=fs, low_bpm=50, high_bpm=130)
    else:
        peak_bpm = float(hr_bpm)
        alarm = not (50.0 <= peak_bpm <= 130.0)

    if alarm:
        st.error(f"ALARM: Estimated rate {peak_bpm:.1f} BPM outside 50–130 BPM")
    else:
        st.success(f"Normal: Estimated rate {peak_bpm:.1f} BPM")

    st.line_chart({"Noisy": noisy[: fs * 2], "Filtered": filtered[: fs * 2]})

with tabs[2]:
    st.header("Tissue Cancer Detection (PathMNIST)")
    model = get_tissue_model()
    if model is None:
        st.warning("Missing tissue_resnet.pt in Med-Suite/Models/.")
    else:
        uploaded_patch = st.file_uploader(
            "Upload a tissue patch image",
            type=["png", "jpg", "jpeg"],
            key="tissue_upload",
        )
        if uploaded_patch is not None:
            img = Image.open(uploaded_patch)
            st.image(img, caption="Uploaded patch", use_container_width=True)
            label, conf, top3 = predict_tissue(model, img)
            st.metric("Predicted Class", label, f"{conf * 100:.1f}% confidence")
            st.write("Top 3 predictions:", {name: round(score, 3) for name, score in top3})

with tabs[3]:
    st.header("Retina Grading (RetinaMNIST)")
    retina_model = get_retina_model()
    if retina_model is None:
        st.warning("Missing retina_resnet.pt in Med-Suite/Models/.")
    else:
        uploaded_retina = st.file_uploader(
            "Upload a retinal fundus patch",
            type=["png", "jpg", "jpeg"],
            key="retina_upload",
        )
        if uploaded_retina is not None:
            img = Image.open(uploaded_retina)
            st.image(img, caption="Uploaded fundus patch", use_container_width=True)
            label, conf, top3 = predict_retina(retina_model, img)
            st.metric("Predicted Grade", label, f"{conf * 100:.1f}% confidence")
            st.write("Top 3 predictions:", {name: round(score, 3) for name, score in top3})

with tabs[4]:
    st.header("Brain MRI U-Net Segmentation")
    brain_model = get_brain_model()
    if brain_model is None:
        st.warning("Missing brain_unet.pt in Med-Suite/Models/.")
    else:
        uploaded_mri = st.file_uploader(
            "Upload a brain MRI slice",
            type=["png", "jpg", "jpeg"],
            key="brain_upload",
        )
        thresh = st.slider("Mask threshold", 0.1, 0.9, 0.5, 0.05)
        if uploaded_mri is not None:
            img = Image.open(uploaded_mri)
            mask, coverage_pct = predict_brain_mask(brain_model, img, threshold=thresh)
            c1, c2 = st.columns(2)
            c1.image(img.convert("L").resize((128, 128)), caption="MRI slice (128x128)", use_container_width=True)
            c2.image(mask * 255, caption=f"Predicted mask ({coverage_pct:.1f}% area)", use_container_width=True)

with tabs[5]:
    st.header("ECG Rythm Classifier (1D CNN)")
    ecg_model = get_ecg_model()
    if ecg_model is None:
        st.warning("Missing ecg_cnn.pt in Med-Suite/Models/.")
    else:
        mode = st.radio("Input source", ["Synthetic rhythm", "Upload .csv / .npy"], horizontal=True)
        sig = None
        if mode == "Synthetic rhythm":
            rhythm_hr = st.slider("Heart rate (BPM)", 40, 180, 75, 5, key="ecg_hr")
            t = np.linspace(0, 1, 250, endpoint=False)
            freq = rhythm_hr / 60.0
            sig = 0.8 * np.sin(2 * np.pi * freq * t)
            for sp in np.linspace(0.1, 0.9, max(2, int(freq * 2))):
                sig += 1.6 * np.exp(-((t - sp) / 0.015) ** 2)
        else:
            up = st.file_uploader("Upload 1D ECG (.csv or .npy)", type=["csv", "npy"], key="ecg_upload")
            if up is not None:
                sig = np.load(up) if up.name.endswith(".npy") else np.loadtxt(up, delimiter=",")

        if sig is not None:
            st.line_chart(sig[:250])
            label, conf, top3 = predict_ecg(ecg_model, sig)
            st.metric("Predicted Rhythm", label, f"{conf * 100:.1f}% confidence")
            st.write("Top 3 predictions:", {name: round(score, 3) for name, score in top3})