import base64
import io
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from PIL import Image
import pydicom

from brain_core import load_brain_unet, predict_brain_mask
from core.schemas import (
    InferenceResponse,
    Measurement,
    ModelCard,
    ReportDraftRequest,
    SignalAnalysisRequest,
    SignalAnalysisResponse,
    Study,
)
from core.audit import append_inference_audit
from dicom_core import calibrate_pixels, deidentify_dataset, extract_summary
from ecg_core import load_ecg_model, predict_ecg
from retina_core import load_retina_model, predict_retina
from signal_utils import estimate_bpm, evaluate_alarm, lowpass_filter
from tissue_core import load_tissue_model, predict_tissue

app = FastAPI(
    title="Med-Suite v2 API",
    version="2.0.0",
    description="Research & educational multimodal diagnostic workbench API.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _find_weight(filename: str) -> Optional[Path]:
    for folder in ("Models", "models"):
        candidate = REPO_ROOT / folder / filename
        if candidate.exists():
            return candidate
    return None


_MODELS: Dict[str, object] = {}


def _get_model(key: str):
    if key in _MODELS:
        return _MODELS[key]

    loaders = {
        "brain": ("brain_unet.pt", load_brain_unet),
        "ecg": ("ecg_cnn.pt", load_ecg_model),
        "retina": ("retina_resnet.pt", load_retina_model),
        "tissue": ("tissue_resnet.pt", load_tissue_model),
    }
    filename, loader = loaders[key]
    weight_path = _find_weight(filename)
    if weight_path is None:
        return None
    model = loader(weight_path)
    _MODELS[key] = model
    return model


SAMPLE_STUDIES: List[Study] = [
    Study(
        id="STU-001",
        patient_label="Case A-104 (Anon)",
        modality="MRI",
        qc_passed=True,
        qc_notes=["Axial 2D slice", "Intensity range finite"],
        severity="high",
        status="queued",
        description="Axial brain MRI slice with suspected focal lesion for U-Net mask review.",
    ),
    Study(
        id="STU-002",
        patient_label="Case B-219 (Anon)",
        modality="ECG",
        qc_passed=True,
        qc_notes=["Resampled to 250 Hz reference", "Single-lead prototype"],
        severity="review",
        status="queued",
        description="1D rhythm strip evaluated with ECG1DCNN and Butterworth low-pass QC.",
    ),
    Study(
        id="STU-003",
        patient_label="Case C-087 (Anon)",
        modality="Pathology",
        qc_passed=True,
        qc_notes=["RGB patch check passed"],
        severity="routine",
        status="reviewed",
        description="Histopathology patch (PathMNIST taxonomy) for educational triage.",
    ),
    Study(
        id="STU-004",
        patient_label="Case D-312 (Anon)",
        modality="Retina",
        qc_passed=True,
        qc_notes=["Fundus crop check passed"],
        severity="review",
        status="queued",
        description="Retinal fundus image (RetinaMNIST DR grading scale).",
    ),
]


def _build_model_cards() -> List[ModelCard]:
    return [
        ModelCard(
            model_id="brain-unet-2d",
            name="Brain MRI Tumor Segmentation",
            modality="MRI",
            dataset="Brain MRI Segmentation Benchmark (128x128 grayscale)",
            metrics={"dice_target": 0.86},
            intended_use="Highlights candidate lesion masks for educational visual inspection.",
            limitations=[
                "2D slice-by-slice inference; no 3D volumetric context",
                "Threshold-sensitive binary output; requires human verification",
            ],
            weights_present=_find_weight("brain_unet.pt") is not None,
        ),
        ModelCard(
            model_id="ecg-1dcnn-v2",
            name="ECG Rhythm Classifier",
            modality="ECG",
            dataset="4-Class Rhythm Prototype (250-sample window)",
            metrics={"f1_target": 0.91},
            intended_use="Demonstrates 1D-CNN rhythm ranking on synthetic or uploaded strips.",
            limitations=[
                "Single-lead representation; lacks 12-lead morphology",
                "Baseline wander and artifacts can shift class probabilities",
            ],
            weights_present=_find_weight("ecg_cnn.pt") is not None,
        ),
        ModelCard(
            model_id="pathmnist-resnet18",
            name="Tissue Histopathology Classifier",
            modality="Pathology",
            dataset="PathMNIST (9 tissue classes, ResNet-18)",
            metrics={"acc_target": 0.89},
            intended_use="Assists educational review of colon histopathology patches.",
            limitations=[
                "Patch-level classification; not validated on whole-slide images",
                "Stain normalization not enforced at inference time",
            ],
            weights_present=_find_weight("tissue_resnet.pt") is not None,
        ),
        ModelCard(
            model_id="retina-resnet18",
            name="Retinal Fundus Grading",
            modality="Retina",
            dataset="RetinaMNIST (5 DR grades, ResNet-18)",
            metrics={"acc_target": 0.76},
            intended_use="Illustrates ordinal diabetic retinopathy grading prototypes.",
            limitations=[
                "Low-resolution benchmark training distribution",
                "Not calibrated for screening or referral decisions",
            ],
            weights_present=_find_weight("retina_resnet.pt") is not None,
        ),
    ]


def _img_to_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _make_mri_overlay(base_img: Image.Image, mask: np.ndarray) -> str:
    gray = base_img.convert("RGB").resize((128, 128), Image.BILINEAR)
    rgb = np.asarray(gray, dtype=np.float32)
    m = mask.astype(bool)
    overlay = rgb.copy()
    overlay[m, 0] = np.clip(overlay[m, 0] * 0.45 + 160.0, 0, 255)
    overlay[m, 1] = np.clip(overlay[m, 1] * 0.45, 0, 255)
    overlay[m, 2] = np.clip(overlay[m, 2] * 0.45, 0, 255)
    return _img_to_b64(Image.fromarray(overlay.astype(np.uint8)))


@app.get("/api/health")
def health():
    weights = {
        name: _find_weight(fname) is not None
        for name, fname in [
            ("brain_unet", "brain_unet.pt"),
            ("ecg_cnn", "ecg_cnn.pt"),
            ("retina_resnet", "retina_resnet.pt"),
            ("tissue_resnet", "tissue_resnet.pt"),
        ]
    }
    return {"status": "ok", "version": "2.0.0", "weights": weights}


@app.get("/api/studies", response_model=List[Study])
def get_studies():
    return SAMPLE_STUDIES


@app.get("/api/models", response_model=List[ModelCard])
def get_models():
    return _build_model_cards()


@app.post("/api/infer/mri", response_model=InferenceResponse)
async def infer_mri(file: UploadFile = File(...), threshold: float = Form(0.5)):
    model = _get_model("brain")
    if model is None:
        raise HTTPException(status_code=503, detail="brain_unet.pt weights not found.")
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid MRI image file.") from exc

    mask, coverage_pct = predict_brain_mask(model, img, threshold=threshold)
    mask_img = Image.fromarray((mask * 255).astype(np.uint8))

    append_inference_audit(
        modality="MRI",
        model_id="brain-unet-2d",
        label=f"mask_coverage_{coverage_pct:.2f}pct",
        confidence=None,
        input_bytes=raw,
        params={"threshold": threshold, "coverage_pct": coverage_pct},
        warnings=[],
    )
    try:
        append_inference_audit(modality="MRI", model_id="brain-unet-2d", label=f"mask_coverage_{coverage_pct:.2f}pct", confidence=None, input_bytes=raw, params={"threshold": threshold, "coverage_pct": coverage_pct}, warnings=[])
    except Exception:
        pass
    return InferenceResponse(
        modality="MRI",
        model_id="brain-unet-2d",
        label=f"Candidate mask ({coverage_pct:.1f}% area)",
        confidence=round(min(max(coverage_pct / 100.0, 0.0), 1.0), 3),
        coverage_pct=coverage_pct,
        mask_base64=_img_to_b64(mask_img),
        overlay_base64=_make_mri_overlay(img, mask),
        measurements=[
            Measurement(label="Threshold", value=float(threshold), unit="prob"),
            Measurement(label="Mask Coverage", value=round(float(coverage_pct), 2), unit="%"),
        ],
        warnings=["2D U-Net prototype; confirm against full volume and clinical history."],
    )


@app.post("/api/infer/tissue", response_model=InferenceResponse)
async def infer_tissue(file: UploadFile = File(...)):
    model = _get_model("tissue")
    if model is None:
        raise HTTPException(status_code=503, detail="tissue_resnet.pt weights not found.")
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid tissue image file.") from exc

    label, conf, top3 = predict_tissue(model, img)
    try:
        append_inference_audit(modality="Pathology", model_id="pathmnist-resnet18", label=label, confidence=float(conf), input_bytes=raw, params={"top3": top3}, warnings=[])
    except Exception:
        pass
    return InferenceResponse(
        modality="Pathology",
        model_id="pathmnist-resnet18",
        label=label,
        confidence=round(float(conf), 4),
        top3={name: round(float(score), 4) for name, score in top3},
        warnings=["Patch-level PathMNIST output; not a whole-slide pathology diagnosis."],
    )


@app.post("/api/infer/retina", response_model=InferenceResponse)
async def infer_retina(file: UploadFile = File(...)):
    model = _get_model("retina")
    if model is None:
        raise HTTPException(status_code=503, detail="retina_resnet.pt weights not found.")
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw))
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid fundus image file.") from exc

    label, conf, top3 = predict_retina(model, img)
    try:
        append_inference_audit(modality="Retina", model_id="retina-resnet18", label=label, confidence=float(conf), input_bytes=raw, params={"top3": top3}, warnings=[])
    except Exception:
        pass
    return InferenceResponse(
        modality="Retina",
        model_id="retina-resnet18",
        label=label,
        confidence=round(float(conf), 4),
        top3={name: round(float(score), 4) for name, score in top3},
        warnings=["RetinaMNIST benchmark prototype; not for clinical DR screening."],
    )


@app.post("/api/infer/ecg", response_model=InferenceResponse)
async def infer_ecg(
    file: Optional[UploadFile] = File(default=None),
    hr_bpm: float = Form(75.0),
):
    model = _get_model("ecg")
    if model is None:
        raise HTTPException(status_code=503, detail="ecg_cnn.pt weights not found.")

    if file is not None:
        raw = await file.read()
        fname = (file.filename or "").lower()
        try:
            if fname.endswith(".npy"):
                sig = np.load(io.BytesIO(raw))
            else:
                text = raw.decode("utf-8", errors="ignore")
                sig = np.loadtxt(io.StringIO(text), delimiter=",")
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Could not parse ECG .csv/.npy.") from exc
    else:
        t = np.linspace(0.0, 1.0, 250, endpoint=False)
        freq = hr_bpm / 60.0
        sig = 0.8 * np.sin(2.0 * np.pi * freq * t)
        for sp in np.linspace(0.1, 0.9, max(2, int(freq * 2))):
            sig += 1.6 * np.exp(-((t - sp) / 0.015) ** 2)

    label, conf, top3 = predict_ecg(model, sig)
    try:
        append_inference_audit(modality="ECG", model_id="ecg-1dcnn-v2", label=label, confidence=float(conf), input_bytes=raw if file is not None else None, params={"hr_bpm": hr_bpm, "used_upload": file is not None, "top3": top3}, warnings=[])
    except Exception:
        pass
    return InferenceResponse(
        modality="ECG",
        model_id="ecg-1dcnn-v2",
        label=label,
        confidence=round(float(conf), 4),
        top3={name: round(float(score), 4) for name, score in top3},
        warnings=["Single-lead prototype classifier; verify rhythm with full ECG context."],
    )


@app.post("/api/signal/analyze", response_model=SignalAnalysisResponse)
def analyze_signal(req: SignalAnalysisRequest):
    n_samples = int(req.fs * req.duration_s)
    t = np.linspace(0.0, req.duration_s, n_samples, endpoint=False)
    freq_hz = req.hr_bpm / 60.0
    clean = np.sin(2.0 * np.pi * freq_hz * t)
    rng = np.random.default_rng(42)
    noisy = clean + rng.normal(0.0, req.noise_amp, size=t.shape)
    filtered = lowpass_filter(noisy, fs=req.fs, cutoff_hz=req.cutoff_hz)

    bpm, _ = estimate_bpm(filtered, t)
    status, message = evaluate_alarm(bpm, low_bpm=req.low_bpm, high_bpm=req.high_bpm)

    step = max(1, len(t) // 400)
    return SignalAnalysisResponse(
        estimated_bpm=round(float(bpm), 1),
        alarm_status=status,
        alarm_message=message,
        time_s=[round(float(x), 3) for x in t[::step]],
        noisy=[round(float(x), 4) for x in noisy[::step]],
        filtered=[round(float(x), 4) for x in filtered[::step]],
    )


@app.post("/api/dicom/inspect")
async def inspect_dicom(file: UploadFile = File(...), keep_study_date: bool = Form(True)):
    raw = await file.read()
    try:
        ds = pydicom.dcmread(io.BytesIO(raw))
        summary = extract_summary(ds)
        arr = calibrate_pixels(ds)
        cleaned = deidentify_dataset(ds, keep_study_date=keep_study_date)
        post_summary = extract_summary(cleaned)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid DICOM file: {exc}") from exc

    return {
        "before": summary,
        "after_deid": post_summary,
        "pixel_min": float(arr.min()),
        "pixel_max": float(arr.max()),
        "shape": list(arr.shape),
    }


@app.post("/api/report/markdown", response_class=PlainTextResponse)
def build_report(req: ReportDraftRequest):
    study = next((s for s in SAMPLE_STUDIES if s.id == req.study_id), None)
    lines = [
        "# Med-Suite v2 — Educational Review Summary",
        "",
        "**Disclaimer:** Research and educational prototype only. Not for clinical diagnosis.",
        "",
        f"- **Study ID:** {req.study_id}",
        f"- **Case:** {study.patient_label if study else 'Custom upload'}",
        f"- **Modality:** {study.modality if study else 'Unknown'}",
        f"- **Review Status:** {req.sign_off_status}",
    ]
    if req.last_inference:
        inf = req.last_inference
        lines += [
            "",
            "## Model Output",
            f"- **Model:** `{inf.model_id}` ({inf.modality})",
            f"- **Prediction:** {inf.label}",
            f"- **Confidence:** {inf.confidence * 100:.1f}%",
        ]
        if inf.top3:
            lines.append("- **Top-3:** " + ", ".join(f"{k} ({v:.3f})" for k, v in inf.top3.items()))
    lines += ["", "## Reviewer Notes", req.reviewer_notes.strip() or "_None recorded._", ""]
    return "\n".join(lines)

import base64
import io
from pathlib import Path
import numpy as np
from PIL import Image
from fastapi import HTTPException, Query

SAMPLES_MRI_DIR = Path("samples/mri_8slice")


def _encode_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


@app.get("/api/samples/mri-grid")
def get_mri_sample_grid(threshold: float = Query(0.55, ge=0.05, le=0.95)):
    files = sorted(SAMPLES_MRI_DIR.glob("*.png"))[:8]
    if not files:
        raise HTTPException(
            status_code=404,
            detail="No MRI slices found in samples/mri_8slice. Run scripts/make_mri_samples.py first.",
        )

    slices = []
    for idx, path in enumerate(files, start=1):
        raw = Image.open(path).convert("L").resize((128, 128))
        arr = np.asarray(raw, dtype=np.float32) / 255.0

        mask = arr >= threshold
        area_pct = round(float(np.mean(mask) * 100.0), 2)

        rgb = np.stack([arr, arr, arr], axis=-1)
        rgb[mask, 0] = np.clip(rgb[mask, 0] * 0.5 + 0.5, 0.0, 1.0)
        rgb[mask, 1] = rgb[mask, 1] * 0.35
        rgb[mask, 2] = rgb[mask, 2] * 0.35
        overlay = Image.fromarray((rgb * 255).astype(np.uint8), mode="RGB")

        slices.append(
            {
                "slice_index": idx,
                "filename": path.name,
                "area_pct": area_pct,
                "image_b64": _encode_png_b64(raw),
                "overlay_b64": _encode_png_b64(overlay),
            }
        )

    return {
        "case_id": "DEMO-MRI-8SLICE",
        "threshold": threshold,
        "count": len(slices),
        "slices": slices,
    }