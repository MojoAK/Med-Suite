# Med-Suite v2 — Model Cards & Governance Notes

> **Scope:** Research and educational prototype only. Not cleared or validated for clinical diagnosis, screening, or treatment decisions.

## Models

| Modality | Model ID | Architecture / Input | Target Metric (Placeholder) | Key Limitations |
| :--- | :--- | :--- | :--- | :--- |
| MRI | `brain-unet-2d` | 2D U-Net (`brain_unet.pt`), 128x128 grayscale | `dice_target: 0.86` | Slice-by-slice 2D only; no 3D volumetric context; threshold-sensitive masks |
| Pathology | `pathmnist-resnet18` | ResNet-18 (`tissue_resnet.pt`), PathMNIST patches | `acc_target: 0.89` | Patch-level only; not validated on whole-slide images or stain shifts |
| Retina | `retina-resnet18` | ResNet-18 (`retina_resnet.pt`), RetinaMNIST fundus | `acc_target: 0.76` | Low-resolution benchmark distribution; uncalibrated for referral |
| ECG | `ecg-1dcnn-v2` | 1D CNN (`ecg_cnn.pt`), 4-class window | `f1_target: 0.91` | Single-lead representation; lacks 12-lead morphology; artifact-sensitive |

## Auditability & Privacy
- Inference calls append metadata + SHA-256 input hashes (no raw upload persistence) to `logs/inference_audit.jsonl`.
- Replace `*_target` entries with measured validation/test metrics once logged from training/evaluation runs.
