from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

ECG_LABELS = {
    0: "Normal Sinus",
    1: "Bradycardia",
    2: "Tachycardia",
    3: "Ectopic / Irregular",
}


class ECG1DCNN(nn.Module):
    def __init__(self, num_classes: int = 4):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def load_ecg_model(weights_path: str | Path) -> nn.Module:
    model = ECG1DCNN(num_classes=len(ECG_LABELS))
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def predict_ecg(
    model: nn.Module, signal: np.ndarray, target_len: int = 250
) -> tuple[str, float, list[tuple[str, float]]]:
    arr = np.asarray(signal, dtype=np.float32).flatten()
    if arr.size == 0:
        raise ValueError("ECG signal cannot be empty.")

    x_old = np.linspace(0.0, 1.0, arr.size)
    x_new = np.linspace(0.0, 1.0, target_len)
    resampled = np.interp(x_new, x_old, arr).astype(np.float32)

    tensor = torch.from_numpy(resampled).unsqueeze(0).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1).squeeze(0).numpy()

    ranked = sorted(
        [(ECG_LABELS[i], float(probs[i])) for i in range(len(ECG_LABELS))],
        key=lambda item: item[1],
        reverse=True,
    )
    return ranked[0][0], ranked[0][1], ranked[:3]