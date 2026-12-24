from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

RETINAMNIST_LABELS = {
    0: "Grade 0 — No DR",
    1: "Grade 1 — Mild",
    2: "Grade 2 — Moderate",
    3: "Grade 3 — Severe",
    4: "Grade 4 — Proliferative DR",
}

_TFM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_retina_model(weights_path: str | Path) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(RETINAMNIST_LABELS))
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def predict_retina(model: nn.Module, image: Image.Image) -> tuple[str, float, list[tuple[str, float]]]:
    rgb = image.convert("RGB")
    x = _TFM(rgb).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).squeeze(0).numpy()

    ranked = sorted(
        [(RETINAMNIST_LABELS[i], float(probs[i])) for i in range(len(RETINAMNIST_LABELS))],
        key=lambda item: item[1],
        reverse=True,
    )
    top_label, top_conf = ranked[0]
    return top_label, top_conf, ranked[:3]