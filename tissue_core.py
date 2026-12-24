from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms

PATHMNIST_LABELS = {
    0: "Adipose (ADI)",
    1: "Background (BACK)",
    2: "Debris (DEB)",
    3: "Lymphocytes (LYM)",
    4: "Mucus (MUC)",
    5: "Smooth Muscle (MUS)",
    6: "Normo-colonic Mucosa (NORM)",
    7: "Cancer-Associated Stroma (STR)",
    8: "Colorectal Adenocarcinoma Epithelium (TUM)",
}

_TFM = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_tissue_model(weights_path: str | Path) -> nn.Module:
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, len(PATHMNIST_LABELS))
    state = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    return model


def predict_tissue(model: nn.Module, image: Image.Image) -> tuple[str, float, list[tuple[str, float]]]:
    rgb = image.convert("RGB")
    x = _TFM(rgb).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1).squeeze(0).numpy()

    ranked = sorted(
        [(PATHMNIST_LABELS[i], float(probs[i])) for i in range(len(PATHMNIST_LABELS))],
        key=lambda item: item[1],
        reverse=True,
    )
    top_label, top_conf = ranked[0]
    return top_label, top_conf, ranked[:3]