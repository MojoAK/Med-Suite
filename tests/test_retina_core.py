from pathlib import Path
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models

from retina_core import RETINAMNIST_LABELS, load_retina_model, predict_retina


def test_labels_complete():
    assert set(RETINAMNIST_LABELS.keys()) == {0, 1, 2, 3, 4}
    assert all(isinstance(v, str) and len(v) > 0 for v in RETINAMNIST_LABELS.values())


def test_load_and_predict_contract(tmp_path: Path):
    dummy = models.resnet18(weights=None)
    dummy.fc = nn.Linear(dummy.fc.in_features, len(RETINAMNIST_LABELS))
    weights_file = tmp_path / "dummy_retina.pt"
    torch.save(dummy.state_dict(), weights_file)

    model = load_retina_model(weights_file)
    assert not model.training

    img_rgba = Image.new("RGBA", (64, 64), (180, 90, 60, 255))
    label1, conf1, top3_1 = predict_retina(model, img_rgba)
    label2, conf2, top3_2 = predict_retina(model, img_rgba)

    assert label1 in RETINAMNIST_LABELS.values()
    assert 0.0 <= conf1 <= 1.0
    assert len(top3_1) == 3
    assert label1 == label2 and conf1 == conf2 and top3_1 == top3_2