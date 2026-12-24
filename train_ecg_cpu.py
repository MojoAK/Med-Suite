from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ECG_LABELS = {
    0: "Normal Sinus",
    1: "Bradycardia",
    2: "Tachycardia",
    3: "Ectopic / Irregular",
}

def make_ecg_batch(n: int, length: int = 250, seed: int = 0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, length, endpoint=False)
    xs, ys = [], []
    for i in range(n):
        label = i % 4
        hr_hz = {0: 1.2, 1: 0.7, 2: 2.3, 3: 1.4}[label]
        phase = rng.uniform(0, 2 * np.pi)
        sig = 0.8 * np.sin(2 * np.pi * hr_hz * t + phase)
        spike_pos = np.linspace(0.1, 0.9, max(2, int(hr_hz * 2)))
        for sp in spike_pos:
            jitter = rng.normal(0, 0.06 if label == 3 else 0.005)
            sig += 1.6 * np.exp(-((t - (sp + jitter)) / 0.015) ** 2)
        sig += rng.normal(0, 0.08, size=length)
        xs.append(sig.astype(np.float32))
        ys.append(label)
    return torch.tensor(np.stack(xs)).unsqueeze(1), torch.tensor(ys, dtype=torch.long)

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

    def forward(self, x):
        return self.classifier(self.features(x))

train_x, train_y = make_ecg_batch(1200, seed=1)
val_x, val_y = make_ecg_batch(300, seed=2)

train_loader = DataLoader(TensorDataset(train_x, train_y), batch_size=32, shuffle=True)
val_loader = DataLoader(TensorDataset(val_x, val_y), batch_size=64, shuffle=False)

model = ECG1DCNN(num_classes=len(ECG_LABELS))
crit = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(1, 8):
    model.train()
    for x, y in train_loader:
        opt.zero_grad()
        loss = crit(model(x), y)
        loss.backward()
        opt.step()

    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in val_loader:
            preds = model(x).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)
    print(f"Epoch {epoch}/7 | val_acc: {correct/total:.3f}")

out_path = Path("Models") / "ecg_cnn.pt"
out_path.parent.mkdir(exist_ok=True)
torch.save(model.state_dict(), out_path)
print(f"Saved {out_path}")