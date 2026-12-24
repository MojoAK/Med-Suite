from pathlib import Path
import numpy as np
import pandas as pd

fs = 250 # hz
duration_s = 10
t = np.linspace(0, duration_s, fs * duration_s, endpoint=False)

# ~72 bpm 1.25 Hz
hr_hz = 1.2
phase = (t * hr_hz) % 1.0
pulse = np.exp (-((phase - 0.15) / 0.03) ** 2) - 0.25 * np.exp(-((phase - 0.22) / 0.02) ** 2)

rng = np.random.default_rng(42)
noise = rng.normal(0, 0.15, size=t.shape) + 0.2 * np.sin(2 * np.pi * 0.3 * t)

out_dir = Path("data")
out_dir.mkdir(exist_ok=True)
df = pd.DataFrame({"time_s": t, "signal": pulse + noise})
df.to_csv(out_dir / "sample_ecg.csv", index=False)
print("Wrote", out_dir / "sample_ecg.csv", "rows:", len(df))