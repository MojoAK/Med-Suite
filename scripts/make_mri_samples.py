from pathlib import Path
import numpy as np
from PIL import Image

OUT = Path("samples/mri_8slice")
OUT.mkdir(parents=True, exist_ok=True)

SIZE = 128
yy, xx = np.mgrid[0:SIZE, 0:SIZE]
cx, cy = SIZE / 2.0, SIZE / 2.0

for i in range(8):
    t = i / 7.0
    rx = 32 + 18 * np.sin(np.pi * t)
    ry = 38 + 20 * np.sin(np.pi * t)
    norm = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2

    img = np.zeros((SIZE, SIZE), dtype=np.float32)
    brain = norm <= 1.0
    img[brain] = 0.48 + 0.12 * np.cos(norm[brain] * 3.0)

    if 2 <= i <= 5:
        vent = (((xx - cx) / 7.0) ** 2 + ((yy - cy) / 14.0) ** 2) <= 1.0
        img[vent] = 0.12

    if 3 <= i <= 6:
        r_lesion = 6 + 4 * np.sin(np.pi * (i - 2) / 5.0)
        lesion = ((xx - (cx + 14)) ** 2 + (yy - (cy - 10)) ** 2) <= r_lesion ** 2
        img[lesion] = 0.92

    rng = np.random.default_rng(100 + i)
    img = np.clip(img + rng.normal(0, 0.025, img.shape), 0.0, 1.0)
    Image.fromarray((img * 255).astype(np.uint8), mode="L").save(OUT / f"slice_{i+1:02d}.png")

print(f"Wrote 8 slices to {OUT.resolve()}")