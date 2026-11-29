"""The simulated real-world shift: claim photos taken in poor light on a phone camera.

Darker, slightly soft and noisy, as photos taken at dusk or in a car park come out. Mild enough
to pass the app's photo-quality gate (brightness >= 40, sharpness >= 60), strong enough that
Evidently sees the photo features and the model's confidence move.

Used twice: scripts/simulate_drift.py sends shifted photos to the live app to cause the drift,
and training/retrain.py adds a labelled batch of shifted photos, the "new data", to fine-tune
the challenger on.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

DEFAULT = {"brightness": 0.5, "blur": 0.8, "noise": 10.0}


def low_light(
    image: Image.Image, brightness: float = 0.5, blur: float = 0.8, noise: float = 10.0, seed: int = 0
) -> Image.Image:
    img = image.convert("RGB")
    if blur > 0:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    arr = np.asarray(img, dtype=np.float32) * brightness
    arr[..., 2] *= 1.08  # a slight blue cast, like sodium-free street lighting
    if noise > 0:
        arr += np.random.default_rng(seed).normal(0, noise, arr.shape)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
