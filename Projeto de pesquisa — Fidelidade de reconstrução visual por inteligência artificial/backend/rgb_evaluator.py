from __future__ import annotations

import numpy as np
from PIL import Image


def evaluate_rgb(original: Image.Image, reconstruction: Image.Image, grid: int = 64) -> dict:
    """Average corresponding spatial cells, then compare their RGB means."""
    if grid < 1:
        raise ValueError("RGB grouping resolution must be at least 1")
    a = np.asarray(original.convert("RGB"), dtype=np.float64)
    b = np.asarray(reconstruction.convert("RGB"), dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"RGB images must have identical dimensions after preprocessing; got {a.shape[:2]} and {b.shape[:2]}")
    h, w = a.shape[:2]
    if grid > min(h, w):
        raise ValueError(f"RGB grouping resolution ({grid}) cannot exceed the evaluation dimensions ({w}x{h})")
    ys = np.linspace(0, h, grid + 1, dtype=int)
    xs = np.linspace(0, w, grid + 1, dtype=int)
    mean_a = np.empty((grid, grid, 3), np.float64)
    mean_b = np.empty_like(mean_a)
    for y in range(grid):
        for x in range(grid):
            mean_a[y, x] = a[ys[y]:ys[y + 1], xs[x]:xs[x + 1]].mean(axis=(0, 1))
            mean_b[y, x] = b[ys[y]:ys[y + 1], xs[x]:xs[x + 1]].mean(axis=(0, 1))
    # Scoring uses unrounded cell means; rounding is only for 8-bit PNG previews.
    small_a = np.uint8(np.clip(np.rint(mean_a), 0, 255))
    small_b = np.uint8(np.clip(np.rint(mean_b), 0, 255))
    distance = np.linalg.norm(mean_a - mean_b, axis=2)
    mean_distance = float(distance.mean())
    maximum_distance = float(255 * np.sqrt(3))
    score = float(np.clip(100 * (1 - mean_distance / maximum_distance), 0, 100))
    return {"score": score, "grid": grid, "mean_rgb_distance": mean_distance,
            "maximum_rgb_distance": maximum_distance,
            "evaluation_resolution": f"{w}x{h}", "distance_method": "Euclidean RGB distance between corresponding cell means",
            "original_groups": Image.fromarray(small_a),
            "reconstruction_groups": Image.fromarray(small_b),
            "original_pixelated": Image.fromarray(small_a).resize((512, 512), Image.Resampling.NEAREST),
            "reconstruction_pixelated": Image.fromarray(small_b).resize((512, 512), Image.Resampling.NEAREST),
            "comparison": Image.fromarray(np.abs(small_a.astype(np.int16) - small_b.astype(np.int16)).astype(np.uint8))}
