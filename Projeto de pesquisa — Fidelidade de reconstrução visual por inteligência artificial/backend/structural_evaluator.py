from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

# Parameters are defined in pixels on the normalized 512x512 evaluation canvas.
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)
CANNY_LOW = 50
CANNY_HIGH = 150
TOLERANCE_RADIUS = 2.0


def _normalized_gray(image: Image.Image) -> np.ndarray:
    gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    # CLAHE locally equalizes luminance, reducing sensitivity to exposure and contrast.
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)
    return clahe.apply(gray)


def _distance_to_edges(edge_map: np.ndarray) -> np.ndarray:
    # distanceTransform measures each non-zero pixel to the nearest zero pixel.
    return cv2.distanceTransform((edge_map == 0).astype(np.uint8), cv2.DIST_L2, 3)


def _tolerant_similarity(edges_a: np.ndarray, edges_b: np.ndarray, radius: float) -> tuple[float, np.ndarray, np.ndarray]:
    mask_a, mask_b = edges_a > 0, edges_b > 0
    count_a, count_b = int(mask_a.sum()), int(mask_b.sum())
    distances_a = _distance_to_edges(edges_b)
    distances_b = _distance_to_edges(edges_a)
    if count_a == 0 and count_b == 0:
        return 100.0, distances_a, distances_b
    if count_a == 0 or count_b == 0:
        return 0.0, distances_a, distances_b

    # Symmetric soft precision/recall. Each edge receives exp(-d²/(2r²))
    # credit according to its distance to the nearest edge in the other image.
    precision = float(np.exp(-(distances_a[mask_a] ** 2) / (2 * radius ** 2)).mean())
    recall = float(np.exp(-(distances_b[mask_b] ** 2) / (2 * radius ** 2)).mean())
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return 100.0 * f1, distances_a, distances_b


def evaluate_structure(original: Image.Image, reconstruction: Image.Image,
                        tolerance_radius: float = TOLERANCE_RADIUS) -> dict:
    """Compare normalized contours using strict IoU and symmetric tolerant F1."""
    if tolerance_radius <= 0:
        raise ValueError("Structural tolerance radius must be greater than zero")
    gray_a = _normalized_gray(original)
    gray_b = _normalized_gray(reconstruction)
    if gray_a.shape != gray_b.shape:
        raise ValueError("Structural images must have identical dimensions after preprocessing")

    edges_a = cv2.Canny(gray_a, CANNY_LOW, CANNY_HIGH, L2gradient=True)
    edges_b = cv2.Canny(gray_b, CANNY_LOW, CANNY_HIGH, L2gradient=True)
    mask_a, mask_b = edges_a > 0, edges_b > 0
    # Binary inputs use black edge foreground on a white background. Inverting
    # polarity preserves the represented sets, so IoU is unchanged.
    binary_a, binary_b = ~mask_a, ~mask_b
    intersection = int(np.logical_and(~binary_a, ~binary_b).sum())
    union = int(np.logical_or(~binary_a, ~binary_b).sum())
    strict_iou = 100.0 if union == 0 else 100.0 * intersection / union
    tolerant, dist_a, dist_b = _tolerant_similarity(edges_a, edges_b, tolerance_radius)

    # For inspection, clip the displayed distance field at 4 radii. Values are
    # actual nearest-edge distances; clipping affects only this visualization.
    display_limit = tolerance_radius * 4
    vis_a = np.uint8(np.clip(dist_a / display_limit, 0, 1) * 255)
    vis_b = np.uint8(np.clip(dist_b / display_limit, 0, 1) * 255)
    return {
        "score": float(np.clip(tolerant, 0, 100)),
        "strict_iou": float(np.clip(strict_iou, 0, 100)),
        "tolerant_similarity": float(np.clip(tolerant, 0, 100)),
        "tolerance_radius_pixels": float(tolerance_radius),
        "canny_low": CANNY_LOW, "canny_high": CANNY_HIGH,
        "clahe_clip_limit": CLAHE_CLIP_LIMIT,
        "clahe_tile_grid": f"{CLAHE_TILE_GRID[0]}x{CLAHE_TILE_GRID[1]}",
        "tolerant_method": "Symmetric edge F1: harmonic mean of mean exp(-d^2/(2r^2)) in both directions",
        "original_gray": Image.fromarray(gray_a), "reconstruction_gray": Image.fromarray(gray_b),
        "original_edges": Image.fromarray(edges_a), "reconstruction_edges": Image.fromarray(edges_b),
        "original_binary": Image.fromarray(binary_a.astype(np.uint8) * 255),
        "reconstruction_binary": Image.fromarray(binary_b.astype(np.uint8) * 255),
        "distance_original_to_reconstruction": Image.fromarray(vis_a),
        "distance_reconstruction_to_original": Image.fromarray(vis_b),
    }
