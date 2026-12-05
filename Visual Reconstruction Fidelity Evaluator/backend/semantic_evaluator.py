from __future__ import annotations

import time
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

MODEL_NAME = "yolo11n.pt"
MODEL_PATH = Path(__file__).parent.parent / "models" / MODEL_NAME
CONFIDENCE = 0.25


@lru_cache(maxsize=1)
def _model():
    from ultralytics import YOLO
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Place the pretrained {MODEL_NAME} weights at {MODEL_PATH}; the app does not download model files.")
    return YOLO(str(MODEL_PATH))


def _detect(image: Image.Image) -> list[dict]:
    result = _model().predict(np.asarray(image.convert("RGB")), conf=CONFIDENCE, verbose=False)[0]
    items = []
    width, height = image.size
    for box in result.boxes:
        x1, y1, x2, y2 = [float(x) for x in box.xyxy[0].tolist()]
        cls = int(box.cls[0])
        items.append({"class_id": cls, "class": result.names[cls], "confidence": float(box.conf[0]),
                      "bbox": [x1, y1, x2, y2], "center": [(x1+x2)/(2*width), (y1+y2)/(2*height)],
                      "size": [(x2-x1)/width, (y2-y1)/height]})
    return items


def _iou(a: list[float], b: list[float]) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2-x1) * max(0, y2-y1)
    area_a = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    area_b = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / max(area_a + area_b - inter, 1e-9)


def _optimal_pairs(left: list[dict], right: list[dict]) -> list[tuple[int, int, float]]:
    """Maximum-weight class-compatible assignment via the Hungarian algorithm."""
    size = max(len(left), len(right))
    if not size:
        return []
    # Dummy rows/columns have zero weight, allowing detections to remain unmatched.
    weights = [[0.0] * size for _ in range(size)]
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            weights[i][j] = _iou(a["bbox"], b["bbox"]) if a["class_id"] == b["class_id"] else -1.0
    # Hungarian algorithm for the square minimum-cost assignment.
    costs = [[-value for value in row] for row in weights]
    u, v, p, way = [0.0]*(size+1), [0.0]*(size+1), [0]*(size+1), [0]*(size+1)
    for i in range(1, size+1):
        p[0] = i; j0 = 0; minv = [float("inf")]*(size+1); used = [False]*(size+1)
        while True:
            used[j0] = True; i0 = p[j0]; delta = float("inf"); j1 = 0
            for j in range(1, size+1):
                if not used[j]:
                    cur = costs[i0-1][j-1] - u[i0] - v[j]
                    if cur < minv[j]: minv[j], way[j] = cur, j0
                    if minv[j] < delta: delta, j1 = minv[j], j
            for j in range(size+1):
                if used[j]: u[p[j]] += delta; v[j] -= delta
                else: minv[j] -= delta
            j0 = j1
            if p[j0] == 0: break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0: break
    return [(p[j]-1, j-1, weights[p[j]-1][j-1]) for j in range(1,size+1)
            if p[j] and p[j]-1 < len(left) and j-1 < len(right)
            and left[p[j]-1]["class_id"] == right[j-1]["class_id"]]


def _draw(image: Image.Image, detections: list[dict], matched: set[int]) -> Image.Image:
    out = image.copy()
    draw = ImageDraw.Draw(out)
    for i, d in enumerate(detections):
        color = "lime" if i in matched else "red"
        draw.rectangle(d["bbox"], outline=color, width=2)
        draw.text((d["bbox"][0], max(0, d["bbox"][1]-14)),
                  f'{d["class"]} {d["confidence"]:.0%}', fill=color)
    return out


def evaluate_semantics(original: Image.Image, reconstruction: Image.Image) -> dict:
    started = time.perf_counter()
    try:
        left, right = _detect(original), _detect(reconstruction)
    except Exception as exc:
        return {"score": None, "status": "unavailable", "error": f"Detector unavailable: {exc}",
                "seconds": time.perf_counter()-started, "model": MODEL_NAME, "confidence_threshold": CONFIDENCE,
                "original_detections": [], "reconstruction_detections": [], "matches": [],
                "original_overlay": original, "reconstruction_overlay": reconstruction}
    pairs = _optimal_pairs(left, right)
    used_l = {i for i, _, _ in pairs}; used_r = {j for _, j, _ in pairs}
    if not left and not right:
        return {"score": None, "status": "unavailable", "error": "No detectable objects in either image; semantic similarity is indeterminate.",
                "original_detections": [], "reconstruction_detections": [], "matches": [], "seconds": time.perf_counter()-started,
                "original_overlay": original, "reconstruction_overlay": reconstruction, "model": MODEL_NAME, "confidence_threshold": CONFIDENCE}
    # Matched objects are scored on spatial IoU; unmatched objects incur zero over the union count.
    score = 100 * sum(x[2] for x in pairs) / max(len(left), len(right), 1)
    return {"score": float(score), "status": "available", "original_detections": left,
            "reconstruction_detections": right, "matches": [{"original_index": i, "reconstruction_index": j, "iou": v} for i,j,v in pairs],
            "seconds": time.perf_counter()-started, "model": MODEL_NAME, "confidence_threshold": CONFIDENCE,
            "original_overlay": _draw(original, left, used_l), "reconstruction_overlay": _draw(reconstruction, right, used_r)}
