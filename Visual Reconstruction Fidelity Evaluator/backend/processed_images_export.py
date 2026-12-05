from __future__ import annotations

import base64
import re
from pathlib import Path
from typing import Any

# Requested destination on the research workstation.
DEFAULT_IMAGE_EXPORT_DIR = Path(
    r"C:\Users\davil\OneDrive\Documentos\(Imagens) Projeto de pesquisa — Fidelidade de reconstrução visual por inteligência artificial\Process images"
)


def _safe_stem(value: str) -> str:
    value = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "-", value).strip(" .")
    return value or "IMG-001"


def _unique_path(directory: Path, stem: str) -> Path:
    path = directory / f"{stem}.png"
    suffix = 2
    while path.exists():
        path = directory / f"{stem}_{suffix}.png"
        suffix += 1
    return path


def _write_png_data_url(data_url: str, path: Path) -> None:
    prefix = "data:image/png;base64,"
    if not data_url.startswith(prefix):
        raise ValueError("Processing preview is not a PNG data URL")
    path.write_bytes(base64.b64decode(data_url[len(prefix):], validate=True))


def export_processing_images(result: dict[str, Any], destination: Path = DEFAULT_IMAGE_EXPORT_DIR) -> dict[str, Any]:
    """Save the actual normalized images and evaluator intermediates as named PNGs."""
    rows = result.get("rows", [])
    if not rows:
        raise ValueError("This evaluation has no images to export")
    metadata = result.get("metadata", {})
    raw_id = str(metadata.get("image_id") or rows[0].get("image_id") or "IMG-001")
    base_id = re.sub(r"(?i)-(?:OG|RC)(?:[- ]?G?\d+|\(\d+\))?$", "", raw_id).strip("- ") or raw_id
    base_id = _safe_stem(base_id)
    destination.mkdir(parents=True, exist_ok=True)
    exported: list[str] = []

    for index, row in enumerate(rows):
        visualizations = row.get("visualizations") or {}
        generation = int(row.get("generation") or index + 1)
        gen_suffix = "" if generation == 1 else f"-G{generation:02d}"
        original_stem = f"{base_id}-OG"
        reconstruction_stem = f"{base_id}-RC{gen_suffix}"
        rgb_stem = f"{base_id}-RGB absolute channel difference{gen_suffix}"

        files: list[tuple[str, str]] = []
        if index == 0:
            files.extend([
                (f"{original_stem}", "original"),
                (f"{original_stem}-{row.get('rgb', {}).get('grid', 64)}X{row.get('rgb', {}).get('grid', 64)}", "rgb_original_groups"),
                (f"{original_stem}-binary edge maps", "binary_original"),
                (f"{original_stem}-Canny edge detail", "edges_original"),
                (f"{original_stem}-GRAY", "gray_original"),
                (f"{original_stem}-opposite edge map", "distance_original_to_reconstruction"),
            ])
            if row.get("semantic", {}).get("status") == "available":
                files.append((f"{original_stem}-YOLO detections", "semantic_original"))
        else:
            # The reference image is shared; only this pair-specific distance map changes.
            files.append((f"{original_stem}{gen_suffix}-opposite edge map", "distance_original_to_reconstruction"))

        files.extend([
            (reconstruction_stem, "reconstruction"),
            (f"{reconstruction_stem}-{row.get('rgb', {}).get('grid', 64)}X{row.get('rgb', {}).get('grid', 64)}", "rgb_reconstruction_groups"),
            (f"{reconstruction_stem}-binary edge maps", "binary_reconstruction"),
            (f"{reconstruction_stem}-Canny edge detail", "edges_reconstruction"),
            (f"{reconstruction_stem}-GRAY", "gray_reconstruction"),
            (f"{reconstruction_stem}-opposite edge map", "distance_reconstruction_to_original"),
        ])
        if row.get("semantic", {}).get("status") == "available":
            files.append((f"{reconstruction_stem}-YOLO detections", "semantic_reconstruction"))
        files.append((rgb_stem, "rgb_comparison"))

        for stem, visualization_key in files:
            data_url = visualizations.get(visualization_key)
            if not data_url:
                continue
            target = _unique_path(destination, _safe_stem(stem))
            _write_png_data_url(data_url, target)
            exported.append(target.name)

    return {"directory": str(destination), "files": exported, "count": len(exported)}
