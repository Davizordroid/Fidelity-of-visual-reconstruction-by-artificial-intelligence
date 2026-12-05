from __future__ import annotations

import base64
import io
import re
import time
from pathlib import Path
from typing import Callable

from PIL import Image

from .excel_export import export_workbook
from .overall import calculate_overall
from .preprocessing import normalize_image
from .rgb_evaluator import evaluate_rgb
from .semantic_evaluator import evaluate_semantics
from .structural_evaluator import evaluate_structure


def _data_url(image: Image.Image) -> str:
    stream = io.BytesIO(); image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _metadata_from_name(name: str, index: int, metadata: dict) -> tuple[str, int]:
    stem = Path(name).stem
    match = re.search(r"(?i)(.+?)[_-]recon[_-]?(\d+)", stem)
    image_id = metadata.get("image_id") or (match.group(1) if match else stem)
    generation = int(match.group(2)) if match else index
    return str(image_id), generation


def evaluate_experiment(original_path: Path, recon_paths: list[Path], metadata: dict, grid: int, tolerance_radius: float,
                        progress: Callable[[dict], None], workdir: Path) -> dict:
    original = normalize_image(original_path)
    rows, n = [], len(recon_paths)
    for index, path in enumerate(recon_paths, 1):
        start = time.perf_counter(); progress({"progress": round((index-1)/n*100), "stage": f"RGB evaluation: {path.name}", "current": path.name, "completed": index-1, "total": n})
        source_name = metadata.get("_filenames", [])[index - 1] if len(metadata.get("_filenames", [])) >= index else path.name
        image_id, generation = _metadata_from_name(source_name, index, metadata)
        row = {"image_id": image_id, "generation": generation, "filename": source_name}
        try:
            reconstruction = normalize_image(path)
            t = time.perf_counter(); rgb = evaluate_rgb(original, reconstruction, grid); rgb["seconds"] = time.perf_counter()-t
            progress({"progress": round(((index-1)+0.30)/n*100), "stage": f"Structural evaluation: {path.name}", "completed": index-1, "total": n})
            t = time.perf_counter(); structural = evaluate_structure(original, reconstruction, tolerance_radius); structural["seconds"] = time.perf_counter()-t
            progress({"progress": round(((index-1)+0.55)/n*100), "stage": f"Semantic evaluation: {path.name}", "completed": index-1, "total": n})
            semantic = evaluate_semantics(original, reconstruction)
            progress({"progress": round(((index-1)+0.90)/n*100), "stage": f"Overall calculation: {path.name}", "completed": index-1, "total": n})
            row.update(rgb=rgb, structural=structural, semantic=semantic,
                       overall=calculate_overall({"rgb":rgb["score"], "structural":structural["score"], "semantic":semantic["score"]}),
                       seconds=time.perf_counter()-start)
            row["visualizations"] = {"original": _data_url(original), "reconstruction": _data_url(reconstruction),
                "rgb_original": _data_url(rgb["original_pixelated"]), "rgb_reconstruction": _data_url(rgb["reconstruction_pixelated"]), "rgb_comparison":_data_url(rgb["comparison"]),
                "rgb_original_groups": _data_url(rgb["original_groups"]), "rgb_reconstruction_groups": _data_url(rgb["reconstruction_groups"]),
                "gray_original": _data_url(structural["original_gray"]), "gray_reconstruction":_data_url(structural["reconstruction_gray"]),
                "edges_original":_data_url(structural["original_edges"]), "edges_reconstruction":_data_url(structural["reconstruction_edges"]),
                "binary_original":_data_url(structural["original_binary"]), "binary_reconstruction":_data_url(structural["reconstruction_binary"]),
                "distance_original_to_reconstruction":_data_url(structural["distance_original_to_reconstruction"]),
                "distance_reconstruction_to_original":_data_url(structural["distance_reconstruction_to_original"]),
                "semantic_original":_data_url(semantic["original_overlay"]), "semantic_reconstruction":_data_url(semantic["reconstruction_overlay"])}
            # Remove PIL images and redundant detector representations from JSON response.
            row["rgb"] = {k:v for k,v in rgb.items() if not isinstance(v, Image.Image)}
            row["structural"] = {k:v for k,v in structural.items() if not isinstance(v, Image.Image)}
            row["semantic"].pop("original_overlay", None); row["semantic"].pop("reconstruction_overlay", None)
        except Exception as exc:
            # Never leave PIL image objects in the JSON result on partial failures.
            for metric_name in ("rgb", "structural", "semantic"):
                metric = row.get(metric_name)
                if isinstance(metric, dict):
                    row[metric_name] = {key: value for key, value in metric.items()
                                        if not isinstance(value, Image.Image)}
            row.update(error=str(exc), overall={"score":None,"status":"failed","weights_used":{}}, seconds=time.perf_counter()-start)
        rows.append(row)
    progress({"progress": 96, "stage":"Generating Excel workbook", "completed":n,"total":n})
    workbook = workdir / "results.xlsx"
    export_workbook(rows, metadata, workbook, grid, tolerance_radius)
    return {"rows": rows, "workbook": str(workbook), "metadata": metadata}
