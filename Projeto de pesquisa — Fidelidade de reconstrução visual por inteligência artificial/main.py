from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from backend.experiment import evaluate_experiment
from backend.processed_images_export import export_processing_images

ROOT = Path(__file__).parent
FRONTEND = ROOT / "frontend"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)
app = FastAPI(title="Visual Reconstruction Fidelity Evaluator", version="0.1.0")
app.mount("/static", StaticFiles(directory=FRONTEND), name="static")
JOBS: dict[str, dict[str, Any]] = {}


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (FRONTEND / "index.html").read_text(encoding="utf-8")


async def _save_upload(upload: UploadFile, directory: Path) -> Path:
    suffix = Path(upload.filename or "image").suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}:
        raise HTTPException(400, f"Unsupported image format: {upload.filename}")
    path = directory / f"{uuid.uuid4().hex}{suffix}"
    size = 0
    with path.open("wb") as out:
        while chunk := await upload.read(1024 * 1024):
            size += len(chunk)
            if size > 50 * 1024 * 1024:
                path.unlink(missing_ok=True)
                raise HTTPException(413, "Each image must be 50 MB or smaller")
            out.write(chunk)
    return path


@app.post("/api/evaluations")
async def start_evaluation(
    original: UploadFile = File(...),
    reconstructions: list[UploadFile] = File(...),
    metadata: str = Form("{}"),
    rgb_grid: int = Form(64),
    structural_tolerance_radius: float = Form(2.0),
) -> dict[str, str]:
    if not reconstructions:
        raise HTTPException(400, "Select at least one reconstruction")
    if not 1 <= rgb_grid <= 512:
        raise HTTPException(400, "RGB grouping resolution must be between 1 and 512")
    if not 0 < structural_tolerance_radius <= 8:
        raise HTTPException(400, "Structural tolerance radius must be greater than 0 and no more than 8 pixels")
    try:
        meta = json.loads(metadata)
        if not isinstance(meta, dict):
            raise ValueError
    except ValueError:
        raise HTTPException(400, "Metadata must be a JSON object")
    job_id = uuid.uuid4().hex
    workdir = Path(tempfile.mkdtemp(prefix=f"vref_{job_id}_"))
    try:
        original_path = await _save_upload(original, workdir)
        paths = [await _save_upload(item, workdir) for item in reconstructions]
    except Exception:
        shutil.rmtree(workdir, ignore_errors=True)
        raise
    JOBS[job_id] = {"status": "queued", "progress": 0, "stage": "Queued", "result": None, "error": None, "workdir": str(workdir)}
    meta["_filenames"] = [item.filename or f"reconstruction_{index + 1}" for index, item in enumerate(reconstructions)]

    async def run() -> None:
        JOBS[job_id].update(status="running", stage="Starting")
        try:
            result = await asyncio.to_thread(evaluate_experiment, original_path, paths, meta, rgb_grid, structural_tolerance_radius,
                                             lambda value: JOBS[job_id].update(**value), workdir)
            saved_workbook = RESULTS_DIR / f"evaluation_{job_id[:8]}.xlsx"
            shutil.copy2(result["workbook"], saved_workbook)
            result["workbook"] = str(saved_workbook)
            JOBS[job_id].update(status="complete", progress=100, stage="Complete", result=result)
            shutil.rmtree(workdir, ignore_errors=True)
        except Exception as exc:
            JOBS[job_id].update(status="error", stage="Failed", error=str(exc))
            shutil.rmtree(workdir, ignore_errors=True)
    asyncio.create_task(run())
    return {"job_id": job_id}


@app.get("/api/evaluations/{job_id}")
def get_evaluation(job_id: str) -> dict[str, Any]:
    if job_id not in JOBS:
        raise HTTPException(404, "Evaluation not found")
    item = JOBS[job_id]
    return {k: item[k] for k in ("status", "progress", "stage", "current", "completed", "total", "result", "error") if k in item}


@app.get("/api/evaluations/{job_id}/export")
def export_evaluation(job_id: str) -> FileResponse:
    job = JOBS.get(job_id)
    if not job or job["status"] != "complete":
        raise HTTPException(409, "Workbook is not ready")
    path = Path(job["result"]["workbook"])
    return FileResponse(path, filename=f"evaluation_{job_id[:8]}.xlsx",
                        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")


@app.post("/api/evaluations/{job_id}/export-images")
def export_evaluation_images(job_id: str) -> dict[str, Any]:
    job = JOBS.get(job_id)
    if not job or job["status"] != "complete":
        raise HTTPException(409, "Evaluation images are not ready")
    try:
        return export_processing_images(job["result"])
    except (OSError, ValueError) as exc:
        raise HTTPException(500, f"Could not export processing images: {exc}") from exc
