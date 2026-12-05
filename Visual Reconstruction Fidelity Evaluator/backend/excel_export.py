from __future__ import annotations

import platform
import re
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy
import openpyxl
import PIL
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HEADERS = [
    "Image ID", "Category", "Descriptive Model", "Generative Model", "Generation Number",
    "RGB", "Structural", "Semantic", "Overall", "Processing Time (s)", "Evaluation Status",
    "Evaluation Date", "Error Information", "RGB Mean Distance", "RGB Maximum Distance",
    "RGB Evaluation Resolution", "Structural Strict IoU", "Structural Tolerant Similarity",
    "Structural Tolerance Radius (px)",
]
WIDTHS = [22, 18, 24, 24, 19, 14, 14, 14, 14, 20, 20, 30, 42, 22, 23, 24, 22, 30, 30]


def _sheet_title(metadata: dict, rows: list[dict]) -> str:
    raw = str(metadata.get("image_id") or (rows[0].get("image_id") if rows else "IMG-001") or "IMG-001")
    title = re.sub(r'[\\/*?:\[\]]', "-", raw).strip("'") or "IMG-001"
    return title[:31]


def _reconstruction_id(row: dict) -> str:
    image_id = str(row.get("image_id") or "IMG-001")
    generation = int(row.get("generation") or 1)
    # Match the ID convention used by the supplied IMG-001 sheet.
    base = re.sub(r"(?i)-RC(?:\(\d+\))?$", "", image_id)
    return f"{base}-RC" if generation == 1 else f"{base}-RC({generation})"


def export_workbook(rows: list[dict], metadata: dict, path: str | Path,
                    rgb_grid: int, tolerance_radius: float = 2.0) -> None:
    """Create one importable worksheet matching the supplied IMG-001 layout."""
    wb = Workbook()
    ws = wb.active
    ws.title = _sheet_title(metadata, rows)
    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "A2"

    # Main reconstruction table.
    ws.append(HEADERS)
    execution_date = datetime.now(timezone.utc).isoformat()
    for row in rows:
        rgb, structural = row.get("rgb", {}), row.get("structural", {})
        ws.append([
            _reconstruction_id(row), metadata.get("category"), metadata.get("descriptive_model"),
            metadata.get("generative_model"), row.get("generation"), rgb.get("score"),
            structural.get("score"), row.get("semantic", {}).get("score"),
            row.get("overall", {}).get("score"), row.get("seconds"),
            row.get("overall", {}).get("status"), execution_date,
            row.get("error") or row.get("semantic", {}).get("error"),
            rgb.get("mean_rgb_distance"), rgb.get("maximum_rgb_distance"),
            rgb.get("evaluation_resolution"), structural.get("strict_iou"),
            structural.get("tolerant_similarity"), structural.get("tolerance_radius_pixels"),
        ])

    total_row = ws.max_row + 1
    ws.cell(total_row, 8, "Total")
    if rows:
        ws.cell(total_row, 9, f"=AVERAGE(I2:I{total_row - 1})")
    summary_title_row = total_row + 2
    ws.cell(summary_title_row, 1, "Summary")
    summary_header_row = summary_title_row + 1
    ws.cell(summary_header_row, 1, "Statistic")
    ws.cell(summary_header_row, 2, "Value")

    summary_values: list[tuple[str, object]] = [
        ("Original images", 1 if rows else 0),
        ("Successful reconstructions", sum(row.get("overall", {}).get("score") is not None for row in rows)),
        ("Failed evaluations", sum(bool(row.get("error")) for row in rows)),
        ("Statistics method", "Generation means and sample standard deviations for this single original image."),
    ]
    for metric in ("RGB", "Structural", "Semantic", "Overall"):
        values = [row.get(metric.lower(), {}).get("score") for row in rows
                  if row.get(metric.lower(), {}).get("score") is not None]
        mean = sum(values) / len(values) if values else None
        sd = (sum((value - mean) ** 2 for value in values) / (len(values) - 1)) ** 0.5 if len(values) > 1 else None
        summary_values.extend([(f"Mean {metric}", mean), (f"SD {metric}", sd)])
    for offset, (label, value) in enumerate(summary_values, start=1):
        ws.cell(summary_header_row + offset, 1, label)
        ws.cell(summary_header_row + offset, 2, value)

    methodology_title_row = summary_header_row + len(summary_values) + 2
    ws.cell(methodology_title_row, 1, "Methodology")
    method_header_row = methodology_title_row + 1
    ws.cell(method_header_row, 1, "Parameter")
    ws.cell(method_header_row, 2, "Value")
    params = {
        "Software version": "0.1.0",
        "Python": platform.python_version(),
        "NumPy": numpy.__version__,
        "Pillow": PIL.__version__,
        "OpenCV": cv2.__version__,
        "OpenPyXL": openpyxl.__version__,
        "Semantic model": "YOLO11n (Ultralytics)",
        "Evaluation resolution": "512x512, aspect ratio preserved, white padding",
        "RGB method": f"Corresponding {rgb_grid}x{rgb_grid} cell means; Euclidean RGB distance; score=100*(1-mean distance/(255*sqrt(3)))",
        "RGB maximum distance": "255*sqrt(3) = 441.673",
        "Structural primary score": "Symmetric edge F1: harmonic mean of directional averages of exp(-d^2/(2r^2))",
        "Structural strict diagnostic": "Binary Canny edge IoU",
        "Structural preprocessing": "Grayscale CLAHE (clip=2.0, tiles=8x8); Canny L2gradient=true",
        "Structural Canny thresholds": "low=50, high=150",
        "Structural tolerance radius": f"{tolerance_radius} px on normalized 512x512 canvas; allowed range 0-8 px",
        "Semantic confidence": 0.25,
        "Overall weights": "RGB/Structural/Semantic = 1/3 each, renormalized when unavailable",
        "Execution time": execution_date,
    }
    for offset, (key, value) in enumerate(params.items(), start=1):
        ws.cell(method_header_row + offset, 1, key)
        ws.cell(method_header_row + offset, 2, value)

    # Match the reference sheet's compact dark header and two-column sections.
    dark_fill = PatternFill("solid", fgColor="334155")
    white_bold = Font(name="Arial", bold=True, color="FFFFFF")
    normal_font = Font(name="Arial", size=10)
    title_font = Font(name="Arial", size=12, bold=True)
    for cell in ws[1]:
        cell.fill = dark_fill
        cell.font = white_bold
        cell.alignment = Alignment(vertical="center", wrap_text=True)
    for row_index in (summary_header_row, method_header_row):
        for cell in ws[row_index][:2]:
            cell.fill = dark_fill
            cell.font = white_bold
    for row_index in (summary_title_row, methodology_title_row):
        ws.cell(row_index, 1).font = title_font
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            if cell.value is not None and not cell.font.bold:
                cell.font = normal_font
            cell.alignment = Alignment(vertical="top", wrap_text=cell.column in (2, 3, 4, 11, 12, 13, 19))

    for column, width in enumerate(WIDTHS, start=1):
        ws.column_dimensions[get_column_letter(column)].width = width
    ws.row_dimensions[1].height = 32
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:S{total_row - 1}"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    ws.print_area = f"A1:S{method_header_row + len(params)}"
    wb.calculation.fullCalcOnLoad = True
    wb.calculation.forceFullCalc = True
    wb.save(path)
