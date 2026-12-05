"""Controlled evaluator validation. Run with: python -m backend.validation [image-file]."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .preprocessing import normalize_image
from .rgb_evaluator import evaluate_rgb
from .structural_evaluator import evaluate_structure

SIZE = 512
GRID = 64


def _independent_rgb_score(a: Image.Image, b: Image.Image, grid: int) -> float:
    """Reference formula kept separate from the production evaluator."""
    left, right = np.asarray(a.convert("RGB"), np.float64), np.asarray(b.convert("RGB"), np.float64)
    h, w = left.shape[:2]
    ys, xs = np.linspace(0, h, grid + 1, dtype=int), np.linspace(0, w, grid + 1, dtype=int)
    distances = []
    for row in range(grid):
        for col in range(grid):
            sl = (slice(ys[row], ys[row + 1]), slice(xs[col], xs[col + 1]))
            delta = left[sl].mean(axis=(0, 1)) - right[sl].mean(axis=(0, 1))
            distances.append(float(np.sqrt(np.sum(delta ** 2))))
    return 100 * (1 - float(np.mean(distances)) / (255 * np.sqrt(3)))


def _base() -> Image.Image:
    image = Image.new("RGB", (SIZE, SIZE), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((90, 90, 220, 390), fill=(20, 70, 130))
    draw.ellipse((280, 120, 420, 260), fill=(190, 45, 25))
    return image


def _shift(image: Image.Image, pixels: int) -> Image.Image:
    shifted = Image.new("RGB", image.size, "white")
    shifted.paste(image.crop((0, 0, SIZE - pixels, SIZE)), (pixels, 0))
    return shifted


def run_validation_report(image_path: str | Path | None = None,
                          output_path: str | Path = "validation_report.json") -> dict:
    if image_path:
        source = normalize_image(image_path)
        source_description = str(image_path)
    else:
        source = _base()
        source_description = "controlled synthetic RGB image"

    inverted = ImageOps.invert(source)
    actual = evaluate_rgb(source, inverted, GRID)["score"]
    expected = _independent_rgb_score(source, inverted, GRID)
    identical_rgb = evaluate_rgb(source, source.copy(), GRID)["score"]
    identical_structure = evaluate_structure(source, source.copy())

    lower_contrast_np = np.asarray(source, dtype=np.float32)
    lower_contrast = Image.fromarray(np.uint8(np.clip(128 + (lower_contrast_np - 128) * .35, 0, 255)))
    rectangle = Image.new("RGB", (SIZE, SIZE), "white")
    ImageDraw.Draw(rectangle).rectangle((140, 140, 370, 370), fill="black")
    circle = Image.new("RGB", (SIZE, SIZE), "white")
    ImageDraw.Draw(circle).ellipse((140, 140, 370, 370), fill="black")
    one_object = Image.new("RGB", (SIZE, SIZE), "white")
    ImageDraw.Draw(one_object).rectangle((60, 80, 170, 210), fill="black")
    two_objects = one_object.copy()
    ImageDraw.Draw(two_objects).ellipse((300, 280, 430, 420), fill="black")

    pairs = {
        "A_identical": (source, source.copy()),
        "B_inverted_colors": (source, inverted),
        "C_contrast_change": (source, lower_contrast),
        "D_shift_1px": (source, _shift(source, 1)),
        "E_shift_5px": (source, _shift(source, 5)),
        "F_different_contours": (rectangle, circle),
        "G_missing_object": (two_objects, one_object),
        "H_additional_object": (one_object, two_objects),
    }
    case_results = {}
    for name, (left, right) in pairs.items():
        rgb = evaluate_rgb(left, right, GRID)
        structural = evaluate_structure(left, right)
        case_results[name] = {"rgb_similarity": rgb["score"],
                              "structural_tolerant_similarity": structural["score"],
                              "structural_strict_iou": structural["strict_iou"]}

    report = {
        "source_image": source_description,
        "parameters": {"evaluation_canvas": "512x512", "rgb_grouping": f"{GRID}x{GRID}",
                       "rgb_formula": "100*(1-mean(Euclidean distance of corresponding group RGB means)/(255*sqrt(3)))",
                       "structural_tolerance_radius_pixels": 2.0},
        "rgb_exact_inversion_validation": {"expected_score": expected, "actual_score": actual,
                                           "absolute_difference": abs(expected - actual)},
        "identical_image_validation": {"rgb_score": identical_rgb,
                                       "structural_tolerant_score": identical_structure["score"],
                                       "structural_strict_iou": identical_structure["strict_iou"]},
        "synthetic_cases": case_results,
    }
    report["checks"] = {
        "inversion_matches_independent_formula": abs(expected - actual) < 1e-9,
        "identical_rgb_is_100": identical_rgb == 100.0,
        "identical_structure_is_100": identical_structure["score"] == 100.0,
        "identical_strict_iou_is_100": identical_structure["strict_iou"] == 100.0,
        "color_inversion_has_higher_structural_than_rgb_score": case_results["B_inverted_colors"]["structural_tolerant_similarity"] > case_results["B_inverted_colors"]["rgb_similarity"],
        "rgb_responds_to_color_change": case_results["B_inverted_colors"]["rgb_similarity"] < 100,
        "contrast_change_is_structurally_robust": case_results["C_contrast_change"]["structural_tolerant_similarity"] > 90,
        "one_pixel_shift_is_limited": case_results["D_shift_1px"]["structural_tolerant_similarity"] > 75,
        "one_pixel_shift_scores_above_five_pixel_shift": case_results["D_shift_1px"]["structural_tolerant_similarity"] > case_results["E_shift_5px"]["structural_tolerant_similarity"],
        "different_contour_reduces_strict_iou": case_results["F_different_contours"]["structural_strict_iou"] < 100,
        "missing_object_reduces_similarity": case_results["G_missing_object"]["structural_tolerant_similarity"] < 100,
        "additional_object_reduces_similarity": case_results["H_additional_object"]["structural_tolerant_similarity"] < 100,
    }
    report["checks"] = {name: bool(value) for name, value in report["checks"].items()}
    report["passed"] = all(report["checks"].values())
    output = Path(output_path)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    supplied_image = sys.argv[1] if len(sys.argv) > 1 else None
    result = run_validation_report(supplied_image)
    print(json.dumps(result, indent=2))
    if not result["passed"]:
        raise SystemExit(1)
