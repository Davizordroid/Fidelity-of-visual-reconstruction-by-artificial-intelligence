# Visual Reconstruction Fidelity Evaluator

Local FastAPI app for comparing one reference image with multiple reconstructions. RGB uses mean RGB per corresponding pixel group, structural similarity uses Canny edge IoU, and semantic similarity uses local YOLO detections with one-to-one, class-compatible matching. A metric that cannot be computed is reported as unavailable; Overall uses the remaining configured weights normalized to sum to one.

## Run

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies with `pip install -r requirements.txt`.
3. Put the Ultralytics YOLO11n weights at `models/yolo11n.pt`. The app intentionally does not download model weights or call remote services. Without the weights, semantic similarity is explicitly unavailable.
4. Start with `uvicorn main:app --host 127.0.0.1 --port 8000` and open `http://127.0.0.1:8000`.

The preprocessing uses EXIF orientation correction, composites transparency over white, resizes within a 512×512 canvas with aspect ratio preserved, and pads with white. RGB grouping defaults to 64×64 cells and can be changed in the interface. RGB diagnostics report mean grouped-cell Euclidean distance, its maximum possible value (255√3), the score, and evaluation resolution.

Structural analysis applies grayscale CLAHE (clip limit 2.0, 8×8 tiles), then Canny with L2 gradient and thresholds 50/150. Strict binary edge IoU is retained as a diagnostic. The primary structural score is symmetric tolerant edge F1: for edge sets A and B, directional precision and recall are the means of `exp(-d²/(2r²))` over A and B respectively, where d is distance to the nearest edge in the other image and r is the configured radius in pixels; the score is their harmonic mean times 100. The default radius is 2 px and the UI permits 0.1–8 px on the 512×512 canvas. The structural views include the actual normalized grayscale, binary maps, and both directional distance maps.

Evaluation inputs and previews are temporary and removed after a job. Each downloaded workbook contains one worksheet, named from the image ID (for example, `IMG-001`), matching the supplied master sheet's structure: reconstruction table, summary, and methodology are stacked on that sheet. This makes the export easy to copy into the multi-image research workbook. Downloaded workbooks are saved under `results/`.

After an evaluation, **Export processing images** writes the normalized originals, reconstruction previews, RGB 64×64 group images, channel-difference image, grayscale/edge/binary maps, distance maps, and available YOLO overlays as PNG files in `C:\Users\davil\OneDrive\Documentos\(Imagens) Projeto de pesquisa — Fidelidade de reconstrução visual por inteligência artificial\Process images`. Filenames follow the `IMG-001-OG` / `IMG-001-RC` convention. Later generations receive `-G02`, `-G03`, etc.; existing files are never overwritten and receive numeric suffixes if names collide. Semantic detection uses COCO classes, so it cannot assess objects outside the detector's supported classes or guarantee semantic understanding.

## Validation

Run `pytest` to check identical inputs, color-only changes, contrast, 1 px and 5 px shifts, different contours, missing/additional objects, transparent input normalization, and incomplete Overall calculation. The exact RGB inversion test independently computes the grouped-cell formula and prints expected score, actual score, and their difference. Run `python -m backend.validation [optional-image-path]` to create `validation_report.json` with the inversion comparison and controlled A–H case scores. These checks do not validate YOLO accuracy or establish scientific validity of the metrics for every image category.
