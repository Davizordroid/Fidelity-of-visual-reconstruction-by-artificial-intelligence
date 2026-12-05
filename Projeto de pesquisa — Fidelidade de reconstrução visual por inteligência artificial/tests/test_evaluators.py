import numpy as np
from PIL import Image, ImageDraw, ImageOps

from backend.overall import calculate_overall
from backend.preprocessing import normalize_image
from backend.rgb_evaluator import evaluate_rgb
from backend.structural_evaluator import evaluate_structure

SIZE = 512


def base_image() -> Image.Image:
    image = Image.new("RGB", (SIZE, SIZE), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((90, 90, 220, 390), fill=(20, 70, 130))
    draw.ellipse((280, 120, 420, 260), fill=(190, 45, 25))
    return image


def _independent_group_score(original: Image.Image, reconstruction: Image.Image, grid: int) -> float:
    """Independent reference implementation of the specified grouped RGB formula."""
    a = np.asarray(original.convert("RGB"), dtype=np.float64)
    b = np.asarray(reconstruction.convert("RGB"), dtype=np.float64)
    height, width = a.shape[:2]
    ys = np.linspace(0, height, grid + 1, dtype=int)
    xs = np.linspace(0, width, grid + 1, dtype=int)
    means_a, means_b = [], []
    for row in range(grid):
        for column in range(grid):
            block = (slice(ys[row], ys[row + 1]), slice(xs[column], xs[column + 1]))
            means_a.append(a[block].mean(axis=(0, 1)))
            means_b.append(b[block].mean(axis=(0, 1)))
    delta = np.asarray(means_a) - np.asarray(means_b)
    mean_distance = float(np.sqrt(np.sum(delta * delta, axis=1)).mean())
    return 100 * (1 - mean_distance / (255 * np.sqrt(3)))


def test_a_identical_images_are_exactly_100_percent():
    image = base_image()
    assert evaluate_rgb(image, image.copy(), 64)["score"] == 100.0
    assert evaluate_structure(image, image.copy())["score"] == 100.0
    assert evaluate_structure(image, image.copy())["strict_iou"] == 100.0


def test_exact_color_inversion_matches_independent_rgb_calculation():
    image = base_image()
    inverted = ImageOps.invert(image)
    grid = 64
    expected = _independent_group_score(image, inverted, grid)
    actual = evaluate_rgb(image, inverted, grid)["score"]
    report = {"expected_score": expected, "actual_score": actual,
              "absolute_difference": abs(expected - actual)}
    print(f"Exact inversion RGB validation: {report}")
    assert abs(expected - actual) < 1e-9
    assert actual > 0  # Inversion is not assumed to be maximum possible RGB distance.


def test_b_inverted_colors_affect_rgb_much_more_than_structure():
    image = base_image()
    inverted = ImageOps.invert(image)
    rgb_score = evaluate_rgb(image, inverted, 64)["score"]
    structural_score = evaluate_structure(image, inverted)["score"]
    assert rgb_score < 90
    assert structural_score > 90
    assert 100 - structural_score < 100 - rgb_score


def test_c_contrast_change_has_limited_structural_penalty():
    image = base_image()
    values = np.asarray(image, dtype=np.float32)
    lower_contrast = Image.fromarray(np.uint8(np.clip(128 + (values - 128) * 0.35, 0, 255)))
    assert evaluate_rgb(image, lower_contrast, 64)["score"] < 100
    assert evaluate_structure(image, lower_contrast)["score"] > 90


def _shift(image: Image.Image, pixels: int) -> Image.Image:
    # Preserve the background while moving the image content by an integer pixel offset.
    output = Image.new("RGB", image.size, "white")
    output.paste(image.crop((0, 0, SIZE - pixels, SIZE)), (pixels, 0))
    return output


def test_d_one_pixel_shift_is_tolerated_with_a_limited_penalty():
    image = base_image()
    shifted = _shift(image, 1)
    score = evaluate_structure(image, shifted)["score"]
    assert 75 < score < 100


def test_e_five_pixel_shift_is_penalized_more_than_one_pixel():
    image = base_image()
    one_pixel = evaluate_structure(image, _shift(image, 1))["score"]
    five_pixels = evaluate_structure(image, _shift(image, 5))["score"]
    assert five_pixels < one_pixel - 10
    assert five_pixels < 80


def test_f_different_contours_reduce_structural_similarity():
    rectangle = Image.new("RGB", (SIZE, SIZE), "white")
    ImageDraw.Draw(rectangle).rectangle((140, 140, 370, 370), fill="black")
    circle = Image.new("RGB", (SIZE, SIZE), "white")
    ImageDraw.Draw(circle).ellipse((140, 140, 370, 370), fill="black")
    result = evaluate_structure(rectangle, circle)
    assert result["strict_iou"] < 80
    assert result["score"] < 95


def test_g_missing_and_h_additional_objects_reduce_similarity():
    one_object = Image.new("RGB", (SIZE, SIZE), "white")
    draw = ImageDraw.Draw(one_object); draw.rectangle((60, 80, 170, 210), fill="black")
    two_objects = one_object.copy()
    ImageDraw.Draw(two_objects).ellipse((300, 280, 430, 420), fill="black")
    full = evaluate_structure(two_objects, two_objects.copy())
    missing = evaluate_structure(two_objects, one_object)
    additional = evaluate_structure(one_object, two_objects)
    assert missing["score"] < full["score"]
    assert additional["score"] < full["score"]
    assert missing["strict_iou"] < 100 and additional["strict_iou"] < 100


def test_tolerance_radius_is_validated_and_recorded():
    image = base_image()
    assert evaluate_structure(image, image, tolerance_radius=3.5)["tolerance_radius_pixels"] == 3.5
    try:
        evaluate_structure(image, image, tolerance_radius=0)
    except ValueError:
        pass
    else:
        raise AssertionError("A zero tolerance radius must be rejected")


def test_preprocessing_alpha_and_dimensions(tmp_path):
    image = Image.new("RGBA", (80, 40), (0, 0, 0, 0)); image.putpixel((20, 20), (0, 0, 0, 255))
    path = tmp_path / "alpha.png"; image.save(path)
    normalized = normalize_image(path)
    assert normalized.size == (512, 512)
    assert normalized.getpixel((0, 0)) == (255, 255, 255)


def test_overall_renormalizes_available_metrics():
    result = calculate_overall({"rgb": 60, "structural": 90, "semantic": None})
    assert result["status"] == "incomplete"
    assert result["score"] == 75
