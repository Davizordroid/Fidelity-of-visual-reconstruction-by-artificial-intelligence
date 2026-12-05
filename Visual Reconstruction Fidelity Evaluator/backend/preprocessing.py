from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageOps

CANVAS = (512, 512)
BACKGROUND = (255, 255, 255)


def normalize_image(path: str | Path, canvas: tuple[int, int] = CANVAS) -> Image.Image:
    """Apply EXIF orientation, composite alpha over white, contain, and pad."""
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGBA")
        background = Image.new("RGBA", image.size, (*BACKGROUND, 255))
        image = Image.alpha_composite(background, image).convert("RGB")
        image.thumbnail(canvas, Image.Resampling.LANCZOS)
        result = Image.new("RGB", canvas, BACKGROUND)
        result.paste(image, ((canvas[0] - image.width) // 2, (canvas[1] - image.height) // 2))
        return result
