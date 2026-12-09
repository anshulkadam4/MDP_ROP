"""Safe local loading of common fundus image formats as RGB arrays."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError


SUPPORTED_FORMATS = {"JPEG", "PNG"}
SUPPORTED_SUFFIXES = {".jpg", ".jpeg", ".png"}


class ImageLoadError(ValueError):
    """Raised when an image cannot be loaded as a supported RGB image."""


def load_image(path: str | Path) -> np.ndarray:
    """Load a JPEG or PNG file as an ``(height, width, 3)`` uint8 RGB array.

    The extension and Pillow's detected file format must both be supported.
    Invalid, truncated, zero-sized, or unsupported images raise ``ImageLoadError``
    with a message suitable for display to a local user.
    """
    image_path = Path(path)
    if image_path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ImageLoadError(f"Unsupported image extension: {image_path.suffix or '(none)'}")
    if not image_path.is_file():
        raise ImageLoadError(f"Image file does not exist: {image_path}")

    try:
        with Image.open(image_path) as image:
            if image.format not in SUPPORTED_FORMATS:
                raise ImageLoadError(f"Unsupported image format: {image.format or 'unknown'}")
            width, height = image.size
            if width <= 0 or height <= 0:
                raise ImageLoadError(f"Invalid image dimensions: {width} × {height}")
            image.load()
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except ImageLoadError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ImageLoadError(f"Could not decode image '{image_path}': {exc}") from exc

    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[0] == 0 or rgb.shape[1] == 0:
        raise ImageLoadError(f"Decoded image has invalid dimensions: {rgb.shape}")
    return np.ascontiguousarray(rgb)
