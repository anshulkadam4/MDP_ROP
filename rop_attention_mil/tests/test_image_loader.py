"""Unit tests for local image loading."""

import numpy as np
import pytest
from PIL import Image

from src.preprocessing.image_loader import ImageLoadError, load_image


def test_loads_rgb_jpeg_as_rgb(tmp_path):
    pixels = np.zeros((12, 20, 3), dtype=np.uint8)
    pixels[..., 0] = 230
    path = tmp_path / "fundus.jpg"
    Image.fromarray(pixels).save(path, quality=100)

    loaded = load_image(path)

    assert loaded.shape == (12, 20, 3)
    assert loaded.dtype == np.uint8
    assert loaded[..., 0].mean() > loaded[..., 1].mean()


def test_converts_grayscale_png_to_rgb(tmp_path):
    path = tmp_path / "gray.png"
    Image.fromarray(np.full((7, 9), 127, dtype=np.uint8)).save(path)

    loaded = load_image(path)

    assert loaded.shape == (7, 9, 3)
    assert np.array_equal(loaded[..., 0], loaded[..., 1])
    assert np.array_equal(loaded[..., 1], loaded[..., 2])


def test_rejects_unsupported_extension(tmp_path):
    path = tmp_path / "image.bmp"
    Image.new("RGB", (4, 4)).save(path)
    with pytest.raises(ImageLoadError, match="Unsupported image extension"):
        load_image(path)


def test_handles_corrupted_supported_file(tmp_path):
    path = tmp_path / "broken.png"
    path.write_bytes(b"not a valid PNG")
    with pytest.raises(ImageLoadError, match="Could not decode image"):
        load_image(path)
