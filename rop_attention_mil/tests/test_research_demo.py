"""Tests for local upload validation and demo preprocessing helpers."""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from src.research_demo import (
    UploadValidationError,
    analyze_image,
    decode_uploaded_image,
    patch_grid_visualization,
    retinal_mask_visualization,
)


def encoded_png(size=(36, 24), color=(120, 60, 30)):
    output = BytesIO()
    Image.new("RGB", size, color).save(output, format="PNG")
    return output.getvalue()


def test_decode_uploaded_png_as_rgb():
    decoded = decode_uploaded_image("sample.png", encoded_png())

    assert decoded.shape == (24, 36, 3)
    assert decoded.dtype == np.uint8
    assert np.array_equal(decoded[0, 0], (120, 60, 30))


def test_upload_validation_rejects_unsupported_mismatched_and_corrupt_files():
    with pytest.raises(UploadValidationError, match="Unsupported file type"):
        decode_uploaded_image("sample.bmp", b"anything")
    with pytest.raises(UploadValidationError, match="extension indicates JPEG"):
        decode_uploaded_image("wrong.jpg", encoded_png())
    with pytest.raises(UploadValidationError, match="Could not read"):
        decode_uploaded_image("broken.png", b"not an image")


def test_analysis_returns_full_grid_quality_and_mask_visualizations():
    analysis = analyze_image(np.full((80, 120, 3), 140, dtype=np.uint8))

    assert len(analysis.preprocessing.patches) == 16
    assert len(analysis.patch_quality) == 16
    assert analysis.preprocessing.processed_image.shape == (768, 768, 3)
    assert analysis.preprocessing.retinal_field_mask.shape == (768, 768)
    assert patch_grid_visualization(analysis.preprocessing).size == (768, 768)
    assert retinal_mask_visualization(analysis.preprocessing.retinal_field_mask).size == (768, 768)
