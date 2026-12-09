"""Unit tests for aspect fitting and retinal-aware patch extraction."""

import numpy as np

from config import IMAGE_SIZE, MIN_RETINAL_FRACTION, PATCH_SIZE
from src.preprocessing.patch_generator import generate_patches
from src.preprocessing.retinal_field import estimate_retinal_field


def test_generates_sixteen_exact_size_patches_from_rgb():
    image = np.full((900, 1200, 3), 180, dtype=np.uint8)
    result = generate_patches(image)

    assert result.processed_image.shape == (IMAGE_SIZE, IMAGE_SIZE, 3)
    assert len(result.patches) == 16
    assert all(patch.image.shape == (PATCH_SIZE, PATCH_SIZE, 3) for patch in result.patches)
    assert [patch.index for patch in result.patches] == list(range(16))


def test_accepts_grayscale_arrays_and_preserves_aspect_ratio():
    image = np.full((400, 1000), 120, dtype=np.uint8)
    result = generate_patches(image, retinal_mask=np.ones_like(image, dtype=bool))

    assert result.processed_image.shape == (768, 768, 3)
    assert result.transform.resized_width == 768
    assert result.transform.resized_height == 307
    assert result.transform.offset_y > 0
    assert np.all(result.processed_image[: result.transform.offset_y] == 0)


def test_original_canvas_coordinate_mapping_round_trip():
    image = np.zeros((500, 1200, 3), dtype=np.uint8)
    result = generate_patches(image, retinal_mask=np.ones((500, 1200), dtype=bool))
    x, y = 410.25, 220.5

    canvas_point = result.transform.original_to_canvas(x, y)
    restored = result.transform.canvas_to_original(*canvas_point)

    assert np.allclose(restored, (x, y))
    assert result.patches[4].original_image_coordinates[0] == 0


def test_patch_eligibility_uses_center_and_minimum_coverage():
    image = np.full((768, 768, 3), 100, dtype=np.uint8)
    mask = np.zeros((768, 768), dtype=bool)
    # Exactly 50% coverage, with the patch center inside the retinal mask.
    mask[0:192, 0:96] = True
    mask[96, 96] = True
    mask[0, 0] = False
    # Just below 50%, while keeping the center inside the mask.
    mask[0:192, 192:288] = True
    mask[96, 288] = True
    mask[0, 192] = False
    mask[0, 193] = False
    # More than 50% coverage but center outside the retinal mask.
    mask[0:192, 384:576] = True
    mask[96, 480] = False
    result = generate_patches(image, retinal_mask=mask)

    first, second, third = result.patches[:3]
    assert first.retinal_coverage == MIN_RETINAL_FRACTION
    assert first.eligible
    assert second.retinal_coverage < MIN_RETINAL_FRACTION
    assert not second.eligible
    assert third.retinal_coverage > MIN_RETINAL_FRACTION
    assert not third.eligible


def test_mask_estimator_uses_fallback_for_uninformative_image():
    result = estimate_retinal_field(np.zeros((100, 120, 3), dtype=np.uint8))

    assert result.mask.shape == (100, 120)
    assert result.mask.dtype == bool
    assert result.used_fallback
