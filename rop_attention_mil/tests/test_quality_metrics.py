"""Tests for non-clinical patch-quality measurements."""

import cv2
import numpy as np
import pytest

from src.preprocessing.patch_generator import Patch
from src.quality.quality_metrics import (
    QualityConfig,
    assess_patch_quality,
    assess_patches,
)


def make_patch(image: np.ndarray, coverage: float = 1.0, index: int = 3) -> Patch:
    return Patch(
        index=index,
        grid_index=(index // 4, index % 4),
        image=image,
        canvas_coordinates=(0, 0, image.shape[1] if image.ndim > 1 else 0,
                           image.shape[0] if image.ndim > 1 else 0),
        original_image_coordinates=(0.0, 0.0, 1.0, 1.0),
        retinal_coverage=coverage,
        eligible=coverage >= 0.5,
    )


def test_laplacian_sharpness_is_higher_for_sharp_than_blurred_patch():
    edge = np.zeros((96, 96), dtype=np.uint8)
    edge[:, 48:] = 255
    sharp = np.repeat(edge[:, :, None], 3, axis=2)
    blurred = cv2.GaussianBlur(sharp, (9, 9), sigmaX=2)

    sharp_result = assess_patch_quality(make_patch(sharp))
    blurred_result = assess_patch_quality(make_patch(blurred))

    assert sharp_result.sharpness > blurred_result.sharpness
    assert sharp_result.sharpness_score > blurred_result.sharpness_score


def test_bright_patch_has_high_glare_fraction():
    result = assess_patch_quality(make_patch(np.full((24, 24, 3), 255, dtype=np.uint8)))

    assert result.glare_fraction == 1.0
    assert result.glare_score == 0.0


def test_bright_saturated_color_pixels_are_glare_candidates():
    saturated_red = np.zeros((16, 16, 3), dtype=np.uint8)
    saturated_red[..., 0] = 220
    result = assess_patch_quality(make_patch(saturated_red))

    assert result.glare_fraction == 1.0


def test_dark_patch_has_no_glare_and_zero_sharpness():
    result = assess_patch_quality(make_patch(np.zeros((24, 24, 3), dtype=np.uint8)))

    assert result.glare_fraction == 0.0
    assert result.sharpness == 0.0
    assert result.valid


def test_coverage_is_reused_and_contributes_to_normalized_score():
    image = np.zeros((24, 24, 3), dtype=np.uint8)
    image[:, 12:] = 150
    patch = make_patch(image, coverage=0.25)
    result = assess_patch_quality(patch)

    assert result.retinal_coverage == patch.retinal_coverage
    assert result.retinal_coverage_score == patch.retinal_coverage
    assert result.combined_score == pytest.approx(
        result.sharpness_score * result.glare_score * patch.retinal_coverage
    )
    assert 0 <= result.combined_score <= 1


def test_quality_is_calculated_for_partially_empty_patch_without_reestimating_coverage():
    image = np.zeros((20, 20, 3), dtype=np.uint8)
    image[:, :10] = 100
    result = assess_patch_quality(make_patch(image, coverage=0.5))

    assert result.valid
    assert result.retinal_coverage == 0.5


def test_invalid_patch_returns_finite_invalid_result():
    result = assess_patch_quality(make_patch(np.empty((0, 0, 3), dtype=np.uint8), coverage=0.4))

    assert not result.valid
    assert result.error
    assert result.combined_score == 0.0
    assert all(np.isfinite(value) for value in (result.sharpness, result.glare_fraction, result.combined_score))


def test_thresholds_and_sharpness_scale_are_configurable():
    image = np.zeros((12, 12, 3), dtype=np.uint8)
    image[:, 6:] = 220
    config = QualityConfig(bright_pixel_threshold=210, sharpness_scale=250)

    result = assess_patch_quality(make_patch(image), config)

    assert result.glare_fraction == 0.5
    assert result.sharpness_score == pytest.approx(result.sharpness / (result.sharpness + 250))


def test_assess_patches_preserves_order_and_indices():
    patches = [
        make_patch(np.zeros((8, 8, 3), dtype=np.uint8), index=7),
        make_patch(np.zeros((8, 8, 3), dtype=np.uint8), index=2),
    ]

    results = assess_patches(patches)

    assert [result.patch_index for result in results] == [7, 2]


def test_invalid_config_clipping_bounds_are_rejected():
    with pytest.raises(ValueError, match="clipping bounds"):
        QualityConfig(combined_score_floor=0.9, combined_score_ceiling=0.8)
