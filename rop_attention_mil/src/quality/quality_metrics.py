"""Heuristic, non-clinical patch-quality measurements.

The defaults below are convenient engineering starting points only; they are
not derived from clinical evidence. The combined score is a normalized summary
for research experiments and must not be interpreted as a diagnostic or
clinically validated quality measure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from src.preprocessing.patch_generator import Patch


@dataclass(frozen=True)
class QualityConfig:
    """Configurable pixel cutoffs, normalization scale, and clipping bounds.

    ``bright_pixel_threshold`` marks pixels at or above this luma value.
    Saturated-color pixels are counted as glare candidates only when their
    maximum channel also meets ``saturated_pixel_brightness_threshold``.
    Saturation is ``(max_channel - min_channel) / max_channel``. These are
    heuristic pixel definitions, not clinical cutoffs.

    Laplacian variance is normalized as ``v / (v + sharpness_scale)``. The
    manuscript's quality rule multiplies this score by one minus glare fraction
    and by retinal coverage, then clips to the configured score bounds.
    """

    bright_pixel_threshold: float = 245.0
    saturation_threshold: float = 0.85
    saturated_pixel_brightness_threshold: float = 180.0
    sharpness_scale: float = 1000.0
    combined_score_floor: float = 0.001
    combined_score_ceiling: float = 1.0

    def __post_init__(self) -> None:
        if not 0 <= self.bright_pixel_threshold <= 255:
            raise ValueError("bright_pixel_threshold must be between 0 and 255")
        if not 0 <= self.saturation_threshold <= 1:
            raise ValueError("saturation_threshold must be between 0 and 1")
        if not 0 <= self.saturated_pixel_brightness_threshold <= 255:
            raise ValueError("saturated_pixel_brightness_threshold must be between 0 and 255")
        if not np.isfinite(self.sharpness_scale) or self.sharpness_scale <= 0:
            raise ValueError("sharpness_scale must be a finite positive number")
        if (
            not np.isfinite(self.combined_score_floor)
            or not np.isfinite(self.combined_score_ceiling)
            or self.combined_score_floor < 0
            or self.combined_score_ceiling > 1
            or self.combined_score_floor > self.combined_score_ceiling
        ):
            raise ValueError("Combined score clipping bounds must satisfy 0 <= floor <= ceiling <= 1")


@dataclass(frozen=True)
class PatchQualityResult:
    """Quality measurements and normalized components for one input patch."""

    patch_index: int
    grid_index: tuple[int, int]
    sharpness: float
    glare_fraction: float
    retinal_coverage: float
    sharpness_score: float
    glare_score: float
    retinal_coverage_score: float
    combined_score: float
    valid: bool
    error: str | None = None

    @property
    def glare_percent(self) -> float:
        """Fraction of glare-candidate pixels as a percentage."""
        return self.glare_fraction * 100.0


def _as_rgb_uint8(image: np.ndarray) -> np.ndarray:
    """Validate and convert a grayscale, RGB, or RGBA patch to RGB uint8."""
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    elif array.ndim == 3 and array.shape[2] == 4:
        array = array[:, :, :3]
    if array.ndim != 3 or array.shape[2] != 3 or min(array.shape[:2], default=0) < 2:
        raise ValueError("Patch must be a non-empty grayscale, RGB, or RGBA image at least 2×2")
    if not np.issubdtype(array.dtype, np.number) or not np.all(np.isfinite(array)):
        raise ValueError("Patch pixels must be finite numeric values")
    if np.issubdtype(array.dtype, np.floating) and array.size and array.min() >= 0 and array.max() <= 1:
        array = array * 255.0
    return np.ascontiguousarray(np.clip(array, 0, 255).astype(np.uint8))


def _invalid_result(patch: Patch, coverage: float, error: str) -> PatchQualityResult:
    """Return a finite zero-score record while preserving patch identity."""
    safe_coverage = coverage if np.isfinite(coverage) and 0 <= coverage <= 1 else 0.0
    return PatchQualityResult(
        patch_index=patch.index,
        grid_index=patch.grid_index,
        sharpness=0.0,
        glare_fraction=1.0,
        retinal_coverage=float(safe_coverage),
        sharpness_score=0.0,
        glare_score=0.0,
        retinal_coverage_score=float(safe_coverage),
        combined_score=0.0,
        valid=False,
        error=error,
    )


def assess_patch_quality(
    patch: Patch,
    config: QualityConfig | None = None,
) -> PatchQualityResult:
    """Calculate heuristic sharpness, glare, and reused retinal coverage.

    Sharpness is variance of the 3×3 Laplacian of grayscale intensity. Glare
    fraction is the proportion of pixels that are either above the luma cutoff
    or meet both the configured saturation and saturated-brightness cutoffs.
    Retinal coverage is copied from preprocessing's ``Patch`` record without
    recalculating it. Invalid image data returns a finite result with
    ``valid=False`` and a descriptive ``error`` rather than dividing by zero.
    """
    settings = config or QualityConfig()
    try:
        coverage = float(patch.retinal_coverage)
    except (TypeError, ValueError):
        return _invalid_result(patch, 0.0, "Patch retinal coverage must be numeric")
    if not np.isfinite(coverage) or not 0 <= coverage <= 1:
        return _invalid_result(patch, 0.0, "Patch retinal coverage must be finite and between 0 and 1")

    try:
        rgb = _as_rgb_uint8(patch.image)
    except (TypeError, ValueError) as exc:
        return _invalid_result(patch, coverage, str(exc))

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    laplacian = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    sharpness = float(np.var(laplacian, dtype=np.float64))

    channels = rgb.astype(np.float32)
    maximum = channels.max(axis=2)
    minimum = channels.min(axis=2)
    saturation = np.divide(
        maximum - minimum,
        maximum,
        out=np.zeros_like(maximum),
        where=maximum > 0,
    )
    glare_pixels = (gray >= settings.bright_pixel_threshold) | (
        (maximum >= settings.saturated_pixel_brightness_threshold)
        & (saturation >= settings.saturation_threshold)
    )
    glare_fraction = float(np.count_nonzero(glare_pixels) / glare_pixels.size)

    # The rational mapping is bounded in [0, 1] and defined at zero sharpness.
    sharpness_score = sharpness / (sharpness + settings.sharpness_scale)
    glare_score = 1.0 - glare_fraction
    combined = float(
        np.clip(
            sharpness_score * glare_score * coverage,
            settings.combined_score_floor,
            settings.combined_score_ceiling,
        )
    )

    return PatchQualityResult(
        patch_index=patch.index,
        grid_index=patch.grid_index,
        sharpness=sharpness,
        glare_fraction=glare_fraction,
        retinal_coverage=coverage,
        sharpness_score=float(sharpness_score),
        glare_score=glare_score,
        retinal_coverage_score=coverage,
        combined_score=combined,
        valid=True,
    )


def assess_patches(
    patches: Sequence[Patch],
    config: QualityConfig | None = None,
) -> tuple[PatchQualityResult, ...]:
    """Return quality records in the same order as the supplied patches."""
    settings = config or QualityConfig()
    return tuple(assess_patch_quality(patch, settings) for patch in patches)
