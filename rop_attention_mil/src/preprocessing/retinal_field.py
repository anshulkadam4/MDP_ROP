"""Preliminary heuristic retinal-field-of-view mask estimation.

This is conservative image processing for a research prototype, not a retinal
segmentation model and not a clinically validated method. It detects the largest
connected non-dark region and uses a centered elliptical fallback when that
estimate has implausible size or geometry.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class RetinalFieldResult:
    """Binary retinal field mask and information about the heuristic fallback."""

    mask: np.ndarray
    used_fallback: bool
    reason: str | None = None


def _validate_rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 or not array.shape[0] or not array.shape[1]:
        raise ValueError("Expected a non-empty RGB image with shape (height, width, 3)")
    return array.astype(np.uint8, copy=False)


def _elliptical_fallback(height: int, width: int) -> np.ndarray:
    """Return a centered ellipse inset slightly from the image edge."""
    mask = np.zeros((height, width), dtype=np.uint8)
    axes = (max(1, int(width * 0.475)), max(1, int(height * 0.475)))
    cv2.ellipse(mask, (width // 2, height // 2), axes, 0, 0, 360, 1, thickness=-1)
    return mask.astype(bool)


def estimate_retinal_field(image: np.ndarray) -> RetinalFieldResult:
    """Estimate retinal pixels from a decoded RGB image.

    Pixels with sufficient channel brightness form a candidate. Small gaps are
    closed, then the largest connected component is accepted only if it covers a
    plausible image fraction. If the estimate looks unreliable, use an inset
    centered ellipse and report that fallback in the result.
    """
    rgb = _validate_rgb(image)
    height, width = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    p95 = float(np.percentile(gray, 95))
    # Relative cutoff works across exposure levels; the floor excludes sensor-black borders.
    threshold = max(8.0, p95 * 0.10)
    candidate = (gray > threshold).astype(np.uint8)
    kernel_size = max(3, (min(height, width) // 100) | 1)
    kernel_size = min(kernel_size, 21)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)

    if count <= 1:
        return RetinalFieldResult(_elliptical_fallback(height, width), True, "No bright component found")

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[largest_label, cv2.CC_STAT_AREA])
    fraction = area / float(height * width)
    mask = labels == largest_label
    # An extremely small or near-full-frame component is commonly a failed threshold.
    if not 0.10 <= fraction <= 0.995:
        return RetinalFieldResult(
            _elliptical_fallback(height, width), True,
            f"Largest candidate occupied an implausible fraction ({fraction:.3f})",
        )
    return RetinalFieldResult(mask.astype(bool), False)
