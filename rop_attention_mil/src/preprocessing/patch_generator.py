"""Aspect-preserving image fitting and fixed-grid MIL patch generation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from config import GRID_SIZE, IMAGE_SIZE, MIN_RETINAL_FRACTION, PATCH_SIZE
from src.preprocessing.image_loader import load_image
from src.preprocessing.retinal_field import estimate_retinal_field


@dataclass(frozen=True)
class ImageTransform:
    """Mapping between original image coordinates and the fitted canvas."""

    original_width: int
    original_height: int
    resized_width: int
    resized_height: int
    offset_x: int
    offset_y: int

    @property
    def scale_x(self) -> float:
        return self.resized_width / self.original_width

    @property
    def scale_y(self) -> float:
        return self.resized_height / self.original_height

    def original_to_canvas(self, x: float, y: float) -> tuple[float, float]:
        """Map an original-image point to canvas coordinates."""
        return x * self.scale_x + self.offset_x, y * self.scale_y + self.offset_y

    def canvas_to_original(self, x: float, y: float) -> tuple[float, float]:
        """Map a canvas point back to original-image coordinates."""
        return (x - self.offset_x) / self.scale_x, (y - self.offset_y) / self.scale_y


@dataclass(frozen=True)
class Patch:
    """A patch and its fixed-grid identity, coverage, and source coordinates."""

    index: int
    grid_index: tuple[int, int]
    image: np.ndarray
    canvas_coordinates: tuple[int, int, int, int]
    original_image_coordinates: tuple[float, float, float, float]
    retinal_coverage: float
    eligible: bool

    @property
    def retinal_coverage_percent(self) -> float:
        """Retinal pixel percentage within this patch."""
        return self.retinal_coverage * 100.0


@dataclass(frozen=True)
class PreprocessingResult:
    """Complete image and patch data consumed by a downstream MIL model."""

    processed_image: np.ndarray
    retinal_field_mask: np.ndarray
    patches: tuple[Patch, ...]
    transform: ImageTransform


def _as_rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    elif array.ndim == 3 and array.shape[2] == 4:
        array = np.asarray(Image.fromarray(array).convert("RGB"))
    if array.ndim != 3 or array.shape[2] != 3 or not array.shape[0] or not array.shape[1]:
        raise ValueError("Expected a non-empty grayscale or RGB image")
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def _fit_to_canvas(image: np.ndarray) -> tuple[np.ndarray, ImageTransform]:
    height, width = image.shape[:2]
    scale = min(IMAGE_SIZE / width, IMAGE_SIZE / height)
    resized_width = max(1, min(IMAGE_SIZE, int(round(width * scale))))
    resized_height = max(1, min(IMAGE_SIZE, int(round(height * scale))))
    resized = np.asarray(
        Image.fromarray(image).resize((resized_width, resized_height), Image.Resampling.LANCZOS),
        dtype=np.uint8,
    )
    offset_x = (IMAGE_SIZE - resized_width) // 2
    offset_y = (IMAGE_SIZE - resized_height) // 2
    canvas = np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    canvas[offset_y : offset_y + resized_height, offset_x : offset_x + resized_width] = resized
    transform = ImageTransform(width, height, resized_width, resized_height, offset_x, offset_y)
    return canvas, transform


def generate_patches(
    image: np.ndarray | str | Path,
    retinal_mask: np.ndarray | None = None,
) -> PreprocessingResult:
    """Fit an image and generate the configured grid of retinal-aware patches.

    ``image`` may be a decoded grayscale/RGB array or a local JPEG/PNG path. If
    no mask is supplied, the preliminary retinal-field heuristic is used. A
    patch qualifies only when its center is inside the mask and its retinal
    coverage meets ``MIN_RETINAL_FRACTION``.
    """
    original = load_image(image) if isinstance(image, (str, Path)) else _as_rgb(image)
    canvas, transform = _fit_to_canvas(original)

    if retinal_mask is None:
        mask = estimate_retinal_field(canvas).mask
    else:
        source_mask = np.asarray(retinal_mask, dtype=bool)
        if source_mask.shape != original.shape[:2]:
            raise ValueError("retinal_mask must have the same height and width as the original image")
        resized_mask = np.asarray(
            Image.fromarray(source_mask.astype(np.uint8) * 255).resize(
                (transform.resized_width, transform.resized_height), Image.Resampling.NEAREST
            )
        ) > 0
        mask = np.zeros((IMAGE_SIZE, IMAGE_SIZE), dtype=bool)
        y0, x0 = transform.offset_y, transform.offset_x
        mask[y0 : y0 + transform.resized_height, x0 : x0 + transform.resized_width] = resized_mask

    expected_size = GRID_SIZE * PATCH_SIZE
    if expected_size != IMAGE_SIZE:
        raise ValueError("IMAGE_SIZE must equal GRID_SIZE * PATCH_SIZE for a full non-overlapping grid")

    patches: list[Patch] = []
    for row in range(GRID_SIZE):
        for column in range(GRID_SIZE):
            x0, y0 = column * PATCH_SIZE, row * PATCH_SIZE
            x1, y1 = x0 + PATCH_SIZE, y0 + PATCH_SIZE
            patch_mask = mask[y0:y1, x0:x1]
            coverage = float(np.count_nonzero(patch_mask) / (PATCH_SIZE * PATCH_SIZE))
            center_inside = bool(mask[y0 + PATCH_SIZE // 2, x0 + PATCH_SIZE // 2])
            ox0, oy0 = transform.canvas_to_original(x0, y0)
            ox1, oy1 = transform.canvas_to_original(x1, y1)
            # Coordinates identify the source-area intersection, excluding canvas padding.
            original_coords = (
                float(np.clip(ox0, 0, transform.original_width)),
                float(np.clip(oy0, 0, transform.original_height)),
                float(np.clip(ox1, 0, transform.original_width)),
                float(np.clip(oy1, 0, transform.original_height)),
            )
            patches.append(
                Patch(
                    index=row * GRID_SIZE + column,
                    grid_index=(row, column),
                    image=canvas[y0:y1, x0:x1].copy(),
                    canvas_coordinates=(x0, y0, x1, y1),
                    original_image_coordinates=original_coords,
                    retinal_coverage=coverage,
                    eligible=center_inside and coverage >= MIN_RETINAL_FRACTION,
                )
            )

    return PreprocessingResult(canvas, mask, tuple(patches), transform)
