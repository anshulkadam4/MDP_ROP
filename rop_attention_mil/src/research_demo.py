"""Local helpers used by the Streamlit research demonstration."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
import torch
from PIL import Image, ImageDraw, UnidentifiedImageError

from src.models.attention_mil import AttentionMILModel, AttentionMILOutput
from src.preprocessing.patch_generator import PreprocessingResult, generate_patches
from src.preprocessing.retinal_field import RetinalFieldResult, estimate_retinal_field
from src.quality.quality_metrics import PatchQualityResult, assess_patches


SUPPORTED_UPLOADS = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}


class UploadValidationError(ValueError):
    """Raised when an uploaded file is not a valid supported image."""


@dataclass(frozen=True)
class ImageAnalysis:
    """Preprocessing and preliminary quality measurements for one local image."""

    original_image: np.ndarray
    retinal_field: RetinalFieldResult
    preprocessing: PreprocessingResult
    patch_quality: tuple[PatchQualityResult, ...]


def decode_uploaded_image(filename: str, content: bytes) -> np.ndarray:
    """Validate upload extension, file signature, and dimensions, then return RGB."""
    extension = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""
    suffix = f".{extension}"
    if suffix not in SUPPORTED_UPLOADS:
        raise UploadValidationError("Unsupported file type. Upload a JPG, JPEG, or PNG image.")
    if not content:
        raise UploadValidationError("The uploaded file is empty.")

    try:
        with Image.open(BytesIO(content)) as image:
            expected_format = SUPPORTED_UPLOADS[suffix]
            if image.format != expected_format:
                raise UploadValidationError(
                    f"The file extension indicates {expected_format}, but the image data is "
                    f"{image.format or 'unrecognized'}."
                )
            width, height = image.size
            if width <= 0 or height <= 0:
                raise UploadValidationError("The image must have non-zero width and height.")
            image.load()
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    except UploadValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise UploadValidationError(f"Could not read the uploaded image: {exc}") from exc

    if rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
        raise UploadValidationError("The uploaded image decoded to invalid dimensions.")
    return np.ascontiguousarray(rgb)


def analyze_image(image: np.ndarray) -> ImageAnalysis:
    """Estimate the retinal field, generate patches, and assess their quality."""
    retinal_field = estimate_retinal_field(image)
    preprocessing = generate_patches(image, retinal_mask=retinal_field.mask)
    patch_quality = assess_patches(preprocessing.patches)
    return ImageAnalysis(
        original_image=image,
        retinal_field=retinal_field,
        preprocessing=preprocessing,
        patch_quality=patch_quality,
    )


def retinal_mask_visualization(mask: np.ndarray) -> Image.Image:
    """Convert a binary retinal mask to a visible monochrome RGB image."""
    return Image.fromarray(np.asarray(mask, dtype=np.uint8) * 255).convert("RGB")


def patch_grid_visualization(result: PreprocessingResult) -> Image.Image:
    """Draw eligible/ineligible grid boxes and indices over the fitted canvas."""
    visualization = Image.fromarray(result.processed_image.copy())
    draw = ImageDraw.Draw(visualization)
    for patch in result.patches:
        x0, y0, x1, y1 = patch.canvas_coordinates
        color = (20, 190, 70) if patch.eligible else (225, 55, 55)
        draw.rectangle((x0, y0, x1 - 1, y1 - 1), outline=color, width=3)
        draw.text((x0 + 6, y0 + 5), str(patch.index), fill=color, stroke_width=1, stroke_fill=(0, 0, 0))
    return visualization


def build_dummy_mil_model() -> AttentionMILModel:
    """Create a deterministic, untrained model without requesting weights."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return AttentionMILModel(pretrained=False).eval()


def run_dummy_mil_forward(model: AttentionMILModel) -> AttentionMILOutput:
    """Run an illustrative four-patch forward pass using generated dummy tensors."""
    generator = torch.Generator(device="cpu").manual_seed(23)
    dummy_patches = torch.rand((1, 4, 3, 192, 192), generator=generator)
    eligible = torch.tensor([[True, True, False, True]], dtype=torch.bool)
    # Synthetic values demonstrate the interface only; they are not image measurements.
    quality_scores = torch.tensor([[0.90, 0.55, 0.20, 0.80]], dtype=torch.float32)
    with torch.inference_mode():
        return model(dummy_patches, eligible_mask=eligible, quality_scores=quality_scores)
