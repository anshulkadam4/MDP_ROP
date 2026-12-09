"""TorchVision MobileNetV2 patch feature encoder."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from config import IMAGENET_WEIGHTS_PATH, USE_IMAGENET_PRETRAINED


class PatchEncoder(nn.Module):
    """Encode a batch of RGB image patches with MobileNetV2.

    The classifier is discarded. Spatial features from the final convolutional
    stage are globally average-pooled into one 1280-dimensional embedding per
    patch. ImageNet initialization is disabled by default. When requested, a
    supplied checkpoint or TorchVision's already-cached checkpoint is loaded;
    this class never downloads weights.
    """

    def __init__(
        self,
        pretrained: bool | None = None,
        weights_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        use_pretrained = USE_IMAGENET_PRETRAINED if pretrained is None else pretrained
        checkpoint_path = weights_path if weights_path is not None else IMAGENET_WEIGHTS_PATH

        backbone = mobilenet_v2(weights=None)
        if use_pretrained:
            state_dict = self._load_local_imagenet_weights(checkpoint_path)
            backbone.load_state_dict(state_dict, strict=True)

        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.output_dim = int(backbone.last_channel)

    @staticmethod
    def _load_local_imagenet_weights(weights_path: str | Path | None) -> dict[str, torch.Tensor]:
        """Load an ImageNet checkpoint locally, without network access."""
        default_weights = MobileNet_V2_Weights.DEFAULT
        if weights_path is None:
            cache_path = Path(torch.hub.get_dir()) / "checkpoints" / Path(default_weights.url).name
            if not cache_path.is_file():
                raise FileNotFoundError(
                    "ImageNet weights were requested but are not cached. Provide weights_path "
                    "to a local TorchVision MobileNetV2 checkpoint; automatic downloads are disabled."
                )
            weights_path = cache_path

        path = Path(weights_path)
        if not path.is_file():
            raise FileNotFoundError(f"MobileNetV2 weights file does not exist: {path}")
        try:
            loaded = torch.load(path, map_location="cpu", weights_only=True)
        except (OSError, RuntimeError, ValueError) as exc:
            raise ValueError(f"Could not load MobileNetV2 weights from '{path}': {exc}") from exc
        if not isinstance(loaded, dict) or not all(isinstance(key, str) for key in loaded):
            raise ValueError("MobileNetV2 checkpoint must contain a state dictionary")
        # Accept common training-checkpoint wrappers while preserving strict shape checks.
        if "state_dict" in loaded and isinstance(loaded["state_dict"], dict):
            loaded = loaded["state_dict"]
        if loaded and all(key.startswith("module.") for key in loaded):
            loaded = {key.removeprefix("module."): value for key, value in loaded.items()}
        return loaded

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        """Return one feature embedding for each ``[N, 3, H, W]`` patch."""
        if patches.ndim != 4 or patches.shape[1] != 3:
            raise ValueError("PatchEncoder expects a tensor shaped [N, 3, H, W]")
        if patches.shape[0] == 0 or patches.shape[2] == 0 or patches.shape[3] == 0:
            raise ValueError("PatchEncoder does not accept empty batches or spatial dimensions")
        features = self.features(patches)
        return self.pool(features).flatten(start_dim=1)
