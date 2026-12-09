"""Shared configuration constants for the ROP attention MIL prototype."""

IMAGE_SIZE = 768
GRID_SIZE = 4
PATCH_SIZE = 192
MIN_RETINAL_FRACTION = 0.50

# Model defaults. Pretrained weights are opt-in and loaded from a local file/cache only.
USE_IMAGENET_PRETRAINED = False
IMAGENET_WEIGHTS_PATH = None
ATTENTION_HIDDEN_DIM = 256
QUALITY_ATTENTION_BETA = 1.0
QUALITY_SCORE_MIN = 0.001
