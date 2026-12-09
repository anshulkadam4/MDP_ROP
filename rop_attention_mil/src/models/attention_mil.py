"""Quality-aware gated attention MIL for one bag of patches per image."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn

from config import (
    ATTENTION_HIDDEN_DIM,
    QUALITY_ATTENTION_BETA,
    QUALITY_SCORE_MIN,
)
from src.models.patch_encoder import PatchEncoder
from src.models.task_heads import TaskHeads


@dataclass(frozen=True)
class AttentionMILOutput:
    """Intermediate tensors and task logits from one model forward pass."""

    patch_embeddings: Tensor
    attention_scores: Tensor
    attention_weights: Tensor
    pooled_representation: Tensor
    task_logits: dict[str, Tensor]
    valid_patch_mask: Tensor


class GatedAttentionPool(nn.Module):
    """Gated attention pooling, optionally biased by patch-quality scores."""

    def __init__(
        self,
        embedding_dim: int,
        attention_dim: int = ATTENTION_HIDDEN_DIM,
        beta: float = QUALITY_ATTENTION_BETA,
        quality_min: float = QUALITY_SCORE_MIN,
    ) -> None:
        super().__init__()
        if embedding_dim <= 0 or attention_dim <= 0:
            raise ValueError("embedding_dim and attention_dim must be positive")
        if beta < 0 or not torch.isfinite(torch.tensor(beta)):
            raise ValueError("beta must be a finite non-negative value")
        if not 0 < quality_min <= 1:
            raise ValueError("quality_min must be in (0, 1]")
        self.beta = float(beta)
        self.quality_min = float(quality_min)
        self.attention_v = nn.Linear(embedding_dim, attention_dim)
        self.attention_u = nn.Linear(embedding_dim, attention_dim)
        self.attention_w = nn.Linear(attention_dim, 1, bias=False)

    def forward(
        self,
        embeddings: Tensor,
        eligible_mask: Tensor | None = None,
        quality_scores: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Return masked scores, weights, pooled features, and the valid mask.

        Inputs use ``[batch, patches, embedding_dim]``. Non-finite quality
        values and non-finite embeddings mark an instance invalid. Finite
        quality values are clipped to ``[quality_min, 1]`` before ``log``;
        zero and negative values therefore remain safe and receive the minimum
        configured quality. Bags with no eligible instances produce zero
        weights and a zero pooled representation.
        """
        if embeddings.ndim != 3:
            raise ValueError("embeddings must have shape [batch, patches, embedding_dim]")
        batch_size, patch_count, _ = embeddings.shape
        if patch_count == 0:
            raise ValueError("Each bag must contain at least one patch tensor")

        if eligible_mask is None:
            eligible = torch.ones((batch_size, patch_count), dtype=torch.bool, device=embeddings.device)
        else:
            if tuple(eligible_mask.shape) != (batch_size, patch_count):
                raise ValueError("eligible_mask must have shape [batch, patches]")
            eligible = eligible_mask.to(device=embeddings.device, dtype=torch.bool)

        if quality_scores is None:
            quality = torch.ones_like(eligible, dtype=embeddings.dtype)
            quality_is_finite = eligible
        else:
            if tuple(quality_scores.shape) != (batch_size, patch_count):
                raise ValueError("quality_scores must have shape [batch, patches]")
            quality = torch.as_tensor(quality_scores, device=embeddings.device, dtype=embeddings.dtype)
            quality_is_finite = torch.isfinite(quality)

        embedding_is_finite = torch.isfinite(embeddings).all(dim=-1)
        valid = eligible & quality_is_finite & embedding_is_finite
        safe_embeddings = torch.nan_to_num(embeddings, nan=0.0, posinf=0.0, neginf=0.0)
        safe_quality = torch.where(quality_is_finite, quality, torch.ones_like(quality))
        safe_quality = safe_quality.clamp(min=self.quality_min, max=1.0)

        gate = torch.tanh(self.attention_v(safe_embeddings)) * torch.sigmoid(
            self.attention_u(safe_embeddings)
        )
        base_scores = self.attention_w(gate).squeeze(-1)
        scores = base_scores + self.beta * torch.log(safe_quality)
        scores = scores.masked_fill(~valid, -torch.inf)

        # Avoid softmax(-inf, ..., -inf) for a bag with no valid patches.
        has_valid = valid.any(dim=1, keepdim=True)
        softmax_input = torch.where(has_valid, scores, torch.zeros_like(scores))
        weights = torch.softmax(softmax_input, dim=1) * valid.to(dtype=embeddings.dtype)
        pooled = torch.bmm(weights.unsqueeze(1), safe_embeddings).squeeze(1)
        return scores, weights, pooled, valid


class AttentionMILModel(nn.Module):
    """MobileNetV2 patch encoder, gated MIL pool, and three placeholder heads.

    The model accepts patch bags shaped ``[B, K, 3, H, W]``. It is untrained;
    emitted task logits are raw architectural outputs and are not clinically
    meaningful predictions.
    """

    def __init__(
        self,
        *,
        pretrained: bool | None = None,
        weights_path: str | Path | None = None,
        attention_dim: int = ATTENTION_HIDDEN_DIM,
        beta: float = QUALITY_ATTENTION_BETA,
        quality_min: float = QUALITY_SCORE_MIN,
        patch_encoder: nn.Module | None = None,
        embedding_dim: int | None = None,
    ) -> None:
        super().__init__()
        self.patch_encoder = (
            patch_encoder
            if patch_encoder is not None
            else PatchEncoder(pretrained=pretrained, weights_path=weights_path)
        )
        inferred_dim = getattr(self.patch_encoder, "output_dim", None)
        self.embedding_dim = embedding_dim if embedding_dim is not None else inferred_dim
        if self.embedding_dim is None or self.embedding_dim <= 0:
            raise ValueError("embedding_dim must be set when the patch encoder does not expose output_dim")

        self.attention = GatedAttentionPool(
            embedding_dim=self.embedding_dim,
            attention_dim=attention_dim,
            beta=beta,
            quality_min=quality_min,
        )
        self.task_heads = TaskHeads(self.embedding_dim)

    def forward(
        self,
        patches: Tensor,
        eligible_mask: Tensor | None = None,
        quality_scores: Tensor | None = None,
    ) -> AttentionMILOutput:
        """Encode a batch of bags and return all attention and task outputs."""
        if patches.ndim != 5 or patches.shape[2] != 3:
            raise ValueError("patches must have shape [batch, patches, 3, height, width]")
        batch_size, patch_count = patches.shape[:2]
        if batch_size == 0 or patch_count == 0:
            raise ValueError("patches must contain at least one image and one patch per bag")

        flattened = patches.reshape(batch_size * patch_count, *patches.shape[2:])
        flattened_embeddings = self.patch_encoder(flattened)
        if flattened_embeddings.ndim != 2 or flattened_embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                "patch_encoder must return [batch * patches, embedding_dim] features "
                f"with embedding_dim={self.embedding_dim}"
            )
        embeddings = flattened_embeddings.reshape(batch_size, patch_count, self.embedding_dim)
        scores, weights, pooled, valid = self.attention(
            embeddings,
            eligible_mask=eligible_mask,
            quality_scores=quality_scores,
        )
        logits = self.task_heads(pooled)
        return AttentionMILOutput(
            patch_embeddings=embeddings,
            attention_scores=scores,
            attention_weights=weights,
            pooled_representation=pooled,
            task_logits=logits,
            valid_patch_mask=valid,
        )
