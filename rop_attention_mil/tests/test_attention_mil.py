"""Tests for the untrained attention-based MIL architecture."""

import pytest
import torch
from torch import nn

from config import QUALITY_SCORE_MIN
from src.models.attention_mil import AttentionMILModel, GatedAttentionPool
from src.models.patch_encoder import PatchEncoder


class TinyPatchEncoder(nn.Module):
    """Small differentiable encoder used to keep MIL tests fast."""

    output_dim = 8

    def __init__(self):
        super().__init__()
        self.projection = nn.Conv2d(3, self.output_dim, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, patches):
        return self.pool(self.projection(patches)).flatten(start_dim=1)


@pytest.fixture
def tiny_model():
    torch.manual_seed(21)
    return AttentionMILModel(
        patch_encoder=TinyPatchEncoder(),
        attention_dim=5,
        beta=0.7,
        quality_min=QUALITY_SCORE_MIN,
    )


def test_torchvision_mobilenet_encoder_outputs_one_embedding_per_192_patch():
    encoder = PatchEncoder(pretrained=False).eval()
    patches = torch.randn(1, 3, 192, 192)

    with torch.inference_mode():
        embeddings = encoder(patches)

    assert embeddings.shape == (1, 1280)
    assert torch.isfinite(embeddings).all()


def test_batch_forward_returns_expected_embedding_attention_and_head_shapes(tiny_model):
    patches = torch.randn(2, 4, 3, 32, 32)
    quality = torch.tensor([[0.8, 0.7, 0.9, 1.0], [0.2, 0.5, 0.3, 0.6]])
    result = tiny_model(patches, quality_scores=quality)

    assert result.patch_embeddings.shape == (2, 4, 8)
    assert result.attention_scores.shape == (2, 4)
    assert result.attention_weights.shape == (2, 4)
    assert result.pooled_representation.shape == (2, 8)
    assert result.task_logits["stage"].shape == (2, 6)
    assert result.task_logits["plus_disease"].shape == (2, 3)
    assert result.task_logits["zone"].shape == (2, 3)
    assert result.valid_patch_mask.shape == (2, 4)


def test_weights_sum_to_one_over_eligible_patches(tiny_model):
    patches = torch.randn(2, 4, 3, 24, 24)
    eligible = torch.tensor([[True, False, True, False], [False, True, True, True]])
    result = tiny_model(patches, eligible_mask=eligible)

    assert torch.allclose(result.attention_weights.sum(dim=1), torch.ones(2), atol=1e-6)
    assert torch.allclose(result.attention_weights[~eligible], torch.zeros_like(result.attention_weights[~eligible]))


def test_ineligible_patches_receive_no_attention_and_no_valid_bag_is_finite(tiny_model):
    patches = torch.randn(2, 3, 3, 24, 24)
    eligible = torch.tensor([[True, False, False], [False, False, False]])
    result = tiny_model(patches, eligible_mask=eligible)

    assert torch.equal(result.attention_weights[0], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.equal(result.attention_weights[1], torch.zeros(3))
    assert torch.equal(result.pooled_representation[1], torch.zeros(8))
    assert torch.isfinite(result.pooled_representation).all()


def test_invalid_quality_values_are_excluded_and_low_values_are_clamped(tiny_model):
    patches = torch.randn(1, 4, 3, 24, 24)
    quality = torch.tensor([[float("nan"), 0.0, -2.0, float("inf")]])
    result = tiny_model(patches, quality_scores=quality)

    assert result.valid_patch_mask.tolist() == [[False, True, True, False]]
    assert torch.allclose(result.attention_weights[0, [0, 3]], torch.zeros(2))
    assert torch.isfinite(result.attention_scores[0, [1, 2]]).all()
    assert torch.isfinite(result.attention_weights).all()
    assert torch.allclose(result.attention_weights.sum(dim=1), torch.ones(1), atol=1e-6)


def test_non_finite_patch_embedding_is_excluded_from_attention(tiny_model):
    patches = torch.randn(1, 3, 3, 20, 20)
    patches[0, 1, 0, 0, 0] = float("nan")
    result = tiny_model(patches)

    assert not result.valid_patch_mask[0, 1]
    assert result.attention_weights[0, 1] == 0
    assert torch.isfinite(result.pooled_representation).all()


def test_quality_contribution_uses_beta_log_quality():
    pool = GatedAttentionPool(embedding_dim=4, attention_dim=3, beta=0.8)
    embeddings = torch.randn(1, 2, 4)
    quality = torch.tensor([[1.0, 0.25]])
    scores, _, _, _ = pool(embeddings, quality_scores=quality)

    # Verify that the raw score includes the configured beta * log(q) term.
    gate = torch.tanh(pool.attention_v(embeddings)) * torch.sigmoid(pool.attention_u(embeddings))
    learned_score = pool.attention_w(gate).squeeze(-1)
    expected = learned_score + pool.beta * torch.log(quality.clamp_min(pool.quality_min))

    assert torch.allclose(scores, expected)


def test_gradients_propagate_through_encoder_attention_and_task_head(tiny_model):
    patches = torch.randn(2, 3, 3, 24, 24)
    result = tiny_model(patches)
    loss = result.task_logits["stage"].square().mean() + result.pooled_representation.square().mean()
    loss.backward()

    assert tiny_model.patch_encoder.projection.weight.grad is not None
    assert tiny_model.attention.attention_v.weight.grad is not None
    assert tiny_model.attention.attention_w.weight.grad is not None
    assert tiny_model.task_heads.heads["stage"].weight.grad is not None


def test_pretrained_weights_are_off_by_default_and_missing_local_file_does_not_download(tmp_path):
    encoder = PatchEncoder()
    assert encoder.output_dim == 1280

    with pytest.raises(FileNotFoundError, match="does not exist"):
        PatchEncoder(pretrained=True, weights_path=tmp_path / "missing_weights.pth")


def test_pool_rejects_bad_mask_shape(tiny_model):
    with pytest.raises(ValueError, match="eligible_mask"):
        tiny_model(torch.randn(1, 2, 3, 12, 12), eligible_mask=torch.ones(1, 3))
