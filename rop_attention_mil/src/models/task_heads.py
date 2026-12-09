"""Separate raw-logit heads for the prototype's three grading tasks."""

from __future__ import annotations

from torch import Tensor, nn


class TaskHeads(nn.Module):
    """Project one pooled image representation into task-specific logits.

    These heads are randomly initialized architectural placeholders. Their
    outputs are not trained predictions and are not valid ROP assessments.
    """

    TASK_CLASS_NAMES = {
        "stage": ("0", "1", "2", "3", "4", "5"),
        "plus_disease": ("normal", "pre-plus", "plus"),
        "zone": ("I", "II", "III"),
    }
    NUM_CLASSES = {name: len(classes) for name, classes in TASK_CLASS_NAMES.items()}

    def __init__(self, embedding_dim: int) -> None:
        super().__init__()
        if embedding_dim <= 0:
            raise ValueError("embedding_dim must be positive")
        self.heads = nn.ModuleDict(
            {name: nn.Linear(embedding_dim, count) for name, count in self.NUM_CLASSES.items()}
        )

    def forward(self, pooled: Tensor) -> dict[str, Tensor]:
        """Return raw logits; no softmax or clinical interpretation is applied."""
        return {name: head(pooled) for name, head in self.heads.items()}
