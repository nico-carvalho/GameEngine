"""Masked losses and shared optimization utilities."""

from __future__ import annotations

from typing import Any

from rl.games.four_in_a_row.encoding import (
    TrainingExample,
)
from rl.torch_backend import torch


def _legal_mask_tensor(batch: list[TrainingExample]) -> Any:
    masks: list[list[bool]] = []
    for example in batch:
        if example.legal_mask is not None:
            masks.append([bool(v) for v in example.legal_mask])
        else:
            masks.append([prob > 0.0 for prob in example.policy])
    return torch.tensor(masks, dtype=torch.bool)


def _sample_weight_tensor(batch: list[TrainingExample]) -> Any:
    weights = [max(0.0, float(ex.sample_weight)) for ex in batch]
    if not any(weight > 0.0 for weight in weights):
        weights = [1.0 for _ in batch]
    return torch.tensor(weights, dtype=torch.float32)


def _weighted_mean(values: Any, weights: Any) -> Any:
    total = torch.clamp(weights.sum(), min=1e-6)
    return (values * weights).sum() / total


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch is required for 4-in-a-row RL. Install with: pip install -e .[rl]"
        )
