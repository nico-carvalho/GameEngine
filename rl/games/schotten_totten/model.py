"""Schotten Totten policy and value heads."""

from __future__ import annotations

from typing import Any

from rl.games.schotten_totten.data import (
    ACTION_SIZE,
    INPUT_SIZE,
)
from rl.torch_backend import nn, torch

if nn is not None:

    class SchottenTottenPolicyValueMLP(nn.Module):
        """Compact policy/value network for fixed ST tensors."""

        def __init__(
            self,
            input_size: int = INPUT_SIZE,
            action_size: int = ACTION_SIZE,
            hidden_size: int = 256,
        ) -> None:
            super().__init__()
            self.input_size = input_size
            self.action_size = action_size
            self.hidden_size = hidden_size
            self.trunk = nn.Sequential(
                nn.Linear(input_size, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
            )
            self.policy_head = nn.Linear(hidden_size, action_size)
            self.value_head = nn.Linear(hidden_size, 1)

        def forward(self, x: Any) -> tuple[Any, Any]:
            z = self.trunk(x)
            return self.policy_head(z), torch.tanh(self.value_head(z)).squeeze(-1)

else:  # pragma: no cover

    class SchottenTottenPolicyValueMLP:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("PyTorch is required for Schotten Totten search training")


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch is required for Schotten Totten search training. "
            "Install with: pip install -e .[rl]"
        )
