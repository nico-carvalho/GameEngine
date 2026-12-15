"""Small DQN models for 4IR experiments."""

from __future__ import annotations

from typing import Any

try:  # pragma: no cover - exercised by smoke tests when torch is installed.
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


def torch_available() -> bool:
    return torch is not None


def require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch is required for DQN experiments. Install game-theory-ai-agent[rl]."
        )


if nn is not None:

    class FourInARowDQN(nn.Module):
        """Compact convolutional Q-network: board planes in, column Q-values out."""

        def __init__(
            self,
            *,
            rows: int = 6,
            cols: int = 7,
            channels: int = 32,
            hidden: int = 128,
        ) -> None:
            super().__init__()
            self.rows = rows
            self.cols = cols
            self.body = nn.Sequential(
                nn.Conv2d(2, channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(channels, channels, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(channels * rows * cols, hidden),
                nn.ReLU(),
            )
            self.head = nn.Linear(hidden, cols)

        def forward(self, x):  # type: ignore[no-untyped-def]
            return self.head(self.body(x))

else:  # pragma: no cover

    class FourInARowDQN:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            require_torch()


def build_dqn(
    *,
    rows: int = 6,
    cols: int = 7,
    channels: int = 32,
    hidden: int = 128,
) -> FourInARowDQN:
    require_torch()
    return FourInARowDQN(rows=rows, cols=cols, channels=channels, hidden=hidden)
