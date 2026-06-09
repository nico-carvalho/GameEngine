"""4 in a Row policy/value network definitions."""

from __future__ import annotations

from typing import Any

try:  # pragma: no cover - skip-aware tests cover both environments.
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]


MODEL_TINY = "tiny"
MODEL_RESNET = "resnet"


if nn is not None:

    class TinyFourInARowCNN(nn.Module):
        """Small CNN kept for smoke tests and backward-compatible checkpoints."""

        def __init__(self, rows: int = 6, cols: int = 7) -> None:
            super().__init__()
            self.rows = rows
            self.cols = cols
            self.trunk = nn.Sequential(
                nn.Conv2d(2, 16, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(32 * rows * cols, 64),
                nn.ReLU(),
            )
            self.policy_head = nn.Linear(64, cols)
            self.value_head = nn.Linear(64, 1)

        def forward(self, x: Any) -> tuple[Any, Any]:
            z = self.trunk(x)
            return self.policy_head(z), torch.tanh(self.value_head(z)).squeeze(-1)


    class ResidualBlock(nn.Module):
        """Compact residual block for fixed-size 4IR boards."""

        def __init__(self, channels: int) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
            self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
            self.norm1 = nn.BatchNorm2d(channels)
            self.norm2 = nn.BatchNorm2d(channels)

        def forward(self, x: Any) -> Any:
            y = torch.relu(self.norm1(self.conv1(x)))
            y = self.norm2(self.conv2(y))
            return torch.relu(x + y)


    class ResidualFourInARowCNN(nn.Module):
        """Small AlphaZero-style residual policy/value network for 4IR."""

        def __init__(
            self,
            rows: int = 6,
            cols: int = 7,
            channels: int = 64,
            blocks: int = 4,
        ) -> None:
            super().__init__()
            self.rows = rows
            self.cols = cols
            self.channels = channels
            self.blocks = blocks
            self.stem = nn.Sequential(
                nn.Conv2d(2, channels, kernel_size=3, padding=1),
                nn.BatchNorm2d(channels),
                nn.ReLU(),
            )
            self.residual = nn.Sequential(
                *[ResidualBlock(channels) for _ in range(blocks)]
            )
            self.policy_head = nn.Sequential(
                nn.Conv2d(channels, 2, kernel_size=1),
                nn.BatchNorm2d(2),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(2 * rows * cols, cols),
            )
            self.value_head = nn.Sequential(
                nn.Conv2d(channels, 1, kernel_size=1),
                nn.BatchNorm2d(1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(rows * cols, channels),
                nn.ReLU(),
                nn.Linear(channels, 1),
                nn.Tanh(),
            )

        def forward(self, x: Any) -> tuple[Any, Any]:
            z = self.residual(self.stem(x))
            return self.policy_head(z), self.value_head(z).squeeze(-1)

else:  # pragma: no cover

    class TinyFourInARowCNN:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("PyTorch is required for FourInARow RL training")

    class ResidualFourInARowCNN:  # type: ignore[no-redef]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise RuntimeError("PyTorch is required for FourInARow RL training")


def build_four_in_a_row_model(
    model_kind: str = MODEL_TINY,
    *,
    rows: int = 6,
    cols: int = 7,
    channels: int = 64,
    blocks: int = 4,
) -> Any:
    """Construct a 4IR policy/value model by stable architecture key."""

    if model_kind == MODEL_TINY:
        return TinyFourInARowCNN(rows=rows, cols=cols)
    if model_kind == MODEL_RESNET:
        return ResidualFourInARowCNN(
            rows=rows,
            cols=cols,
            channels=channels,
            blocks=blocks,
        )
    raise ValueError(f"Unknown 4IR RL model kind: {model_kind!r}")
