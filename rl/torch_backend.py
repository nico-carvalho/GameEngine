"""Optional Torch imports shared only by model, training and inference modules."""

from __future__ import annotations

try:  # pragma: no cover - skip-aware tests cover both environments.
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
