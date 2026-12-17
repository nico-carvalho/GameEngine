"""Load compatible MLP checkpoints and mask illegal actions."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rl.games.schotten_totten.data import (
    ACTION_SIZE,
    INPUT_SIZE,
    latest_checkpoint_path,
)
from rl.games.schotten_totten.model import (
    SchottenTottenPolicyValueMLP,
    _require_torch,
)
from rl.provenance import (
    validate_learning_schema,
)
from rl.torch_backend import torch


def load_schotten_totten_policy_fn(
    checkpoint_path: str | Path | None = None,
    *,
    checkpoint_dir: str | Path = "checkpoints",
    temperature: float = 0.0,
) -> Any:
    """Load a search-imitation checkpoint as an ``RLAgent`` policy fn."""
    _require_torch()
    path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else latest_checkpoint_path(checkpoint_dir)
    )
    if not path.exists():
        raise FileNotFoundError(
            f"No Schotten Totten search checkpoint found at {path}. "
            "Generate data with cli.generate_search_data and train it with "
            "cli.train_search_policy."
        )
    payload = torch.load(path, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("RL checkpoint must contain a dictionary payload")
    validate_learning_schema(payload.get("learning_schema", {}), "schotten_totten")
    if payload.get("input_size") != INPUT_SIZE:
        raise ValueError(
            "Checkpoint uses an obsolete Schotten Totten observation; retrain with version 2"
        )
    if payload.get("action_size") != ACTION_SIZE:
        raise ValueError("Unsupported Schotten Totten action size")
    model = SchottenTottenPolicyValueMLP(
        input_size=int(payload["input_size"]),
        action_size=int(payload["action_size"]),
        hidden_size=int(payload["hidden_size"]),
    )
    model.load_state_dict(payload["model_state"])
    model.eval()

    def _policy(observation_tensor: list[float], legal_mask: list[int]) -> int:
        x = torch.tensor([observation_tensor], dtype=torch.float32)
        mask = torch.tensor(list(legal_mask), dtype=torch.bool)
        with torch.no_grad():
            logits, _ = model(x)
            logits = logits[0].masked_fill(~mask, -1e9)
            if temperature <= 0.0:
                return int(torch.argmax(logits).item())
            probs = torch.softmax(logits / max(temperature, 1e-6), dim=0)
            return int(torch.multinomial(probs, num_samples=1).item())

    return _policy
