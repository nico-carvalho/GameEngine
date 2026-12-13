"""Schotten Totten policy/value MLP trained from search data."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rl.provenance import learning_schema, validate_learning_examples, validate_learning_schema
from rl.search_data import SearchDataExample, read_search_data

try:  # pragma: no cover - skip-aware tests cover both environments.
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]


INPUT_SIZE = 1082
ACTION_SIZE = 496


@dataclass(frozen=True)
class SchottenTottenMLPConfig:
    dataset_path: str
    epochs: int = 5
    batch_size: int = 128
    learning_rate: float = 1e-3
    hidden_size: int = 256
    value_loss_weight: float = 1.0
    checkpoint_dir: str = "checkpoints"
    seed: int | None = None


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


def latest_checkpoint_path(checkpoint_dir: str | Path = "checkpoints") -> Path:
    return Path(checkpoint_dir) / "schotten_totten_search" / "latest.pt"


def train_schotten_totten_from_search_data(
    config: SchottenTottenMLPConfig,
) -> list[dict[str, float]]:
    """Train the MLP from JSONL examples and save a checkpoint."""
    _require_torch()
    rng = random.Random(config.seed)
    if config.seed is not None:
        torch.manual_seed(config.seed)

    examples = read_search_data(config.dataset_path)
    _validate_examples(examples)
    model = SchottenTottenPolicyValueMLP(hidden_size=config.hidden_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        rng.shuffle(examples)
        metrics = _train_epoch(model, optimizer, examples, config, rng)
        row = {"epoch": float(epoch), **metrics}
        history.append(row)

    run_dir = Path(config.checkpoint_dir) / "schotten_totten_search"
    run_dir.mkdir(parents=True, exist_ok=True)
    _save_checkpoint(run_dir, model, config, history)
    return history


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
    validate_learning_schema(payload.get("learning_schema", {}), "schotten_totten")
    if payload.get("input_size") != INPUT_SIZE:
        raise ValueError(
            "Checkpoint uses an obsolete Schotten Totten observation; retrain with version 2"
        )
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


def _train_epoch(
    model: Any,
    optimizer: Any,
    examples: list[SearchDataExample],
    config: SchottenTottenMLPConfig,
    rng: random.Random,
) -> dict[str, float]:
    losses: list[float] = []
    policy_losses: list[float] = []
    value_losses: list[float] = []
    indices = list(range(len(examples)))
    rng.shuffle(indices)

    for start in range(0, len(indices), config.batch_size):
        batch = [examples[i] for i in indices[start : start + config.batch_size]]
        x = torch.tensor([ex.observation for ex in batch], dtype=torch.float32)
        legal = torch.tensor([ex.legal_mask for ex in batch], dtype=torch.bool)
        target_policy = torch.tensor(
            [ex.policy_target for ex in batch],
            dtype=torch.float32,
        )
        target_value = torch.tensor([ex.value_target for ex in batch], dtype=torch.float32)

        logits, values = model(x)
        logits = logits.masked_fill(~legal, -1e9)
        policy_loss = -(target_policy * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
        known = torch.tensor(
            [
                float(ex.metadata.get("value_source") in {"terminal", "search_bootstrap"})
                for ex in batch
            ]
        )
        value_loss = (
            F.mse_loss(values, target_value, reduction="none") * known
        ).sum() / known.sum().clamp(min=1)
        loss = policy_loss + config.value_loss_weight * value_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(float(loss.item()))
        policy_losses.append(float(policy_loss.item()))
        value_losses.append(float(value_loss.item()))

    return {
        "loss": sum(losses) / len(losses),
        "policy_loss": sum(policy_losses) / len(policy_losses),
        "value_loss": sum(value_losses) / len(value_losses),
        "examples": float(len(examples)),
    }


def _validate_examples(examples: list[SearchDataExample]) -> None:
    if not examples:
        raise ValueError("Search dataset is empty")
    validate_learning_examples(examples, "schotten_totten")
    for idx, example in enumerate(examples):
        if len(example.observation) != INPUT_SIZE:
            raise ValueError(f"Example {idx} has invalid observation length")
        if len(example.legal_mask) != ACTION_SIZE:
            raise ValueError(f"Example {idx} has invalid legal_mask length")
        if len(example.policy_target) != ACTION_SIZE:
            raise ValueError(f"Example {idx} has invalid policy_target length")


def _save_checkpoint(
    run_dir: Path,
    model: Any,
    config: SchottenTottenMLPConfig,
    history: list[dict[str, float]],
) -> None:
    payload = {
        "learning_schema": learning_schema("schotten_totten"),
        "model_state": model.state_dict(),
        "input_size": INPUT_SIZE,
        "action_size": ACTION_SIZE,
        "hidden_size": config.hidden_size,
        "history": history,
    }
    torch.save(payload, run_dir / "latest.pt")
    (run_dir / "history.json").write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )


def _require_torch() -> None:
    if torch is None:
        raise RuntimeError(
            "PyTorch is required for Schotten Totten search training. "
            "Install with: pip install -e .[rl]"
        )
