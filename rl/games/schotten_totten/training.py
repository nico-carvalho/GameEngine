"""Supervised optimization and checkpoint persistence."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, TypedDict

from rl.games.schotten_totten.data import (
    ACTION_SIZE,
    INPUT_SIZE,
    SchottenTottenMLPConfig,
    load_dataset,
)
from rl.games.schotten_totten.model import (
    SchottenTottenPolicyValueMLP,
    _require_torch,
)
from rl.provenance import (
    LearningIdentity,
    learning_schema,
)
from rl.search_data import SearchDataExample
from rl.torch_backend import F, torch


def train_schotten_totten_from_search_data(
    config: SchottenTottenMLPConfig,
) -> list[dict[str, float]]:
    """Train the MLP from JSONL examples and save a checkpoint."""
    _require_torch()
    rng = random.Random(config.seed)
    if config.seed is not None:
        torch.manual_seed(config.seed)

    examples = load_dataset(config.dataset_path)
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


class SchottenCheckpoint(TypedDict):
    learning_schema: LearningIdentity
    model_state: dict[str, Any]
    input_size: int
    action_size: int
    hidden_size: int
    history: list[dict[str, float]]


def _save_checkpoint(
    run_dir: Path,
    model: Any,
    config: SchottenTottenMLPConfig,
    history: list[dict[str, float]],
) -> None:
    payload: SchottenCheckpoint = {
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
