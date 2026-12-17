"""Configuration and original checkpoint location."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FourInARowTrainingConfig:
    iterations: int = 100
    games_per_iteration: int = 50
    bootstrap_iterations: int = 10
    train_steps: int = 50
    batch_size: int = 128
    learning_rate: float = 1e-3
    replay_capacity: int = 100_000
    exploration: float = 0.10
    policy_temperature: float = 0.75
    eval_games: int = 10
    save_every: int = 1
    checkpoint_dir: str = "checkpoints"
    resume_from: str | None = None
    seed: int | None = None
    save_games: bool = True


@dataclass(frozen=True)
class FourInARowSearchTrainingConfig:
    """Train the 4IR CNN from search-generated JSONL policy/value targets."""

    dataset_path: str
    epochs: int = 5
    batch_size: int = 128
    learning_rate: float = 1e-3
    value_loss_weight: float = 1.0
    hard_policy_loss_weight: float = 0.0
    checkpoint_dir: str = "checkpoints"
    seed: int | None = None
    mirror_augment: bool = True
    tactical_oversample: int = 0
    tactical_target_override: bool = False
    validation_dataset_path: str | None = None
    validation_fraction: float = 0.0
    model_kind: str = "tiny"
    channels: int = 64
    residual_blocks: int = 4
    best_metric: str = "val_policy_top1"


def latest_checkpoint_path(checkpoint_dir: str | Path = "checkpoints") -> Path:
    return Path(checkpoint_dir) / "four_in_a_row" / "latest.pt"
