"""Fixed actor-view dimensions, training configuration and validated data."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rl.provenance import (
    validate_learning_examples,
)
from rl.search_data import SearchDataExample, read_search_data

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


def latest_checkpoint_path(checkpoint_dir: str | Path = "checkpoints") -> Path:
    return Path(checkpoint_dir) / "schotten_totten_search" / "latest.pt"


def validate_examples(examples: list[SearchDataExample]) -> None:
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


def load_dataset(path: str | Path) -> list[SearchDataExample]:
    examples = read_search_data(path)
    validate_examples(examples)
    return examples
