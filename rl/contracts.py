"""Runtime learning capabilities. No framework or game imports at runtime."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

if TYPE_CHECKING:
    from engine.game import Game
    from rl.search_data import SearchDataExample

Capability = Literal[
    "collection", "supervised", "self_play", "inference", "evaluation", "promotion"
]


class TensorPolicy(Protocol):
    def __call__(self, observation: list[float], mask: list[int], /) -> int: ...


@dataclass(frozen=True)
class SupervisedRequest:
    data: str
    checkpoint_dir: str = "checkpoints"
    epochs: int = 5
    batch_size: int = 128
    learning_rate: float = 1e-3
    hidden_size: int = 256
    value_loss_weight: float = 1.0
    hard_policy_loss_weight: float = 0.0
    validation_data: str | None = None
    validation_fraction: float = 0.0
    model_kind: str = "tiny"
    channels: int = 64
    residual_blocks: int = 4
    no_mirror_augment: bool = False
    tactical_oversample: int = 0
    tactical_target_override: bool = False
    seed: int | None = None


@dataclass(frozen=True)
class SelfPlayRequest:
    iterations: int
    games_per_iter: int
    checkpoint_dir: str
    bootstrap_iterations: int | None
    train_steps: int
    batch_size: int
    learning_rate: float
    replay_capacity: int
    exploration: float
    policy_temperature: float
    eval_games: int
    save_every: int
    resume: bool
    resume_from: str | None
    seed: int | None


@dataclass(frozen=True)
class TrainingRun:
    """Supervised history requires epoch and loss. Additional metrics are optional."""

    history: Sequence[dict[str, Any]]
    latest: Path
    best: Path | None = None


@dataclass(frozen=True)
class LearningSpec:
    """Optional entry points. Promotion checks eligibility and never publishes a model."""

    key: str
    collection: bool = True
    supervised: Callable[[SupervisedRequest], TrainingRun] | None = None
    self_play: Callable[[SelfPlayRequest], TrainingRun] | None = None
    inference: Callable[[Path], TensorPolicy] | None = None
    policy_value_lookahead: Callable[[Path], Callable[[Any, Any], int | None]] | None = None
    evaluation: Callable[..., Any] | None = None
    promotion: Callable[..., dict[str, Any]] | None = None
    validate_data: Callable[[Path], list[SearchDataExample]] | None = None
    opening_suite: Callable[[str], Sequence[Any]] | None = None
    target_features: (
        Callable[[Game, Any, list[float | None] | None], tuple[list[str], float]] | None
    ) = None

    @property
    def policy_only(self) -> Callable[[Path], TensorPolicy] | None:
        """Greedy tensor policy, without evaluating successor states."""
        return self.inference
