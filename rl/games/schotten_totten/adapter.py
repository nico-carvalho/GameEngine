"""Schotten Totten runs supervised learning on public observations."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, cast

from rl.contracts import LearningSpec, SupervisedRequest, TensorPolicy, TrainingRun

if TYPE_CHECKING:
    from rl.search_data import SearchDataExample


def validate_data(path: Path) -> list[SearchDataExample]:
    from rl.games.schotten_totten.data import load_dataset

    return load_dataset(path)


def train(args: SupervisedRequest) -> TrainingRun:
    from rl.games.schotten_totten.data import SchottenTottenMLPConfig, latest_checkpoint_path
    from rl.games.schotten_totten.training import train_schotten_totten_from_search_data

    config = SchottenTottenMLPConfig(
        dataset_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        hidden_size=args.hidden_size,
        value_loss_weight=args.value_loss_weight,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
    )
    return TrainingRun(
        train_schotten_totten_from_search_data(config), latest_checkpoint_path(args.checkpoint_dir)
    )


def load_policy(path: Path) -> TensorPolicy:
    from rl.games.schotten_totten.inference import load_schotten_totten_policy_fn

    return cast(TensorPolicy, load_schotten_totten_policy_fn(path))


SPEC = LearningSpec(
    "schotten_totten", supervised=train, inference=load_policy, validate_data=validate_data
)
