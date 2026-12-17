"""Four in a Row learning entry points. Torch is loaded only for model operations."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from rl.contracts import LearningSpec, SelfPlayRequest, SupervisedRequest, TensorPolicy, TrainingRun
from rl.games.four_in_a_row.collection import target_features
from rl.games.four_in_a_row.config import (
    FourInARowSearchTrainingConfig,
    FourInARowTrainingConfig,
    latest_checkpoint_path,
)

if TYPE_CHECKING:
    from rl.search_data import SearchDataExample


def train(args: SupervisedRequest) -> TrainingRun:
    from rl.games.four_in_a_row.imitation import train_four_in_a_row_from_search_data

    config = FourInARowSearchTrainingConfig(
        dataset_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        value_loss_weight=args.value_loss_weight,
        hard_policy_loss_weight=args.hard_policy_loss_weight,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
        mirror_augment=not args.no_mirror_augment,
        tactical_oversample=args.tactical_oversample,
        tactical_target_override=args.tactical_target_override,
        validation_dataset_path=args.validation_data,
        validation_fraction=args.validation_fraction,
        model_kind=args.model_kind,
        channels=args.channels,
        residual_blocks=args.residual_blocks,
    )
    history = train_four_in_a_row_from_search_data(config)

    path = latest_checkpoint_path(args.checkpoint_dir)
    return TrainingRun(history, path, path.with_name("best.pt"))


def self_play(args: SelfPlayRequest) -> TrainingRun:
    from rl.games.four_in_a_row.self_play import train_four_in_a_row

    bootstrap_iterations = (
        args.bootstrap_iterations
        if args.bootstrap_iterations is not None
        else min(10, args.iterations)
    )
    config = FourInARowTrainingConfig(
        iterations=args.iterations,
        games_per_iteration=args.games_per_iter,
        bootstrap_iterations=bootstrap_iterations,
        train_steps=args.train_steps,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        replay_capacity=args.replay_capacity,
        exploration=args.exploration,
        policy_temperature=args.policy_temperature,
        eval_games=args.eval_games,
        save_every=args.save_every,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=(
            args.resume_from
            or (str(latest_checkpoint_path(args.checkpoint_dir)) if args.resume else None)
        ),
        seed=args.seed,
    )
    return TrainingRun(train_four_in_a_row(config), latest_checkpoint_path(args.checkpoint_dir))


def load_policy(path: Path) -> TensorPolicy:
    from rl.games.four_in_a_row.inference import load_four_in_a_row_policy_fn

    return cast(TensorPolicy, load_four_in_a_row_policy_fn(path))


def load_lookahead(path: Path) -> Callable[[Any, Any], int | None]:
    from rl.games.four_in_a_row.inference import load_four_in_a_row_state_policy_fn

    checkpoint = path if path.suffix == ".pt" else latest_checkpoint_path(path)
    return cast(Callable[[Any, Any], int | None], load_four_in_a_row_state_policy_fn(checkpoint))


def validate_data(path: Path) -> list[SearchDataExample]:
    from rl.games.four_in_a_row.data import load_training_data

    return load_training_data(path)[0]


def opening_suite(name: str) -> list[Any]:
    from games.four_in_a_row.openings import get_opening_suite

    return list(get_opening_suite(name))


def evaluate(**kwargs: Any) -> Any:
    from rl.games.four_in_a_row.evaluation import evaluate_four_in_a_row_checkpoint

    return evaluate_four_in_a_row_checkpoint(**kwargs)


def qualify(**kwargs: Any) -> dict[str, Any]:
    from rl.games.four_in_a_row.qualification import score_four_in_a_row_checkpoint

    return score_four_in_a_row_checkpoint(**kwargs)


SPEC = LearningSpec(
    "four_in_a_row",
    supervised=train,
    self_play=self_play,
    inference=load_policy,
    policy_value_lookahead=load_lookahead,
    evaluation=evaluate,
    promotion=qualify,
    validate_data=validate_data,
    opening_suite=opening_suite,
    target_features=target_features,
)
