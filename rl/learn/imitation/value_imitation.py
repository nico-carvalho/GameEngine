"""Policy/value imitation wrappers for the current 4IR CNN trainer."""

from __future__ import annotations

from dataclasses import dataclass

from rl.search_data import read_search_data


@dataclass(frozen=True)
class PolicyValueImitationConfig:
    dataset_path: str
    checkpoint_dir: str = "checkpoints"
    epochs: int = 5
    batch_size: int = 128
    learning_rate: float = 1e-3
    value_loss_weight: float = 1.0
    hard_policy_loss_weight: float = 0.0
    seed: int | None = None
    model_key: str = "pv_resnet_ab_d4"
    mirror_augment: bool = True
    tactical_oversample: int = 0
    validation_fraction: float = 0.0


def load_value_targets(dataset_path: str) -> list[float]:
    return [float(example.value_target) for example in read_search_data(dataset_path)]


def train_policy_value_imitation(
    config: PolicyValueImitationConfig,
) -> list[dict[str, float]]:
    from rl.four_in_a_row_cnn import (
        FourInARowSearchTrainingConfig,
        train_four_in_a_row_from_search_data,
    )

    return train_four_in_a_row_from_search_data(
        FourInARowSearchTrainingConfig(
            dataset_path=config.dataset_path,
            epochs=config.epochs,
            batch_size=config.batch_size,
            learning_rate=config.learning_rate,
            value_loss_weight=config.value_loss_weight,
            hard_policy_loss_weight=config.hard_policy_loss_weight,
            checkpoint_dir=config.checkpoint_dir,
            seed=config.seed,
            mirror_augment=config.mirror_augment,
            tactical_oversample=config.tactical_oversample,
            validation_fraction=config.validation_fraction,
        )
    )
