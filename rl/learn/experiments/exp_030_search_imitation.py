"""Experiment 6/7: supervised imitation from search data."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rl.learn.common.metrics import with_learning_ladder_integrity
from rl.learn.imitation.policy_imitation import PolicyImitationConfig, train_policy_imitation
from rl.learn.imitation.value_imitation import (
    PolicyValueImitationConfig,
    train_policy_value_imitation,
)


@dataclass(frozen=True)
class SearchImitationExperimentConfig:
    dataset_path: str
    checkpoint_dir: str = "checkpoints"
    epochs: int = 5
    batch_size: int = 128
    policy_only: bool = False
    seed: int | None = None
    output_path: str | None = None


def run(config: SearchImitationExperimentConfig) -> dict[str, Any]:
    if config.policy_only:
        history = train_policy_imitation(
            PolicyImitationConfig(
                dataset_path=config.dataset_path,
                checkpoint_dir=config.checkpoint_dir,
                epochs=config.epochs,
                batch_size=config.batch_size,
                seed=config.seed,
            )
        )
        model_key = "imit_policy_ab_d4"
    else:
        history = train_policy_value_imitation(
            PolicyValueImitationConfig(
                dataset_path=config.dataset_path,
                checkpoint_dir=config.checkpoint_dir,
                epochs=config.epochs,
                batch_size=config.batch_size,
                seed=config.seed,
            )
        )
        model_key = "pv_resnet_ab_d4"

    report = {
        "experiment": "exp_030_search_imitation",
        "model_key": model_key,
        "epochs": config.epochs,
        "history": history,
        "metadata": with_learning_ladder_integrity(
            {
                "promotion_scoring_command": (
                    "python -m cli.score_rl_checkpoint --profile default "
                    "--dataset <validation.jsonl>"
                )
            },
            strict_matches=False,
        ),
    }
    if config.output_path is not None:
        path = Path(config.output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train 4IR policy/value imitation from search data."
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--policy-only", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    print(
        json.dumps(
            run(
                SearchImitationExperimentConfig(
                    dataset_path=args.dataset,
                    checkpoint_dir=args.checkpoint_dir,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    policy_only=args.policy_only,
                    seed=args.seed,
                    output_path=args.output,
                )
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
