"""Train policy/value models from search-generated JSONL data."""

from __future__ import annotations

import argparse

from rl.four_in_a_row_cnn import (
    FourInARowSearchTrainingConfig,
    train_four_in_a_row_from_search_data,
)
from rl.four_in_a_row_cnn import (
    latest_checkpoint_path as latest_4ir_checkpoint_path,
)
from rl.schotten_totten_mlp import (
    SchottenTottenMLPConfig,
    latest_checkpoint_path,
    train_schotten_totten_from_search_data,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train search-imitation policy")
    parser.add_argument(
        "--game",
        choices=["four_in_a_row", "schotten_totten"],
        default="schotten_totten",
        help="Game model to train.",
    )
    parser.add_argument("--data", required=True, help="Search-data JSONL path.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--value-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--hard-policy-loss-weight",
        type=float,
        default=0.0,
        help=(
            "Extra 4IR cross-entropy weight on the argmax policy target. "
            "Keeps soft search targets while pushing the model's top action "
            "toward the teacher's best action."
        ),
    )
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument(
        "--validation-data",
        default=None,
        help="Optional held-out JSONL validation set for 4IR search training.",
    )
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=0.0,
        help="Hold out this fraction of --data for 4IR validation.",
    )
    parser.add_argument(
        "--model-kind",
        choices=["tiny", "resnet"],
        default="tiny",
        help="4IR model architecture.",
    )
    parser.add_argument("--channels", type=int, default=64, help="4IR resnet channels.")
    parser.add_argument(
        "--residual-blocks",
        type=int,
        default=4,
        help="4IR resnet residual block count.",
    )
    parser.add_argument(
        "--no-mirror-augment",
        action="store_true",
        help="Disable left/right mirror augmentation for 4 in a Row.",
    )
    parser.add_argument(
        "--tactical-oversample",
        type=int,
        default=0,
        help="Extra copies for tactical 4IR states with wins, blocks, or unsafe moves.",
    )
    tactical_group = parser.add_mutually_exclusive_group()
    tactical_group.add_argument(
        "--tactical-target-override",
        dest="tactical_target_override",
        action="store_true",
        help=(
            "Rewrite tactical 4IR targets during training. Prefer baking these "
            "targets with cli.prepare_rl_dataset so validation and scoring match."
        ),
    )
    tactical_group.add_argument(
        "--no-tactical-target-override",
        dest="tactical_target_override",
        action="store_false",
        help="Keep prepared search policy targets on tactical 4IR states.",
    )
    parser.set_defaults(tactical_target_override=False)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.game == "four_in_a_row":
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

        print("\nSearch Policy Training: 4 in a Row")
        print(f"Data: {args.data}")
        print(f"Epochs: {args.epochs}")
        print(f"Mirror augment: {not args.no_mirror_augment}")
        print(f"Tactical oversample: {args.tactical_oversample}")
        print(f"Tactical target override: {args.tactical_target_override}")
        print(f"Hard policy loss weight: {args.hard_policy_loss_weight}")
        print(f"Model: {args.model_kind}")
        for row in history:
            val = ""
            if "val_policy_top1" in row:
                val = (
                    f" | ValTop1: {row['val_policy_top1']:.3f}"
                    f" | ValTop3: {row['val_policy_top3']:.3f}"
                )
            print(
                f"Epoch {int(row['epoch'])}/{args.epochs} | "
                f"Loss: {row['loss']:.4f} | "
                f"Policy: {row['policy_loss']:.4f} | "
                f"HardPolicy: {row.get('hard_policy_loss', 0.0):.4f} | "
                f"Value: {row['value_loss']:.4f} | "
                f"Examples: {int(row['examples'])}"
                f"{val}"
            )
        print(f"Latest checkpoint: {latest_4ir_checkpoint_path(args.checkpoint_dir)}")
        print(
            f"Best checkpoint: {latest_4ir_checkpoint_path(args.checkpoint_dir).with_name('best.pt')}"
        )
        return

    schotten_config = SchottenTottenMLPConfig(
        dataset_path=args.data,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        hidden_size=args.hidden_size,
        value_loss_weight=args.value_loss_weight,
        checkpoint_dir=args.checkpoint_dir,
        seed=args.seed,
    )
    history = train_schotten_totten_from_search_data(schotten_config)

    print("\nSearch Policy Training: Schotten Totten")
    print(f"Data: {args.data}")
    print(f"Epochs: {args.epochs}")
    for row in history:
        print(
            f"Epoch {int(row['epoch'])}/{args.epochs} | "
            f"Loss: {row['loss']:.4f} | "
            f"Policy: {row['policy_loss']:.4f} | "
            f"Value: {row['value_loss']:.4f}"
        )
    print(f"Latest checkpoint: {latest_checkpoint_path(args.checkpoint_dir)}")


if __name__ == "__main__":
    main()
