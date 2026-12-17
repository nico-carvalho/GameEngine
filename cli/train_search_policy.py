"""Train policy/value models from search-generated JSONL data."""

from __future__ import annotations

import argparse
from dataclasses import fields
from pathlib import Path

from games.registry import get_game_spec
from rl.contracts import SupervisedRequest
from rl.registry import get_learner, learning_games

# Compatibility for scripts that import the original choices.
SUPERVISED_GAMES = learning_games("supervised")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train search-imitation policy")
    parser.add_argument(
        "--game",
        choices=learning_games("supervised"),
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
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the input and optional holdout without training or loading Torch.",
    )
    args = parser.parse_args()

    spec = get_learner(args.game)
    if args.validate_only:
        if spec.validate_data is None:
            parser.error("Dataset validation unavailable")
        rows = spec.validate_data(Path(args.data))
        if args.validation_data:
            from rl.dataset_split import require_disjoint

            require_disjoint(rows, spec.validate_data(Path(args.validation_data)))
        print(f"Validated {len(rows)} training examples")
        return
    if spec.supervised is None:
        parser.error("No supervised trainer registered")
    request = SupervisedRequest(
        **{f.name: getattr(args, f.name) for f in fields(SupervisedRequest)}
    )
    run = spec.supervised(request)
    print(f"\nSearch Policy Training: {get_game_spec(args.game).display_name}")
    print(f"Data: {args.data}")
    print(f"Epochs: {args.epochs}")
    for row in run.history:
        metrics = [f"Loss: {row['loss']:.4f}"]
        for field, label, fmt in (
            ("policy_loss", "Policy", ".4f"),
            ("hard_policy_loss", "HardPolicy", ".4f"),
            ("value_loss", "Value", ".4f"),
            ("examples", "Examples", ".0f"),
            ("val_policy_top1", "ValTop1", ".3f"),
            ("val_policy_top3", "ValTop3", ".3f"),
        ):
            if field in row:
                metrics.append(f"{label}: {row[field]:{fmt}}")
        print(f"Epoch {int(row['epoch'])}/{args.epochs} | " + " | ".join(metrics))
    print(f"Latest checkpoint: {run.latest}")
    if run.best is not None:
        print(f"Best checkpoint: {run.best}")


if __name__ == "__main__":
    main()
